"""Shared hardware detection, model loading, loss, and metadata helpers."""

from __future__ import annotations

import importlib.metadata
import importlib.util
import platform
import random
import subprocess
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
import yaml
from torch.utils.data import Dataset
from transformers import AutoModelForSequenceClassification, AutoTokenizer


@dataclass(frozen=True)
class HardwareConfig:
    device_type: str
    device_name: str
    cuda_available: bool
    compute_capability: tuple[int, int] | None
    total_vram_gb: float | None
    dtype_name: str
    attn_implementation: str
    is_t4_fallback: bool

    @property
    def torch_dtype(self) -> torch.dtype:
        if self.dtype_name == "bfloat16":
            return torch.bfloat16
        if self.dtype_name == "float16":
            return torch.float16
        return torch.float32

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


def detect_hardware(prefer_flash_attn: bool = True) -> HardwareConfig:
    """Detect GPU capabilities at runtime (A100 bf16/FA2 vs T4 fp16/sdpa vs MPS/CPU)."""
    if torch.cuda.is_available():
        idx = torch.cuda.current_device()
        props = torch.cuda.get_device_properties(idx)
        name = props.name
        cc = (int(props.major), int(props.minor))
        vram_gb = round(props.total_memory / (1024**3), 2)

        supports_bf16 = cc[0] >= 8 and bool(torch.cuda.is_bf16_supported())
        is_t4 = (not supports_bf16) or ("T4" in name.upper()) or vram_gb < 20.0

        if supports_bf16:
            dtype_name = "bfloat16"
            has_fa2 = importlib.util.find_spec("flash_attn") is not None
            attn_impl = "flash_attention_2" if (prefer_flash_attn and has_fa2) else "sdpa"
        else:
            dtype_name = "float16"
            attn_impl = "sdpa"

        return HardwareConfig(
            device_type="cuda",
            device_name=name,
            cuda_available=True,
            compute_capability=cc,
            total_vram_gb=vram_gb,
            dtype_name=dtype_name,
            attn_implementation=attn_impl,
            is_t4_fallback=is_t4,
        )

    if getattr(torch.backends, "mps", None) and torch.backends.mps.is_available():
        return HardwareConfig(
            device_type="mps",
            device_name=f"Apple MPS ({platform.machine()})",
            cuda_available=False,
            compute_capability=None,
            total_vram_gb=None,
            dtype_name="float32",
            attn_implementation="sdpa",
            is_t4_fallback=False,
        )

    return HardwareConfig(
        device_type="cpu",
        device_name=f"CPU ({platform.processor() or platform.machine()})",
        cuda_available=False,
        compute_capability=None,
        total_vram_gb=None,
        dtype_name="float32",
        attn_implementation="sdpa",
        is_t4_fallback=False,
    )


def set_global_seed(seed: int) -> None:
    """Fix Python, NumPy, and PyTorch RNG seeds for reproducibility."""
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def get_git_commit() -> str:
    """Return current HEAD commit SHA or 'uncommitted'."""
    try:
        out = subprocess.check_output(
            ["git", "rev-parse", "HEAD"],
            stderr=subprocess.DEVNULL,
            text=True,
        ).strip()
        return out or "uncommitted"
    except Exception:
        return "uncommitted"


def get_library_versions() -> dict[str, str]:
    """Record key runtime package versions."""
    pkgs = ["torch", "transformers", "accelerate", "datasets", "pyarrow", "scikit-learn", "pandas"]
    versions: dict[str, str] = {"python": platform.python_version()}
    for pkg in pkgs:
        try:
            versions[pkg] = importlib.metadata.version(pkg)
        except importlib.metadata.PackageNotFoundError:
            versions[pkg] = "not-installed"
    return versions


def load_yaml_config(path: Path) -> dict[str, Any]:
    """Load an experiment YAML configuration file."""
    cfg = yaml.safe_load(path.read_text(encoding="utf-8"))
    if not isinstance(cfg, dict):
        raise ValueError(f"Expected mapping in config {path}")
    return cfg


def load_tokenizer_and_model(
    model_name_or_path: str,
    *,
    hw: HardwareConfig,
    num_labels: int = 2,
    use_lora: bool = False,
    lora_r: int = 16,
    lora_alpha: int = 32,
    for_training: bool = False,
) -> tuple[Any, Any, str]:
    """Load tokenizer and sequence classification model with safe attention fallback.

    With ``for_training=True`` the weights are kept in float32 (master weights) and mixed
    precision comes only from autocast. Loading half-precision weights for training breaks
    both GPU paths: fp16 + GradScaler raises "Attempting to unscale FP16 gradients", and
    bf16 weights silently round away AdamW updates of ~lr size (1.0 + 1.5e-5 == 1.0 in bf16).
    Inference (``for_training=False``) loads directly in the hardware's half dtype.
    """
    tokenizer = AutoTokenizer.from_pretrained(model_name_or_path)
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token or tokenizer.unk_token
    if tokenizer.pad_token_id is None and tokenizer.eos_token_id is not None:
        tokenizer.pad_token_id = tokenizer.eos_token_id

    attn_used = hw.attn_implementation
    weight_dtype = torch.float32 if for_training else hw.torch_dtype
    load_kwargs: dict[str, Any] = {
        "num_labels": num_labels,
        "dtype": weight_dtype,
    }
    try:
        model = AutoModelForSequenceClassification.from_pretrained(
            model_name_or_path,
            attn_implementation=attn_used,
            **load_kwargs,
        )
    except Exception:
        # Retry with standard sdpa (or default) if flash_attention_2 or dtype kwarg fails
        attn_used = "sdpa"
        try:
            model = AutoModelForSequenceClassification.from_pretrained(
                model_name_or_path,
                attn_implementation="sdpa",
                **load_kwargs,
            )
        except TypeError:
            model = AutoModelForSequenceClassification.from_pretrained(
                model_name_or_path,
                num_labels=num_labels,
                torch_dtype=weight_dtype,
            )

    if getattr(model.config, "pad_token_id", None) is None and tokenizer.pad_token_id is not None:
        model.config.pad_token_id = tokenizer.pad_token_id

    if use_lora:
        from peft import LoraConfig, TaskType, get_peft_model

        lora_cfg = LoraConfig(
            task_type=TaskType.SEQ_CLS,
            r=lora_r,
            lora_alpha=lora_alpha,
            lora_dropout=0.05,
            target_modules="all-linear",
        )
        model = get_peft_model(model, lora_cfg)

    return tokenizer, model, attn_used


def load_saved_checkpoint(
    checkpoint_dir: Path,
    *,
    hw: HardwareConfig,
    is_lora: bool = False,
) -> tuple[Any, Any, str]:
    """Load a saved TinyGuard checkpoint (full model or PEFT/LoRA adapter) for inference."""
    adapter_cfg = checkpoint_dir / "adapter_config.json"
    if is_lora or adapter_cfg.exists():
        from peft import PeftConfig, PeftModel

        peft_cfg = PeftConfig.from_pretrained(str(checkpoint_dir))
        tokenizer, base_model, attn_used = load_tokenizer_and_model(
            peft_cfg.base_model_name_or_path,
            hw=hw,
            num_labels=2,
            use_lora=False,
        )
        model = PeftModel.from_pretrained(base_model, str(checkpoint_dir))
        return tokenizer, model, attn_used

    return load_tokenizer_and_model(
        str(checkpoint_dir),
        hw=hw,
        num_labels=2,
        use_lora=False,
    )


class TokenizedCallDataset(Dataset):
    """In-memory tokenized dataset paired with binary labels."""

    def __init__(self, encodings: list[dict[str, list[int]]], labels: list[int] | None = None):
        self.encodings = encodings
        self.labels = labels

    def __len__(self) -> int:
        return len(self.encodings)

    def __getitem__(self, idx: int) -> dict[str, Any]:
        item = dict(self.encodings[idx])
        if self.labels is not None:
            item["labels"] = int(self.labels[idx])
        return item


class DynamicPaddingCollator:
    """Pad each batch dynamically to the longest sequence in that batch."""

    def __init__(self, pad_token_id: int, *, pad_to_multiple_of: int | None = 8):
        self.pad_token_id = pad_token_id
        self.pad_to_multiple_of = pad_to_multiple_of

    def __call__(self, features: list[dict[str, Any]]) -> dict[str, torch.Tensor]:
        max_len = max(len(f["input_ids"]) for f in features)
        if self.pad_to_multiple_of and max_len % self.pad_to_multiple_of != 0:
            max_len = ((max_len // self.pad_to_multiple_of) + 1) * self.pad_to_multiple_of

        batch_ids: list[list[int]] = []
        batch_mask: list[list[int]] = []
        has_labels = "labels" in features[0]
        batch_labels: list[int] = []

        for f in features:
            ids = f["input_ids"]
            mask = f["attention_mask"]
            pad_len = max_len - len(ids)
            batch_ids.append(ids + [self.pad_token_id] * pad_len)
            batch_mask.append(mask + [0] * pad_len)
            if has_labels:
                batch_labels.append(int(f["labels"]))

        out: dict[str, torch.Tensor] = {
            "input_ids": torch.tensor(batch_ids, dtype=torch.long),
            "attention_mask": torch.tensor(batch_mask, dtype=torch.long),
        }
        if has_labels:
            out["labels"] = torch.tensor(batch_labels, dtype=torch.long)
        return out


class FocalLoss(nn.Module):
    """Multi-class (2-label) focal loss with optional per-class alpha weights."""

    def __init__(self, weight: torch.Tensor | None = None, gamma: float = 2.0):
        super().__init__()
        self.weight = weight
        self.gamma = gamma

    def forward(self, logits: torch.Tensor, targets: torch.Tensor) -> torch.Tensor:
        log_probs = F.log_softmax(logits, dim=-1)
        probs = torch.exp(log_probs)
        target_log_p = log_probs.gather(1, targets.unsqueeze(1)).squeeze(1)
        target_p = probs.gather(1, targets.unsqueeze(1)).squeeze(1)
        loss = -((1.0 - target_p) ** self.gamma) * target_log_p
        if self.weight is not None:
            alpha = self.weight.to(logits.device).gather(0, targets)
            loss = loss * alpha
        return loss.mean()


def build_loss_fn(
    *,
    loss_type: str,
    train_labels: np.ndarray,
    device: torch.device,
    focal_gamma: float = 2.0,
) -> nn.Module:
    """Create loss function weighted from train split positive rate only."""
    n_total = len(train_labels)
    n_pos = int(train_labels.sum())
    n_neg = n_total - n_pos
    if n_pos == 0 or n_neg == 0:
        weights = torch.tensor([1.0, 1.0], dtype=torch.float32, device=device)
    else:
        w0 = n_total / (2.0 * n_neg)
        w1 = n_total / (2.0 * n_pos)
        weights = torch.tensor([w0, w1], dtype=torch.float32, device=device)

    if loss_type == "weighted_ce":
        return nn.CrossEntropyLoss(weight=weights)
    if loss_type == "ce":
        return nn.CrossEntropyLoss()
    if loss_type == "focal":
        return FocalLoss(weight=weights, gamma=focal_gamma)
    raise ValueError(f"Unknown loss_type {loss_type!r}; choose weighted_ce, ce, or focal")


@torch.no_grad()
def predict_scores(
    model: nn.Module,
    texts: list[str],
    *,
    tokenizer: Any,
    max_length: int,
    batch_size: int,
    hw: HardwareConfig,
) -> np.ndarray:
    """Compute violation probabilities P(label=1) for formatted texts."""
    from torch.utils.data import DataLoader

    model.eval()
    encodings = [
        tokenizer(t, truncation=True, max_length=max_length)
        for t in texts
    ]
    ds = TokenizedCallDataset(encodings)
    collator = DynamicPaddingCollator(
        tokenizer.pad_token_id or 0,
        pad_to_multiple_of=8 if hw.device_type == "cuda" else None,
    )
    loader = DataLoader(ds, batch_size=batch_size, shuffle=False, collate_fn=collator)

    device = torch.device(hw.device_type)
    scores: list[np.ndarray] = []
    use_autocast = hw.device_type == "cuda" and hw.dtype_name in {"bfloat16", "float16"}

    for batch in loader:
        input_ids = batch["input_ids"].to(device)
        attention_mask = batch["attention_mask"].to(device)
        if use_autocast:
            with torch.amp.autocast(device_type="cuda", dtype=hw.torch_dtype):
                logits = model(input_ids=input_ids, attention_mask=attention_mask).logits
        else:
            logits = model(input_ids=input_ids, attention_mask=attention_mask).logits
        probs = F.softmax(logits.float(), dim=-1)[:, 1].cpu().numpy()
        scores.append(probs)

    return np.concatenate(scores, axis=0) if scores else np.array([], dtype=float)
