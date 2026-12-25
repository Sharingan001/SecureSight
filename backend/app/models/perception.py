"""The base of the detectors trained for SecureSight: Meta's Perception Encoder (Apache 2.0).

Training changed only its LayerNorms and added a last layer. Those numbers are in weights/<name>.safetensors;
the detectors share the rest, 1.2 GB, in memory.
"""

from __future__ import annotations

import copy
import threading
from pathlib import Path

import numpy as np

from app.config import settings

# The retrained numbers only fit this exact version of the base model.
_BASE = "timm/vit_pe_core_large_patch14_336.fb@e63206c8e3a0e9b699e40f31080eebd78fd2258e"
_WEIGHTS = Path(__file__).resolve().parents[2] / "weights"
SIZE = 336

_models: dict[str, tuple] = {}
_lock = threading.Lock()  # the detectors run at the same time, and the first one loads the base


def _load(name: str) -> tuple:
    """(body, head) of one detector. Raises if that fails, and is tried again on the next analysis."""
    import timm
    import torch
    from safetensors.torch import load_file
    with _lock:
        if name not in _models:
            trained = load_file(_WEIGHTS / f"{name}.safetensors")
            if _models:
                base = next(iter(_models.values()))[0]
                shared = {id(t): t for m in base.modules() if not isinstance(m, torch.nn.LayerNorm)
                          for t in (*m.parameters(recurse=False), *m.buffers(recurse=False))}
                body = copy.deepcopy(base, shared)
            else:
                body = timm.create_model("vit_pe_core_large_patch14_336.fb", pretrained=True, num_classes=0,
                                         pretrained_cfg_overlay={"hf_hub_id": _BASE})
            head = torch.nn.Linear(body.num_features, 2)
            head.load_state_dict({k[5:]: v for k, v in trained.items() if k.startswith("head.")})
            unknown = body.load_state_dict({k[5:]: v for k, v in trained.items() if k.startswith("body.")},
                                           strict=False).unexpected_keys
            if unknown:
                raise RuntimeError(f"weights do not fit the base model: {unknown[:3]}")
            if settings.resolved_device == "cuda":  # as in training: half precision except the LayerNorms
                body.to(torch.bfloat16)
                for module in body.modules():
                    if isinstance(module, torch.nn.LayerNorm):
                        module.float()
            for part in (body, head):
                part.requires_grad_(False).eval().to(settings.resolved_device)
            _models[name] = body, head
    return _models[name]


def examine(name: str, squares: list[np.ndarray]) -> float:
    """Mean raw output of a detector for BGR squares of SIZE pixels: higher is more suspicious."""
    import torch
    body, head = _load(name)
    device = settings.resolved_device
    x = torch.from_numpy(np.stack(squares)[..., ::-1].copy()).permute(0, 3, 1, 2).to(device).float() / 127.5 - 1
    with torch.inference_mode(), torch.autocast(device, torch.bfloat16, enabled=device == "cuda"):
        out = head(torch.nn.functional.normalize(body(x), dim=1) * 16).float()
    return (out[:, 1] - out[:, 0]).mean().item()
