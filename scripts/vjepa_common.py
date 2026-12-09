"""Shared Phase 1/2 encoder, spatial preprocessing, and uniform sampling."""
import gc
from functools import lru_cache
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]


def load_encoder(checkpoint):
    import torch
    sys.path.insert(0, str(ROOT / "vendor/vjepa2"))
    from app.vjepa_2_1.models.vision_transformer import vit_base

    model = vit_base(
        img_size=(384, 384), patch_size=16, tubelet_size=2, num_frames=64,
        use_sdpa=True, use_silu=False, wide_silu=True, uniform_power=False,
        use_rope=True, img_temporal_dim_size=1, interpolate_rope=True,
    )
    weights = torch.load(checkpoint, map_location="cpu", weights_only=True, mmap=True)
    state = {k.replace("module.", "").replace("backbone.", ""): v
             for k, v in weights["ema_encoder"].items()}
    loaded = model.load_state_dict(state, strict=True)
    details = {
        "checkpoint_key": "ema_encoder", "strict_load": True,
        "missing_keys": loaded.missing_keys, "unexpected_keys": loaded.unexpected_keys,
        "parameters": sum(p.numel() for p in model.parameters()),
    }
    del state, weights
    model.requires_grad_(False).eval()
    gc.collect()
    return model, details


@lru_cache(maxsize=1)
def preprocessor():
    sys.path.insert(0, str(ROOT / "vendor/vjepa2"))
    from evals.hub.preprocessor import vjepa2_preprocessor
    return vjepa2_preprocessor(crop_size=384)


def preprocess_frames(frames):
    return preprocessor()(frames)[0].unsqueeze(0).contiguous()


def uniform_indices(decoded_frame_count, budget):
    import numpy as np
    if decoded_frame_count < 1 or budget < 1:
        raise ValueError("Frame count and budget must both be positive")
    return np.linspace(0, decoded_frame_count - 1, budget, dtype=np.int64)
