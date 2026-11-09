"""Shared test fixtures. Tiny CLIP keeps 24 blocks so depth/fork logic matches ViT-L (AGENTS 5)."""
from __future__ import annotations

import sys
from pathlib import Path

import pytest

# Make `import g2s` work for plain `pytest tests -q` (no package install, no extra config file).
REPO = Path(__file__).resolve().parents[1]
if str(REPO) not in sys.path:
    sys.path.insert(0, str(REPO))

import torch
from transformers import CLIPVisionConfig, CLIPVisionModelWithProjection

TINY_CLIP_CONFIG = dict(
    hidden_size=32,
    intermediate_size=64,
    num_hidden_layers=24,
    num_attention_heads=2,
    image_size=28,
    patch_size=14,
    projection_dim=24,
)


@pytest.fixture
def tiny_clip() -> CLIPVisionModelWithProjection:
    """Randomly initialized tiny CLIP vision model with projection (CPU, fixed seed)."""
    torch.manual_seed(0)
    model = CLIPVisionModelWithProjection(CLIPVisionConfig(**TINY_CLIP_CONFIG))
    return model.eval()
