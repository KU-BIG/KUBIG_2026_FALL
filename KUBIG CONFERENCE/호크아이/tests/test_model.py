"""Model tests. For now only checks the tiny CLIP fixture."""
from __future__ import annotations


def test_tiny_clip_has_24_encoder_layers(tiny_clip):
    assert len(tiny_clip.vision_model.encoder.layers) == 24
