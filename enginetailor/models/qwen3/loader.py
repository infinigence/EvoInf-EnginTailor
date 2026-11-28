"""Legacy Qwen/Llama checkpoint entrypoints.

The shared reader lives in enginetailor.checkpoint. Keep these names while existing
judges and callers use the historical family-local import path. Target-specific
weight packing and checkpoint identity checks stay outside the raw reader.
"""
from enginetailor.checkpoint import find_model_dir
from enginetailor.checkpoint import load_safetensors_checkpoint as load_qwen3

__all__ = ["find_model_dir", "load_qwen3"]
