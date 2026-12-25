"""Subject-agnostic linear relighting primitives and Gaussian PBR shading."""

from .light import Studio
from .shading import shade

__all__ = ["Studio", "shade"]
