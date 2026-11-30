"""
LinguaLens — Multilingual Aspect, Stance, Emotion & Discourse Intelligence.
"""

from .pipeline import LinguaLensEngine, analyze_text, analyze_dataframe

__all__ = ["LinguaLensEngine", "analyze_text", "analyze_dataframe"]
__version__ = "2.0.0"
