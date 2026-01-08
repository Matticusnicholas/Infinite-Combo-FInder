"""
MTG Infinite Combo Finder
GPU-accelerated Magic: The Gathering infinite combo detection for Standard format
"""

__version__ = "1.0.0"
__author__ = "MTG Combo Finder Team"

from .combo_detector.finder import ComboFinder
from .cards.database import CardDatabase
from .rules_engine.game import GameState

__all__ = ["ComboFinder", "CardDatabase", "GameState"]
