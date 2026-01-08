"""
Configuration management
"""
from __future__ import annotations
from dataclasses import dataclass, field
from typing import Optional, Set, List
from pathlib import Path
import json
import os


@dataclass
class Config:
    """Application configuration"""
    # Paths
    data_dir: str = "data"
    cache_dir: str = "data/cache"
    db_path: str = "data/cards.db"

    # API settings
    scryfall_delay: float = 0.1  # Seconds between API requests

    # Search settings
    default_min_cards: int = 2
    default_max_cards: int = 4
    default_min_confidence: float = 0.5
    default_max_results: int = 100

    # GPU settings
    use_gpu: bool = True
    gpu_device_id: int = 0
    gpu_batch_size: int = 10000

    # Web server settings
    web_host: str = "0.0.0.0"
    web_port: int = 8000

    @classmethod
    def load(cls, path: Optional[str] = None) -> Config:
        """Load configuration from file"""
        if path is None:
            path = os.environ.get('MTG_COMBO_CONFIG', 'config.json')

        if Path(path).exists():
            with open(path, 'r') as f:
                data = json.load(f)
            return cls(**data)

        return cls()

    def save(self, path: str = 'config.json'):
        """Save configuration to file"""
        with open(path, 'w') as f:
            json.dump(self.__dict__, f, indent=2)


def setup_logger(name: str = 'mtg_combo_finder', level: str = 'INFO'):
    """Set up logging"""
    import logging

    logger = logging.getLogger(name)
    logger.setLevel(getattr(logging, level.upper()))

    if not logger.handlers:
        handler = logging.StreamHandler()
        formatter = logging.Formatter(
            '%(asctime)s - %(name)s - %(levelname)s - %(message)s'
        )
        handler.setFormatter(formatter)
        logger.addHandler(handler)

    return logger
