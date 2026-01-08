"""
Card Database - Fetches and caches card data from Scryfall API
"""
from __future__ import annotations
import asyncio
import aiohttp
import json
import sqlite3
import time
from pathlib import Path
from typing import List, Optional, Dict, Any, Set
from dataclasses import asdict
import logging

from .models import Card, CardType, Color, Supertype, ManaCost, Ability
from .ability_parser import AbilityParser

logger = logging.getLogger(__name__)


class CardDatabase:
    """
    Database for Magic: The Gathering cards.
    Fetches from Scryfall API and caches locally.
    """

    SCRYFALL_API = "https://api.scryfall.com"
    RATE_LIMIT_DELAY = 0.1  # 100ms between requests (Scryfall recommends 50-100ms)

    def __init__(self, db_path: str = "data/cards.db", cache_dir: str = "data/cache"):
        self.db_path = Path(db_path)
        self.cache_dir = Path(cache_dir)
        self.db_path.parent.mkdir(parents=True, exist_ok=True)
        self.cache_dir.mkdir(parents=True, exist_ok=True)

        self._cards: Dict[str, Card] = {}
        self._cards_by_name: Dict[str, Card] = {}
        self._standard_cards: List[Card] = []
        self._ability_parser = AbilityParser()

        self._init_database()

    def _init_database(self):
        """Initialize SQLite database for card caching"""
        conn = sqlite3.connect(self.db_path)
        cursor = conn.cursor()

        cursor.execute("""
            CREATE TABLE IF NOT EXISTS cards (
                id TEXT PRIMARY KEY,
                name TEXT NOT NULL,
                oracle_id TEXT,
                data JSON NOT NULL,
                updated_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP
            )
        """)

        cursor.execute("""
            CREATE TABLE IF NOT EXISTS metadata (
                key TEXT PRIMARY KEY,
                value TEXT,
                updated_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP
            )
        """)

        cursor.execute("""
            CREATE INDEX IF NOT EXISTS idx_cards_name ON cards(name)
        """)

        cursor.execute("""
            CREATE INDEX IF NOT EXISTS idx_cards_oracle_id ON cards(oracle_id)
        """)

        conn.commit()
        conn.close()

    async def fetch_standard_cards(self, force_refresh: bool = False) -> List[Card]:
        """
        Fetch all Standard-legal cards from Scryfall.
        Uses bulk data for efficiency.
        """
        cache_file = self.cache_dir / "standard_cards.json"

        # Check cache
        if not force_refresh and cache_file.exists():
            cache_age = time.time() - cache_file.stat().st_mtime
            if cache_age < 86400:  # 24 hours
                logger.info("Loading Standard cards from cache...")
                return await self._load_cached_cards(cache_file)

        logger.info("Fetching Standard cards from Scryfall...")
        cards = await self._fetch_standard_from_api()

        # Cache the results
        await self._cache_cards(cards, cache_file)

        return cards

    async def _fetch_standard_from_api(self) -> List[Card]:
        """Fetch Standard-legal cards using Scryfall search API"""
        cards = []
        next_page = f"{self.SCRYFALL_API}/cards/search?q=f:standard&unique=cards"

        async with aiohttp.ClientSession() as session:
            while next_page:
                async with session.get(next_page) as response:
                    if response.status == 200:
                        data = await response.json()

                        for card_data in data.get('data', []):
                            card = self._parse_card(card_data)
                            if card:
                                cards.append(card)
                                self._cards[card.id] = card
                                self._cards_by_name[card.name.lower()] = card

                        # Check for more pages
                        if data.get('has_more'):
                            next_page = data.get('next_page')
                            await asyncio.sleep(self.RATE_LIMIT_DELAY)
                        else:
                            next_page = None
                    elif response.status == 429:
                        # Rate limited, wait and retry
                        logger.warning("Rate limited, waiting...")
                        await asyncio.sleep(1)
                    else:
                        logger.error(f"API error: {response.status}")
                        break

        self._standard_cards = cards
        logger.info(f"Fetched {len(cards)} Standard-legal cards")
        return cards

    def _parse_card(self, data: Dict[str, Any]) -> Optional[Card]:
        """Parse Scryfall card data into Card model"""
        try:
            # Handle double-faced cards
            if 'card_faces' in data and data.get('layout') in ['transform', 'modal_dfc', 'adventure']:
                # Use front face for main data
                face_data = data['card_faces'][0]
                oracle_text = face_data.get('oracle_text', '')
                mana_cost_str = face_data.get('mana_cost', '')
                power = face_data.get('power')
                toughness = face_data.get('toughness')
            else:
                oracle_text = data.get('oracle_text', '')
                mana_cost_str = data.get('mana_cost', '')
                power = data.get('power')
                toughness = data.get('toughness')

            # Parse type line
            type_line = data.get('type_line', '')
            card_types = self._parse_types(type_line)
            subtypes = self._parse_subtypes(type_line)
            supertypes = self._parse_supertypes(type_line)

            # Parse colors
            colors = {Color(c) for c in data.get('colors', [])}
            color_identity = {Color(c) for c in data.get('color_identity', [])}

            # Parse mana cost
            mana_cost = ManaCost.from_string(mana_cost_str) if mana_cost_str else None

            # Parse abilities
            abilities = self._ability_parser.parse_abilities(oracle_text)

            # Extract keywords
            keywords = data.get('keywords', [])

            # Determine triggers
            triggers_on = self._extract_triggers(oracle_text)

            # Check if produces mana
            produces_mana = self._check_produces_mana(oracle_text)

            # Get image
            image_uri = ""
            if 'image_uris' in data:
                image_uri = data['image_uris'].get('normal', '')
            elif 'card_faces' in data and data['card_faces']:
                image_uri = data['card_faces'][0].get('image_uris', {}).get('normal', '')

            card = Card(
                id=data['id'],
                name=data['name'],
                oracle_id=data.get('oracle_id', ''),
                type_line=type_line,
                card_types=card_types,
                subtypes=subtypes,
                supertypes=supertypes,
                mana_cost=mana_cost,
                mana_cost_string=mana_cost_str,
                cmc=data.get('cmc', 0),
                colors=colors,
                color_identity=color_identity,
                oracle_text=oracle_text,
                abilities=abilities,
                keywords=keywords,
                power=power,
                toughness=toughness,
                loyalty=data.get('loyalty'),
                legalities=data.get('legalities', {}),
                set_code=data.get('set', ''),
                rarity=data.get('rarity', ''),
                image_uri=image_uri,
                scryfall_uri=data.get('scryfall_uri', ''),
                triggers_on=triggers_on,
                produces_mana=produces_mana,
                infinite_potential=self._calculate_infinite_potential(oracle_text, keywords)
            )

            return card

        except Exception as e:
            logger.error(f"Error parsing card {data.get('name', 'unknown')}: {e}")
            return None

    def _parse_types(self, type_line: str) -> List[CardType]:
        """Extract card types from type line"""
        types = []
        type_line_lower = type_line.lower()

        # Split by em-dash to separate supertypes/types from subtypes
        main_types = type_line_lower.split('—')[0] if '—' in type_line_lower else type_line_lower

        for card_type in CardType:
            if card_type.value in main_types:
                types.append(card_type)

        return types

    def _parse_subtypes(self, type_line: str) -> List[str]:
        """Extract subtypes from type line"""
        if '—' not in type_line:
            return []

        subtypes_part = type_line.split('—')[1].strip()
        return [s.strip() for s in subtypes_part.split()]

    def _parse_supertypes(self, type_line: str) -> List[Supertype]:
        """Extract supertypes from type line"""
        supertypes = []
        type_line_lower = type_line.lower()

        for supertype in Supertype:
            if supertype.value in type_line_lower:
                supertypes.append(supertype)

        return supertypes

    def _extract_triggers(self, oracle_text: str) -> List[str]:
        """Extract trigger conditions from oracle text"""
        triggers = []
        text_lower = oracle_text.lower()

        trigger_patterns = {
            "etb": ["enters the battlefield", "enters under your control"],
            "ltb": ["leaves the battlefield"],
            "death": ["dies", "is put into a graveyard from the battlefield"],
            "attack": ["attacks", "whenever.*attacks"],
            "block": ["blocks", "becomes blocked"],
            "damage": ["deals damage", "deals combat damage"],
            "cast": ["cast a", "cast an", "whenever you cast"],
            "draw": ["draw a card", "draws a card"],
            "discard": ["discard", "discards"],
            "sacrifice": ["sacrifice", "sacrificed"],
            "upkeep": ["at the beginning of your upkeep", "at the beginning of each upkeep"],
            "end_step": ["at the beginning of your end step", "at the beginning of each end step"],
            "untap": ["untap", "untaps"],
            "tap": ["{t}", "tap.*creature", "becomes tapped"],
            "life_gain": ["gain life", "gains life", "whenever you gain life"],
            "life_loss": ["lose life", "loses life"],
            "counter": ["counter is placed", "counter is put", "+1/+1 counter", "-1/-1 counter"],
        }

        for trigger_type, patterns in trigger_patterns.items():
            for pattern in patterns:
                if pattern in text_lower:
                    triggers.append(trigger_type)
                    break

        return list(set(triggers))

    def _check_produces_mana(self, oracle_text: str) -> bool:
        """Check if card produces mana"""
        text_lower = oracle_text.lower()
        return any(pattern in text_lower for pattern in [
            "add {",
            "add one mana",
            "adds one mana",
            "add two mana",
            "add three mana",
            "add x mana",
            "adds {",
        ])

    def _calculate_infinite_potential(self, oracle_text: str, keywords: List[str]) -> float:
        """Calculate a score indicating how likely this card is part of an infinite combo"""
        score = 0.0
        text_lower = oracle_text.lower()

        # High-value combo indicators
        high_indicators = {
            "untap": 0.3,
            "return.*to your hand": 0.25,
            "return.*to the battlefield": 0.35,
            "copy": 0.2,
            "create a token that's a copy": 0.35,
            "whenever.*enters the battlefield": 0.25,
            "whenever.*dies": 0.25,
            "sacrifice": 0.15,
            "add {": 0.2,
            "+1/+1 counter": 0.15,
            "-1/-1 counter": 0.15,
            "remove.*counter": 0.2,
            "each opponent": 0.1,
            "all opponents": 0.1,
        }

        # Keyword bonuses
        keyword_bonuses = {
            "persist": 0.35,
            "undying": 0.35,
            "haste": 0.05,
            "flash": 0.05,
        }

        import re
        for pattern, value in high_indicators.items():
            if re.search(pattern, text_lower):
                score += value

        for keyword in keywords:
            keyword_lower = keyword.lower()
            if keyword_lower in keyword_bonuses:
                score += keyword_bonuses[keyword_lower]

        return min(1.0, score)

    async def _load_cached_cards(self, cache_file: Path) -> List[Card]:
        """Load cards from cache file"""
        with open(cache_file, 'r') as f:
            cards_data = json.load(f)

        cards = []
        for card_data in cards_data:
            card = self._parse_card(card_data)
            if card:
                cards.append(card)
                self._cards[card.id] = card
                self._cards_by_name[card.name.lower()] = card

        self._standard_cards = cards
        logger.info(f"Loaded {len(cards)} cards from cache")
        return cards

    async def _cache_cards(self, cards: List[Card], cache_file: Path):
        """Cache cards to file - stores raw API data"""
        # We need to fetch raw data again or store during initial fetch
        # For now, store in database
        conn = sqlite3.connect(self.db_path)
        cursor = conn.cursor()

        for card in cards:
            cursor.execute("""
                INSERT OR REPLACE INTO cards (id, name, oracle_id, data)
                VALUES (?, ?, ?, ?)
            """, (card.id, card.name, card.oracle_id, json.dumps({
                'id': card.id,
                'name': card.name,
                'oracle_id': card.oracle_id,
                'type_line': card.type_line,
                'mana_cost': card.mana_cost_string,
                'cmc': card.cmc,
                'colors': [c.value for c in card.colors],
                'color_identity': [c.value for c in card.color_identity],
                'oracle_text': card.oracle_text,
                'keywords': card.keywords,
                'power': card.power,
                'toughness': card.toughness,
                'loyalty': card.loyalty,
                'legalities': card.legalities,
                'set': card.set_code,
                'rarity': card.rarity,
                'image_uris': {'normal': card.image_uri} if card.image_uri else {},
                'scryfall_uri': card.scryfall_uri,
            })))

        conn.commit()
        conn.close()
        logger.info(f"Cached {len(cards)} cards to database")

    def get_card(self, card_id: str) -> Optional[Card]:
        """Get card by ID"""
        return self._cards.get(card_id)

    def get_card_by_name(self, name: str) -> Optional[Card]:
        """Get card by name (case-insensitive)"""
        return self._cards_by_name.get(name.lower())

    def get_standard_cards(self) -> List[Card]:
        """Get all Standard-legal cards"""
        return self._standard_cards

    def search_cards(
        self,
        name: Optional[str] = None,
        card_types: Optional[List[CardType]] = None,
        colors: Optional[Set[Color]] = None,
        keywords: Optional[List[str]] = None,
        text_contains: Optional[str] = None,
        min_infinite_potential: float = 0.0
    ) -> List[Card]:
        """Search cards with filters"""
        results = self._standard_cards

        if name:
            name_lower = name.lower()
            results = [c for c in results if name_lower in c.name.lower()]

        if card_types:
            results = [c for c in results if any(ct in c.card_types for ct in card_types)]

        if colors:
            results = [c for c in results if colors.issubset(c.colors) or colors.issubset(c.color_identity)]

        if keywords:
            keywords_lower = [k.lower() for k in keywords]
            results = [c for c in results if any(k.lower() in keywords_lower for k in c.keywords)]

        if text_contains:
            text_lower = text_contains.lower()
            results = [c for c in results if text_lower in c.oracle_text.lower()]

        if min_infinite_potential > 0:
            results = [c for c in results if c.infinite_potential >= min_infinite_potential]

        return results

    def get_high_combo_potential_cards(self, min_score: float = 0.2) -> List[Card]:
        """Get cards with high infinite combo potential"""
        return sorted(
            [c for c in self._standard_cards if c.infinite_potential >= min_score],
            key=lambda c: c.infinite_potential,
            reverse=True
        )

    def get_cards_with_trigger(self, trigger_type: str) -> List[Card]:
        """Get all cards with a specific trigger type"""
        return [c for c in self._standard_cards if trigger_type in c.triggers_on]

    def get_mana_producing_cards(self) -> List[Card]:
        """Get all cards that produce mana"""
        return [c for c in self._standard_cards if c.produces_mana]
