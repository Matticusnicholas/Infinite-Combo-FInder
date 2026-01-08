"""
Card data models for MTG Combo Finder
"""
from __future__ import annotations
from enum import Enum, auto
from dataclasses import dataclass, field
from typing import Optional, List, Set, Dict, Any
import hashlib


class Color(Enum):
    """MTG mana colors"""
    WHITE = "W"
    BLUE = "U"
    BLACK = "B"
    RED = "R"
    GREEN = "G"
    COLORLESS = "C"


class CardType(Enum):
    """MTG card types"""
    CREATURE = "creature"
    INSTANT = "instant"
    SORCERY = "sorcery"
    ENCHANTMENT = "enchantment"
    ARTIFACT = "artifact"
    PLANESWALKER = "planeswalker"
    LAND = "land"
    BATTLE = "battle"


class Supertype(Enum):
    """MTG supertypes"""
    LEGENDARY = "legendary"
    BASIC = "basic"
    SNOW = "snow"
    WORLD = "world"


class Keyword(Enum):
    """Common MTG keywords relevant to combos"""
    HASTE = "haste"
    VIGILANCE = "vigilance"
    LIFELINK = "lifelink"
    DEATHTOUCH = "deathtouch"
    FLYING = "flying"
    TRAMPLE = "trample"
    FLASH = "flash"
    HEXPROOF = "hexproof"
    INDESTRUCTIBLE = "indestructible"
    PERSIST = "persist"
    UNDYING = "undying"
    MODULAR = "modular"
    PROLIFERATE = "proliferate"
    MENTOR = "mentor"
    CONVOKE = "convoke"
    AFFINITY = "affinity"
    EXTORT = "extort"
    EXALTED = "exalted"


@dataclass
class ManaCost:
    """Represents a mana cost"""
    generic: int = 0
    white: int = 0
    blue: int = 0
    black: int = 0
    red: int = 0
    green: int = 0
    colorless: int = 0  # Specifically colorless (not generic)
    hybrid: List[tuple] = field(default_factory=list)
    phyrexian: List[Color] = field(default_factory=list)
    x_cost: int = 0

    @property
    def cmc(self) -> int:
        """Calculate converted mana cost"""
        return (self.generic + self.white + self.blue + self.black +
                self.red + self.green + self.colorless +
                len(self.hybrid) + len(self.phyrexian))

    @property
    def colors(self) -> Set[Color]:
        """Get colors in this mana cost"""
        colors = set()
        if self.white > 0: colors.add(Color.WHITE)
        if self.blue > 0: colors.add(Color.BLUE)
        if self.black > 0: colors.add(Color.BLACK)
        if self.red > 0: colors.add(Color.RED)
        if self.green > 0: colors.add(Color.GREEN)
        return colors

    @classmethod
    def from_string(cls, mana_string: str) -> ManaCost:
        """Parse mana cost from string like {2}{W}{U}"""
        cost = cls()
        if not mana_string:
            return cost

        import re
        symbols = re.findall(r'\{([^}]+)\}', mana_string)

        for symbol in symbols:
            symbol = symbol.upper()
            if symbol == 'W':
                cost.white += 1
            elif symbol == 'U':
                cost.blue += 1
            elif symbol == 'B':
                cost.black += 1
            elif symbol == 'R':
                cost.red += 1
            elif symbol == 'G':
                cost.green += 1
            elif symbol == 'C':
                cost.colorless += 1
            elif symbol == 'X':
                cost.x_cost += 1
            elif symbol.isdigit():
                cost.generic += int(symbol)
            elif '/' in symbol:  # Hybrid or Phyrexian
                if 'P' in symbol:
                    # Phyrexian mana
                    color = symbol.replace('/P', '').replace('P/', '')
                    color_map = {'W': Color.WHITE, 'U': Color.BLUE, 'B': Color.BLACK,
                                'R': Color.RED, 'G': Color.GREEN}
                    if color in color_map:
                        cost.phyrexian.append(color_map[color])
                else:
                    # Hybrid mana
                    parts = symbol.split('/')
                    cost.hybrid.append(tuple(parts))

        return cost


@dataclass
class Ability:
    """Represents a card ability"""
    text: str
    ability_type: str  # "activated", "triggered", "static", "mana", "keyword"
    cost: Optional[str] = None  # For activated abilities
    trigger_condition: Optional[str] = None  # For triggered abilities
    effect: Optional[str] = None
    is_mana_ability: bool = False
    targets: List[str] = field(default_factory=list)

    # Parsed effect components
    adds_mana: bool = False
    mana_produced: Optional[str] = None
    creates_tokens: bool = False
    token_description: Optional[str] = None
    draws_cards: bool = False
    cards_drawn: int = 0
    deals_damage: bool = False
    damage_amount: Optional[str] = None
    gains_life: bool = False
    life_gained: Optional[str] = None
    loses_life: bool = False
    life_lost: Optional[str] = None
    untaps: bool = False
    untap_target: Optional[str] = None
    returns_to_hand: bool = False
    returns_to_battlefield: bool = False
    puts_counters: bool = False
    counter_type: Optional[str] = None
    removes_counters: bool = False
    sacrifices: bool = False
    sacrifice_target: Optional[str] = None

    def __hash__(self):
        return hash(self.text)


@dataclass
class Card:
    """Represents a Magic: The Gathering card"""
    # Core identifiers
    id: str
    name: str
    oracle_id: str

    # Type information
    type_line: str
    card_types: List[CardType] = field(default_factory=list)
    subtypes: List[str] = field(default_factory=list)
    supertypes: List[Supertype] = field(default_factory=list)

    # Mana and color
    mana_cost: Optional[ManaCost] = None
    mana_cost_string: str = ""
    cmc: float = 0.0
    colors: Set[Color] = field(default_factory=set)
    color_identity: Set[Color] = field(default_factory=set)

    # Rules text
    oracle_text: str = ""
    abilities: List[Ability] = field(default_factory=list)
    keywords: List[str] = field(default_factory=list)

    # Stats (for creatures)
    power: Optional[str] = None
    toughness: Optional[str] = None
    loyalty: Optional[str] = None  # For planeswalkers

    # Legality
    legalities: Dict[str, str] = field(default_factory=dict)

    # Metadata
    set_code: str = ""
    rarity: str = ""
    image_uri: str = ""
    scryfall_uri: str = ""

    # Combo-relevant parsed data
    triggers_on: List[str] = field(default_factory=list)  # ETB, death, attack, etc.
    produces_mana: bool = False
    infinite_potential: float = 0.0  # Score indicating combo potential

    @property
    def is_creature(self) -> bool:
        return CardType.CREATURE in self.card_types

    @property
    def is_instant(self) -> bool:
        return CardType.INSTANT in self.card_types

    @property
    def is_sorcery(self) -> bool:
        return CardType.SORCERY in self.card_types

    @property
    def is_enchantment(self) -> bool:
        return CardType.ENCHANTMENT in self.card_types

    @property
    def is_artifact(self) -> bool:
        return CardType.ARTIFACT in self.card_types

    @property
    def is_planeswalker(self) -> bool:
        return CardType.PLANESWALKER in self.card_types

    @property
    def is_land(self) -> bool:
        return CardType.LAND in self.card_types

    @property
    def is_legendary(self) -> bool:
        return Supertype.LEGENDARY in self.supertypes

    @property
    def is_permanent(self) -> bool:
        return not (self.is_instant or self.is_sorcery)

    @property
    def has_etb_trigger(self) -> bool:
        return "enters" in self.oracle_text.lower() or "enters the battlefield" in self.oracle_text.lower()

    @property
    def has_death_trigger(self) -> bool:
        text = self.oracle_text.lower()
        return "dies" in text or "when ~ is put into a graveyard" in text.replace(self.name.lower(), "~")

    @property
    def has_tap_ability(self) -> bool:
        return "{t}" in self.oracle_text.lower() or "{t}:" in self.oracle_text.lower()

    @property
    def has_untap_ability(self) -> bool:
        return "untap" in self.oracle_text.lower()

    @property
    def can_go_infinite(self) -> bool:
        """Quick check for infinite combo potential"""
        text = self.oracle_text.lower()
        indicators = [
            "untap",
            "return.*to.*hand",
            "return.*to the battlefield",
            "copy",
            "create.*token",
            "whenever",
            "+1/+1 counter",
            "remove.*counter",
            "add {",
            "add one mana",
            "sacrifice",
            "enters the battlefield",
            "dies",
            "each",
            "all",
        ]
        return any(ind in text for ind in indicators)

    def __hash__(self):
        return hash(self.id)

    def __eq__(self, other):
        if isinstance(other, Card):
            return self.id == other.id
        return False

    def get_combo_hash(self) -> str:
        """Generate hash for combo detection based on functional text"""
        # Normalize oracle text for comparison
        normalized = self.oracle_text.lower().replace(self.name.lower(), "~")
        return hashlib.md5(normalized.encode()).hexdigest()[:12]


@dataclass
class Token:
    """Represents a token that can be created"""
    name: str
    card_types: List[CardType]
    subtypes: List[str]
    power: Optional[str] = None
    toughness: Optional[str] = None
    colors: Set[Color] = field(default_factory=set)
    abilities: List[str] = field(default_factory=list)

    @property
    def is_creature(self) -> bool:
        return CardType.CREATURE in self.card_types


@dataclass
class ComboResult:
    """Represents a discovered infinite combo"""
    cards: List[Card]
    combo_type: str  # "infinite_mana", "infinite_damage", "infinite_tokens", etc.
    description: str
    steps: List[str]
    requirements: List[str]  # Additional requirements like "creature on battlefield"
    result: str  # What the combo achieves
    difficulty: float  # 0-1 score of how hard to assemble
    card_count: int
    colors_required: Set[Color]
    total_cmc: float

    @property
    def combo_id(self) -> str:
        """Generate unique ID for this combo"""
        card_ids = sorted([c.id for c in self.cards])
        return hashlib.md5("_".join(card_ids).encode()).hexdigest()[:16]

    def __hash__(self):
        return hash(self.combo_id)
