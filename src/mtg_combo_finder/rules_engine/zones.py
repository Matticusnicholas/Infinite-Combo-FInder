"""
MTG Game Zones - Library, Hand, Battlefield, Graveyard, Exile, Stack, Command
"""
from __future__ import annotations
from enum import Enum, auto
from typing import List, Optional, Dict, Any, TYPE_CHECKING
from dataclasses import dataclass, field
import random
from copy import deepcopy

if TYPE_CHECKING:
    from ..cards.models import Card


class ZoneType(Enum):
    """Types of zones in MTG"""
    LIBRARY = "library"
    HAND = "hand"
    BATTLEFIELD = "battlefield"
    GRAVEYARD = "graveyard"
    EXILE = "exile"
    STACK = "stack"
    COMMAND = "command"


@dataclass
class Permanent:
    """Represents a permanent on the battlefield"""
    card: Card
    controller: int  # Player index
    owner: int  # Player index
    tapped: bool = False
    summoning_sick: bool = True
    counters: Dict[str, int] = field(default_factory=dict)
    attached_to: Optional[Permanent] = None
    attachments: List[Permanent] = field(default_factory=list)
    damage_marked: int = 0
    abilities_activated_this_turn: int = 0

    # For tracking state
    entered_battlefield_this_turn: bool = True
    attacked_this_turn: bool = False

    # Unique identifier for this instance
    instance_id: int = 0

    _next_id: int = 0

    def __post_init__(self):
        Permanent._next_id += 1
        self.instance_id = Permanent._next_id

    @property
    def power(self) -> int:
        """Calculate current power including modifications"""
        base_power = int(self.card.power) if self.card.power and self.card.power.isdigit() else 0
        # Add +1/+1 counters
        base_power += self.counters.get('+1/+1', 0)
        # Subtract -1/-1 counters
        base_power -= self.counters.get('-1/-1', 0)
        return max(0, base_power)

    @property
    def toughness(self) -> int:
        """Calculate current toughness including modifications"""
        base_toughness = int(self.card.toughness) if self.card.toughness and self.card.toughness.isdigit() else 0
        # Add +1/+1 counters
        base_toughness += self.counters.get('+1/+1', 0)
        # Subtract -1/-1 counters
        base_toughness -= self.counters.get('-1/-1', 0)
        return max(0, base_toughness)

    @property
    def is_creature(self) -> bool:
        return self.card.is_creature

    @property
    def can_tap(self) -> bool:
        """Check if this permanent can be tapped"""
        if self.tapped:
            return False
        if self.is_creature and self.summoning_sick and 'haste' not in [k.lower() for k in self.card.keywords]:
            return False
        return True

    @property
    def can_attack(self) -> bool:
        """Check if this creature can attack"""
        if not self.is_creature:
            return False
        if self.tapped:
            return False
        if self.summoning_sick and 'haste' not in [k.lower() for k in self.card.keywords]:
            return False
        if 'defender' in [k.lower() for k in self.card.keywords]:
            return False
        return True

    def tap(self) -> bool:
        """Tap this permanent"""
        if not self.can_tap:
            return False
        self.tapped = True
        return True

    def untap(self) -> bool:
        """Untap this permanent"""
        if not self.tapped:
            return False
        self.tapped = False
        return True

    def add_counter(self, counter_type: str, amount: int = 1):
        """Add counters to this permanent"""
        if counter_type not in self.counters:
            self.counters[counter_type] = 0
        self.counters[counter_type] += amount

    def remove_counter(self, counter_type: str, amount: int = 1) -> int:
        """Remove counters from this permanent, returns amount actually removed"""
        if counter_type not in self.counters:
            return 0
        removed = min(self.counters[counter_type], amount)
        self.counters[counter_type] -= removed
        if self.counters[counter_type] <= 0:
            del self.counters[counter_type]
        return removed

    def deal_damage(self, amount: int):
        """Mark damage on this permanent"""
        self.damage_marked += amount

    def is_lethal_damage(self) -> bool:
        """Check if damage marked is lethal"""
        return self.damage_marked >= self.toughness

    def cleanup(self):
        """End of turn cleanup"""
        self.damage_marked = 0
        self.summoning_sick = False
        self.entered_battlefield_this_turn = False
        self.attacked_this_turn = False
        self.abilities_activated_this_turn = 0

    def __hash__(self):
        return hash(self.instance_id)

    def __eq__(self, other):
        if isinstance(other, Permanent):
            return self.instance_id == other.instance_id
        return False

    def copy(self) -> Permanent:
        """Create a deep copy of this permanent"""
        new_perm = Permanent(
            card=self.card,
            controller=self.controller,
            owner=self.owner,
            tapped=self.tapped,
            summoning_sick=self.summoning_sick,
            counters=self.counters.copy(),
            damage_marked=self.damage_marked,
        )
        new_perm.instance_id = self.instance_id
        return new_perm


@dataclass
class Zone:
    """Represents a game zone"""
    zone_type: ZoneType
    owner: int  # Player index (-1 for shared zones like stack)
    cards: List[Card] = field(default_factory=list)
    permanents: List[Permanent] = field(default_factory=list)  # Only for battlefield

    def add_card(self, card: Card, position: str = "top"):
        """Add a card to this zone"""
        if position == "top":
            self.cards.append(card)
        elif position == "bottom":
            self.cards.insert(0, card)
        elif position == "random":
            pos = random.randint(0, len(self.cards))
            self.cards.insert(pos, card)

    def remove_card(self, card: Card) -> Optional[Card]:
        """Remove a card from this zone"""
        if card in self.cards:
            self.cards.remove(card)
            return card
        return None

    def get_top(self) -> Optional[Card]:
        """Get the top card (without removing)"""
        return self.cards[-1] if self.cards else None

    def draw(self) -> Optional[Card]:
        """Remove and return the top card"""
        return self.cards.pop() if self.cards else None

    def shuffle(self):
        """Shuffle the cards in this zone"""
        random.shuffle(self.cards)

    def add_permanent(self, permanent: Permanent):
        """Add a permanent to the battlefield"""
        if self.zone_type == ZoneType.BATTLEFIELD:
            self.permanents.append(permanent)

    def remove_permanent(self, permanent: Permanent) -> Optional[Permanent]:
        """Remove a permanent from the battlefield"""
        if permanent in self.permanents:
            self.permanents.remove(permanent)
            return permanent
        return None

    def get_permanents(
        self,
        controller: Optional[int] = None,
        card_type: Optional[str] = None,
        tapped: Optional[bool] = None
    ) -> List[Permanent]:
        """Get permanents matching criteria"""
        results = self.permanents

        if controller is not None:
            results = [p for p in results if p.controller == controller]

        if card_type is not None:
            results = [p for p in results if card_type.lower() in p.card.type_line.lower()]

        if tapped is not None:
            results = [p for p in results if p.tapped == tapped]

        return results

    def get_creatures(self, controller: Optional[int] = None) -> List[Permanent]:
        """Get all creatures"""
        return [p for p in self.get_permanents(controller=controller) if p.is_creature]

    def count(self) -> int:
        """Count items in zone"""
        if self.zone_type == ZoneType.BATTLEFIELD:
            return len(self.permanents)
        return len(self.cards)

    def is_empty(self) -> bool:
        """Check if zone is empty"""
        return self.count() == 0

    def copy(self) -> Zone:
        """Create a copy of this zone"""
        new_zone = Zone(
            zone_type=self.zone_type,
            owner=self.owner,
            cards=self.cards.copy(),
            permanents=[p.copy() for p in self.permanents]
        )
        return new_zone


@dataclass
class ManaPool:
    """Represents a player's mana pool"""
    white: int = 0
    blue: int = 0
    black: int = 0
    red: int = 0
    green: int = 0
    colorless: int = 0

    def add(self, mana_string: str):
        """Add mana from a string like {W}{U}{2}"""
        import re
        symbols = re.findall(r'\{([^}]+)\}', mana_string)

        for symbol in symbols:
            symbol = symbol.upper()
            if symbol == 'W':
                self.white += 1
            elif symbol == 'U':
                self.blue += 1
            elif symbol == 'B':
                self.black += 1
            elif symbol == 'R':
                self.red += 1
            elif symbol == 'G':
                self.green += 1
            elif symbol == 'C':
                self.colorless += 1
            elif symbol.isdigit():
                self.colorless += int(symbol)

    def add_any(self, amount: int = 1):
        """Add colorless mana"""
        self.colorless += amount

    def total(self) -> int:
        """Total mana available"""
        return self.white + self.blue + self.black + self.red + self.green + self.colorless

    def can_pay(self, cost_string: str) -> bool:
        """Check if mana pool can pay a cost"""
        from ..cards.models import ManaCost
        cost = ManaCost.from_string(cost_string)

        # Check colored requirements
        if cost.white > self.white:
            return False
        if cost.blue > self.blue:
            return False
        if cost.black > self.black:
            return False
        if cost.red > self.red:
            return False
        if cost.green > self.green:
            return False
        if cost.colorless > self.colorless:
            return False

        # Check generic can be paid
        remaining_colored = (
            (self.white - cost.white) +
            (self.blue - cost.blue) +
            (self.black - cost.black) +
            (self.red - cost.red) +
            (self.green - cost.green)
        )
        remaining_colorless = self.colorless - cost.colorless
        return (remaining_colored + remaining_colorless) >= cost.generic

    def pay(self, cost_string: str) -> bool:
        """Pay mana cost, returns True if successful"""
        if not self.can_pay(cost_string):
            return False

        from ..cards.models import ManaCost
        cost = ManaCost.from_string(cost_string)

        self.white -= cost.white
        self.blue -= cost.blue
        self.black -= cost.black
        self.red -= cost.red
        self.green -= cost.green
        self.colorless -= cost.colorless

        # Pay generic with remaining
        generic_remaining = cost.generic
        for color in ['colorless', 'white', 'blue', 'black', 'red', 'green']:
            available = getattr(self, color)
            paid = min(available, generic_remaining)
            setattr(self, color, available - paid)
            generic_remaining -= paid
            if generic_remaining <= 0:
                break

        return True

    def empty(self):
        """Empty the mana pool"""
        self.white = 0
        self.blue = 0
        self.black = 0
        self.red = 0
        self.green = 0
        self.colorless = 0

    def copy(self) -> ManaPool:
        """Create a copy of this mana pool"""
        return ManaPool(
            white=self.white,
            blue=self.blue,
            black=self.black,
            red=self.red,
            green=self.green,
            colorless=self.colorless
        )

    def __str__(self) -> str:
        parts = []
        if self.white: parts.append(f"W:{self.white}")
        if self.blue: parts.append(f"U:{self.blue}")
        if self.black: parts.append(f"B:{self.black}")
        if self.red: parts.append(f"R:{self.red}")
        if self.green: parts.append(f"G:{self.green}")
        if self.colorless: parts.append(f"C:{self.colorless}")
        return "{" + ", ".join(parts) + "}" if parts else "{empty}"
