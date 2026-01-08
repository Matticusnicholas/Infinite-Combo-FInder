"""
MTG Stack - Handles spell and ability resolution
"""
from __future__ import annotations
from enum import Enum, auto
from typing import List, Optional, Dict, Any, Callable, TYPE_CHECKING
from dataclasses import dataclass, field
import logging

if TYPE_CHECKING:
    from ..cards.models import Card, Ability
    from .zones import Permanent

logger = logging.getLogger(__name__)


class StackObjectType(Enum):
    """Types of objects on the stack"""
    SPELL = "spell"
    ACTIVATED_ABILITY = "activated_ability"
    TRIGGERED_ABILITY = "triggered_ability"


@dataclass
class StackObject:
    """Represents an object on the stack"""
    object_type: StackObjectType
    source: Card | Permanent
    controller: int
    targets: List[Any] = field(default_factory=list)
    ability: Optional[Ability] = None
    effect_text: str = ""

    # For spells
    is_spell: bool = False

    # Resolution callback
    on_resolve: Optional[Callable] = None

    # Unique ID for tracking
    stack_id: int = 0
    _next_id: int = 0

    def __post_init__(self):
        StackObject._next_id += 1
        self.stack_id = StackObject._next_id
        self.is_spell = self.object_type == StackObjectType.SPELL

    @property
    def name(self) -> str:
        if self.object_type == StackObjectType.SPELL:
            if hasattr(self.source, 'name'):
                return self.source.name
            return "Unknown Spell"
        else:
            source_name = self.source.card.name if hasattr(self.source, 'card') else str(self.source)
            return f"{source_name}'s ability"

    def __hash__(self):
        return hash(self.stack_id)

    def __eq__(self, other):
        if isinstance(other, StackObject):
            return self.stack_id == other.stack_id
        return False


class Stack:
    """
    The game stack - LIFO structure for spells and abilities
    """

    def __init__(self):
        self._stack: List[StackObject] = []
        self._triggered_abilities_waiting: List[StackObject] = []

    def push(self, obj: StackObject):
        """Push an object onto the stack"""
        logger.debug(f"Pushing to stack: {obj.name}")
        self._stack.append(obj)

    def pop(self) -> Optional[StackObject]:
        """Pop the top object from the stack"""
        if self._stack:
            obj = self._stack.pop()
            logger.debug(f"Popping from stack: {obj.name}")
            return obj
        return None

    def peek(self) -> Optional[StackObject]:
        """Look at the top object without removing"""
        return self._stack[-1] if self._stack else None

    def is_empty(self) -> bool:
        """Check if stack is empty"""
        return len(self._stack) == 0

    def size(self) -> int:
        """Get stack size"""
        return len(self._stack)

    def get_all(self) -> List[StackObject]:
        """Get all objects on stack (top to bottom)"""
        return list(reversed(self._stack))

    def remove(self, obj: StackObject) -> bool:
        """Remove specific object from stack (for countering)"""
        if obj in self._stack:
            self._stack.remove(obj)
            logger.debug(f"Removed from stack: {obj.name}")
            return True
        return False

    def add_triggered_ability(self, ability: StackObject):
        """Add a triggered ability waiting to go on stack"""
        self._triggered_abilities_waiting.append(ability)

    def get_triggered_abilities(self) -> List[StackObject]:
        """Get and clear waiting triggered abilities"""
        abilities = self._triggered_abilities_waiting
        self._triggered_abilities_waiting = []
        return abilities

    def has_triggered_abilities_waiting(self) -> bool:
        """Check if there are triggered abilities waiting"""
        return len(self._triggered_abilities_waiting) > 0

    def clear(self):
        """Clear the stack"""
        self._stack.clear()
        self._triggered_abilities_waiting.clear()

    def copy(self) -> Stack:
        """Create a copy of the stack"""
        new_stack = Stack()
        new_stack._stack = self._stack.copy()
        new_stack._triggered_abilities_waiting = self._triggered_abilities_waiting.copy()
        return new_stack


@dataclass
class TriggerEvent:
    """Represents an event that can trigger abilities"""
    event_type: str  # etb, death, attack, etc.
    source: Any  # The object causing the event
    data: Dict[str, Any] = field(default_factory=dict)  # Additional event data


class TriggerManager:
    """Manages triggered abilities and their conditions"""

    def __init__(self):
        # Map trigger types to registered triggers
        self._triggers: Dict[str, List[tuple]] = {}  # type -> [(permanent, ability, callback)]

    def register_trigger(
        self,
        trigger_type: str,
        permanent: Permanent,
        ability: Ability,
        callback: Callable
    ):
        """Register a triggered ability"""
        if trigger_type not in self._triggers:
            self._triggers[trigger_type] = []
        self._triggers[trigger_type].append((permanent, ability, callback))

    def unregister_triggers(self, permanent: Permanent):
        """Remove all triggers for a permanent"""
        for trigger_type in self._triggers:
            self._triggers[trigger_type] = [
                (p, a, c) for p, a, c in self._triggers[trigger_type]
                if p != permanent
            ]

    def check_triggers(self, event: TriggerEvent) -> List[StackObject]:
        """Check for triggered abilities from an event"""
        triggered = []

        triggers_for_event = self._triggers.get(event.event_type, [])

        for permanent, ability, callback in triggers_for_event:
            # Create stack object for the triggered ability
            stack_obj = StackObject(
                object_type=StackObjectType.TRIGGERED_ABILITY,
                source=permanent,
                controller=permanent.controller,
                ability=ability,
                effect_text=ability.text if ability else "",
                on_resolve=callback
            )
            triggered.append(stack_obj)

        return triggered

    def clear(self):
        """Clear all registered triggers"""
        self._triggers.clear()


# Common trigger types
TRIGGER_TYPES = {
    'etb': 'enters the battlefield',
    'ltb': 'leaves the battlefield',
    'death': 'dies',
    'attack': 'attacks',
    'block': 'blocks',
    'damage_dealt': 'deals damage',
    'combat_damage_dealt': 'deals combat damage',
    'tap': 'becomes tapped',
    'untap': 'untaps',
    'cast': 'is cast',
    'draw': 'draws a card',
    'discard': 'discards',
    'life_gain': 'gains life',
    'life_loss': 'loses life',
    'counter_added': 'counter is placed',
    'counter_removed': 'counter is removed',
    'sacrifice': 'is sacrificed',
    'upkeep': 'beginning of upkeep',
    'end_step': 'beginning of end step',
    'main_phase': 'beginning of main phase',
}
