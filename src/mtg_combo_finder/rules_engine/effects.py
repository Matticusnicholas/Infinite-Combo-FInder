"""
MTG Effects System - Defines and executes game effects
"""
from __future__ import annotations
from enum import Enum, auto
from typing import List, Optional, Dict, Any, Callable, TYPE_CHECKING, Union
from dataclasses import dataclass, field
import re
import logging

if TYPE_CHECKING:
    from .game import GameState
    from .zones import Permanent
    from ..cards.models import Card

logger = logging.getLogger(__name__)


class EffectType(Enum):
    """Types of effects in MTG"""
    # Mana effects
    ADD_MANA = "add_mana"

    # Card movement
    DRAW = "draw"
    DISCARD = "discard"
    MILL = "mill"
    RETURN_TO_HAND = "return_to_hand"
    RETURN_TO_BATTLEFIELD = "return_to_battlefield"
    PUT_ON_BATTLEFIELD = "put_on_battlefield"
    EXILE = "exile"
    SHUFFLE_INTO_LIBRARY = "shuffle_into_library"

    # Permanent state
    TAP = "tap"
    UNTAP = "untap"
    DESTROY = "destroy"
    SACRIFICE = "sacrifice"

    # Counters
    ADD_COUNTER = "add_counter"
    REMOVE_COUNTER = "remove_counter"

    # Life
    GAIN_LIFE = "gain_life"
    LOSE_LIFE = "lose_life"
    DAMAGE = "damage"

    # Tokens
    CREATE_TOKEN = "create_token"

    # Copy
    COPY_PERMANENT = "copy_permanent"
    COPY_SPELL = "copy_spell"

    # Combat
    ATTACK = "attack"
    BLOCK = "block"

    # Generic
    CUSTOM = "custom"


class TriggerCondition(Enum):
    """When an effect triggers"""
    ETB = "etb"  # Enters the battlefield
    LTB = "ltb"  # Leaves the battlefield
    DEATH = "death"
    ATTACK = "attack"
    BLOCK = "block"
    DAMAGE_DEALT = "damage_dealt"
    COMBAT_DAMAGE = "combat_damage"
    TAP = "tap"
    UNTAP = "untap"
    CAST = "cast"
    DRAW = "draw"
    DISCARD = "discard"
    LIFE_GAIN = "life_gain"
    LIFE_LOSS = "life_loss"
    COUNTER_ADDED = "counter_added"
    COUNTER_REMOVED = "counter_removed"
    SACRIFICE = "sacrifice"
    UPKEEP = "upkeep"
    END_STEP = "end_step"
    ACTIVATED = "activated"  # When an ability is activated


@dataclass
class EffectTarget:
    """Defines what an effect can target"""
    target_type: str  # "permanent", "creature", "player", "card", "any"
    controller: Optional[str] = None  # "you", "opponent", "any"
    zone: Optional[str] = None  # For cards in zones
    filters: Dict[str, Any] = field(default_factory=dict)
    is_optional: bool = False

    def matches(self, target: Any, game_state: GameState, controller: int) -> bool:
        """Check if a target matches this specification"""
        if self.target_type == "player":
            return isinstance(target, int) and 0 <= target < len(game_state.players)

        if self.target_type == "permanent":
            if not hasattr(target, 'card'):
                return False
            # Check controller filter
            if self.controller == "you" and target.controller != controller:
                return False
            if self.controller == "opponent" and target.controller == controller:
                return False
            return True

        if self.target_type == "creature":
            if not hasattr(target, 'card') or not target.is_creature:
                return False
            if self.controller == "you" and target.controller != controller:
                return False
            if self.controller == "opponent" and target.controller == controller:
                return False
            return True

        return True


@dataclass
class Effect:
    """Represents a game effect"""
    effect_type: EffectType
    value: Any = None  # Amount, card, etc.
    targets: List[EffectTarget] = field(default_factory=list)
    conditions: List[str] = field(default_factory=list)
    source_text: str = ""

    # For combo detection
    produces_resource: bool = False
    consumes_resource: bool = False
    resource_type: Optional[str] = None
    net_resource_change: int = 0

    def execute(
        self,
        game_state: GameState,
        controller: int,
        resolved_targets: List[Any] = None
    ) -> Dict[str, Any]:
        """Execute this effect and return results"""
        results = {
            'success': True,
            'state_changes': [],
            'triggered': [],
        }

        try:
            if self.effect_type == EffectType.ADD_MANA:
                results = self._execute_add_mana(game_state, controller)

            elif self.effect_type == EffectType.DRAW:
                results = self._execute_draw(game_state, controller)

            elif self.effect_type == EffectType.DISCARD:
                results = self._execute_discard(game_state, controller, resolved_targets)

            elif self.effect_type == EffectType.TAP:
                results = self._execute_tap(game_state, resolved_targets)

            elif self.effect_type == EffectType.UNTAP:
                results = self._execute_untap(game_state, resolved_targets)

            elif self.effect_type == EffectType.DESTROY:
                results = self._execute_destroy(game_state, resolved_targets)

            elif self.effect_type == EffectType.SACRIFICE:
                results = self._execute_sacrifice(game_state, controller, resolved_targets)

            elif self.effect_type == EffectType.ADD_COUNTER:
                results = self._execute_add_counter(game_state, resolved_targets)

            elif self.effect_type == EffectType.REMOVE_COUNTER:
                results = self._execute_remove_counter(game_state, resolved_targets)

            elif self.effect_type == EffectType.GAIN_LIFE:
                results = self._execute_gain_life(game_state, controller)

            elif self.effect_type == EffectType.LOSE_LIFE:
                results = self._execute_lose_life(game_state, controller, resolved_targets)

            elif self.effect_type == EffectType.DAMAGE:
                results = self._execute_damage(game_state, resolved_targets)

            elif self.effect_type == EffectType.CREATE_TOKEN:
                results = self._execute_create_token(game_state, controller)

            elif self.effect_type == EffectType.RETURN_TO_HAND:
                results = self._execute_return_to_hand(game_state, resolved_targets)

            elif self.effect_type == EffectType.RETURN_TO_BATTLEFIELD:
                results = self._execute_return_to_battlefield(game_state, controller, resolved_targets)

            elif self.effect_type == EffectType.EXILE:
                results = self._execute_exile(game_state, resolved_targets)

            elif self.effect_type == EffectType.COPY_PERMANENT:
                results = self._execute_copy_permanent(game_state, controller, resolved_targets)

        except Exception as e:
            logger.error(f"Error executing effect {self.effect_type}: {e}")
            results['success'] = False
            results['error'] = str(e)

        return results

    def _execute_add_mana(self, game_state: GameState, controller: int) -> Dict:
        """Add mana to pool"""
        mana_string = self.value if isinstance(self.value, str) else "{C}"
        game_state.players[controller].mana_pool.add(mana_string)
        return {
            'success': True,
            'state_changes': [('mana_added', controller, mana_string)],
            'triggered': []
        }

    def _execute_draw(self, game_state: GameState, controller: int) -> Dict:
        """Draw cards"""
        amount = self.value if isinstance(self.value, int) else 1
        cards_drawn = []
        for _ in range(amount):
            card = game_state.draw_card(controller)
            if card:
                cards_drawn.append(card)

        return {
            'success': True,
            'state_changes': [('drew', controller, len(cards_drawn))],
            'triggered': [('draw', controller, card) for card in cards_drawn]
        }

    def _execute_discard(self, game_state: GameState, controller: int, targets: List) -> Dict:
        """Discard cards"""
        discarded = []
        if targets:
            for target in targets:
                if game_state.discard_card(controller, target):
                    discarded.append(target)
        return {
            'success': True,
            'state_changes': [('discarded', controller, len(discarded))],
            'triggered': [('discard', controller, card) for card in discarded]
        }

    def _execute_tap(self, game_state: GameState, targets: List) -> Dict:
        """Tap permanents"""
        tapped = []
        for target in (targets or []):
            if hasattr(target, 'tap') and target.tap():
                tapped.append(target)

        return {
            'success': len(tapped) > 0,
            'state_changes': [('tapped', t) for t in tapped],
            'triggered': [('tap', t) for t in tapped]
        }

    def _execute_untap(self, game_state: GameState, targets: List) -> Dict:
        """Untap permanents"""
        untapped = []
        for target in (targets or []):
            if hasattr(target, 'untap') and target.untap():
                untapped.append(target)

        return {
            'success': len(untapped) > 0,
            'state_changes': [('untapped', t) for t in untapped],
            'triggered': [('untap', t) for t in untapped]
        }

    def _execute_destroy(self, game_state: GameState, targets: List) -> Dict:
        """Destroy permanents"""
        destroyed = []
        for target in (targets or []):
            if game_state.destroy_permanent(target):
                destroyed.append(target)

        return {
            'success': len(destroyed) > 0,
            'state_changes': [('destroyed', t) for t in destroyed],
            'triggered': [('death', t) for t in destroyed if hasattr(t, 'is_creature') and t.is_creature]
        }

    def _execute_sacrifice(self, game_state: GameState, controller: int, targets: List) -> Dict:
        """Sacrifice permanents"""
        sacrificed = []
        for target in (targets or []):
            if hasattr(target, 'controller') and target.controller == controller:
                if game_state.sacrifice_permanent(target):
                    sacrificed.append(target)

        return {
            'success': len(sacrificed) > 0,
            'state_changes': [('sacrificed', t) for t in sacrificed],
            'triggered': [('sacrifice', t) for t in sacrificed] + [('death', t) for t in sacrificed if t.is_creature]
        }

    def _execute_add_counter(self, game_state: GameState, targets: List) -> Dict:
        """Add counters to permanents"""
        counter_type = self.value.get('type', '+1/+1') if isinstance(self.value, dict) else '+1/+1'
        amount = self.value.get('amount', 1) if isinstance(self.value, dict) else 1

        modified = []
        for target in (targets or []):
            if hasattr(target, 'add_counter'):
                target.add_counter(counter_type, amount)
                modified.append(target)

        return {
            'success': len(modified) > 0,
            'state_changes': [('counter_added', t, counter_type, amount) for t in modified],
            'triggered': [('counter_added', t, counter_type) for t in modified]
        }

    def _execute_remove_counter(self, game_state: GameState, targets: List) -> Dict:
        """Remove counters from permanents"""
        counter_type = self.value.get('type', '+1/+1') if isinstance(self.value, dict) else '+1/+1'
        amount = self.value.get('amount', 1) if isinstance(self.value, dict) else 1

        modified = []
        for target in (targets or []):
            if hasattr(target, 'remove_counter'):
                removed = target.remove_counter(counter_type, amount)
                if removed > 0:
                    modified.append((target, removed))

        return {
            'success': len(modified) > 0,
            'state_changes': [('counter_removed', t, counter_type, amt) for t, amt in modified],
            'triggered': [('counter_removed', t, counter_type) for t, _ in modified]
        }

    def _execute_gain_life(self, game_state: GameState, controller: int) -> Dict:
        """Gain life"""
        amount = self.value if isinstance(self.value, int) else 1
        game_state.players[controller].life += amount

        return {
            'success': True,
            'state_changes': [('life_gained', controller, amount)],
            'triggered': [('life_gain', controller, amount)]
        }

    def _execute_lose_life(self, game_state: GameState, controller: int, targets: List) -> Dict:
        """Lose life"""
        amount = self.value if isinstance(self.value, int) else 1

        # If targets specified, those players lose life
        players = targets if targets else [controller]
        for player_idx in players:
            if isinstance(player_idx, int):
                game_state.players[player_idx].life -= amount

        return {
            'success': True,
            'state_changes': [('life_lost', p, amount) for p in players],
            'triggered': [('life_loss', p, amount) for p in players]
        }

    def _execute_damage(self, game_state: GameState, targets: List) -> Dict:
        """Deal damage"""
        amount = self.value if isinstance(self.value, int) else 1
        damaged = []

        for target in (targets or []):
            if isinstance(target, int):
                # Player
                game_state.players[target].life -= amount
                damaged.append(('player', target, amount))
            elif hasattr(target, 'deal_damage'):
                # Permanent
                target.deal_damage(amount)
                damaged.append(('permanent', target, amount))

        return {
            'success': len(damaged) > 0,
            'state_changes': damaged,
            'triggered': [('damage_dealt', d[1], amount) for d in damaged]
        }

    def _execute_create_token(self, game_state: GameState, controller: int) -> Dict:
        """Create token(s)"""
        token_data = self.value if isinstance(self.value, dict) else {}
        count = token_data.get('count', 1)

        tokens_created = []
        for _ in range(count):
            token = game_state.create_token(controller, token_data)
            if token:
                tokens_created.append(token)

        return {
            'success': len(tokens_created) > 0,
            'state_changes': [('token_created', controller, t) for t in tokens_created],
            'triggered': [('etb', t) for t in tokens_created]
        }

    def _execute_return_to_hand(self, game_state: GameState, targets: List) -> Dict:
        """Return permanents to hand"""
        returned = []
        for target in (targets or []):
            if game_state.return_to_hand(target):
                returned.append(target)

        return {
            'success': len(returned) > 0,
            'state_changes': [('returned_to_hand', t) for t in returned],
            'triggered': [('ltb', t) for t in returned]
        }

    def _execute_return_to_battlefield(self, game_state: GameState, controller: int, targets: List) -> Dict:
        """Return cards to battlefield"""
        returned = []
        for target in (targets or []):
            permanent = game_state.put_on_battlefield(target, controller)
            if permanent:
                returned.append(permanent)

        return {
            'success': len(returned) > 0,
            'state_changes': [('entered_battlefield', t) for t in returned],
            'triggered': [('etb', t) for t in returned]
        }

    def _execute_exile(self, game_state: GameState, targets: List) -> Dict:
        """Exile permanents or cards"""
        exiled = []
        for target in (targets or []):
            if game_state.exile(target):
                exiled.append(target)

        return {
            'success': len(exiled) > 0,
            'state_changes': [('exiled', t) for t in exiled],
            'triggered': [('ltb', t) for t in exiled if hasattr(t, 'card')]
        }

    def _execute_copy_permanent(self, game_state: GameState, controller: int, targets: List) -> Dict:
        """Create a copy of a permanent"""
        copies_created = []
        for target in (targets or []):
            if hasattr(target, 'card'):
                copy = game_state.create_copy(target, controller)
                if copy:
                    copies_created.append(copy)

        return {
            'success': len(copies_created) > 0,
            'state_changes': [('copy_created', c) for c in copies_created],
            'triggered': [('etb', c) for c in copies_created]
        }


class EffectParser:
    """Parses effect text into Effect objects"""

    EFFECT_PATTERNS = [
        (r'[Aa]dd\s+(\{[WUBRGC\d/]+\})+', EffectType.ADD_MANA),
        (r'[Dd]raw\s+(a\s+card|\d+\s+cards?)', EffectType.DRAW),
        (r'[Dd]iscard\s+(a\s+card|\d+\s+cards?)', EffectType.DISCARD),
        (r'[Uu]ntap\s+', EffectType.UNTAP),
        (r'[Tt]ap\s+', EffectType.TAP),
        (r'[Dd]estroy\s+', EffectType.DESTROY),
        (r'[Ss]acrifice\s+', EffectType.SACRIFICE),
        (r'[Pp]ut\s+.+counter', EffectType.ADD_COUNTER),
        (r'[Rr]emove\s+.+counter', EffectType.REMOVE_COUNTER),
        (r'[Gg]ain\s+\d+\s+life', EffectType.GAIN_LIFE),
        (r'[Ll]ose\s+\d+\s+life', EffectType.LOSE_LIFE),
        (r'[Dd]eals?\s+\d+\s+damage', EffectType.DAMAGE),
        (r'[Cc]reate.+token', EffectType.CREATE_TOKEN),
        (r'[Rr]eturn.+to.+hand', EffectType.RETURN_TO_HAND),
        (r'[Rr]eturn.+to the battlefield', EffectType.RETURN_TO_BATTLEFIELD),
        (r'[Ee]xile\s+', EffectType.EXILE),
        (r'[Cc]opy\s+', EffectType.COPY_PERMANENT),
    ]

    @classmethod
    def parse(cls, text: str) -> List[Effect]:
        """Parse effect text into Effect objects"""
        effects = []

        for pattern, effect_type in cls.EFFECT_PATTERNS:
            match = re.search(pattern, text, re.IGNORECASE)
            if match:
                effect = Effect(
                    effect_type=effect_type,
                    source_text=text,
                )

                # Extract value based on effect type
                if effect_type == EffectType.ADD_MANA:
                    mana_match = re.findall(r'\{[WUBRGC\d/]+\}', text)
                    effect.value = ''.join(mana_match)
                    effect.produces_resource = True
                    effect.resource_type = 'mana'

                elif effect_type == EffectType.DRAW:
                    num_match = re.search(r'(\d+)', match.group(0))
                    effect.value = int(num_match.group(1)) if num_match else 1
                    effect.produces_resource = True
                    effect.resource_type = 'cards'

                elif effect_type in [EffectType.GAIN_LIFE, EffectType.LOSE_LIFE]:
                    num_match = re.search(r'(\d+)', text)
                    effect.value = int(num_match.group(1)) if num_match else 1
                    effect.produces_resource = effect_type == EffectType.GAIN_LIFE
                    effect.resource_type = 'life'

                elif effect_type == EffectType.DAMAGE:
                    num_match = re.search(r'(\d+)', text)
                    effect.value = int(num_match.group(1)) if num_match else 1

                elif effect_type in [EffectType.ADD_COUNTER, EffectType.REMOVE_COUNTER]:
                    counter_match = re.search(r'([+-]?\d+/[+-]?\d+|\w+)\s+counter', text)
                    num_match = re.search(r'(\d+)\s+.+counter', text)
                    effect.value = {
                        'type': counter_match.group(1) if counter_match else '+1/+1',
                        'amount': int(num_match.group(1)) if num_match else 1
                    }

                effects.append(effect)

        return effects
