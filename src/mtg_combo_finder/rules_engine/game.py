"""
MTG Game State - Core game simulation engine
"""
from __future__ import annotations
from enum import Enum, auto
from typing import List, Optional, Dict, Any, Set, Tuple
from dataclasses import dataclass, field
from copy import deepcopy
import logging

from .zones import Zone, ZoneType, Permanent, ManaPool
from .stack import Stack, StackObject, StackObjectType, TriggerManager, TriggerEvent
from .effects import Effect, EffectType, TriggerCondition
from .abilities import AbilityParser, ParsedAbility, AbilityExecutor
from ..cards.models import Card, CardType, Token

logger = logging.getLogger(__name__)


class Phase(Enum):
    """Game phases"""
    UNTAP = "untap"
    UPKEEP = "upkeep"
    DRAW = "draw"
    MAIN_1 = "main_1"
    COMBAT_BEGIN = "combat_begin"
    COMBAT_ATTACKERS = "combat_attackers"
    COMBAT_BLOCKERS = "combat_blockers"
    COMBAT_DAMAGE = "combat_damage"
    COMBAT_END = "combat_end"
    MAIN_2 = "main_2"
    END = "end"
    CLEANUP = "cleanup"


@dataclass
class Player:
    """Represents a player in the game"""
    index: int
    life: int = 20
    mana_pool: ManaPool = field(default_factory=ManaPool)
    poison_counters: int = 0
    has_lost: bool = False
    lands_played_this_turn: int = 0
    max_lands_per_turn: int = 1

    # Zones
    library: Zone = None
    hand: Zone = None
    graveyard: Zone = None
    exile: Zone = None

    def __post_init__(self):
        if self.library is None:
            self.library = Zone(ZoneType.LIBRARY, self.index)
        if self.hand is None:
            self.hand = Zone(ZoneType.HAND, self.index)
        if self.graveyard is None:
            self.graveyard = Zone(ZoneType.GRAVEYARD, self.index)
        if self.exile is None:
            self.exile = Zone(ZoneType.EXILE, self.index)

    def can_play_land(self) -> bool:
        return self.lands_played_this_turn < self.max_lands_per_turn

    def reset_for_turn(self):
        """Reset per-turn counters"""
        self.lands_played_this_turn = 0
        self.mana_pool.empty()


class GameState:
    """
    Complete MTG game state for combo simulation.
    Designed for fast cloning and state comparison.
    """

    def __init__(self, num_players: int = 2):
        self.players: List[Player] = [Player(i) for i in range(num_players)]
        self.battlefield = Zone(ZoneType.BATTLEFIELD, -1)
        self.stack = Stack()
        self.trigger_manager = TriggerManager()

        self.active_player: int = 0
        self.priority_player: int = 0
        self.current_phase: Phase = Phase.MAIN_1
        self.turn_number: int = 1

        self._ability_parser = AbilityParser()
        self._ability_executor = AbilityExecutor(self)

        # State tracking for combo detection
        self._state_history: List[str] = []
        self._loop_detected: bool = False
        self._actions_this_loop: int = 0
        self._max_loop_iterations: int = 1000

        # Resource tracking
        self._mana_generated: int = 0
        self._damage_dealt: int = 0
        self._life_gained: int = 0
        self._cards_drawn: int = 0
        self._tokens_created: int = 0
        self._triggers_fired: int = 0

    def get_state_hash(self) -> str:
        """Generate a hash of the current game state for loop detection"""
        components = []

        # Player states
        for player in self.players:
            components.append(f"P{player.index}:L{player.life}:M{player.mana_pool.total()}")

        # Battlefield state
        for perm in self.battlefield.permanents:
            components.append(
                f"B:{perm.card.name}:T{perm.tapped}:C{sum(perm.counters.values())}"
            )

        # Stack state
        components.append(f"S:{self.stack.size()}")

        return "|".join(sorted(components))

    def clone(self) -> GameState:
        """Create a deep copy of the game state"""
        new_state = GameState(len(self.players))

        # Clone players
        for i, player in enumerate(self.players):
            new_state.players[i].life = player.life
            new_state.players[i].mana_pool = player.mana_pool.copy()
            new_state.players[i].poison_counters = player.poison_counters
            new_state.players[i].has_lost = player.has_lost
            new_state.players[i].lands_played_this_turn = player.lands_played_this_turn
            new_state.players[i].library = player.library.copy()
            new_state.players[i].hand = player.hand.copy()
            new_state.players[i].graveyard = player.graveyard.copy()
            new_state.players[i].exile = player.exile.copy()

        # Clone battlefield
        new_state.battlefield = self.battlefield.copy()

        # Clone stack
        new_state.stack = self.stack.copy()

        # Copy tracking
        new_state.active_player = self.active_player
        new_state.priority_player = self.priority_player
        new_state.current_phase = self.current_phase
        new_state.turn_number = self.turn_number

        return new_state

    # ===== Card Movement =====

    def draw_card(self, player_idx: int) -> Optional[Card]:
        """Draw a card for a player"""
        player = self.players[player_idx]
        card = player.library.draw()
        if card:
            player.hand.add_card(card)
            self._cards_drawn += 1
            self._fire_trigger('draw', player_idx, card)
        return card

    def discard_card(self, player_idx: int, card: Card) -> bool:
        """Discard a card from hand"""
        player = self.players[player_idx]
        removed = player.hand.remove_card(card)
        if removed:
            player.graveyard.add_card(removed)
            self._fire_trigger('discard', player_idx, card)
            return True
        return False

    def put_on_battlefield(self, card: Card, controller: int) -> Optional[Permanent]:
        """Put a card onto the battlefield"""
        if not card.is_permanent:
            return None

        permanent = Permanent(
            card=card,
            controller=controller,
            owner=controller,
            summoning_sick=card.is_creature,
        )

        self.battlefield.add_permanent(permanent)

        # Register triggers
        self._register_permanent_triggers(permanent)

        # Fire ETB trigger
        self._fire_trigger('etb', permanent)

        return permanent

    def destroy_permanent(self, permanent: Permanent) -> bool:
        """Destroy a permanent (checks indestructible)"""
        if 'indestructible' in [k.lower() for k in permanent.card.keywords]:
            return False

        return self._remove_permanent(permanent, 'graveyard')

    def sacrifice_permanent(self, permanent: Permanent) -> bool:
        """Sacrifice a permanent"""
        result = self._remove_permanent(permanent, 'graveyard')
        if result:
            self._fire_trigger('sacrifice', permanent)
        return result

    def exile(self, target) -> bool:
        """Exile a permanent or card"""
        if isinstance(target, Permanent):
            return self._remove_permanent(target, 'exile')
        elif isinstance(target, Card):
            # Find and move card
            for player in self.players:
                for zone in [player.hand, player.graveyard]:
                    if target in zone.cards:
                        zone.remove_card(target)
                        player.exile.add_card(target)
                        return True
        return False

    def _remove_permanent(self, permanent: Permanent, destination: str) -> bool:
        """Remove permanent from battlefield"""
        removed = self.battlefield.remove_permanent(permanent)
        if not removed:
            return False

        # Unregister triggers
        self.trigger_manager.unregister_triggers(permanent)

        # Fire LTB trigger
        self._fire_trigger('ltb', permanent)

        # Fire death trigger for creatures
        if permanent.is_creature:
            self._fire_trigger('death', permanent)

        # Move card to destination
        owner = self.players[permanent.owner]
        if destination == 'graveyard':
            owner.graveyard.add_card(permanent.card)
        elif destination == 'exile':
            owner.exile.add_card(permanent.card)
        elif destination == 'hand':
            owner.hand.add_card(permanent.card)

        return True

    def return_to_hand(self, permanent: Permanent) -> bool:
        """Return a permanent to its owner's hand"""
        return self._remove_permanent(permanent, 'hand')

    # ===== Token Creation =====

    def create_token(self, controller: int, token_data: Dict[str, Any]) -> Optional[Permanent]:
        """Create a token"""
        # Create a pseudo-card for the token
        token_card = Card(
            id=f"token_{self._tokens_created}",
            name=token_data.get('name', 'Token'),
            oracle_id="",
            type_line=token_data.get('type', 'Creature'),
            card_types=[CardType.CREATURE] if 'creature' in token_data.get('type', '').lower() else [],
            power=token_data.get('power', '1'),
            toughness=token_data.get('toughness', '1'),
            oracle_text=token_data.get('abilities', ''),
        )

        permanent = Permanent(
            card=token_card,
            controller=controller,
            owner=controller,
            summoning_sick=token_card.is_creature,
        )

        self.battlefield.add_permanent(permanent)
        self._tokens_created += 1
        self._fire_trigger('etb', permanent)

        return permanent

    def create_copy(self, permanent: Permanent, controller: int) -> Optional[Permanent]:
        """Create a copy of a permanent"""
        copy = Permanent(
            card=permanent.card,
            controller=controller,
            owner=controller,
            summoning_sick=permanent.card.is_creature,
        )

        self.battlefield.add_permanent(copy)
        self._register_permanent_triggers(copy)
        self._fire_trigger('etb', copy)

        return copy

    # ===== Ability Execution =====

    def _register_permanent_triggers(self, permanent: Permanent):
        """Register triggered abilities for a permanent"""
        abilities = self._ability_parser.parse_abilities(permanent.card.oracle_text)

        for ability in abilities:
            if ability.trigger_condition:
                trigger_type = ability.trigger_condition.value

                def make_callback(perm, ab):
                    def callback():
                        return self._execute_triggered_ability(perm, ab)
                    return callback

                self.trigger_manager.register_trigger(
                    trigger_type,
                    permanent,
                    ability,
                    make_callback(permanent, ability)
                )

    def _fire_trigger(self, trigger_type: str, source: Any, data: Any = None):
        """Fire a trigger event"""
        event = TriggerEvent(
            event_type=trigger_type,
            source=source,
            data={'value': data} if data else {}
        )

        triggered = self.trigger_manager.check_triggers(event)
        for trigger in triggered:
            self.stack.add_triggered_ability(trigger)
            self._triggers_fired += 1

    def activate_ability(
        self,
        permanent: Permanent,
        ability_index: int = 0,
        targets: List[Any] = None
    ) -> Dict[str, Any]:
        """Activate an ability on a permanent"""
        abilities = self._ability_parser.parse_abilities(permanent.card.oracle_text)
        activatable = [a for a in abilities if a.ability_type in ['activated', 'mana']]

        if ability_index >= len(activatable):
            return {'success': False, 'error': 'Invalid ability index'}

        ability = activatable[ability_index]
        return self._ability_executor.activate_ability(
            ability, permanent, permanent.controller, targets
        )

    def _execute_triggered_ability(self, permanent: Permanent, ability: ParsedAbility):
        """Execute a triggered ability"""
        for effect in ability.effects:
            result = effect.execute(self, permanent.controller, [])
            self._track_effect_results(result)

    def _track_effect_results(self, result: Dict):
        """Track resource changes from effects"""
        for change in result.get('state_changes', []):
            if isinstance(change, tuple):
                if change[0] == 'mana_added':
                    self._mana_generated += 1
                elif change[0] == 'life_gained':
                    self._life_gained += change[2] if len(change) > 2 else 1
                elif change[0] == 'drew':
                    self._cards_drawn += change[2] if len(change) > 2 else 1

    # ===== Stack Resolution =====

    def resolve_stack(self) -> List[Dict]:
        """Resolve all items on the stack"""
        results = []

        while not self.stack.is_empty():
            # Put triggered abilities on stack
            triggered = self.stack.get_triggered_abilities()
            for trigger in triggered:
                self.stack.push(trigger)

            # Resolve top of stack
            stack_obj = self.stack.pop()
            if stack_obj:
                if stack_obj.is_spell:
                    result = self._resolve_spell(stack_obj)
                else:
                    result = self._ability_executor.resolve_ability(stack_obj)
                results.append(result)

        return results

    def _resolve_spell(self, stack_obj: StackObject) -> Dict:
        """Resolve a spell"""
        card = stack_obj.source
        controller = stack_obj.controller

        result = {
            'success': True,
            'state_changes': [],
            'triggered': [],
        }

        if card.is_permanent:
            # Put on battlefield
            permanent = self.put_on_battlefield(card, controller)
            if permanent:
                result['state_changes'].append(('entered_battlefield', permanent))
        else:
            # Instant/sorcery - execute effects
            abilities = self._ability_parser.parse_abilities(card.oracle_text)
            for ability in abilities:
                for effect in ability.effects:
                    effect_result = effect.execute(self, controller, stack_obj.targets)
                    result['state_changes'].extend(effect_result.get('state_changes', []))
                    result['triggered'].extend(effect_result.get('triggered', []))

            # Move to graveyard
            self.players[controller].graveyard.add_card(card)

        return result

    # ===== Combo Detection Support =====

    def get_available_actions(self, player_idx: int) -> List[Dict[str, Any]]:
        """Get all available actions for combo exploration"""
        actions = []
        player = self.players[player_idx]

        # Mana abilities
        for perm in self.battlefield.get_permanents(controller=player_idx):
            abilities = self._ability_parser.parse_abilities(perm.card.oracle_text)
            for i, ability in enumerate(abilities):
                if ability.ability_type == 'mana' and ability.can_activate(self, perm, player_idx):
                    actions.append({
                        'type': 'mana_ability',
                        'permanent': perm,
                        'ability_index': i,
                        'ability': ability,
                    })

        # Activated abilities
        for perm in self.battlefield.get_permanents(controller=player_idx):
            abilities = self._ability_parser.parse_abilities(perm.card.oracle_text)
            activatable = [a for a in abilities if a.ability_type == 'activated']
            for i, ability in enumerate(activatable):
                if ability.can_activate(self, perm, player_idx):
                    actions.append({
                        'type': 'activated_ability',
                        'permanent': perm,
                        'ability_index': i,
                        'ability': ability,
                    })

        # Cast spells from hand
        for card in player.hand.cards:
            if player.mana_pool.can_pay(card.mana_cost_string):
                actions.append({
                    'type': 'cast_spell',
                    'card': card,
                })

        return actions

    def execute_action(self, action: Dict[str, Any]) -> Dict[str, Any]:
        """Execute an action and return results"""
        action_type = action.get('type')

        if action_type in ['mana_ability', 'activated_ability']:
            return self.activate_ability(
                action['permanent'],
                action['ability_index'],
                action.get('targets', [])
            )

        elif action_type == 'cast_spell':
            card = action['card']
            controller = self.active_player

            # Pay mana
            if not self.players[controller].mana_pool.pay(card.mana_cost_string):
                return {'success': False, 'error': 'Cannot pay mana cost'}

            # Remove from hand
            self.players[controller].hand.remove_card(card)

            # Add to stack
            stack_obj = StackObject(
                object_type=StackObjectType.SPELL,
                source=card,
                controller=controller,
                targets=action.get('targets', []),
            )
            self.stack.push(stack_obj)

            return {'success': True, 'stack_object': stack_obj}

        return {'success': False, 'error': 'Unknown action type'}

    def check_for_loop(self) -> Tuple[bool, str]:
        """Check if we've entered an infinite loop"""
        current_hash = self.get_state_hash()

        if current_hash in self._state_history:
            self._loop_detected = True
            return True, "State repeated - infinite loop detected"

        self._state_history.append(current_hash)
        self._actions_this_loop += 1

        if self._actions_this_loop > self._max_loop_iterations:
            return True, "Max iterations exceeded"

        return False, ""

    def reset_loop_tracking(self):
        """Reset loop detection state"""
        self._state_history.clear()
        self._loop_detected = False
        self._actions_this_loop = 0
        self._mana_generated = 0
        self._damage_dealt = 0
        self._life_gained = 0
        self._cards_drawn = 0
        self._tokens_created = 0
        self._triggers_fired = 0

    def get_resource_summary(self) -> Dict[str, int]:
        """Get summary of resources generated"""
        return {
            'mana_generated': self._mana_generated,
            'damage_dealt': self._damage_dealt,
            'life_gained': self._life_gained,
            'cards_drawn': self._cards_drawn,
            'tokens_created': self._tokens_created,
            'triggers_fired': self._triggers_fired,
        }

    # ===== Setup for Combo Testing =====

    def setup_combo_test(
        self,
        cards: List[Card],
        controller: int = 0,
        starting_mana: Optional[str] = None
    ):
        """Set up the game state for combo testing"""
        # Put all cards on battlefield
        for card in cards:
            if card.is_permanent:
                perm = self.put_on_battlefield(card, controller)
                if perm:
                    # Remove summoning sickness for testing
                    perm.summoning_sick = False
            else:
                # Put instants/sorceries in hand
                self.players[controller].hand.add_card(card)

        # Add starting mana if specified
        if starting_mana:
            self.players[controller].mana_pool.add(starting_mana)

        # Reset tracking
        self.reset_loop_tracking()
