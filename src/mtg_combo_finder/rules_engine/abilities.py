"""
MTG Ability System - Handles activated, triggered, and static abilities
"""
from __future__ import annotations
from typing import List, Optional, Dict, Any, Callable, TYPE_CHECKING
from dataclasses import dataclass, field
import re
import logging

from .effects import Effect, EffectType, EffectParser, TriggerCondition
from .stack import StackObject, StackObjectType

if TYPE_CHECKING:
    from .game import GameState
    from .zones import Permanent
    from ..cards.models import Card, Ability

logger = logging.getLogger(__name__)


@dataclass
class ParsedAbility:
    """A fully parsed ability ready for execution"""
    ability_type: str  # "activated", "triggered", "static", "mana"
    source_text: str

    # For activated abilities
    costs: List[str] = field(default_factory=list)
    tap_cost: bool = False
    mana_cost: Optional[str] = None
    sacrifice_cost: bool = False
    sacrifice_target: Optional[str] = None

    # For triggered abilities
    trigger_condition: Optional[TriggerCondition] = None
    trigger_text: str = ""

    # Effects
    effects: List[Effect] = field(default_factory=list)

    # Metadata
    is_mana_ability: bool = False
    targets_required: int = 0
    restrictions: List[str] = field(default_factory=list)

    def can_activate(
        self,
        game_state: GameState,
        permanent: Permanent,
        controller: int
    ) -> bool:
        """Check if this ability can be activated"""
        if self.ability_type not in ["activated", "mana"]:
            return False

        # Check tap cost
        if self.tap_cost and not permanent.can_tap:
            return False

        # Check mana cost
        if self.mana_cost:
            if not game_state.players[controller].mana_pool.can_pay(self.mana_cost):
                return False

        # Check sacrifice cost
        if self.sacrifice_cost:
            # Must be able to sacrifice something
            pass  # Simplified for now

        return True

    def get_activation_cost_string(self) -> str:
        """Get human-readable cost string"""
        parts = []
        if self.mana_cost:
            parts.append(self.mana_cost)
        if self.tap_cost:
            parts.append("{T}")
        if self.sacrifice_cost:
            parts.append(f"Sacrifice {self.sacrifice_target or 'this'}")
        return ", ".join(parts) if parts else "Free"


class AbilityParser:
    """
    Advanced ability parser that extracts structured ability data from oracle text
    """

    # Cost patterns
    TAP_COST = re.compile(r'\{T\}')
    UNTAP_COST = re.compile(r'\{Q\}')
    MANA_COST = re.compile(r'(\{[WUBRGC\d/X]+\})+')
    SACRIFICE_COST = re.compile(r'[Ss]acrifice\s+(a|an|another|~|\w+[^:,]*)', re.IGNORECASE)
    DISCARD_COST = re.compile(r'[Dd]iscard\s+(a|an|\d+)\s+card', re.IGNORECASE)
    PAY_LIFE_COST = re.compile(r'[Pp]ay\s+(\d+)\s+life', re.IGNORECASE)

    # Trigger patterns
    TRIGGER_PATTERNS = {
        TriggerCondition.ETB: [
            re.compile(r'^When(?:ever)?\s+(?:~|this\s+\w+|.+)\s+enters\s+the\s+battlefield', re.IGNORECASE),
            re.compile(r'^When(?:ever)?\s+(?:a|an|another)\s+.+\s+enters\s+the\s+battlefield', re.IGNORECASE),
        ],
        TriggerCondition.LTB: [
            re.compile(r'^When(?:ever)?\s+(?:~|this\s+\w+)\s+leaves\s+the\s+battlefield', re.IGNORECASE),
        ],
        TriggerCondition.DEATH: [
            re.compile(r'^When(?:ever)?\s+(?:~|this\s+\w+|.+)\s+dies', re.IGNORECASE),
            re.compile(r'^When(?:ever)?\s+(?:a|an|another)\s+.+\s+(?:dies|is\s+put\s+into\s+.+graveyard)', re.IGNORECASE),
        ],
        TriggerCondition.ATTACK: [
            re.compile(r'^When(?:ever)?\s+(?:~|this\s+\w+|.+)\s+attacks', re.IGNORECASE),
        ],
        TriggerCondition.TAP: [
            re.compile(r'^When(?:ever)?\s+(?:~|this\s+\w+|you\s+tap)\s+(?:becomes?\s+)?tapped', re.IGNORECASE),
        ],
        TriggerCondition.UNTAP: [
            re.compile(r'^When(?:ever)?\s+(?:~|this\s+\w+)\s+(?:becomes?\s+)?untapped', re.IGNORECASE),
            re.compile(r'^When(?:ever)?\s+you\s+untap\s+(?:~|this\s+\w+)', re.IGNORECASE),
        ],
        TriggerCondition.CAST: [
            re.compile(r'^When(?:ever)?\s+you\s+cast\s+', re.IGNORECASE),
        ],
        TriggerCondition.DRAW: [
            re.compile(r'^When(?:ever)?\s+you\s+draw\s+', re.IGNORECASE),
        ],
        TriggerCondition.LIFE_GAIN: [
            re.compile(r'^When(?:ever)?\s+you\s+gain\s+life', re.IGNORECASE),
        ],
        TriggerCondition.SACRIFICE: [
            re.compile(r'^When(?:ever)?\s+you\s+sacrifice\s+', re.IGNORECASE),
            re.compile(r'^When(?:ever)?\s+(?:a|an|another)\s+.+\s+is\s+sacrificed', re.IGNORECASE),
        ],
        TriggerCondition.UPKEEP: [
            re.compile(r'^At\s+the\s+beginning\s+of\s+(?:your|each)\s+upkeep', re.IGNORECASE),
        ],
        TriggerCondition.END_STEP: [
            re.compile(r'^At\s+the\s+beginning\s+of\s+(?:your|each|the)\s+end\s+step', re.IGNORECASE),
        ],
        TriggerCondition.COUNTER_ADDED: [
            re.compile(r'^When(?:ever)?\s+(?:a|one\s+or\s+more)\s+.+\s+counters?\s+(?:is|are)\s+(?:put|placed)', re.IGNORECASE),
        ],
    }

    # Activated ability pattern
    ACTIVATED_ABILITY = re.compile(r'^([^:]+):\s*(.+)$', re.MULTILINE)

    def __init__(self):
        self._effect_parser = EffectParser()

    def parse_abilities(self, oracle_text: str) -> List[ParsedAbility]:
        """Parse all abilities from oracle text"""
        if not oracle_text:
            return []

        abilities = []
        paragraphs = oracle_text.split('\n')

        for para in paragraphs:
            para = para.strip()
            if not para:
                continue

            # Try to parse as activated ability
            activated = self._parse_activated_ability(para)
            if activated:
                abilities.append(activated)
                continue

            # Try to parse as triggered ability
            triggered = self._parse_triggered_ability(para)
            if triggered:
                abilities.append(triggered)
                continue

            # Check for keywords/static abilities
            static = self._parse_static_ability(para)
            if static:
                abilities.extend(static)

        return abilities

    def _parse_activated_ability(self, text: str) -> Optional[ParsedAbility]:
        """Parse an activated ability"""
        match = self.ACTIVATED_ABILITY.match(text)
        if not match:
            return None

        cost_text = match.group(1).strip()
        effect_text = match.group(2).strip()

        ability = ParsedAbility(
            ability_type="activated",
            source_text=text,
        )

        # Parse costs
        self._parse_costs(cost_text, ability)

        # Parse effects
        ability.effects = EffectParser.parse(effect_text)

        # Check if it's a mana ability
        ability.is_mana_ability = self._is_mana_ability(ability)
        if ability.is_mana_ability:
            ability.ability_type = "mana"

        return ability

    def _parse_costs(self, cost_text: str, ability: ParsedAbility):
        """Parse activation costs"""
        # Check for tap cost
        if self.TAP_COST.search(cost_text):
            ability.tap_cost = True
            ability.costs.append("tap")

        # Check for untap cost
        if self.UNTAP_COST.search(cost_text):
            ability.costs.append("untap")

        # Check for mana cost
        mana_match = self.MANA_COST.search(cost_text)
        if mana_match:
            ability.mana_cost = mana_match.group(0)
            ability.costs.append(f"mana:{ability.mana_cost}")

        # Check for sacrifice cost
        sac_match = self.SACRIFICE_COST.search(cost_text)
        if sac_match:
            ability.sacrifice_cost = True
            ability.sacrifice_target = sac_match.group(1)
            ability.costs.append(f"sacrifice:{ability.sacrifice_target}")

        # Check for discard cost
        discard_match = self.DISCARD_COST.search(cost_text)
        if discard_match:
            ability.costs.append("discard")

        # Check for pay life
        life_match = self.PAY_LIFE_COST.search(cost_text)
        if life_match:
            ability.costs.append(f"life:{life_match.group(1)}")

    def _parse_triggered_ability(self, text: str) -> Optional[ParsedAbility]:
        """Parse a triggered ability"""
        for condition, patterns in self.TRIGGER_PATTERNS.items():
            for pattern in patterns:
                if pattern.match(text):
                    # Extract effect part
                    effect_text = text
                    comma_idx = text.find(',')
                    if comma_idx > 0:
                        effect_text = text[comma_idx + 1:].strip()

                    ability = ParsedAbility(
                        ability_type="triggered",
                        source_text=text,
                        trigger_condition=condition,
                        trigger_text=text[:comma_idx] if comma_idx > 0 else text,
                        effects=EffectParser.parse(effect_text)
                    )
                    return ability

        return None

    def _parse_static_ability(self, text: str) -> List[ParsedAbility]:
        """Parse static abilities and keywords"""
        abilities = []

        # Known keywords
        keywords = [
            "flying", "first strike", "double strike", "deathtouch", "haste",
            "hexproof", "indestructible", "lifelink", "menace", "reach",
            "trample", "vigilance", "defender", "flash", "persist", "undying",
        ]

        text_lower = text.lower()
        for keyword in keywords:
            if keyword in text_lower:
                ability = ParsedAbility(
                    ability_type="static",
                    source_text=keyword,
                )
                abilities.append(ability)

        return abilities

    def _is_mana_ability(self, ability: ParsedAbility) -> bool:
        """Check if ability is a mana ability"""
        if not ability.effects:
            return False

        # Mana ability: produces mana, doesn't target, doesn't require targets
        has_mana_effect = any(e.effect_type == EffectType.ADD_MANA for e in ability.effects)
        if not has_mana_effect:
            return False

        # Check that it doesn't target
        if ability.targets_required > 0:
            return False

        return True


class AbilityExecutor:
    """Handles execution of abilities"""

    def __init__(self, game_state: GameState):
        self.game_state = game_state

    def activate_ability(
        self,
        ability: ParsedAbility,
        permanent: Permanent,
        controller: int,
        targets: List[Any] = None
    ) -> Dict[str, Any]:
        """Activate an ability"""
        result = {
            'success': False,
            'stack_object': None,
            'state_changes': [],
            'triggered': [],
        }

        # Check if can activate
        if not ability.can_activate(self.game_state, permanent, controller):
            result['error'] = "Cannot activate ability"
            return result

        # Pay costs
        if not self._pay_costs(ability, permanent, controller):
            result['error'] = "Cannot pay costs"
            return result

        # Handle mana abilities (don't use stack)
        if ability.is_mana_ability:
            return self._execute_mana_ability(ability, permanent, controller)

        # Create stack object
        stack_obj = StackObject(
            object_type=StackObjectType.ACTIVATED_ABILITY,
            source=permanent,
            controller=controller,
            ability=ability,
            effect_text=ability.source_text,
            targets=targets or [],
        )

        # Push to stack
        self.game_state.stack.push(stack_obj)

        result['success'] = True
        result['stack_object'] = stack_obj
        return result

    def _pay_costs(
        self,
        ability: ParsedAbility,
        permanent: Permanent,
        controller: int
    ) -> bool:
        """Pay activation costs"""
        # Tap cost
        if ability.tap_cost:
            if not permanent.tap():
                return False

        # Mana cost
        if ability.mana_cost:
            if not self.game_state.players[controller].mana_pool.pay(ability.mana_cost):
                return False

        # Sacrifice cost
        if ability.sacrifice_cost:
            if ability.sacrifice_target in ["~", "this"]:
                if not self.game_state.sacrifice_permanent(permanent):
                    return False

        return True

    def _execute_mana_ability(
        self,
        ability: ParsedAbility,
        permanent: Permanent,
        controller: int
    ) -> Dict[str, Any]:
        """Execute a mana ability (doesn't use stack)"""
        result = {
            'success': True,
            'stack_object': None,
            'state_changes': [],
            'triggered': [],
        }

        for effect in ability.effects:
            effect_result = effect.execute(self.game_state, controller, [])
            result['state_changes'].extend(effect_result.get('state_changes', []))
            result['triggered'].extend(effect_result.get('triggered', []))

        return result

    def resolve_ability(self, stack_obj: StackObject) -> Dict[str, Any]:
        """Resolve an ability from the stack"""
        result = {
            'success': True,
            'state_changes': [],
            'triggered': [],
        }

        ability = stack_obj.ability
        if not ability:
            return result

        controller = stack_obj.controller
        targets = stack_obj.targets

        # Execute all effects
        for effect in ability.effects:
            effect_result = effect.execute(self.game_state, controller, targets)
            result['state_changes'].extend(effect_result.get('state_changes', []))
            result['triggered'].extend(effect_result.get('triggered', []))
            if not effect_result.get('success'):
                result['success'] = False

        return result
