"""
Combo Analyzer - Analyzes and validates potential combos
"""
from __future__ import annotations
from typing import List, Dict, Set, Any, Optional, Tuple
from dataclasses import dataclass, field
from enum import Enum
import logging
import re

from ..cards.models import Card, ComboResult, Color
from ..rules_engine.game import GameState
from ..rules_engine.abilities import AbilityParser

logger = logging.getLogger(__name__)


class ComboType(Enum):
    """Types of infinite combos"""
    INFINITE_MANA = "infinite_mana"
    INFINITE_DAMAGE = "infinite_damage"
    INFINITE_LIFE = "infinite_life"
    INFINITE_TOKENS = "infinite_tokens"
    INFINITE_DRAW = "infinite_draw"
    INFINITE_MILL = "infinite_mill"
    INFINITE_COUNTERS = "infinite_counters"
    INFINITE_TURNS = "infinite_turns"
    INFINITE_ETB = "infinite_etb"
    INFINITE_DEATH = "infinite_death"
    INFINITE_SACRIFICE = "infinite_sacrifice"
    UNKNOWN = "unknown"


@dataclass
class ComboAnalysis:
    """Analysis result for a potential combo"""
    cards: List[Card]
    is_valid: bool = False
    combo_type: ComboType = ComboType.UNKNOWN
    confidence: float = 0.0
    steps: List[str] = field(default_factory=list)
    requirements: List[str] = field(default_factory=list)
    result: str = ""
    failure_reason: str = ""

    # Resource tracking
    net_mana: int = 0
    net_damage: int = 0
    net_life: int = 0
    net_cards: int = 0
    net_tokens: int = 0


class ComboAnalyzer:
    """
    Analyzes potential combos to determine validity and type.
    Uses both static analysis and simulation.
    """

    # Patterns that indicate infinite potential
    INFINITE_PATTERNS = {
        ComboType.INFINITE_MANA: [
            (r"untap.*add.*mana", 0.9),
            (r"add.*mana.*untap", 0.9),
            (r"whenever.*tap.*add", 0.7),
        ],
        ComboType.INFINITE_DAMAGE: [
            (r"whenever.*enters.*deals.*damage", 0.8),
            (r"whenever.*dies.*deals.*damage", 0.8),
            (r"ping.*untap", 0.7),
        ],
        ComboType.INFINITE_LIFE: [
            (r"whenever.*enters.*gain.*life", 0.8),
            (r"lifelink.*untap", 0.7),
        ],
        ComboType.INFINITE_TOKENS: [
            (r"whenever.*enters.*create.*token", 0.9),
            (r"copy.*whenever.*enters", 0.8),
        ],
        ComboType.INFINITE_DRAW: [
            (r"whenever.*enters.*draw", 0.8),
            (r"whenever.*dies.*draw", 0.8),
        ],
        ComboType.INFINITE_ETB: [
            (r"return.*to.*battlefield.*enters", 0.9),
            (r"flicker.*whenever.*enters", 0.8),
        ],
        ComboType.INFINITE_DEATH: [
            (r"persist.*sacrifice", 0.9),
            (r"undying.*sacrifice", 0.9),
            (r"whenever.*dies.*return", 0.8),
        ],
    }

    # Known combo archetypes
    COMBO_ARCHETYPES = [
        {
            'name': 'Persist/Undying Sacrifice',
            'required_keywords': ['persist', 'undying'],
            'required_abilities': ['sacrifice'],
            'output': ComboType.INFINITE_DEATH,
        },
        {
            'name': 'Infinite Mana (Untap)',
            'required_abilities': ['untap', 'add mana'],
            'required_types': ['creature', 'artifact'],
            'output': ComboType.INFINITE_MANA,
        },
        {
            'name': 'Infinite ETB',
            'required_abilities': ['return to battlefield', 'enters'],
            'output': ComboType.INFINITE_ETB,
        },
        {
            'name': 'Infinite Tokens',
            'required_abilities': ['create token', 'copy'],
            'output': ComboType.INFINITE_TOKENS,
        },
    ]

    def __init__(self):
        self._ability_parser = AbilityParser()

    def analyze_combo(self, cards: List[Card], simulate: bool = True) -> ComboAnalysis:
        """Analyze a potential combo"""
        analysis = ComboAnalysis(cards=cards)

        if len(cards) < 2:
            analysis.failure_reason = "Need at least 2 cards"
            return analysis

        # Static analysis first
        static_result = self._static_analysis(cards)
        analysis.combo_type = static_result['type']
        analysis.confidence = static_result['confidence']
        analysis.steps = static_result.get('steps', [])

        # If static analysis looks promising, simulate
        if simulate and analysis.confidence > 0.3:
            sim_result = self._simulate_combo(cards)
            analysis.is_valid = sim_result['is_infinite']
            analysis.net_mana = sim_result.get('net_mana', 0)
            analysis.net_damage = sim_result.get('net_damage', 0)
            analysis.net_life = sim_result.get('net_life', 0)
            analysis.net_cards = sim_result.get('net_cards', 0)
            analysis.net_tokens = sim_result.get('net_tokens', 0)

            if analysis.is_valid:
                analysis.confidence = min(1.0, analysis.confidence + 0.3)
                analysis.result = self._determine_result(sim_result)
        else:
            analysis.is_valid = analysis.confidence > 0.7

        # Generate requirements
        analysis.requirements = self._determine_requirements(cards)

        return analysis

    def _static_analysis(self, cards: List[Card]) -> Dict[str, Any]:
        """Perform static analysis on cards"""
        result = {
            'type': ComboType.UNKNOWN,
            'confidence': 0.0,
            'steps': [],
        }

        # Combine oracle texts
        combined_text = " ".join(c.oracle_text.lower() for c in cards)
        combined_keywords = set()
        for card in cards:
            combined_keywords.update(k.lower() for k in card.keywords)

        # Check for pattern matches
        best_match = (ComboType.UNKNOWN, 0.0)

        for combo_type, patterns in self.INFINITE_PATTERNS.items():
            for pattern, confidence in patterns:
                if re.search(pattern, combined_text):
                    if confidence > best_match[1]:
                        best_match = (combo_type, confidence)

        result['type'] = best_match[0]
        result['confidence'] = best_match[1]

        # Check archetypes
        for archetype in self.COMBO_ARCHETYPES:
            if self._matches_archetype(cards, archetype, combined_text, combined_keywords):
                result['type'] = archetype['output']
                result['confidence'] = max(result['confidence'], 0.7)
                result['steps'] = [f"Uses {archetype['name']} archetype"]
                break

        # Additional confidence boosts
        if self._has_loop_indicators(cards):
            result['confidence'] = min(1.0, result['confidence'] + 0.2)

        # Generate steps
        if not result['steps']:
            result['steps'] = self._generate_combo_steps(cards)

        return result

    def _matches_archetype(
        self,
        cards: List[Card],
        archetype: Dict,
        combined_text: str,
        combined_keywords: Set[str]
    ) -> bool:
        """Check if cards match a combo archetype"""

        # Check required keywords
        if 'required_keywords' in archetype:
            for keyword in archetype['required_keywords']:
                if keyword not in combined_keywords:
                    return False

        # Check required abilities
        if 'required_abilities' in archetype:
            for ability in archetype['required_abilities']:
                if ability not in combined_text:
                    return False

        # Check required types
        if 'required_types' in archetype:
            card_types = set()
            for card in cards:
                if card.is_creature:
                    card_types.add('creature')
                if card.is_artifact:
                    card_types.add('artifact')
                if card.is_enchantment:
                    card_types.add('enchantment')

            for req_type in archetype['required_types']:
                if req_type not in card_types:
                    return False

        return True

    def _has_loop_indicators(self, cards: List[Card]) -> bool:
        """Check for loop indicators across cards"""
        has_untap = False
        has_tap_ability = False
        has_etb = False
        has_return = False
        has_death = False
        has_sacrifice = False
        has_persist_undying = False

        for card in cards:
            text = card.oracle_text.lower()
            keywords = [k.lower() for k in card.keywords]

            if 'untap' in text:
                has_untap = True
            if '{t}:' in text or '{t},' in text:
                has_tap_ability = True
            if 'enters the battlefield' in text:
                has_etb = True
            if 'return' in text and ('hand' in text or 'battlefield' in text):
                has_return = True
            if 'dies' in text or 'graveyard from the battlefield' in text:
                has_death = True
            if 'sacrifice' in text:
                has_sacrifice = True
            if 'persist' in keywords or 'undying' in keywords:
                has_persist_undying = True

        # Common loop patterns
        if has_untap and has_tap_ability:
            return True
        if has_etb and has_return:
            return True
        if has_death and has_sacrifice and has_persist_undying:
            return True

        return False

    def _simulate_combo(self, cards: List[Card]) -> Dict[str, Any]:
        """Simulate the combo to verify it works"""
        result = {
            'is_infinite': False,
            'iterations': 0,
            'net_mana': 0,
            'net_damage': 0,
            'net_life': 0,
            'net_cards': 0,
            'net_tokens': 0,
        }

        try:
            # Create game state
            game = GameState(num_players=2)
            game.setup_combo_test(cards, controller=0, starting_mana="{10}")

            # Try to execute the combo
            max_iterations = 100
            states_seen = set()

            for i in range(max_iterations):
                state_hash = game.get_state_hash()

                if state_hash in states_seen:
                    # Loop detected!
                    result['is_infinite'] = True
                    result['iterations'] = i
                    break

                states_seen.add(state_hash)

                # Get and execute available actions
                actions = game.get_available_actions(0)
                if not actions:
                    break

                # Try mana abilities first, then other abilities
                mana_actions = [a for a in actions if a['type'] == 'mana_ability']
                other_actions = [a for a in actions if a['type'] != 'mana_ability']

                action_to_execute = mana_actions[0] if mana_actions else (other_actions[0] if other_actions else None)

                if action_to_execute:
                    game.execute_action(action_to_execute)
                    game.resolve_stack()

            # Get resource summary
            resources = game.get_resource_summary()
            result['net_mana'] = resources['mana_generated']
            result['net_damage'] = resources['damage_dealt']
            result['net_life'] = resources['life_gained']
            result['net_cards'] = resources['cards_drawn']
            result['net_tokens'] = resources['tokens_created']

        except Exception as e:
            logger.error(f"Simulation error: {e}")

        return result

    def _determine_result(self, sim_result: Dict) -> str:
        """Determine the result description from simulation"""
        results = []

        if sim_result.get('net_mana', 0) > 10:
            results.append("Infinite mana")
        if sim_result.get('net_damage', 0) > 10:
            results.append("Infinite damage")
        if sim_result.get('net_life', 0) > 10:
            results.append("Infinite life")
        if sim_result.get('net_cards', 0) > 10:
            results.append("Infinite card draw")
        if sim_result.get('net_tokens', 0) > 10:
            results.append("Infinite tokens")

        return ", ".join(results) if results else "Unknown infinite effect"

    def _determine_requirements(self, cards: List[Card]) -> List[str]:
        """Determine requirements to execute the combo"""
        requirements = []

        total_cmc = sum(c.cmc for c in cards)
        colors_needed = set()
        for card in cards:
            colors_needed.update(card.colors)

        # Mana requirements
        requirements.append(f"Need at least {int(total_cmc)} mana to cast all pieces")

        # Color requirements
        if colors_needed:
            color_names = {
                Color.WHITE: "White",
                Color.BLUE: "Blue",
                Color.BLACK: "Black",
                Color.RED: "Red",
                Color.GREEN: "Green",
            }
            color_str = ", ".join(color_names.get(c, str(c)) for c in colors_needed if c in color_names)
            if color_str:
                requirements.append(f"Colors needed: {color_str}")

        # Check for specific requirements in card text
        for card in cards:
            text = card.oracle_text.lower()
            if "at the beginning of" in text:
                if "upkeep" in text:
                    requirements.append(f"{card.name} triggers during upkeep")
                if "end step" in text:
                    requirements.append(f"{card.name} triggers during end step")

        # Check for creature requirements
        creatures_needed = sum(1 for c in cards if c.is_creature)
        if creatures_needed > 0:
            requirements.append(f"Need {creatures_needed} creature(s) on battlefield")

        return requirements

    def _generate_combo_steps(self, cards: List[Card]) -> List[str]:
        """Generate step-by-step combo instructions"""
        steps = []

        # Sort cards by type for logical ordering
        permanents = [c for c in cards if c.is_permanent]
        spells = [c for c in cards if not c.is_permanent]

        step_num = 1

        # Cast permanents first
        for card in permanents:
            steps.append(f"{step_num}. Cast {card.name}")
            step_num += 1

        # Then spells
        for card in spells:
            steps.append(f"{step_num}. Cast {card.name}")
            step_num += 1

        # Add interaction hints
        for card in cards:
            text = card.oracle_text.lower()
            if '{t}:' in text:
                steps.append(f"{step_num}. Tap {card.name} for its ability")
                step_num += 1
            if 'whenever' in text and 'enters' in text:
                steps.append(f"{step_num}. {card.name}'s triggered ability goes on stack")
                step_num += 1

        steps.append(f"{step_num}. Repeat the loop for infinite value")

        return steps

    def to_combo_result(self, analysis: ComboAnalysis) -> Optional[ComboResult]:
        """Convert analysis to ComboResult"""
        if not analysis.is_valid:
            return None

        colors = set()
        for card in analysis.cards:
            colors.update(card.colors)

        return ComboResult(
            cards=analysis.cards,
            combo_type=analysis.combo_type.value,
            description=f"{len(analysis.cards)}-card {analysis.combo_type.value} combo",
            steps=analysis.steps,
            requirements=analysis.requirements,
            result=analysis.result,
            difficulty=self._calculate_difficulty(analysis),
            card_count=len(analysis.cards),
            colors_required=colors,
            total_cmc=sum(c.cmc for c in analysis.cards),
        )

    def _calculate_difficulty(self, analysis: ComboAnalysis) -> float:
        """Calculate difficulty score (0-1)"""
        difficulty = 0.0

        # More cards = harder
        card_count = len(analysis.cards)
        difficulty += min(0.4, card_count * 0.1)

        # Higher total CMC = harder
        total_cmc = sum(c.cmc for c in analysis.cards)
        difficulty += min(0.3, total_cmc * 0.02)

        # More colors = harder
        colors = set()
        for card in analysis.cards:
            colors.update(card.colors)
        difficulty += min(0.2, len(colors) * 0.05)

        # More requirements = harder
        difficulty += min(0.1, len(analysis.requirements) * 0.02)

        return min(1.0, difficulty)
