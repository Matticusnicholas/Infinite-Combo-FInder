"""
Ability Parser - Parses card oracle text into structured ability data
"""
from __future__ import annotations
import re
from typing import List, Optional, Tuple, Dict, Any
from dataclasses import dataclass

from .models import Ability


class AbilityParser:
    """
    Parses MTG card oracle text into structured abilities.
    Uses pattern matching and NLP-like techniques.
    """

    # Common MTG patterns
    ACTIVATED_ABILITY_PATTERN = re.compile(
        r'^(.+?):\s*(.+)$',
        re.MULTILINE
    )

    TRIGGERED_ABILITY_PATTERNS = [
        (re.compile(r'^(When(?:ever)?[^,]+),\s*(.+)$', re.IGNORECASE | re.MULTILINE), "triggered"),
        (re.compile(r'^(At the beginning of[^,]+),\s*(.+)$', re.IGNORECASE | re.MULTILINE), "triggered"),
        (re.compile(r'^(At end of[^,]+),\s*(.+)$', re.IGNORECASE | re.MULTILINE), "triggered"),
    ]

    MANA_ABILITY_PATTERN = re.compile(
        r'\{T\}:\s*[Aa]dd\s*(\{[WUBRGC\d]+\})+',
        re.IGNORECASE
    )

    KEYWORD_ABILITIES = {
        "flying", "first strike", "double strike", "deathtouch", "haste",
        "hexproof", "indestructible", "lifelink", "menace", "reach",
        "trample", "vigilance", "defender", "flash", "fear", "intimidate",
        "protection", "shroud", "persist", "undying", "wither", "infect",
        "affinity", "convoke", "delve", "prowess", "skulk", "ward",
        "equip", "enchant", "bestow", "crew", "modular", "proliferate",
        "extort", "exalted", "cascade", "cipher", "overload", "scavenge",
    }

    # Effect patterns for parsing
    EFFECT_PATTERNS = {
        'add_mana': [
            re.compile(r'[Aa]dd\s+(\{[WUBRGC\d/]+\})+', re.IGNORECASE),
            re.compile(r'[Aa]dd\s+(one|two|three|four|five|X)\s+mana\s+of\s+any\s+(color|type)', re.IGNORECASE),
        ],
        'create_token': [
            re.compile(r'[Cc]reate\s+(a|an|\d+|X)\s+(.+?)\s+(?:creature\s+)?tokens?', re.IGNORECASE),
            re.compile(r'[Pp]ut\s+(a|an|\d+|X)\s+(.+?)\s+(?:creature\s+)?tokens?\s+onto\s+the\s+battlefield', re.IGNORECASE),
        ],
        'draw_cards': [
            re.compile(r'[Dd]raw\s+(a\s+card|\d+\s+cards?|X\s+cards?)', re.IGNORECASE),
        ],
        'deal_damage': [
            re.compile(r'[Dd]eals?\s+(\d+|X)\s+damage', re.IGNORECASE),
        ],
        'gain_life': [
            re.compile(r'[Gg]ains?\s+(\d+|X)\s+life', re.IGNORECASE),
        ],
        'lose_life': [
            re.compile(r'[Ll]oses?\s+(\d+|X)\s+life', re.IGNORECASE),
        ],
        'untap': [
            re.compile(r'[Uu]ntap\s+(target|a|an|all|each|~|\w+)', re.IGNORECASE),
        ],
        'return_to_hand': [
            re.compile(r'[Rr]eturn\s+(.+?)\s+to\s+(its|their|your|owner\'?s?)\s+hand', re.IGNORECASE),
        ],
        'return_to_battlefield': [
            re.compile(r'[Rr]eturn\s+(.+?)\s+(?:from\s+.+?\s+)?to\s+the\s+battlefield', re.IGNORECASE),
            re.compile(r'[Pp]ut\s+(.+?)\s+onto\s+the\s+battlefield', re.IGNORECASE),
        ],
        'put_counters': [
            re.compile(r'[Pp]ut\s+(a|an|\d+|X)\s+([+-]?\d+/[+-]?\d+|\w+)\s+counters?\s+on', re.IGNORECASE),
        ],
        'remove_counters': [
            re.compile(r'[Rr]emove\s+(a|an|\d+|X)\s+([+-]?\d+/[+-]?\d+|\w+)\s+counters?\s+from', re.IGNORECASE),
        ],
        'sacrifice': [
            re.compile(r'[Ss]acrifice\s+(a|an|another|\d+|~|\w+)', re.IGNORECASE),
        ],
        'destroy': [
            re.compile(r'[Dd]estroy\s+(target|a|an|all|each|~|\w+)', re.IGNORECASE),
        ],
        'exile': [
            re.compile(r'[Ee]xile\s+(target|a|an|all|each|~|\w+)', re.IGNORECASE),
        ],
        'copy': [
            re.compile(r'[Cc]opy\s+(target|a|an|~|\w+)', re.IGNORECASE),
            re.compile(r'[Cc]reate\s+a\s+(?:token\s+)?(?:that\'s\s+)?a?\s*copy\s+of', re.IGNORECASE),
        ],
    }

    # Trigger condition patterns
    TRIGGER_PATTERNS = {
        'etb': [
            re.compile(r'When(?:ever)?\s+~\s+enters\s+the\s+battlefield', re.IGNORECASE),
            re.compile(r'When(?:ever)?\s+(?:a|another)\s+.+\s+enters\s+the\s+battlefield', re.IGNORECASE),
        ],
        'ltb': [
            re.compile(r'When(?:ever)?\s+~\s+leaves\s+the\s+battlefield', re.IGNORECASE),
        ],
        'death': [
            re.compile(r'When(?:ever)?\s+~\s+dies', re.IGNORECASE),
            re.compile(r'When(?:ever)?\s+(?:a|another)\s+.+\s+dies', re.IGNORECASE),
        ],
        'attack': [
            re.compile(r'When(?:ever)?\s+~\s+attacks', re.IGNORECASE),
            re.compile(r'When(?:ever)?\s+(?:a|another)\s+.+\s+attacks', re.IGNORECASE),
        ],
        'cast': [
            re.compile(r'When(?:ever)?\s+you\s+cast\s+(?:a|an)', re.IGNORECASE),
        ],
        'tap': [
            re.compile(r'When(?:ever)?\s+~\s+becomes\s+tapped', re.IGNORECASE),
            re.compile(r'When(?:ever)?\s+(?:a|another)\s+.+\s+becomes\s+tapped', re.IGNORECASE),
        ],
        'untap': [
            re.compile(r'When(?:ever)?\s+~\s+(?:becomes\s+)?untaps?', re.IGNORECASE),
            re.compile(r'When(?:ever)?\s+you\s+untap\s+~', re.IGNORECASE),
        ],
        'upkeep': [
            re.compile(r'At\s+the\s+beginning\s+of\s+(?:your|each)\s+upkeep', re.IGNORECASE),
        ],
        'end_step': [
            re.compile(r'At\s+the\s+beginning\s+of\s+(?:your|each|the)\s+end\s+step', re.IGNORECASE),
        ],
        'life_gain': [
            re.compile(r'When(?:ever)?\s+you\s+gain\s+life', re.IGNORECASE),
        ],
        'damage': [
            re.compile(r'When(?:ever)?\s+~\s+deals?\s+(?:combat\s+)?damage', re.IGNORECASE),
        ],
    }

    def __init__(self):
        pass

    def parse_abilities(self, oracle_text: str) -> List[Ability]:
        """Parse all abilities from oracle text"""
        abilities = []

        if not oracle_text:
            return abilities

        # Normalize text
        text = oracle_text.replace("~", "CARDNAME")  # Replace self-reference placeholder

        # Split into paragraphs (each paragraph is typically a separate ability)
        paragraphs = text.split('\n')

        for para in paragraphs:
            para = para.strip()
            if not para:
                continue

            # Check for keyword abilities first
            keyword_abilities = self._parse_keywords(para)
            abilities.extend(keyword_abilities)

            # Check for mana abilities
            mana_ability = self._parse_mana_ability(para)
            if mana_ability:
                abilities.append(mana_ability)
                continue

            # Check for activated abilities
            activated = self._parse_activated_ability(para)
            if activated:
                abilities.append(activated)
                continue

            # Check for triggered abilities
            triggered = self._parse_triggered_ability(para)
            if triggered:
                abilities.append(triggered)
                continue

            # Check for static abilities
            static = self._parse_static_ability(para)
            if static:
                abilities.append(static)

        return abilities

    def _parse_keywords(self, text: str) -> List[Ability]:
        """Parse keyword abilities from text"""
        abilities = []
        words = text.lower().split(',')

        for word in words:
            word = word.strip()
            # Check against known keywords
            for keyword in self.KEYWORD_ABILITIES:
                if word == keyword or word.startswith(keyword + ' '):
                    abilities.append(Ability(
                        text=word,
                        ability_type="keyword",
                    ))
                    break

        return abilities

    def _parse_mana_ability(self, text: str) -> Optional[Ability]:
        """Parse mana ability from text"""
        match = self.MANA_ABILITY_PATTERN.search(text)
        if match:
            # Extract mana produced
            mana_match = re.findall(r'\{([WUBRGC\d]+)\}', text)
            mana_produced = ''.join(f'{{{m}}}' for m in mana_match[1:]) if len(mana_match) > 1 else None

            ability = Ability(
                text=text,
                ability_type="mana",
                cost="{T}",
                is_mana_ability=True,
                adds_mana=True,
                mana_produced=mana_produced,
            )
            return ability

        # Check for other mana-producing patterns
        for pattern in self.EFFECT_PATTERNS['add_mana']:
            if pattern.search(text) and '{T}:' in text:
                ability = Ability(
                    text=text,
                    ability_type="mana",
                    cost=text.split(':')[0].strip() if ':' in text else "{T}",
                    is_mana_ability=True,
                    adds_mana=True,
                )
                return ability

        return None

    def _parse_activated_ability(self, text: str) -> Optional[Ability]:
        """Parse activated ability from text"""
        match = self.ACTIVATED_ABILITY_PATTERN.match(text)
        if match:
            cost = match.group(1).strip()
            effect = match.group(2).strip()

            # Check if it's a mana ability
            is_mana = any(p.search(effect) for p in self.EFFECT_PATTERNS['add_mana'])

            ability = Ability(
                text=text,
                ability_type="mana" if is_mana else "activated",
                cost=cost,
                effect=effect,
                is_mana_ability=is_mana,
            )

            # Parse effect details
            self._parse_effect_details(ability, effect)

            return ability

        return None

    def _parse_triggered_ability(self, text: str) -> Optional[Ability]:
        """Parse triggered ability from text"""
        for pattern, ability_type in self.TRIGGERED_ABILITY_PATTERNS:
            match = pattern.match(text)
            if match:
                trigger_condition = match.group(1).strip()
                effect = match.group(2).strip()

                ability = Ability(
                    text=text,
                    ability_type=ability_type,
                    trigger_condition=trigger_condition,
                    effect=effect,
                )

                # Parse effect details
                self._parse_effect_details(ability, effect)

                # Determine trigger type
                for trigger_type, patterns in self.TRIGGER_PATTERNS.items():
                    if any(p.search(trigger_condition) for p in patterns):
                        ability.trigger_condition = trigger_type
                        break

                return ability

        return None

    def _parse_static_ability(self, text: str) -> Optional[Ability]:
        """Parse static ability from text"""
        # Static abilities are those that don't match other patterns
        # They typically describe continuous effects

        static_indicators = [
            "has ", "have ", "gets ", "get ",
            "can't ", "don't ", "doesn't ",
            "costs ", "cost ",
            "is ", "are ", "as long as",
            "each ", "all ", "other ",
        ]

        text_lower = text.lower()
        if any(text_lower.startswith(ind) or f" {ind}" in text_lower for ind in static_indicators):
            return Ability(
                text=text,
                ability_type="static",
                effect=text,
            )

        return None

    def _parse_effect_details(self, ability: Ability, effect_text: str):
        """Parse detailed effect information"""
        effect_lower = effect_text.lower()

        # Check each effect pattern
        for effect_type, patterns in self.EFFECT_PATTERNS.items():
            for pattern in patterns:
                match = pattern.search(effect_text)
                if match:
                    if effect_type == 'add_mana':
                        ability.adds_mana = True
                        ability.mana_produced = match.group(0)
                    elif effect_type == 'create_token':
                        ability.creates_tokens = True
                        ability.token_description = match.group(0)
                    elif effect_type == 'draw_cards':
                        ability.draws_cards = True
                        amount = match.group(1)
                        if amount == 'a card':
                            ability.cards_drawn = 1
                        elif amount[0].isdigit():
                            ability.cards_drawn = int(amount.split()[0])
                    elif effect_type == 'deal_damage':
                        ability.deals_damage = True
                        ability.damage_amount = match.group(1)
                    elif effect_type == 'gain_life':
                        ability.gains_life = True
                        ability.life_gained = match.group(1)
                    elif effect_type == 'lose_life':
                        ability.loses_life = True
                        ability.life_lost = match.group(1)
                    elif effect_type == 'untap':
                        ability.untaps = True
                        ability.untap_target = match.group(1)
                    elif effect_type == 'return_to_hand':
                        ability.returns_to_hand = True
                    elif effect_type == 'return_to_battlefield':
                        ability.returns_to_battlefield = True
                    elif effect_type == 'put_counters':
                        ability.puts_counters = True
                        ability.counter_type = match.group(2)
                    elif effect_type == 'remove_counters':
                        ability.removes_counters = True
                        ability.counter_type = match.group(2)
                    elif effect_type == 'sacrifice':
                        ability.sacrifices = True
                        ability.sacrifice_target = match.group(1)
                    break

    def extract_combo_relevant_info(self, abilities: List[Ability]) -> Dict[str, Any]:
        """Extract information relevant for combo detection"""
        info = {
            'produces_mana': False,
            'mana_types': [],
            'creates_tokens': False,
            'token_types': [],
            'untaps': False,
            'untap_targets': [],
            'returns_cards': False,
            'return_zones': [],
            'triggers': [],
            'counters': [],
            'sacrifices': False,
            'deals_damage': False,
            'gains_life': False,
            'loses_life': False,
            'draws_cards': False,
        }

        for ability in abilities:
            if ability.adds_mana:
                info['produces_mana'] = True
                if ability.mana_produced:
                    info['mana_types'].append(ability.mana_produced)

            if ability.creates_tokens:
                info['creates_tokens'] = True
                if ability.token_description:
                    info['token_types'].append(ability.token_description)

            if ability.untaps:
                info['untaps'] = True
                if ability.untap_target:
                    info['untap_targets'].append(ability.untap_target)

            if ability.returns_to_hand or ability.returns_to_battlefield:
                info['returns_cards'] = True
                if ability.returns_to_hand:
                    info['return_zones'].append('hand')
                if ability.returns_to_battlefield:
                    info['return_zones'].append('battlefield')

            if ability.trigger_condition:
                info['triggers'].append(ability.trigger_condition)

            if ability.puts_counters or ability.removes_counters:
                if ability.counter_type:
                    info['counters'].append(ability.counter_type)

            if ability.sacrifices:
                info['sacrifices'] = True

            if ability.deals_damage:
                info['deals_damage'] = True

            if ability.gains_life:
                info['gains_life'] = True

            if ability.loses_life:
                info['loses_life'] = True

            if ability.draws_cards:
                info['draws_cards'] = True

        return info
