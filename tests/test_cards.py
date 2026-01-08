"""
Tests for the Card Database and Models
"""
import pytest
from mtg_combo_finder.cards.models import Card, CardType, Color, ManaCost, Ability
from mtg_combo_finder.cards.ability_parser import AbilityParser


class TestManaCost:
    def test_parse_simple(self):
        cost = ManaCost.from_string("{1}{W}{U}")

        assert cost.generic == 1
        assert cost.white == 1
        assert cost.blue == 1
        assert cost.cmc == 3

    def test_parse_colorless(self):
        cost = ManaCost.from_string("{2}{C}{C}")

        assert cost.generic == 2
        assert cost.colorless == 2
        assert cost.cmc == 4

    def test_parse_hybrid(self):
        cost = ManaCost.from_string("{W/U}{B/R}")

        assert len(cost.hybrid) == 2
        assert cost.cmc == 2

    def test_parse_phyrexian(self):
        cost = ManaCost.from_string("{G/P}{G/P}")

        assert len(cost.phyrexian) == 2

    def test_colors(self):
        cost = ManaCost.from_string("{W}{U}{B}")

        colors = cost.colors
        assert Color.WHITE in colors
        assert Color.BLUE in colors
        assert Color.BLACK in colors
        assert Color.RED not in colors


class TestCard:
    def test_card_creation(self):
        card = Card(
            id="test-1",
            name="Test Card",
            oracle_id="oracle-1",
            type_line="Creature - Human Warrior",
            card_types=[CardType.CREATURE],
            subtypes=["Human", "Warrior"],
            mana_cost=ManaCost.from_string("{1}{W}"),
            mana_cost_string="{1}{W}",
            cmc=2,
            oracle_text="Vigilance",
            keywords=["Vigilance"],
            power="2",
            toughness="2",
        )

        assert card.name == "Test Card"
        assert card.is_creature
        assert not card.is_instant
        assert card.is_permanent

    def test_card_properties(self):
        card = Card(
            id="test-2",
            name="ETB Card",
            oracle_id="oracle-2",
            type_line="Creature - Elf",
            card_types=[CardType.CREATURE],
            oracle_text="When ETB Card enters the battlefield, draw a card.",
        )

        assert card.has_etb_trigger
        assert not card.has_death_trigger

    def test_death_trigger(self):
        card = Card(
            id="test-3",
            name="Death Card",
            oracle_id="oracle-3",
            type_line="Creature - Spirit",
            card_types=[CardType.CREATURE],
            oracle_text="When Death Card dies, each opponent loses 1 life.",
        )

        assert card.has_death_trigger
        assert not card.has_etb_trigger

    def test_tap_ability(self):
        card = Card(
            id="test-4",
            name="Tap Card",
            oracle_id="oracle-4",
            type_line="Artifact",
            card_types=[CardType.ARTIFACT],
            oracle_text="{T}: Add {C}.",
        )

        assert card.has_tap_ability
        assert card.produces_mana

    def test_can_go_infinite(self):
        # Card with untap ability
        card1 = Card(
            id="inf-1",
            name="Untapper",
            oracle_id="inf-1",
            type_line="Creature",
            card_types=[CardType.CREATURE],
            oracle_text="Untap target creature.",
        )
        assert card1.can_go_infinite

        # Card with return to battlefield
        card2 = Card(
            id="inf-2",
            name="Returner",
            oracle_id="inf-2",
            type_line="Creature",
            card_types=[CardType.CREATURE],
            oracle_text="Return target creature from your graveyard to the battlefield.",
        )
        assert card2.can_go_infinite

        # Normal card
        card3 = Card(
            id="norm-1",
            name="Normal",
            oracle_id="norm-1",
            type_line="Creature",
            card_types=[CardType.CREATURE],
            oracle_text="When Normal enters the battlefield, gain 2 life.",
        )
        # ETB is an infinite indicator
        assert card3.can_go_infinite


class TestAbilityParser:
    def test_parse_mana_ability(self):
        parser = AbilityParser()
        abilities = parser.parse_abilities("{T}: Add {G}.")

        assert len(abilities) > 0
        mana_ability = next((a for a in abilities if a.ability_type == "mana"), None)
        assert mana_ability is not None
        assert mana_ability.is_mana_ability

    def test_parse_activated_ability(self):
        parser = AbilityParser()
        abilities = parser.parse_abilities("{2}, {T}: Draw a card.")

        assert len(abilities) > 0
        activated = next((a for a in abilities if a.ability_type in ["activated", "mana"]), None)
        assert activated is not None

    def test_parse_triggered_ability(self):
        parser = AbilityParser()
        abilities = parser.parse_abilities("When this creature enters the battlefield, draw a card.")

        assert len(abilities) > 0
        triggered = next((a for a in abilities if a.ability_type == "triggered"), None)
        assert triggered is not None

    def test_parse_keywords(self):
        parser = AbilityParser()
        abilities = parser.parse_abilities("Flying, vigilance, haste")

        keyword_abilities = [a for a in abilities if a.ability_type == "keyword"]
        assert len(keyword_abilities) >= 2

    def test_parse_complex_ability(self):
        parser = AbilityParser()
        text = """
        Flying
        Whenever a creature enters the battlefield under your control, put a +1/+1 counter on it.
        {2}{W}, {T}: Create a 1/1 white Soldier creature token.
        """
        abilities = parser.parse_abilities(text)

        # Should find multiple ability types
        types = {a.ability_type for a in abilities}
        assert len(types) > 1

    def test_extract_combo_info(self):
        parser = AbilityParser()
        abilities = parser.parse_abilities("{T}: Add {G}{G}. Untap target creature.")

        info = parser.extract_combo_relevant_info(abilities)

        assert info['produces_mana']
        assert info['untaps']
