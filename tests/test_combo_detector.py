"""
Tests for the Combo Detection System
"""
import pytest
from mtg_combo_finder.combo_detector.graph import InteractionGraph, InteractionEdge, InteractionType
from mtg_combo_finder.combo_detector.analyzer import ComboAnalyzer, ComboType, ComboAnalysis
from mtg_combo_finder.combo_detector.finder import ComboFinder, ComboSearchConfig
from mtg_combo_finder.cards.models import Card, CardType, ManaCost


@pytest.fixture
def untap_creature():
    """Create a creature that untaps another creature"""
    return Card(
        id="untapper-1",
        name="Untapper",
        oracle_id="untap-1",
        type_line="Creature - Elf",
        card_types=[CardType.CREATURE],
        mana_cost=ManaCost.from_string("{G}"),
        mana_cost_string="{G}",
        cmc=1,
        oracle_text="{T}: Untap target creature.",
        power="1",
        toughness="1",
        infinite_potential=0.5,
    )


@pytest.fixture
def mana_dork():
    """Create a mana-producing creature"""
    return Card(
        id="dork-1",
        name="Mana Dork",
        oracle_id="dork-1",
        type_line="Creature - Elf Druid",
        card_types=[CardType.CREATURE],
        mana_cost=ManaCost.from_string("{G}"),
        mana_cost_string="{G}",
        cmc=1,
        oracle_text="{T}: Add {G}{G}.",
        power="0",
        toughness="1",
        produces_mana=True,
        infinite_potential=0.4,
    )


@pytest.fixture
def etb_creature():
    """Create a creature with ETB trigger"""
    return Card(
        id="etb-1",
        name="ETB Creature",
        oracle_id="etb-1",
        type_line="Creature - Human",
        card_types=[CardType.CREATURE],
        mana_cost=ManaCost.from_string("{2}{W}"),
        mana_cost_string="{2}{W}",
        cmc=3,
        oracle_text="When ETB Creature enters the battlefield, create a 1/1 white Soldier token.",
        power="2",
        toughness="2",
        infinite_potential=0.3,
    )


@pytest.fixture
def flicker_spell():
    """Create a flicker spell"""
    return Card(
        id="flicker-1",
        name="Flicker Spell",
        oracle_id="flicker-1",
        type_line="Instant",
        card_types=[CardType.INSTANT],
        mana_cost=ManaCost.from_string("{W}"),
        mana_cost_string="{W}",
        cmc=1,
        oracle_text="Exile target creature you control, then return it to the battlefield under its owner's control.",
        infinite_potential=0.4,
    )


@pytest.fixture
def persist_creature():
    """Create a creature with persist"""
    return Card(
        id="persist-1",
        name="Persist Creature",
        oracle_id="persist-1",
        type_line="Creature - Elf",
        card_types=[CardType.CREATURE],
        mana_cost=ManaCost.from_string("{1}{G}"),
        mana_cost_string="{1}{G}",
        cmc=2,
        oracle_text="Persist",
        keywords=["persist"],
        power="2",
        toughness="1",
        infinite_potential=0.4,
    )


@pytest.fixture
def sac_outlet():
    """Create a sacrifice outlet"""
    return Card(
        id="sac-1",
        name="Sacrifice Outlet",
        oracle_id="sac-1",
        type_line="Creature - Human Cleric",
        card_types=[CardType.CREATURE],
        mana_cost=ManaCost.from_string("{1}{B}"),
        mana_cost_string="{1}{B}",
        cmc=2,
        oracle_text="Sacrifice a creature: Each opponent loses 1 life.",
        power="1",
        toughness="1",
        infinite_potential=0.4,
    )


@pytest.fixture
def counter_removal():
    """Create a card that removes -1/-1 counters"""
    return Card(
        id="counter-1",
        name="Counter Removal",
        oracle_id="counter-1",
        type_line="Creature - Elf",
        card_types=[CardType.CREATURE],
        mana_cost=ManaCost.from_string("{G}"),
        mana_cost_string="{G}",
        cmc=1,
        oracle_text="Whenever a creature enters the battlefield under your control, remove a -1/-1 counter from target creature.",
        power="1",
        toughness="1",
        infinite_potential=0.5,
    )


class TestInteractionGraph:
    def test_add_cards(self, untap_creature, mana_dork):
        graph = InteractionGraph()
        graph.add_card(untap_creature)
        graph.add_card(mana_dork)

        assert graph.graph.number_of_nodes() == 2

    def test_add_interaction(self, untap_creature, mana_dork):
        graph = InteractionGraph()
        graph.add_card(untap_creature)
        graph.add_card(mana_dork)

        edge = InteractionEdge(
            source=untap_creature,
            target=mana_dork,
            interaction_type=InteractionType.UNTAPS,
            strength=0.9,
        )
        graph.add_interaction(edge)

        assert graph.graph.number_of_edges() == 1

    def test_build_from_cards(self, untap_creature, mana_dork, etb_creature):
        graph = InteractionGraph()
        graph.build_from_cards([untap_creature, mana_dork, etb_creature])

        # Should have nodes for all cards
        assert graph.graph.number_of_nodes() == 3

        # Should have detected some interactions
        assert graph.graph.number_of_edges() > 0

    def test_find_cycles(self, untap_creature, mana_dork):
        graph = InteractionGraph()
        graph.add_card(untap_creature)
        graph.add_card(mana_dork)

        # Add bidirectional interaction
        edge1 = InteractionEdge(untap_creature, mana_dork, InteractionType.UNTAPS)
        edge2 = InteractionEdge(mana_dork, untap_creature, InteractionType.PRODUCES)

        graph.add_interaction(edge1)
        graph.add_interaction(edge2)

        cycles = graph.find_cycles(max_length=3)
        assert len(cycles) > 0

    def test_combo_potential_calculation(self, untap_creature, mana_dork):
        graph = InteractionGraph()
        graph.add_card(untap_creature)
        graph.add_card(mana_dork)

        edge = InteractionEdge(untap_creature, mana_dork, InteractionType.UNTAPS, 0.9)
        graph.add_interaction(edge)

        potential = graph.calculate_combo_potential([untap_creature.id, mana_dork.id])
        assert potential > 0


class TestComboAnalyzer:
    def test_analyze_mana_combo(self, untap_creature, mana_dork):
        analyzer = ComboAnalyzer()

        analysis = analyzer.analyze_combo([untap_creature, mana_dork], simulate=False)

        # Should detect some combo potential
        assert analysis.confidence > 0

    def test_analyze_persist_combo(self, persist_creature, sac_outlet, counter_removal):
        analyzer = ComboAnalyzer()

        analysis = analyzer.analyze_combo(
            [persist_creature, sac_outlet, counter_removal],
            simulate=False
        )

        # Should detect persist combo pattern
        assert analysis.confidence > 0.5
        assert analysis.combo_type in [ComboType.INFINITE_DEATH, ComboType.UNKNOWN]

    def test_analyze_etb_combo(self, etb_creature, flicker_spell):
        analyzer = ComboAnalyzer()

        analysis = analyzer.analyze_combo([etb_creature, flicker_spell], simulate=False)

        # Should detect ETB combo potential
        assert analysis.confidence > 0

    def test_requirements_generation(self, untap_creature, mana_dork):
        analyzer = ComboAnalyzer()

        analysis = analyzer.analyze_combo([untap_creature, mana_dork], simulate=False)

        # Should generate requirements
        assert len(analysis.requirements) > 0

    def test_to_combo_result(self, persist_creature, sac_outlet, counter_removal):
        analyzer = ComboAnalyzer()

        analysis = analyzer.analyze_combo(
            [persist_creature, sac_outlet, counter_removal],
            simulate=False
        )
        analysis.is_valid = True  # Force valid for testing

        result = analyzer.to_combo_result(analysis)

        assert result is not None
        assert len(result.cards) == 3
        assert result.combo_id is not None


class TestComboSearchConfig:
    def test_default_config(self):
        config = ComboSearchConfig()

        assert config.min_cards == 2
        assert config.max_cards == 4
        assert config.min_confidence == 0.5
        assert config.use_gpu == True

    def test_custom_config(self):
        config = ComboSearchConfig(
            min_cards=3,
            max_cards=5,
            min_confidence=0.7,
            max_results=100,
            use_gpu=False,
        )

        assert config.min_cards == 3
        assert config.max_cards == 5
        assert config.min_confidence == 0.7
        assert not config.use_gpu


class TestKnownCombos:
    """Test with known infinite combo patterns"""

    def test_infinite_mana_pattern(self):
        """Test detection of infinite mana combo pattern"""
        # Cards that simulate Devoted Druid + Vizier of Remedies pattern
        devoted_druid = Card(
            id="druid-1",
            name="Devoted Druid",
            oracle_id="druid",
            type_line="Creature - Elf Druid",
            card_types=[CardType.CREATURE],
            oracle_text="{T}: Add {G}.\nPut a -1/-1 counter on Devoted Druid: Untap Devoted Druid.",
            produces_mana=True,
            infinite_potential=0.6,
        )

        vizier = Card(
            id="vizier-1",
            name="Vizier of Remedies",
            oracle_id="vizier",
            type_line="Creature - Human Cleric",
            card_types=[CardType.CREATURE],
            oracle_text="If one or more -1/-1 counters would be put on a creature you control, that many -1/-1 counters minus one are put on it instead.",
            infinite_potential=0.5,
        )

        analyzer = ComboAnalyzer()
        analysis = analyzer.analyze_combo([devoted_druid, vizier], simulate=False)

        # Should recognize counter manipulation combo
        assert analysis.confidence > 0.3

    def test_infinite_etb_pattern(self):
        """Test detection of infinite ETB pattern"""
        # Simulating Felidar Guardian + Restoration Angel style
        blinker = Card(
            id="blink-1",
            name="Blink Creature",
            oracle_id="blink",
            type_line="Creature - Cat",
            card_types=[CardType.CREATURE],
            oracle_text="When Blink Creature enters the battlefield, exile another target permanent you control, then return that card to the battlefield under its owner's control.",
            infinite_potential=0.7,
        )

        target = Card(
            id="target-1",
            name="Blink Target",
            oracle_id="target",
            type_line="Creature - Angel",
            card_types=[CardType.CREATURE],
            oracle_text="When Blink Target enters the battlefield, you may exile another target creature you control, then return that card to the battlefield under its owner's control.",
            infinite_potential=0.7,
        )

        analyzer = ComboAnalyzer()
        analysis = analyzer.analyze_combo([blinker, target], simulate=False)

        assert analysis.confidence > 0.3
