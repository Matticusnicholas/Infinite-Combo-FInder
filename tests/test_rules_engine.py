"""
Tests for the MTG Rules Engine
"""
import pytest
from mtg_combo_finder.rules_engine.game import GameState, Phase
from mtg_combo_finder.rules_engine.zones import Zone, ZoneType, Permanent, ManaPool
from mtg_combo_finder.rules_engine.stack import Stack, StackObject, StackObjectType
from mtg_combo_finder.rules_engine.effects import Effect, EffectType
from mtg_combo_finder.cards.models import Card, CardType, ManaCost


@pytest.fixture
def sample_creature():
    """Create a sample creature card"""
    return Card(
        id="test-creature-1",
        name="Test Creature",
        oracle_id="test-oracle-1",
        type_line="Creature - Human",
        card_types=[CardType.CREATURE],
        mana_cost=ManaCost.from_string("{1}{W}"),
        mana_cost_string="{1}{W}",
        cmc=2,
        oracle_text="{T}: Add {W}.",
        power="2",
        toughness="2",
    )


@pytest.fixture
def sample_artifact():
    """Create a sample artifact card"""
    return Card(
        id="test-artifact-1",
        name="Test Artifact",
        oracle_id="test-oracle-2",
        type_line="Artifact",
        card_types=[CardType.ARTIFACT],
        mana_cost=ManaCost.from_string("{2}"),
        mana_cost_string="{2}",
        cmc=2,
        oracle_text="{T}: Add {C}{C}.",
    )


class TestManaPool:
    def test_add_mana(self):
        pool = ManaPool()
        pool.add("{W}{U}{B}")

        assert pool.white == 1
        assert pool.blue == 1
        assert pool.black == 1
        assert pool.total() == 3

    def test_can_pay(self):
        pool = ManaPool(white=2, blue=1)

        assert pool.can_pay("{W}{W}")
        assert pool.can_pay("{W}{U}")
        assert pool.can_pay("{1}{W}")
        assert not pool.can_pay("{W}{W}{W}")

    def test_pay_mana(self):
        pool = ManaPool(white=2, blue=1, colorless=2)

        assert pool.pay("{1}{W}")
        assert pool.white == 1
        assert pool.total() == 3


class TestZone:
    def test_library_operations(self):
        zone = Zone(ZoneType.LIBRARY, 0)

        card1 = Card(id="1", name="Card 1", oracle_id="1", type_line="Instant")
        card2 = Card(id="2", name="Card 2", oracle_id="2", type_line="Instant")

        zone.add_card(card1, position="bottom")
        zone.add_card(card2, position="top")

        assert zone.count() == 2
        assert zone.get_top() == card2

        drawn = zone.draw()
        assert drawn == card2
        assert zone.count() == 1

    def test_battlefield_permanents(self, sample_creature):
        zone = Zone(ZoneType.BATTLEFIELD, -1)

        perm = Permanent(card=sample_creature, controller=0, owner=0)
        zone.add_permanent(perm)

        assert zone.count() == 1
        creatures = zone.get_creatures()
        assert len(creatures) == 1
        assert creatures[0].card.name == "Test Creature"


class TestPermanent:
    def test_tap_untap(self, sample_creature):
        perm = Permanent(card=sample_creature, controller=0, owner=0, summoning_sick=False)

        assert perm.can_tap
        assert perm.tap()
        assert perm.tapped
        assert not perm.can_tap

        assert perm.untap()
        assert not perm.tapped

    def test_counters(self, sample_creature):
        perm = Permanent(card=sample_creature, controller=0, owner=0)

        perm.add_counter("+1/+1", 2)
        assert perm.counters["+1/+1"] == 2
        assert perm.power == 4  # 2 base + 2 counters
        assert perm.toughness == 4

        removed = perm.remove_counter("+1/+1", 1)
        assert removed == 1
        assert perm.counters["+1/+1"] == 1

    def test_summoning_sickness(self, sample_creature):
        perm = Permanent(card=sample_creature, controller=0, owner=0, summoning_sick=True)

        # Can't tap due to summoning sickness
        assert not perm.can_tap

        # Give haste
        sample_creature.keywords = ["haste"]
        perm2 = Permanent(card=sample_creature, controller=0, owner=0, summoning_sick=True)
        assert perm2.can_tap


class TestStack:
    def test_push_pop(self, sample_creature):
        stack = Stack()

        obj = StackObject(
            object_type=StackObjectType.SPELL,
            source=sample_creature,
            controller=0
        )

        stack.push(obj)
        assert stack.size() == 1

        popped = stack.pop()
        assert popped == obj
        assert stack.is_empty()

    def test_lifo_order(self, sample_creature, sample_artifact):
        stack = Stack()

        obj1 = StackObject(StackObjectType.SPELL, sample_creature, 0)
        obj2 = StackObject(StackObjectType.SPELL, sample_artifact, 0)

        stack.push(obj1)
        stack.push(obj2)

        # LIFO - last in, first out
        assert stack.pop() == obj2
        assert stack.pop() == obj1


class TestGameState:
    def test_initialization(self):
        game = GameState(num_players=2)

        assert len(game.players) == 2
        assert game.players[0].life == 20
        assert game.active_player == 0

    def test_draw_card(self, sample_creature):
        game = GameState()
        game.players[0].library.add_card(sample_creature)

        drawn = game.draw_card(0)
        assert drawn == sample_creature
        assert sample_creature in game.players[0].hand.cards

    def test_put_on_battlefield(self, sample_creature):
        game = GameState()

        perm = game.put_on_battlefield(sample_creature, controller=0)

        assert perm is not None
        assert len(game.battlefield.permanents) == 1
        assert perm.card == sample_creature

    def test_state_hash(self, sample_creature, sample_artifact):
        game = GameState()

        hash1 = game.get_state_hash()

        game.put_on_battlefield(sample_creature, 0)
        hash2 = game.get_state_hash()

        # Hashes should be different after state change
        assert hash1 != hash2

    def test_clone(self, sample_creature):
        game = GameState()
        game.put_on_battlefield(sample_creature, 0)
        game.players[0].life = 15

        clone = game.clone()

        assert clone.players[0].life == 15
        assert len(clone.battlefield.permanents) == 1
        assert clone is not game


class TestEffect:
    def test_add_mana_effect(self):
        game = GameState()

        effect = Effect(
            effect_type=EffectType.ADD_MANA,
            value="{W}{W}"
        )

        result = effect.execute(game, controller=0)
        assert result['success']
        assert game.players[0].mana_pool.white == 2

    def test_draw_effect(self, sample_creature):
        game = GameState()
        game.players[0].library.add_card(sample_creature)

        effect = Effect(
            effect_type=EffectType.DRAW,
            value=1
        )

        result = effect.execute(game, controller=0)
        assert result['success']
        assert len(game.players[0].hand.cards) == 1

    def test_gain_life_effect(self):
        game = GameState()

        effect = Effect(
            effect_type=EffectType.GAIN_LIFE,
            value=5
        )

        result = effect.execute(game, controller=0)
        assert result['success']
        assert game.players[0].life == 25
