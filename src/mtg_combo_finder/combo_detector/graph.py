"""
Interaction Graph - Models card interactions as a graph for combo detection
"""
from __future__ import annotations
from typing import List, Dict, Set, Any, Optional, Tuple
from dataclasses import dataclass, field
from collections import defaultdict
import networkx as nx
import numpy as np
import logging

from ..cards.models import Card, ComboResult, CardType

logger = logging.getLogger(__name__)


@dataclass
class InteractionEdge:
    """Represents an interaction between two cards"""
    source: Card
    target: Card
    interaction_type: str  # "triggers", "enables", "produces", "consumes", etc.
    strength: float = 1.0  # How strong the interaction is
    description: str = ""
    bidirectional: bool = False

    @property
    def key(self) -> str:
        return f"{self.source.id}->{self.target.id}:{self.interaction_type}"


class InteractionType:
    """Common interaction types between cards"""
    TRIGGERS = "triggers"  # Card A triggers Card B
    ENABLES = "enables"  # Card A enables Card B's ability
    PRODUCES = "produces"  # Card A produces resource for Card B
    CONSUMES = "consumes"  # Card A consumes what Card B produces
    UNTAPS = "untaps"  # Card A untaps Card B
    RETURNS = "returns"  # Card A returns Card B
    SACRIFICES = "sacrifices"  # Card A can sacrifice Card B
    TARGETS = "targets"  # Card A can target Card B
    COPIES = "copies"  # Card A can copy Card B
    COUNTERS = "counters"  # Card A interacts with Card B's counters


class InteractionGraph:
    """
    Graph representation of card interactions for combo detection.
    Uses NetworkX for graph algorithms and supports GPU acceleration.
    """

    def __init__(self):
        self.graph = nx.DiGraph()
        self._cards: Dict[str, Card] = {}
        self._interaction_matrix: Optional[np.ndarray] = None
        self._card_indices: Dict[str, int] = {}

    def add_card(self, card: Card):
        """Add a card to the graph"""
        self._cards[card.id] = card
        self.graph.add_node(
            card.id,
            name=card.name,
            card=card,
            combo_potential=card.infinite_potential
        )

    def add_interaction(self, edge: InteractionEdge):
        """Add an interaction edge between cards"""
        self.graph.add_edge(
            edge.source.id,
            edge.target.id,
            interaction_type=edge.interaction_type,
            strength=edge.strength,
            description=edge.description
        )

        if edge.bidirectional:
            self.graph.add_edge(
                edge.target.id,
                edge.source.id,
                interaction_type=edge.interaction_type,
                strength=edge.strength,
                description=edge.description
            )

    def build_from_cards(self, cards: List[Card]):
        """Build the interaction graph from a list of cards"""
        logger.info(f"Building interaction graph from {len(cards)} cards")

        # Add all cards
        for card in cards:
            self.add_card(card)

        # Analyze interactions between all pairs
        total_pairs = len(cards) * (len(cards) - 1)
        analyzed = 0

        for card_a in cards:
            for card_b in cards:
                if card_a.id == card_b.id:
                    continue

                interactions = self._analyze_interaction(card_a, card_b)
                for interaction in interactions:
                    self.add_interaction(interaction)

                analyzed += 1
                if analyzed % 10000 == 0:
                    logger.info(f"Analyzed {analyzed}/{total_pairs} pairs")

        logger.info(f"Graph built with {self.graph.number_of_nodes()} nodes and {self.graph.number_of_edges()} edges")

        # Build adjacency matrix for GPU operations
        self._build_matrix()

    def _analyze_interaction(self, card_a: Card, card_b: Card) -> List[InteractionEdge]:
        """Analyze potential interactions between two cards"""
        interactions = []
        text_a = card_a.oracle_text.lower()
        text_b = card_b.oracle_text.lower()

        # Check for trigger interactions
        if self._can_trigger(card_a, card_b):
            interactions.append(InteractionEdge(
                source=card_a,
                target=card_b,
                interaction_type=InteractionType.TRIGGERS,
                strength=0.8,
                description=f"{card_a.name} can trigger {card_b.name}"
            ))

        # Check for untap interactions
        if self._can_untap(card_a, card_b):
            interactions.append(InteractionEdge(
                source=card_a,
                target=card_b,
                interaction_type=InteractionType.UNTAPS,
                strength=0.9,
                description=f"{card_a.name} can untap {card_b.name}"
            ))

        # Check for mana production/consumption
        if self._produces_for(card_a, card_b):
            interactions.append(InteractionEdge(
                source=card_a,
                target=card_b,
                interaction_type=InteractionType.PRODUCES,
                strength=0.7,
                description=f"{card_a.name} produces mana for {card_b.name}"
            ))

        # Check for return interactions
        if self._can_return(card_a, card_b):
            interactions.append(InteractionEdge(
                source=card_a,
                target=card_b,
                interaction_type=InteractionType.RETURNS,
                strength=0.85,
                description=f"{card_a.name} can return {card_b.name}"
            ))

        # Check for sacrifice interactions
        if self._can_sacrifice(card_a, card_b):
            interactions.append(InteractionEdge(
                source=card_a,
                target=card_b,
                interaction_type=InteractionType.SACRIFICES,
                strength=0.75,
                description=f"{card_a.name} can sacrifice {card_b.name}"
            ))

        # Check for counter interactions
        if self._has_counter_synergy(card_a, card_b):
            interactions.append(InteractionEdge(
                source=card_a,
                target=card_b,
                interaction_type=InteractionType.COUNTERS,
                strength=0.8,
                description=f"{card_a.name} has counter synergy with {card_b.name}"
            ))

        # Check for copy interactions
        if self._can_copy(card_a, card_b):
            interactions.append(InteractionEdge(
                source=card_a,
                target=card_b,
                interaction_type=InteractionType.COPIES,
                strength=0.9,
                description=f"{card_a.name} can copy {card_b.name}"
            ))

        return interactions

    def _can_trigger(self, card_a: Card, card_b: Card) -> bool:
        """Check if card_a can trigger card_b"""
        # ETB triggers
        if card_b.has_etb_trigger and card_a.is_permanent:
            if "creature" in card_b.oracle_text.lower() and card_a.is_creature:
                return True
            if "enters" in card_b.oracle_text.lower():
                return True

        # Death triggers
        if card_b.has_death_trigger:
            if "sacrifice" in card_a.oracle_text.lower():
                return True
            if "destroy" in card_a.oracle_text.lower():
                return True

        # Cast triggers
        if "whenever you cast" in card_b.oracle_text.lower():
            return True

        return False

    def _can_untap(self, card_a: Card, card_b: Card) -> bool:
        """Check if card_a can untap card_b"""
        text_a = card_a.oracle_text.lower()

        if not card_b.has_tap_ability:
            return False

        untap_patterns = [
            "untap target",
            "untap all",
            "untap each",
            "untap another",
        ]

        for pattern in untap_patterns:
            if pattern in text_a:
                # Check if card_b matches the untap target
                if "creature" in text_a and card_b.is_creature:
                    return True
                if "permanent" in text_a:
                    return True
                if "artifact" in text_a and card_b.is_artifact:
                    return True

        return False

    def _produces_for(self, card_a: Card, card_b: Card) -> bool:
        """Check if card_a produces mana that card_b can use"""
        if not card_a.produces_mana:
            return False

        if not card_b.mana_cost:
            return False

        return True  # Simplified - any mana producer helps any card with mana cost

    def _can_return(self, card_a: Card, card_b: Card) -> bool:
        """Check if card_a can return card_b to hand/battlefield"""
        text_a = card_a.oracle_text.lower()

        return_patterns = [
            "return.*to.*hand",
            "return.*to the battlefield",
            "put.*onto the battlefield",
        ]

        import re
        for pattern in return_patterns:
            if re.search(pattern, text_a):
                # Check if card_b matches
                if "creature" in text_a and card_b.is_creature:
                    return True
                if "permanent" in text_a and card_b.is_permanent:
                    return True
                if "card" in text_a:
                    return True

        return False

    def _can_sacrifice(self, card_a: Card, card_b: Card) -> bool:
        """Check if card_a can sacrifice card_b"""
        text_a = card_a.oracle_text.lower()

        if "sacrifice" not in text_a:
            return False

        # Check sacrifice patterns
        if "sacrifice a creature" in text_a and card_b.is_creature:
            return True
        if "sacrifice an artifact" in text_a and card_b.is_artifact:
            return True
        if "sacrifice a permanent" in text_a and card_b.is_permanent:
            return True
        if "sacrifice another" in text_a:
            return True

        return False

    def _has_counter_synergy(self, card_a: Card, card_b: Card) -> bool:
        """Check if cards have counter synergy"""
        text_a = card_a.oracle_text.lower()
        text_b = card_b.oracle_text.lower()

        counter_types = ["+1/+1", "-1/-1", "charge", "loyalty"]

        for counter in counter_types:
            if counter in text_a and counter in text_b:
                return True

        # Check for counter movement/doubling
        if "counter" in text_a and "counter" in text_b:
            if any(word in text_a for word in ["put", "add", "remove", "double", "move"]):
                return True

        return False

    def _can_copy(self, card_a: Card, card_b: Card) -> bool:
        """Check if card_a can copy card_b"""
        text_a = card_a.oracle_text.lower()

        if "copy" not in text_a:
            return False

        if "copy target" in text_a or "copy of" in text_a:
            if "creature" in text_a and card_b.is_creature:
                return True
            if "permanent" in text_a and card_b.is_permanent:
                return True
            if "spell" in text_a and (card_b.is_instant or card_b.is_sorcery):
                return True

        return False

    def _build_matrix(self):
        """Build adjacency matrix for GPU operations"""
        nodes = list(self.graph.nodes())
        n = len(nodes)

        self._card_indices = {node: i for i, node in enumerate(nodes)}
        self._interaction_matrix = np.zeros((n, n), dtype=np.float32)

        for u, v, data in self.graph.edges(data=True):
            i = self._card_indices[u]
            j = self._card_indices[v]
            self._interaction_matrix[i, j] = data.get('strength', 1.0)

    def get_adjacency_matrix(self) -> np.ndarray:
        """Get the adjacency matrix for GPU processing"""
        if self._interaction_matrix is None:
            self._build_matrix()
        return self._interaction_matrix

    def find_cycles(self, max_length: int = 5) -> List[List[str]]:
        """Find all cycles in the graph up to max_length"""
        cycles = []

        for node in self.graph.nodes():
            for cycle in self._find_cycles_from_node(node, max_length):
                # Normalize cycle to avoid duplicates
                normalized = self._normalize_cycle(cycle)
                if normalized not in cycles:
                    cycles.append(normalized)

        return cycles

    def _find_cycles_from_node(self, start: str, max_length: int) -> List[List[str]]:
        """Find cycles starting from a specific node"""
        cycles = []

        def dfs(path: List[str], visited: Set[str]):
            current = path[-1]

            if len(path) > max_length:
                return

            for neighbor in self.graph.successors(current):
                if neighbor == start and len(path) > 1:
                    cycles.append(path + [start])
                elif neighbor not in visited:
                    dfs(path + [neighbor], visited | {neighbor})

        dfs([start], {start})
        return cycles

    def _normalize_cycle(self, cycle: List[str]) -> List[str]:
        """Normalize a cycle to start from the smallest element"""
        if not cycle:
            return cycle

        # Remove the duplicate end node
        if cycle[0] == cycle[-1]:
            cycle = cycle[:-1]

        # Rotate to start from minimum
        min_idx = cycle.index(min(cycle))
        return cycle[min_idx:] + cycle[:min_idx]

    def find_strongly_connected_components(self) -> List[Set[str]]:
        """Find strongly connected components"""
        return list(nx.strongly_connected_components(self.graph))

    def get_high_connectivity_subgraphs(self, min_size: int = 2) -> List[Set[str]]:
        """Find subgraphs with high connectivity (potential combo pieces)"""
        sccs = self.find_strongly_connected_components()
        return [scc for scc in sccs if len(scc) >= min_size]

    def get_cards_by_ids(self, ids: List[str]) -> List[Card]:
        """Get cards by their IDs"""
        return [self._cards[id] for id in ids if id in self._cards]

    def calculate_combo_potential(self, card_ids: List[str]) -> float:
        """Calculate the combo potential of a set of cards"""
        if len(card_ids) < 2:
            return 0.0

        # Get subgraph
        subgraph = self.graph.subgraph(card_ids)

        # Factors affecting combo potential:
        # 1. Number of edges between cards
        edge_count = subgraph.number_of_edges()
        edge_score = min(1.0, edge_count / (len(card_ids) * 2))

        # 2. Whether it forms a cycle
        try:
            cycles = list(nx.simple_cycles(subgraph))
            cycle_score = 1.0 if cycles else 0.0
        except:
            cycle_score = 0.0

        # 3. Average interaction strength
        strengths = [data.get('strength', 0) for _, _, data in subgraph.edges(data=True)]
        avg_strength = sum(strengths) / len(strengths) if strengths else 0

        # 4. Individual card combo potentials
        cards = self.get_cards_by_ids(card_ids)
        avg_card_potential = sum(c.infinite_potential for c in cards) / len(cards) if cards else 0

        # Combined score
        return (edge_score * 0.2 + cycle_score * 0.4 + avg_strength * 0.2 + avg_card_potential * 0.2)

    def get_statistics(self) -> Dict[str, Any]:
        """Get graph statistics"""
        return {
            'nodes': self.graph.number_of_nodes(),
            'edges': self.graph.number_of_edges(),
            'density': nx.density(self.graph),
            'strongly_connected_components': nx.number_strongly_connected_components(self.graph),
            'weakly_connected_components': nx.number_weakly_connected_components(self.graph),
        }
