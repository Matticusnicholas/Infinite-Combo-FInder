"""
Combo Finder - Main combo detection engine
"""
from __future__ import annotations
from typing import List, Dict, Set, Any, Optional, Tuple, Iterator
from dataclasses import dataclass, field
from itertools import combinations
import asyncio
import logging
from concurrent.futures import ThreadPoolExecutor, ProcessPoolExecutor
import multiprocessing as mp

from ..cards.models import Card, ComboResult
from ..cards.database import CardDatabase
from .graph import InteractionGraph
from .analyzer import ComboAnalyzer, ComboAnalysis, ComboType

logger = logging.getLogger(__name__)


@dataclass
class ComboSearchConfig:
    """Configuration for combo search"""
    min_cards: int = 2
    max_cards: int = 4
    min_confidence: float = 0.5
    simulate_combos: bool = True
    max_results: int = 1000
    use_gpu: bool = True
    parallel_workers: int = None  # None = auto-detect

    # Filters
    max_cmc: Optional[float] = None
    colors: Optional[Set[str]] = None  # Filter by color
    required_types: Optional[List[str]] = None  # Must include these types
    excluded_cards: Optional[Set[str]] = None  # Exclude these card names

    def __post_init__(self):
        if self.parallel_workers is None:
            self.parallel_workers = mp.cpu_count()


class ComboFinder:
    """
    Main combo detection engine.
    Uses graph analysis and optional GPU acceleration to find infinite combos.
    """

    def __init__(self, db: Optional[CardDatabase] = None):
        self.db = db or CardDatabase()
        self.graph = InteractionGraph()
        self.analyzer = ComboAnalyzer()

        self._gpu_accelerator = None
        self._cards_loaded = False
        self._found_combos: List[ComboResult] = []

    async def initialize(self, force_refresh: bool = False):
        """Initialize the finder with card data"""
        logger.info("Initializing Combo Finder...")

        # Fetch cards
        cards = await self.db.fetch_standard_cards(force_refresh=force_refresh)
        logger.info(f"Loaded {len(cards)} Standard-legal cards")

        # Build interaction graph
        self.graph.build_from_cards(cards)

        # Try to initialize GPU accelerator
        try:
            from ..gpu.accelerator import GPUAccelerator
            self._gpu_accelerator = GPUAccelerator()
            self._gpu_accelerator.initialize(self.graph)
            logger.info("GPU acceleration enabled")
        except Exception as e:
            logger.warning(f"GPU acceleration not available: {e}")
            self._gpu_accelerator = None

        self._cards_loaded = True
        logger.info("Combo Finder initialized")

    def find_combos(
        self,
        config: Optional[ComboSearchConfig] = None
    ) -> List[ComboResult]:
        """
        Find all infinite combos matching the configuration.
        """
        if not self._cards_loaded:
            raise RuntimeError("Finder not initialized. Call initialize() first.")

        config = config or ComboSearchConfig()
        self._found_combos = []

        logger.info(f"Starting combo search with {config.min_cards}-{config.max_cards} card combinations")

        # Get high-potential cards first
        candidate_cards = self._get_candidate_cards(config)
        logger.info(f"Analyzing {len(candidate_cards)} candidate cards")

        # Use GPU acceleration if available
        if config.use_gpu and self._gpu_accelerator:
            return self._find_combos_gpu(candidate_cards, config)
        else:
            return self._find_combos_cpu(candidate_cards, config)

    def _get_candidate_cards(self, config: ComboSearchConfig) -> List[Card]:
        """Get cards that are candidates for combos"""
        # Start with high combo potential cards
        candidates = self.db.get_high_combo_potential_cards(min_score=0.15)

        # Apply filters
        if config.max_cmc is not None:
            candidates = [c for c in candidates if c.cmc <= config.max_cmc]

        if config.colors:
            color_set = {c.upper() for c in config.colors}
            candidates = [c for c in candidates
                         if not c.color_identity or
                         any(col.value in color_set for col in c.color_identity)]

        if config.required_types:
            type_lower = [t.lower() for t in config.required_types]
            candidates = [c for c in candidates
                         if any(t in c.type_line.lower() for t in type_lower)]

        if config.excluded_cards:
            excluded_lower = {name.lower() for name in config.excluded_cards}
            candidates = [c for c in candidates if c.name.lower() not in excluded_lower]

        return candidates

    def _find_combos_cpu(
        self,
        cards: List[Card],
        config: ComboSearchConfig
    ) -> List[ComboResult]:
        """CPU-based combo finding"""
        combos = []

        # Use graph-based cycle detection first
        logger.info("Finding interaction cycles...")
        cycles = self.graph.find_cycles(max_length=config.max_cards)
        logger.info(f"Found {len(cycles)} potential cycles")

        # Analyze cycles
        for cycle in cycles:
            if len(cycle) < config.min_cards or len(cycle) > config.max_cards:
                continue

            cycle_cards = self.graph.get_cards_by_ids(cycle)
            if not cycle_cards:
                continue

            analysis = self.analyzer.analyze_combo(cycle_cards, simulate=config.simulate_combos)

            if analysis.is_valid and analysis.confidence >= config.min_confidence:
                result = self.analyzer.to_combo_result(analysis)
                if result:
                    combos.append(result)

            if len(combos) >= config.max_results:
                break

        # Also check strongly connected components
        logger.info("Checking strongly connected components...")
        sccs = self.graph.get_high_connectivity_subgraphs(min_size=config.min_cards)

        for scc in sccs:
            if len(scc) > config.max_cards:
                # Try subsets
                scc_cards = self.graph.get_cards_by_ids(list(scc))
                for size in range(config.min_cards, min(len(scc_cards), config.max_cards) + 1):
                    for combo_cards in combinations(scc_cards, size):
                        analysis = self.analyzer.analyze_combo(
                            list(combo_cards),
                            simulate=config.simulate_combos
                        )

                        if analysis.is_valid and analysis.confidence >= config.min_confidence:
                            result = self.analyzer.to_combo_result(analysis)
                            if result and result.combo_id not in {c.combo_id for c in combos}:
                                combos.append(result)

                        if len(combos) >= config.max_results:
                            break
            else:
                scc_cards = self.graph.get_cards_by_ids(list(scc))
                analysis = self.analyzer.analyze_combo(scc_cards, simulate=config.simulate_combos)

                if analysis.is_valid and analysis.confidence >= config.min_confidence:
                    result = self.analyzer.to_combo_result(analysis)
                    if result:
                        combos.append(result)

            if len(combos) >= config.max_results:
                break

        # Parallel brute-force for remaining combinations
        if len(combos) < config.max_results:
            logger.info("Running parallel combination search...")
            parallel_combos = self._parallel_combination_search(cards, config)
            for combo in parallel_combos:
                if combo.combo_id not in {c.combo_id for c in combos}:
                    combos.append(combo)
                    if len(combos) >= config.max_results:
                        break

        logger.info(f"Found {len(combos)} valid combos")
        self._found_combos = combos
        return combos

    def _parallel_combination_search(
        self,
        cards: List[Card],
        config: ComboSearchConfig
    ) -> List[ComboResult]:
        """Parallel search through card combinations"""
        combos = []

        # Limit cards for brute force
        max_brute_force_cards = 200
        if len(cards) > max_brute_force_cards:
            # Take top cards by combo potential
            cards = sorted(cards, key=lambda c: c.infinite_potential, reverse=True)[:max_brute_force_cards]

        def analyze_combination(card_combo: Tuple[Card, ...]) -> Optional[ComboResult]:
            analysis = self.analyzer.analyze_combo(list(card_combo), simulate=config.simulate_combos)
            if analysis.is_valid and analysis.confidence >= config.min_confidence:
                return self.analyzer.to_combo_result(analysis)
            return None

        # Generate combinations for each size
        with ThreadPoolExecutor(max_workers=config.parallel_workers) as executor:
            for size in range(config.min_cards, config.max_cards + 1):
                logger.info(f"Checking {size}-card combinations...")

                # Process in batches
                batch_size = 1000
                card_combos = list(combinations(cards, size))

                for i in range(0, len(card_combos), batch_size):
                    batch = card_combos[i:i + batch_size]
                    results = list(executor.map(analyze_combination, batch))

                    for result in results:
                        if result:
                            combos.append(result)
                            if len(combos) >= config.max_results:
                                return combos

        return combos

    def _find_combos_gpu(
        self,
        cards: List[Card],
        config: ComboSearchConfig
    ) -> List[ComboResult]:
        """GPU-accelerated combo finding"""
        if not self._gpu_accelerator:
            return self._find_combos_cpu(cards, config)

        logger.info("Using GPU acceleration...")

        # Use GPU for initial filtering and scoring
        card_ids = [c.id for c in cards]
        high_potential_sets = self._gpu_accelerator.find_high_potential_sets(
            card_ids,
            min_size=config.min_cards,
            max_size=config.max_cards,
            top_k=config.max_results * 2  # Get extra for filtering
        )

        combos = []

        # Analyze high-potential sets on CPU
        for card_id_set, score in high_potential_sets:
            combo_cards = self.graph.get_cards_by_ids(list(card_id_set))

            analysis = self.analyzer.analyze_combo(combo_cards, simulate=config.simulate_combos)

            if analysis.is_valid and analysis.confidence >= config.min_confidence:
                result = self.analyzer.to_combo_result(analysis)
                if result:
                    combos.append(result)

            if len(combos) >= config.max_results:
                break

        # If not enough found, fall back to CPU search
        if len(combos) < config.max_results // 2:
            logger.info("Supplementing with CPU search...")
            cpu_combos = self._find_combos_cpu(cards, config)
            for combo in cpu_combos:
                if combo.combo_id not in {c.combo_id for c in combos}:
                    combos.append(combo)
                    if len(combos) >= config.max_results:
                        break

        logger.info(f"Found {len(combos)} valid combos with GPU acceleration")
        self._found_combos = combos
        return combos

    def find_combos_with_card(
        self,
        card_name: str,
        config: Optional[ComboSearchConfig] = None
    ) -> List[ComboResult]:
        """Find all combos that include a specific card"""
        config = config or ComboSearchConfig()

        card = self.db.get_card_by_name(card_name)
        if not card:
            logger.warning(f"Card not found: {card_name}")
            return []

        # Get cards that interact with this card
        interacting_cards = set()
        for neighbor in self.graph.graph.predecessors(card.id):
            interacting_cards.add(neighbor)
        for neighbor in self.graph.graph.successors(card.id):
            interacting_cards.add(neighbor)

        # Add high-potential cards
        high_potential = self.db.get_high_combo_potential_cards(min_score=0.2)
        for hp_card in high_potential[:100]:
            interacting_cards.add(hp_card.id)

        interacting_cards.discard(card.id)
        interacting_card_objs = self.graph.get_cards_by_ids(list(interacting_cards))

        combos = []

        # Generate combinations that include the target card
        for size in range(config.min_cards - 1, config.max_cards):
            for other_cards in combinations(interacting_card_objs, size):
                combo_cards = [card] + list(other_cards)

                analysis = self.analyzer.analyze_combo(combo_cards, simulate=config.simulate_combos)

                if analysis.is_valid and analysis.confidence >= config.min_confidence:
                    result = self.analyzer.to_combo_result(analysis)
                    if result:
                        combos.append(result)

                if len(combos) >= config.max_results:
                    return combos

        return combos

    def find_combos_by_type(
        self,
        combo_type: ComboType,
        config: Optional[ComboSearchConfig] = None
    ) -> List[ComboResult]:
        """Find combos of a specific type"""
        # First find all combos
        all_combos = self.find_combos(config)

        # Filter by type
        return [c for c in all_combos if c.combo_type == combo_type.value]

    def get_combo_statistics(self) -> Dict[str, Any]:
        """Get statistics about found combos"""
        if not self._found_combos:
            return {'total': 0}

        stats = {
            'total': len(self._found_combos),
            'by_type': {},
            'by_card_count': {},
            'average_cmc': 0,
            'color_distribution': {},
        }

        for combo in self._found_combos:
            # By type
            combo_type = combo.combo_type
            stats['by_type'][combo_type] = stats['by_type'].get(combo_type, 0) + 1

            # By card count
            count = combo.card_count
            stats['by_card_count'][count] = stats['by_card_count'].get(count, 0) + 1

            # CMC
            stats['average_cmc'] += combo.total_cmc

            # Colors
            for color in combo.colors_required:
                color_name = color.value
                stats['color_distribution'][color_name] = stats['color_distribution'].get(color_name, 0) + 1

        if self._found_combos:
            stats['average_cmc'] /= len(self._found_combos)

        return stats

    def export_combos(self, format: str = "json") -> str:
        """Export found combos"""
        import json

        if format == "json":
            export_data = []
            for combo in self._found_combos:
                export_data.append({
                    'id': combo.combo_id,
                    'cards': [c.name for c in combo.cards],
                    'type': combo.combo_type,
                    'description': combo.description,
                    'steps': combo.steps,
                    'requirements': combo.requirements,
                    'result': combo.result,
                    'difficulty': combo.difficulty,
                    'total_cmc': combo.total_cmc,
                    'colors': [c.value for c in combo.colors_required],
                })
            return json.dumps(export_data, indent=2)

        elif format == "markdown":
            lines = ["# MTG Standard Infinite Combos\n"]
            for i, combo in enumerate(self._found_combos, 1):
                lines.append(f"## Combo {i}: {combo.combo_type}")
                lines.append(f"**Cards:** {', '.join(c.name for c in combo.cards)}\n")
                lines.append(f"**Result:** {combo.result}\n")
                lines.append("**Steps:**")
                for step in combo.steps:
                    lines.append(f"- {step}")
                lines.append(f"\n**Difficulty:** {combo.difficulty:.2f}")
                lines.append(f"**Total CMC:** {combo.total_cmc}")
                lines.append("")
            return "\n".join(lines)

        return ""
