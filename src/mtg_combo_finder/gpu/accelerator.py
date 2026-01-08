"""
GPU Accelerator - CUDA-accelerated combo detection
"""
from __future__ import annotations
from typing import List, Dict, Set, Tuple, Optional, Any
import numpy as np
import logging
from dataclasses import dataclass

logger = logging.getLogger(__name__)

# Try to import GPU libraries
try:
    import cupy as cp
    CUPY_AVAILABLE = True
except ImportError:
    cp = None
    CUPY_AVAILABLE = False
    logger.warning("CuPy not available, GPU acceleration disabled")

try:
    from numba import cuda, jit
    import numba
    NUMBA_AVAILABLE = True
except ImportError:
    cuda = None
    numba = None
    NUMBA_AVAILABLE = False
    logger.warning("Numba not available")

try:
    import torch
    TORCH_AVAILABLE = torch.cuda.is_available()
except ImportError:
    torch = None
    TORCH_AVAILABLE = False


@dataclass
class GPUConfig:
    """GPU configuration"""
    device_id: int = 0
    batch_size: int = 10000
    use_tensor_cores: bool = True
    memory_limit_gb: float = None  # None = use all available


class GPUAccelerator:
    """
    GPU-accelerated operations for combo detection.
    Uses CuPy for matrix operations and Numba for custom CUDA kernels.
    """

    def __init__(self, config: Optional[GPUConfig] = None):
        self.config = config or GPUConfig()
        self._initialized = False
        self._device = None

        # Graph data on GPU
        self._adjacency_gpu = None
        self._card_potentials_gpu = None
        self._card_indices: Dict[str, int] = {}
        self._index_to_card: Dict[int, str] = {}

    @property
    def is_available(self) -> bool:
        """Check if GPU acceleration is available"""
        return CUPY_AVAILABLE or TORCH_AVAILABLE

    def initialize(self, graph) -> bool:
        """Initialize GPU with graph data"""
        if not self.is_available:
            logger.warning("No GPU backend available")
            return False

        try:
            if CUPY_AVAILABLE:
                self._initialize_cupy(graph)
            elif TORCH_AVAILABLE:
                self._initialize_torch(graph)

            self._initialized = True
            logger.info("GPU accelerator initialized successfully")
            return True

        except Exception as e:
            logger.error(f"Failed to initialize GPU: {e}")
            return False

    def _initialize_cupy(self, graph):
        """Initialize with CuPy backend"""
        cp.cuda.Device(self.config.device_id).use()

        # Get adjacency matrix
        adj_matrix = graph.get_adjacency_matrix()
        self._adjacency_gpu = cp.asarray(adj_matrix)

        # Build card index mappings
        self._card_indices = {}
        self._index_to_card = {}
        for i, node in enumerate(graph.graph.nodes()):
            self._card_indices[node] = i
            self._index_to_card[i] = node

        # Get card potentials
        potentials = np.array([
            graph.graph.nodes[node].get('combo_potential', 0)
            for node in graph.graph.nodes()
        ], dtype=np.float32)
        self._card_potentials_gpu = cp.asarray(potentials)

        logger.info(f"Loaded {len(self._card_indices)} cards onto GPU")

    def _initialize_torch(self, graph):
        """Initialize with PyTorch backend"""
        device = torch.device(f'cuda:{self.config.device_id}')

        adj_matrix = graph.get_adjacency_matrix()
        self._adjacency_gpu = torch.tensor(adj_matrix, device=device)

        # Build card index mappings
        self._card_indices = {}
        self._index_to_card = {}
        for i, node in enumerate(graph.graph.nodes()):
            self._card_indices[node] = i
            self._index_to_card[i] = node

        potentials = np.array([
            graph.graph.nodes[node].get('combo_potential', 0)
            for node in graph.graph.nodes()
        ], dtype=np.float32)
        self._card_potentials_gpu = torch.tensor(potentials, device=device)

    def find_high_potential_sets(
        self,
        card_ids: List[str],
        min_size: int = 2,
        max_size: int = 4,
        top_k: int = 1000
    ) -> List[Tuple[Set[str], float]]:
        """
        Find card sets with high combo potential using GPU acceleration.
        Uses matrix multiplication to score card combinations.
        """
        if not self._initialized:
            raise RuntimeError("GPU not initialized")

        results = []

        if CUPY_AVAILABLE:
            results = self._find_sets_cupy(card_ids, min_size, max_size, top_k)
        elif TORCH_AVAILABLE:
            results = self._find_sets_torch(card_ids, min_size, max_size, top_k)

        return results

    def _find_sets_cupy(
        self,
        card_ids: List[str],
        min_size: int,
        max_size: int,
        top_k: int
    ) -> List[Tuple[Set[str], float]]:
        """CuPy-based set finding"""
        # Get indices for requested cards
        indices = np.array([self._card_indices[cid] for cid in card_ids if cid in self._card_indices])
        indices_gpu = cp.asarray(indices)

        # Get submatrix for these cards
        sub_adj = self._adjacency_gpu[cp.ix_(indices_gpu, indices_gpu)]
        sub_potentials = self._card_potentials_gpu[indices_gpu]

        # Calculate interaction scores using matrix multiplication
        # Higher scores = more interactions
        interaction_scores = cp.matmul(sub_adj, sub_adj.T)

        # Score pairs first (fastest)
        n = len(indices)
        pair_scores = []

        # Use batch processing for large matrices
        batch_size = self.config.batch_size

        for i in range(0, n, batch_size):
            end_i = min(i + batch_size, n)
            for j in range(i + 1, n, batch_size):
                end_j = min(j + batch_size, n)

                # Calculate pairwise scores for this batch
                batch_scores = interaction_scores[i:end_i, j:end_j]
                potential_boost = (sub_potentials[i:end_i, None] + sub_potentials[None, j:end_j]) / 2

                combined_scores = batch_scores + potential_boost

                # Get top pairs from batch
                combined_np = cp.asnumpy(combined_scores)
                for bi, local_i in enumerate(range(i, end_i)):
                    for bj, local_j in enumerate(range(j, end_j)):
                        if combined_np[bi, bj] > 0.1:  # Threshold
                            pair_scores.append((
                                {card_ids[local_i], card_ids[local_j]},
                                float(combined_np[bi, bj])
                            ))

        # Sort and take top pairs
        pair_scores.sort(key=lambda x: x[1], reverse=True)
        top_pairs = pair_scores[:top_k * 2]

        # Expand top pairs to larger sets if needed
        results = []

        for pair_set, pair_score in top_pairs:
            if min_size <= 2:
                results.append((pair_set, pair_score))

            # Try to expand to 3-4 card combos
            if max_size > 2:
                pair_indices = [self._card_indices[cid] for cid in pair_set]
                expanded = self._expand_set_gpu(pair_indices, indices, sub_adj, sub_potentials, max_size)
                for exp_set, exp_score in expanded:
                    card_set = {self._index_to_card[indices[idx]] for idx in exp_set}
                    results.append((card_set, exp_score))

        # Sort and deduplicate
        results.sort(key=lambda x: x[1], reverse=True)
        seen = set()
        unique_results = []
        for card_set, score in results:
            key = frozenset(card_set)
            if key not in seen:
                seen.add(key)
                unique_results.append((card_set, score))
                if len(unique_results) >= top_k:
                    break

        return unique_results

    def _expand_set_gpu(
        self,
        current_indices: List[int],
        all_indices: np.ndarray,
        adj: cp.ndarray,
        potentials: cp.ndarray,
        max_size: int
    ) -> List[Tuple[List[int], float]]:
        """Expand a set of cards to include more synergistic cards"""
        results = []
        current_set = set(current_indices)

        if len(current_set) >= max_size:
            return results

        # Calculate interaction strength with each other card
        current_vec = cp.zeros(len(all_indices), dtype=cp.float32)
        for idx in current_indices:
            local_idx = np.where(all_indices == idx)[0]
            if len(local_idx) > 0:
                current_vec[local_idx[0]] = 1

        # Score all other cards by their interaction with current set
        expansion_scores = cp.matmul(adj, current_vec) + potentials * 0.5
        expansion_scores_np = cp.asnumpy(expansion_scores)

        # Get best expansions
        for local_idx in np.argsort(expansion_scores_np)[::-1][:20]:
            global_idx = all_indices[local_idx]
            if global_idx not in current_set:
                new_set = list(current_set) + [global_idx]
                new_score = expansion_scores_np[local_idx] + sum(
                    float(adj[local_idx, np.where(all_indices == i)[0][0]])
                    for i in current_indices if len(np.where(all_indices == i)[0]) > 0
                )
                results.append((new_set, new_score))

        return results[:5]  # Return top 5 expansions

    def _find_sets_torch(
        self,
        card_ids: List[str],
        min_size: int,
        max_size: int,
        top_k: int
    ) -> List[Tuple[Set[str], float]]:
        """PyTorch-based set finding"""
        device = self._adjacency_gpu.device

        # Get indices
        indices = torch.tensor([
            self._card_indices[cid] for cid in card_ids if cid in self._card_indices
        ], device=device)

        # Get submatrix
        sub_adj = self._adjacency_gpu[indices][:, indices]
        sub_potentials = self._card_potentials_gpu[indices]

        # Calculate scores
        interaction_scores = torch.mm(sub_adj, sub_adj.t())

        n = len(indices)
        pair_scores = []

        # Extract top pairs
        for i in range(n):
            for j in range(i + 1, n):
                score = float(interaction_scores[i, j]) + float(sub_potentials[i] + sub_potentials[j]) / 2
                if score > 0.1:
                    pair_scores.append((
                        {card_ids[i], card_ids[j]},
                        score
                    ))

        pair_scores.sort(key=lambda x: x[1], reverse=True)
        return pair_scores[:top_k]

    def calculate_combo_scores_batch(
        self,
        card_sets: List[List[str]]
    ) -> List[float]:
        """Calculate combo scores for multiple card sets in parallel"""
        if not self._initialized:
            raise RuntimeError("GPU not initialized")

        scores = []

        for card_set in card_sets:
            indices = [self._card_indices.get(cid, -1) for cid in card_set]
            indices = [i for i in indices if i >= 0]

            if len(indices) < 2:
                scores.append(0.0)
                continue

            if CUPY_AVAILABLE:
                score = self._calculate_score_cupy(indices)
            else:
                score = self._calculate_score_numpy(indices)

            scores.append(score)

        return scores

    def _calculate_score_cupy(self, indices: List[int]) -> float:
        """Calculate combo score using CuPy"""
        indices_gpu = cp.asarray(indices)

        # Get submatrix
        sub_adj = self._adjacency_gpu[cp.ix_(indices_gpu, indices_gpu)]

        # Score = sum of all interactions + average potential
        interaction_score = float(cp.sum(sub_adj))
        potential_score = float(cp.mean(self._card_potentials_gpu[indices_gpu]))

        return interaction_score + potential_score

    def _calculate_score_numpy(self, indices: List[int]) -> float:
        """Fallback numpy scoring"""
        adj_np = cp.asnumpy(self._adjacency_gpu) if CUPY_AVAILABLE else self._adjacency_gpu.numpy()
        pot_np = cp.asnumpy(self._card_potentials_gpu) if CUPY_AVAILABLE else self._card_potentials_gpu.numpy()

        sub_adj = adj_np[np.ix_(indices, indices)]
        interaction_score = float(np.sum(sub_adj))
        potential_score = float(np.mean(pot_np[indices]))

        return interaction_score + potential_score

    def get_device_info(self) -> Dict[str, Any]:
        """Get GPU device information"""
        info = {
            'available': self.is_available,
            'backend': None,
            'device_name': None,
            'memory_total': None,
            'memory_free': None,
        }

        if CUPY_AVAILABLE:
            info['backend'] = 'cupy'
            device = cp.cuda.Device(self.config.device_id)
            info['device_name'] = device.attributes['Name']
            mem_info = device.mem_info
            info['memory_total'] = mem_info[1] / (1024**3)  # GB
            info['memory_free'] = mem_info[0] / (1024**3)  # GB

        elif TORCH_AVAILABLE:
            info['backend'] = 'pytorch'
            info['device_name'] = torch.cuda.get_device_name(self.config.device_id)
            info['memory_total'] = torch.cuda.get_device_properties(self.config.device_id).total_memory / (1024**3)
            info['memory_free'] = (
                torch.cuda.get_device_properties(self.config.device_id).total_memory -
                torch.cuda.memory_allocated(self.config.device_id)
            ) / (1024**3)

        return info

    def cleanup(self):
        """Release GPU memory"""
        if CUPY_AVAILABLE:
            self._adjacency_gpu = None
            self._card_potentials_gpu = None
            cp.get_default_memory_pool().free_all_blocks()

        elif TORCH_AVAILABLE:
            self._adjacency_gpu = None
            self._card_potentials_gpu = None
            torch.cuda.empty_cache()

        self._initialized = False


# CUDA kernel for parallel combo scoring (Numba)
if NUMBA_AVAILABLE:
    @cuda.jit
    def _combo_score_kernel(adjacency, potentials, combo_indices, scores, n_combos, combo_size):
        """CUDA kernel for parallel combo scoring"""
        idx = cuda.grid(1)

        if idx < n_combos:
            # Get indices for this combo
            start = idx * combo_size
            combo = combo_indices[start:start + combo_size]

            # Calculate interaction score
            interaction_sum = 0.0
            potential_sum = 0.0

            for i in range(combo_size):
                card_i = combo[i]
                if card_i >= 0:
                    potential_sum += potentials[card_i]
                    for j in range(i + 1, combo_size):
                        card_j = combo[j]
                        if card_j >= 0:
                            interaction_sum += adjacency[card_i, card_j]
                            interaction_sum += adjacency[card_j, card_i]

            scores[idx] = interaction_sum + (potential_sum / combo_size)
