"""
Web Interface for MTG Infinite Combo Finder
"""
from __future__ import annotations
import asyncio
from typing import Optional, List, Set
from pathlib import Path

from fastapi import FastAPI, HTTPException, Query, BackgroundTasks
from fastapi.responses import HTMLResponse, JSONResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel, Field
import uvicorn

from ..combo_detector.finder import ComboFinder, ComboSearchConfig
from ..combo_detector.analyzer import ComboType
from ..cards.database import CardDatabase


# Pydantic models for API
class SearchRequest(BaseModel):
    min_cards: int = Field(2, ge=2, le=6)
    max_cards: int = Field(4, ge=2, le=6)
    min_confidence: float = Field(0.5, ge=0, le=1)
    max_results: int = Field(50, ge=1, le=500)
    use_gpu: bool = True
    colors: Optional[List[str]] = None
    required_types: Optional[List[str]] = None
    excluded_cards: Optional[List[str]] = None


class CardSearchRequest(BaseModel):
    card_name: str
    max_cards: int = Field(4, ge=2, le=6)
    max_results: int = Field(20, ge=1, le=100)


class ComboResponse(BaseModel):
    id: str
    cards: List[str]
    combo_type: str
    description: str
    steps: List[str]
    requirements: List[str]
    result: str
    difficulty: float
    total_cmc: float
    colors: List[str]


class SearchResponse(BaseModel):
    combos: List[ComboResponse]
    total: int
    statistics: dict


# Global finder instance
_finder: Optional[ComboFinder] = None
_initialized: bool = False


async def get_finder() -> ComboFinder:
    """Get or create the combo finder instance"""
    global _finder, _initialized

    if _finder is None:
        _finder = ComboFinder()

    if not _initialized:
        await _finder.initialize()
        _initialized = True

    return _finder


def create_app() -> FastAPI:
    """Create and configure the FastAPI application"""

    app = FastAPI(
        title="MTG Infinite Combo Finder",
        description="GPU-accelerated infinite combo detection for Magic: The Gathering Standard format",
        version="1.0.0",
    )

    @app.on_event("startup")
    async def startup():
        """Initialize finder on startup"""
        await get_finder()

    @app.get("/", response_class=HTMLResponse)
    async def home():
        """Serve the main page"""
        return get_home_html()

    @app.get("/api/health")
    async def health():
        """Health check endpoint"""
        return {"status": "healthy", "initialized": _initialized}

    @app.post("/api/search", response_model=SearchResponse)
    async def search_combos(request: SearchRequest):
        """Search for infinite combos"""
        finder = await get_finder()

        config = ComboSearchConfig(
            min_cards=request.min_cards,
            max_cards=request.max_cards,
            min_confidence=request.min_confidence,
            max_results=request.max_results,
            use_gpu=request.use_gpu,
            colors=set(request.colors) if request.colors else None,
            required_types=request.required_types,
            excluded_cards=set(request.excluded_cards) if request.excluded_cards else None,
        )

        combos = finder.find_combos(config)
        stats = finder.get_combo_statistics()

        return SearchResponse(
            combos=[
                ComboResponse(
                    id=c.combo_id,
                    cards=[card.name for card in c.cards],
                    combo_type=c.combo_type,
                    description=c.description,
                    steps=c.steps,
                    requirements=c.requirements,
                    result=c.result,
                    difficulty=c.difficulty,
                    total_cmc=c.total_cmc,
                    colors=[col.value for col in c.colors_required],
                )
                for c in combos
            ],
            total=len(combos),
            statistics=stats,
        )

    @app.post("/api/search/card")
    async def search_by_card(request: CardSearchRequest):
        """Search for combos containing a specific card"""
        finder = await get_finder()

        config = ComboSearchConfig(
            min_cards=2,
            max_cards=request.max_cards,
            max_results=request.max_results,
        )

        combos = finder.find_combos_with_card(request.card_name, config)

        if not combos:
            return {"combos": [], "total": 0, "message": f"No combos found for '{request.card_name}'"}

        return {
            "combos": [
                {
                    "id": c.combo_id,
                    "cards": [card.name for card in c.cards],
                    "combo_type": c.combo_type,
                    "steps": c.steps,
                    "result": c.result,
                    "difficulty": c.difficulty,
                }
                for c in combos
            ],
            "total": len(combos),
        }

    @app.get("/api/cards")
    async def list_cards(
        min_potential: float = Query(0.3, ge=0, le=1),
        limit: int = Query(50, ge=1, le=200),
        card_type: Optional[str] = None,
    ):
        """List cards with high combo potential"""
        finder = await get_finder()
        cards = finder.db.get_high_combo_potential_cards(min_score=min_potential)

        if card_type:
            cards = [c for c in cards if card_type.lower() in c.type_line.lower()]

        cards = cards[:limit]

        return {
            "cards": [
                {
                    "id": c.id,
                    "name": c.name,
                    "type_line": c.type_line,
                    "mana_cost": c.mana_cost_string,
                    "oracle_text": c.oracle_text,
                    "combo_potential": c.infinite_potential,
                    "image_uri": c.image_uri,
                }
                for c in cards
            ],
            "total": len(cards),
        }

    @app.get("/api/cards/search")
    async def search_cards(
        query: str = Query(..., min_length=2),
        limit: int = Query(20, ge=1, le=50),
    ):
        """Search cards by name"""
        finder = await get_finder()
        cards = finder.db.search_cards(name=query)[:limit]

        return {
            "cards": [
                {
                    "id": c.id,
                    "name": c.name,
                    "type_line": c.type_line,
                    "combo_potential": c.infinite_potential,
                }
                for c in cards
            ]
        }

    @app.get("/api/combo-types")
    async def get_combo_types():
        """Get available combo types"""
        return {
            "types": [ct.value for ct in ComboType]
        }

    @app.get("/api/statistics")
    async def get_statistics():
        """Get overall statistics"""
        finder = await get_finder()

        graph_stats = finder.graph.get_statistics()
        card_count = len(finder.db.get_standard_cards())

        return {
            "total_cards": card_count,
            "graph_nodes": graph_stats['nodes'],
            "graph_edges": graph_stats['edges'],
            "graph_density": graph_stats['density'],
        }

    @app.get("/api/gpu-info")
    async def gpu_info():
        """Get GPU information"""
        finder = await get_finder()

        if finder._gpu_accelerator:
            return finder._gpu_accelerator.get_device_info()

        return {"available": False, "message": "GPU not available"}

    return app


def get_home_html() -> str:
    """Return the home page HTML"""
    return """
<!DOCTYPE html>
<html lang="en">
<head>
    <meta charset="UTF-8">
    <meta name="viewport" content="width=device-width, initial-scale=1.0">
    <title>MTG Infinite Combo Finder</title>
    <script src="https://cdn.tailwindcss.com"></script>
    <style>
        .card-hover:hover { transform: scale(1.02); transition: transform 0.2s; }
        .combo-card { background: linear-gradient(135deg, #1a1a2e 0%, #16213e 100%); }
    </style>
</head>
<body class="bg-gray-900 text-white min-h-screen">
    <div class="container mx-auto px-4 py-8">
        <header class="text-center mb-12">
            <h1 class="text-5xl font-bold bg-gradient-to-r from-blue-400 to-purple-500 bg-clip-text text-transparent">
                MTG Infinite Combo Finder
            </h1>
            <p class="text-gray-400 mt-2">GPU-accelerated combo detection for Standard format</p>
        </header>

        <!-- Search Form -->
        <div class="max-w-2xl mx-auto mb-12 combo-card rounded-lg p-6 shadow-xl">
            <h2 class="text-2xl font-semibold mb-4">Search Parameters</h2>

            <div class="grid grid-cols-2 gap-4 mb-4">
                <div>
                    <label class="block text-sm text-gray-400 mb-1">Min Cards</label>
                    <input type="number" id="minCards" value="2" min="2" max="6"
                           class="w-full bg-gray-800 rounded px-3 py-2 text-white">
                </div>
                <div>
                    <label class="block text-sm text-gray-400 mb-1">Max Cards</label>
                    <input type="number" id="maxCards" value="4" min="2" max="6"
                           class="w-full bg-gray-800 rounded px-3 py-2 text-white">
                </div>
            </div>

            <div class="grid grid-cols-2 gap-4 mb-4">
                <div>
                    <label class="block text-sm text-gray-400 mb-1">Min Confidence</label>
                    <input type="range" id="confidence" value="0.5" min="0" max="1" step="0.1"
                           class="w-full">
                    <span id="confidenceValue" class="text-sm">0.5</span>
                </div>
                <div>
                    <label class="block text-sm text-gray-400 mb-1">Max Results</label>
                    <input type="number" id="maxResults" value="50" min="1" max="500"
                           class="w-full bg-gray-800 rounded px-3 py-2 text-white">
                </div>
            </div>

            <div class="mb-4">
                <label class="block text-sm text-gray-400 mb-1">Colors (optional)</label>
                <div class="flex gap-2">
                    <label class="flex items-center"><input type="checkbox" value="W" class="color-filter mr-1"> White</label>
                    <label class="flex items-center"><input type="checkbox" value="U" class="color-filter mr-1"> Blue</label>
                    <label class="flex items-center"><input type="checkbox" value="B" class="color-filter mr-1"> Black</label>
                    <label class="flex items-center"><input type="checkbox" value="R" class="color-filter mr-1"> Red</label>
                    <label class="flex items-center"><input type="checkbox" value="G" class="color-filter mr-1"> Green</label>
                </div>
            </div>

            <div class="flex items-center mb-4">
                <input type="checkbox" id="useGpu" checked class="mr-2">
                <label for="useGpu" class="text-sm">Use GPU Acceleration</label>
            </div>

            <button onclick="searchCombos()"
                    class="w-full bg-gradient-to-r from-blue-500 to-purple-600 hover:from-blue-600 hover:to-purple-700 rounded-lg py-3 font-semibold transition-all">
                Find Combos
            </button>
        </div>

        <!-- Card Search -->
        <div class="max-w-2xl mx-auto mb-12 combo-card rounded-lg p-6 shadow-xl">
            <h2 class="text-2xl font-semibold mb-4">Search by Card</h2>
            <div class="flex gap-2">
                <input type="text" id="cardName" placeholder="Enter card name..."
                       class="flex-1 bg-gray-800 rounded px-3 py-2 text-white">
                <button onclick="searchByCard()"
                        class="bg-purple-600 hover:bg-purple-700 rounded px-6 py-2 font-semibold">
                    Search
                </button>
            </div>
        </div>

        <!-- Loading -->
        <div id="loading" class="hidden text-center py-12">
            <div class="animate-spin rounded-full h-16 w-16 border-t-2 border-b-2 border-blue-500 mx-auto"></div>
            <p class="mt-4 text-gray-400">Searching for combos...</p>
        </div>

        <!-- Results -->
        <div id="results" class="grid gap-6 md:grid-cols-2 lg:grid-cols-3">
        </div>

        <!-- Statistics -->
        <div id="stats" class="mt-12 hidden">
            <h2 class="text-2xl font-semibold mb-4 text-center">Statistics</h2>
            <div id="statsContent" class="flex justify-center gap-8 text-center">
            </div>
        </div>
    </div>

    <script>
        const confidenceSlider = document.getElementById('confidence');
        const confidenceValue = document.getElementById('confidenceValue');
        confidenceSlider.addEventListener('input', () => {
            confidenceValue.textContent = confidenceSlider.value;
        });

        async function searchCombos() {
            const loading = document.getElementById('loading');
            const results = document.getElementById('results');
            const stats = document.getElementById('stats');

            loading.classList.remove('hidden');
            results.innerHTML = '';
            stats.classList.add('hidden');

            const colors = Array.from(document.querySelectorAll('.color-filter:checked'))
                               .map(cb => cb.value);

            const response = await fetch('/api/search', {
                method: 'POST',
                headers: {'Content-Type': 'application/json'},
                body: JSON.stringify({
                    min_cards: parseInt(document.getElementById('minCards').value),
                    max_cards: parseInt(document.getElementById('maxCards').value),
                    min_confidence: parseFloat(document.getElementById('confidence').value),
                    max_results: parseInt(document.getElementById('maxResults').value),
                    use_gpu: document.getElementById('useGpu').checked,
                    colors: colors.length > 0 ? colors : null,
                })
            });

            const data = await response.json();
            loading.classList.add('hidden');

            displayCombos(data.combos);
            displayStats(data.statistics);
        }

        async function searchByCard() {
            const cardName = document.getElementById('cardName').value;
            if (!cardName) return;

            const loading = document.getElementById('loading');
            const results = document.getElementById('results');

            loading.classList.remove('hidden');
            results.innerHTML = '';

            const response = await fetch('/api/search/card', {
                method: 'POST',
                headers: {'Content-Type': 'application/json'},
                body: JSON.stringify({
                    card_name: cardName,
                    max_cards: 4,
                    max_results: 20,
                })
            });

            const data = await response.json();
            loading.classList.add('hidden');

            displayCombos(data.combos);
        }

        function displayCombos(combos) {
            const results = document.getElementById('results');

            if (combos.length === 0) {
                results.innerHTML = '<div class="col-span-full text-center text-gray-400 py-12">No combos found</div>';
                return;
            }

            results.innerHTML = combos.map((combo, i) => `
                <div class="combo-card rounded-lg p-6 shadow-xl card-hover">
                    <div class="flex justify-between items-start mb-4">
                        <span class="text-sm bg-purple-600 px-2 py-1 rounded">${combo.combo_type}</span>
                        <span class="text-sm text-gray-400">Difficulty: ${combo.difficulty.toFixed(2)}</span>
                    </div>
                    <h3 class="text-lg font-semibold mb-2">Combo #${i + 1}</h3>
                    <div class="mb-4">
                        <h4 class="text-sm text-gray-400 mb-1">Cards:</h4>
                        <ul class="text-sm">
                            ${combo.cards.map(c => `<li class="text-blue-300">• ${c}</li>`).join('')}
                        </ul>
                    </div>
                    <div class="mb-4">
                        <h4 class="text-sm text-gray-400 mb-1">Result:</h4>
                        <p class="text-green-400 text-sm">${combo.result || 'Infinite loop'}</p>
                    </div>
                    <div class="text-sm text-gray-400">
                        CMC: ${combo.total_cmc} | Colors: ${combo.colors.join('') || 'Colorless'}
                    </div>
                </div>
            `).join('');
        }

        function displayStats(statistics) {
            const stats = document.getElementById('stats');
            const statsContent = document.getElementById('statsContent');

            stats.classList.remove('hidden');
            statsContent.innerHTML = `
                <div class="bg-gray-800 rounded-lg p-4">
                    <div class="text-3xl font-bold text-blue-400">${statistics.total}</div>
                    <div class="text-sm text-gray-400">Total Combos</div>
                </div>
                <div class="bg-gray-800 rounded-lg p-4">
                    <div class="text-3xl font-bold text-purple-400">${statistics.average_cmc?.toFixed(1) || 0}</div>
                    <div class="text-sm text-gray-400">Avg CMC</div>
                </div>
                <div class="bg-gray-800 rounded-lg p-4">
                    <div class="text-3xl font-bold text-green-400">${Object.keys(statistics.by_type || {}).length}</div>
                    <div class="text-sm text-gray-400">Combo Types</div>
                </div>
            `;
        }

        // Check API health on load
        fetch('/api/health').then(r => r.json()).then(data => {
            console.log('API Status:', data);
        });
    </script>
</body>
</html>
"""


if __name__ == "__main__":
    uvicorn.run(create_app(), host="0.0.0.0", port=8000)
