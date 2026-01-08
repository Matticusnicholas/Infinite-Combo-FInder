"""
CLI Interface for MTG Infinite Combo Finder
"""
from __future__ import annotations
import asyncio
import sys
from typing import Optional, List, Set
from pathlib import Path

import typer
from rich.console import Console
from rich.table import Table
from rich.progress import Progress, SpinnerColumn, TextColumn, BarColumn
from rich.panel import Panel
from rich.markdown import Markdown
from rich import print as rprint

from .combo_detector.finder import ComboFinder, ComboSearchConfig
from .combo_detector.analyzer import ComboType
from .cards.database import CardDatabase
from .utils.config import Config
from .utils.logger import setup_logger

app = typer.Typer(
    name="mtg-combo",
    help="MTG Infinite Combo Finder - Find infinite combos in Standard format",
    add_completion=False,
)
console = Console()


@app.command()
def find(
    min_cards: int = typer.Option(2, "--min", "-m", help="Minimum cards in combo"),
    max_cards: int = typer.Option(4, "--max", "-M", help="Maximum cards in combo"),
    confidence: float = typer.Option(0.5, "--confidence", "-c", help="Minimum confidence threshold (0-1)"),
    max_results: int = typer.Option(50, "--results", "-r", help="Maximum number of results"),
    gpu: bool = typer.Option(True, "--gpu/--no-gpu", help="Use GPU acceleration"),
    output: Optional[str] = typer.Option(None, "--output", "-o", help="Output file (json or md)"),
    colors: Optional[str] = typer.Option(None, "--colors", help="Filter by colors (e.g., 'WU' for white/blue)"),
    card_type: Optional[str] = typer.Option(None, "--type", "-t", help="Required card type"),
    verbose: bool = typer.Option(False, "--verbose", "-v", help="Verbose output"),
):
    """Find infinite combos in Standard format"""
    logger = setup_logger(level='DEBUG' if verbose else 'INFO')

    console.print(Panel.fit(
        "[bold blue]MTG Infinite Combo Finder[/bold blue]\n"
        "[dim]GPU-accelerated combo detection for Standard format[/dim]",
        border_style="blue"
    ))

    # Parse colors
    color_set = None
    if colors:
        color_set = set(colors.upper())

    # Parse required types
    required_types = [card_type] if card_type else None

    config = ComboSearchConfig(
        min_cards=min_cards,
        max_cards=max_cards,
        min_confidence=confidence,
        max_results=max_results,
        use_gpu=gpu,
        colors=color_set,
        required_types=required_types,
    )

    async def run_search():
        finder = ComboFinder()

        with Progress(
            SpinnerColumn(),
            TextColumn("[progress.description]{task.description}"),
            BarColumn(),
            console=console,
        ) as progress:
            # Initialize
            task1 = progress.add_task("[cyan]Fetching card data...", total=None)
            await finder.initialize()
            progress.update(task1, completed=True)

            # Search
            task2 = progress.add_task(f"[green]Searching for {min_cards}-{max_cards} card combos...", total=None)
            combos = finder.find_combos(config)
            progress.update(task2, completed=True)

        return combos, finder

    combos, finder = asyncio.run(run_search())

    # Display results
    if not combos:
        console.print("[yellow]No combos found matching criteria[/yellow]")
        return

    console.print(f"\n[bold green]Found {len(combos)} infinite combos![/bold green]\n")

    # Create table
    table = Table(title="Infinite Combos", show_lines=True)
    table.add_column("#", style="dim", width=4)
    table.add_column("Cards", style="cyan", width=40)
    table.add_column("Type", style="magenta", width=15)
    table.add_column("Result", style="green", width=25)
    table.add_column("Difficulty", style="yellow", width=10)

    for i, combo in enumerate(combos[:20], 1):  # Show top 20
        card_names = "\n".join(c.name for c in combo.cards)
        difficulty = f"{combo.difficulty:.2f}"
        table.add_row(
            str(i),
            card_names,
            combo.combo_type,
            combo.result[:50] if combo.result else "Unknown",
            difficulty
        )

    console.print(table)

    # Show statistics
    stats = finder.get_combo_statistics()
    console.print("\n[bold]Statistics:[/bold]")
    console.print(f"  Total combos: {stats['total']}")
    console.print(f"  By type: {stats['by_type']}")
    console.print(f"  Average CMC: {stats['average_cmc']:.1f}")

    # Export if requested
    if output:
        ext = Path(output).suffix.lower()
        if ext == '.json':
            content = finder.export_combos(format='json')
        else:
            content = finder.export_combos(format='markdown')

        Path(output).write_text(content)
        console.print(f"\n[green]Results exported to {output}[/green]")


@app.command()
def search_card(
    card_name: str = typer.Argument(..., help="Card name to search combos for"),
    max_cards: int = typer.Option(4, "--max", "-M", help="Maximum cards in combo"),
    max_results: int = typer.Option(20, "--results", "-r", help="Maximum results"),
):
    """Find combos containing a specific card"""
    console.print(f"[cyan]Searching for combos with: {card_name}[/cyan]\n")

    config = ComboSearchConfig(
        min_cards=2,
        max_cards=max_cards,
        max_results=max_results,
    )

    async def run_search():
        finder = ComboFinder()
        await finder.initialize()
        return finder.find_combos_with_card(card_name, config)

    combos = asyncio.run(run_search())

    if not combos:
        console.print(f"[yellow]No combos found containing '{card_name}'[/yellow]")
        return

    console.print(f"[green]Found {len(combos)} combos with {card_name}:[/green]\n")

    for i, combo in enumerate(combos, 1):
        console.print(f"[bold]{i}. {combo.combo_type}[/bold]")
        console.print(f"   Cards: {', '.join(c.name for c in combo.cards)}")
        console.print(f"   Result: {combo.result}")
        console.print(f"   Steps:")
        for step in combo.steps[:5]:
            console.print(f"      {step}")
        console.print()


@app.command()
def list_cards(
    min_potential: float = typer.Option(0.3, "--min-potential", "-p", help="Minimum combo potential"),
    limit: int = typer.Option(50, "--limit", "-l", help="Number of cards to show"),
    card_type: Optional[str] = typer.Option(None, "--type", "-t", help="Filter by card type"),
):
    """List cards with high combo potential"""
    console.print("[cyan]Loading Standard cards...[/cyan]\n")

    async def load_cards():
        db = CardDatabase()
        await db.fetch_standard_cards()
        return db.get_high_combo_potential_cards(min_score=min_potential)

    cards = asyncio.run(load_cards())

    if card_type:
        cards = [c for c in cards if card_type.lower() in c.type_line.lower()]

    cards = cards[:limit]

    table = Table(title=f"High Combo Potential Cards (min: {min_potential})")
    table.add_column("Card", style="cyan", width=30)
    table.add_column("Type", style="dim", width=25)
    table.add_column("Potential", style="green", width=10)
    table.add_column("Key Abilities", style="yellow", width=40)

    for card in cards:
        # Extract key abilities
        abilities = []
        text = card.oracle_text.lower()
        if 'untap' in text:
            abilities.append('untap')
        if 'add' in text and 'mana' in text:
            abilities.append('mana')
        if 'whenever' in text:
            abilities.append('trigger')
        if 'sacrifice' in text:
            abilities.append('sac')
        if 'return' in text:
            abilities.append('return')

        table.add_row(
            card.name,
            card.type_line[:25],
            f"{card.infinite_potential:.2f}",
            ", ".join(abilities) if abilities else "-"
        )

    console.print(table)
    console.print(f"\n[dim]Showing {len(cards)} cards[/dim]")


@app.command()
def gpu_info():
    """Show GPU information"""
    from .gpu.accelerator import GPUAccelerator

    console.print("[cyan]Checking GPU availability...[/cyan]\n")

    accel = GPUAccelerator()
    info = accel.get_device_info()

    if info['available']:
        console.print("[green]GPU acceleration is available![/green]\n")
        console.print(f"  Backend: {info['backend']}")
        console.print(f"  Device: {info['device_name']}")
        if info['memory_total']:
            console.print(f"  Memory: {info['memory_free']:.1f} GB free / {info['memory_total']:.1f} GB total")
    else:
        console.print("[yellow]GPU acceleration is not available[/yellow]")
        console.print("  Install CuPy or PyTorch with CUDA support for GPU acceleration")


@app.command()
def serve(
    host: str = typer.Option("0.0.0.0", "--host", "-h", help="Host to bind to"),
    port: int = typer.Option(8000, "--port", "-p", help="Port to bind to"),
    reload: bool = typer.Option(False, "--reload", help="Enable auto-reload"),
):
    """Start the web interface"""
    import uvicorn
    from .web.app import create_app

    console.print(f"[green]Starting web server at http://{host}:{port}[/green]")

    uvicorn.run(
        "mtg_combo_finder.web.app:create_app",
        host=host,
        port=port,
        reload=reload,
        factory=True,
    )


@app.command()
def export(
    format: str = typer.Option("json", "--format", "-f", help="Export format (json or markdown)"),
    output: str = typer.Option("combos.json", "--output", "-o", help="Output file"),
    max_cards: int = typer.Option(4, "--max", "-M", help="Maximum cards in combo"),
):
    """Export all found combos to a file"""
    config = ComboSearchConfig(max_cards=max_cards, max_results=1000)

    async def run():
        finder = ComboFinder()
        await finder.initialize()
        finder.find_combos(config)
        return finder.export_combos(format=format)

    content = asyncio.run(run())
    Path(output).write_text(content)
    console.print(f"[green]Exported combos to {output}[/green]")


def main():
    """Entry point"""
    app()


if __name__ == "__main__":
    main()
