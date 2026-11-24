"""Preserve historical report.<module> imports and python -m entry points."""
from pathlib import Path

_root = Path(__file__).resolve().parent
__path__.extend(str(_root / directory) for directory in (
    "builders",
    "portfolio_figures",
    "strategy_figures",
    "tables",
    "validation",
))
