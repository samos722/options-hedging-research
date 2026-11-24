"""Preserve historical src.<module> imports and python -m entry points."""
from pathlib import Path

_root = Path(__file__).resolve().parent
__path__.extend(str(_root / directory) for directory in (
    "data_tools",
    "historical_rules",
    "phase3_early",
    "phase3_late",
    "phase3_models",
    "portfolio_books",
    "replications",
    "stock_experiments",
))
