"""Prepare the archived ETF inputs and check every eligible trading session."""

from fund_minutes import main as download_minutes
from assemble_funds import main as assemble_minutes

if __name__ == "__main__":
    download_minutes()
    assemble_minutes()
