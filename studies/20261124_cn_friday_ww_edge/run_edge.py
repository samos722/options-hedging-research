"""Replay Friday catch-up to the updated lower WW boundary alongside the three controls."""
import argparse
from importlib import import_module
from pathlib import Path
import sys

import numpy as np

HERE = Path(__file__).resolve().parent
FULL = HERE.parent / "20261124_cn_friday_limit_retry"
sys.path.insert(0,str(HERE.parent))
engine = import_module(FULL.name+".replay")

CACHE = HERE.parents[1] / "outputs" / HERE.name


def simulate(z, month, market, quotes):
    edge = engine.replay_block(z,month,market,quotes,to_edge=True)
    full = engine.replay_block(z,month,market,quotes)
    np.testing.assert_array_equal(edge["books"][:,:2],full["books"][:,:2])
    prior_file = engine.CACHE / f"{month}.npz"
    if prior_file.exists():
        with np.load(prior_file) as saved:
            for key in ("books","counts","ticket","attribution"):
                np.testing.assert_allclose(full[key],saved[key],rtol=0,atol=1e-8)
    # Control order is daily, original WW, full Delta, then WW edge.
    edge["books"] = np.concatenate([full["books"],edge["books"][:,2:]],axis=1)
    assert edge["cancel_reasons"].sum()==edge["counts"][3]
    if month==202308:
        np.testing.assert_array_equal(edge["ticket"][:,:2],full["ticket"][:,:2])
        edge["ticket"] = np.column_stack([edge["ticket"],full["ticket"][:,7]])
    engine.save_checkpoint(CACHE,month,edge)


if __name__=="__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--refresh",action="store_true")
    engine.case.tr.previous.run_months(CACHE,simulate,refresh=parser.parse_args().refresh)
