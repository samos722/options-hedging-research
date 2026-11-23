"""Replay the fixed corporate-action books on the registered alternative stock archive."""
import hashlib
import json
from datetime import datetime, timezone
from email.utils import parsedate_to_datetime
from time import sleep
from copy import deepcopy
from functools import partial

import numpy as np
import pandas as pd
import requests

from china_action_audit import sources
from china_cash_distributions import CashDistributions
from china_locked_actions import evaluate as action_ledger
from china_locked_actions import replay
from china_locked_actions_sources import ROOT, target
from china_locked_actions_tape import paths
from china_locked_alternate import augment_source
from china_locked_eras import evaluate as ordinary_ledger
from china_preclose_pilot import MissingObservations, intraday_window
from provider_audit import OUT
from size_execution import FUNDS
from split_policy import HERE


CONTROL_FIELDS = ('net_gain_bp', 'cost_saved_bp', 'D_bp', 'daily_loss_bp', 'alt_loss_bp',
                  'daily_fills', 'alt_fills')
RIGHTS = 'rights_subscription_and_contract_unresolved'


def compare_ledgers(entry, cov, path, source, actions, announced, cash):
    assert cash.reconcile(path)[0] == 'complete'
    ordinary_path = deepcopy(path)
    ordinary = intraday_window(entry, cov, ordinary_path, source, True,
                               partial(ordinary_ledger, method='local_guard_etf'))
    distributions = actions[actions.asset.isin(path.members) & actions.type.eq('CA') &
                            actions.ex.between(path.dates[1], path.dates[-1])]
    events = []
    for row in distributions.itertuples():
        notice = announced.loc[row.asset, str(row.ex.date())]
        pre_ex = path.dates[path.dates.get_loc(row.ex) - 1]
        events.append(dict(symbol=row.asset, announcement=pd.to_datetime(str(int(notice)), format='%Y%m%d'),
                           record=pre_ex, ex=row.ex, pay=row.pay, cash=row.amount))
    run = partial(action_ledger, scale=np.ones_like(path.raw_prices), events=pd.DataFrame(events),
                  fractional=False, terminal_etf=False)
    (result,), allocations = intraday_window(entry, cov, path, source, True, run)
    assert not allocations and result['scenarios'] == ordinary['scenario_count']
    np.testing.assert_array_equal(path.preclose_prices, ordinary_path.preclose_prices)
    np.testing.assert_array_equal(path.preclose_tradable, ordinary_path.preclose_tradable)
    actual = np.array([result[k] for k in CONTROL_FIELDS])
    expected = np.array([ordinary[k] for k in CONTROL_FIELDS])
    np.testing.assert_allclose(actual, expected, atol=1e-8, rtol=0)
    return dict(fields_checked=len(CONTROL_FIELDS), max_field_difference=np.abs(actual-expected).max(),
                scenarios=result['scenarios'], **{k: result[k] for k in CONTROL_FIELDS})


def rights_market_data(entry, cov, path, source):
    # Check only the archive marks and history. No account is run and no payoff is reported.
    path.cash_dividends = np.zeros_like(path.raw_prices)
    def count(entry, cov, path, scenes, next_signal, execution, taxes):
        return len(scenes[0].first_prices)
    return intraday_window(entry, cov, path, source, True, count)


def with_rate_limit_retry(path, original):
    delay = 60
    while True:
        try:
            return augment_source(path, original)
        except requests.HTTPError as exc:
            if exc.response.status_code != 429:
                raise
            header = exc.response.headers.get('Retry-After', '').strip()
            if header.isdigit():
                seconds = int(header)
            elif header:
                seconds = (parsedate_to_datetime(header) - datetime.now(timezone.utc)).total_seconds()
            else:
                seconds = delay
            seconds = max(1, int(np.ceil(seconds)))
            print(path.dates[0].date(), 'rate limited; retry after', seconds, 'seconds', flush=True)
            sleep(seconds)
            delay = min(delay * 2, 300)


def checkpoint_folder():
    digest = hashlib.sha256()
    files = ('china_alt_actions_run.py', 'china_locked_alternate.py', 'china_locked_minute_recovery.py',
             'china_locked_actions.py', 'china_locked_actions_tape.py', 'china_locked_actions_sources.csv',
             'china_action_audit.py', 'china_forward_replay.py', 'china_locked_eras.py',
             'china_split_terms.py', 'china_historical.py', 'china_cash_distributions.py',
             'china_preclose_data.py', 'china_preclose_pilot.py', 'china_transfer_lots.py',
             'conditional_tail_policy.py', 'size_execution.py', 'paired_orders.py')
    for filename in files:
        digest.update((HERE / filename).read_bytes())
    path = OUT / 'china_alt_actions' / digest.hexdigest()[:20]
    path.mkdir(parents=True, exist_ok=True)
    return path


def run():
    old = pd.read_csv(HERE/'china_locked_actions_coverage.csv').set_index('signal')
    controls = pd.read_csv(HERE/'china_locked_actions_controls.csv').set_index('year')
    frozen = json.loads((ROOT/'books.json').read_text())
    terms = pd.read_csv(HERE/'china_locked_actions_sources.csv', dtype={'asset': str})
    records = pd.read_csv(OUT/'china_action_audit/2018-12-01/stock_actions.csv', dtype={'stkcd': str})
    announced = records[records.disttyp.eq('CA')].set_index(['stkcd', 'exdistdt']).annodt
    actions, quotes = sources(1)
    cash = CashDistributions.load()
    coverage, windows, allocations, checks = [], [], [], []
    checkpoints = checkpoint_folder()
    for year, rows in target().groupby('year'):
        control = controls.at[year, 'positive_control']
        for e, c, p, original in paths(year, list(rows.signal) + [control]):
            start = e['signal']
            is_control = start == control
            meta = dict(signal=start, year=int(year))
            if not is_control:
                meta['phase'] = int(old.at[start, 'phase'])
                assert frozen[start] == p.members
            assert len(p.members) == len(set(p.members)) == 50 and len(FUNDS) == 2
            info = meta | dict(alternate_stocks=50, original_etfs=len(FUNDS))
            if not is_control:
                info.update(original_status=old.at[start, 'status'])
            checkpoint = checkpoints / (start + '.json')
            if checkpoint.is_file():
                record = json.loads(checkpoint.read_text())
                (checks if is_control else coverage).append(record['coverage'])
                windows.extend(record['windows'])
                allocations.extend(record['allocations'])
                continue
            new_windows, new_allocations = [], []
            interest = terms[terms.signal.eq(start)]
            rights = interest.rights.fillna(0).gt(0).any()
            try:
                source = with_rate_limit_retry(p, original)
                info['documented_halt_cells'] = int(source['known_halts'].to_numpy().sum())
                if is_control:
                    info.update(compare_ledgers(e,c,p,source,actions,announced,cash), status='complete')
                elif rights:
                    info.update(scenarios=rights_market_data(e,c,p,source), status=RIGHTS,
                                market_data_status='complete')
                else:
                    w, a = replay(e,c,p,source,interest,actions,quotes)
                    assert len(w) in (1,4) and len({r['scenarios'] for r in w}) == 1
                    new_windows = [meta | result for result in w]
                    new_allocations = [meta | row for row in a]
                    info.update(status='fractional_scenarios' if len(w)==4 else 'complete',
                                market_data_status='complete', scenarios=w[0]['scenarios'])
            except (MissingObservations, requests.HTTPError) as exc:
                if isinstance(exc, requests.HTTPError):
                    if exc.response.status_code != 404:
                        raise
                    reason = 'source lacks security-year: ' + exc.response.url.split('?')[0].split('/')[-1]
                else:
                    reason = str(exc)
                info.update(status=RIGHTS if rights else reason, market_data_status=reason)
            staged = checkpoint.with_suffix('.tmp')
            staged.write_text(json.dumps(dict(coverage=info, windows=new_windows, allocations=new_allocations),
                                         default=lambda value: value.item(), allow_nan=False))
            staged.replace(checkpoint)
            (checks if is_control else coverage).append(info)
            windows.extend(new_windows)
            allocations.extend(new_allocations)
            print(start, 'control' if is_control else 'action', info['status'], flush=True)
    assert {r['signal'] for r in coverage} == set(old.index) and len(coverage) == 21
    assert {r['signal'] for r in checks} == set(controls.positive_control) and len(checks) == 5
    assert {r['signal'] for r in windows} == {r['signal'] for r in coverage
                                               if r['status'] in ('complete','fractional_scenarios')}
    if windows:
        validate_output(pd.DataFrame(windows), pd.DataFrame(allocations))
    for suffix, rows in [('windows', windows), ('allocations', allocations),
                         ('controls', checks), ('coverage', coverage)]:
        pd.DataFrame(rows).to_csv(HERE/f'china_alt_actions_{suffix}.csv', index=False)


def validate_output(windows, allocations):
    keys = ['signal', 'baseline_round', 'candidate_round']
    assert not windows.duplicated(keys).any()
    previous = pd.read_csv(HERE/'china_locked_actions_windows.csv')
    for start, group in windows.groupby('signal'):
        expected = previous[previous.signal.eq(start)][keys].sort_values(keys).reset_index(drop=True)
        observed = group[keys].sort_values(keys).reset_index(drop=True)
        pd.testing.assert_frame_equal(observed, expected)
    np.testing.assert_allclose(windows.net_gain_bp, windows.daily_loss_bp - windows.alt_loss_bp,
                               rtol=0, atol=1e-8)
    costs = [c for c in windows if c.endswith('_saved_bp') and c != 'cost_saved_bp']
    np.testing.assert_allclose(windows.cost_saved_bp, windows[costs].sum(axis=1), rtol=0, atol=1e-8)
    np.testing.assert_allclose(windows.net_gain_bp, windows.cost_saved_bp - windows.D_bp,
                               rtol=0, atol=1e-8)
    assert windows.scenarios.between(60, 119).all()
    for who in ('daily', 'candidate'):
        due = windows[who + '_dividends_earned_bp'] - windows[who + '_dividends_paid_bp']
        np.testing.assert_allclose(due, windows[who + '_unpaid_bp'], rtol=0, atol=1e-8)
    if len(allocations):
        assert not allocations.duplicated(keys + ['day','asset','book']).any()
        assert allocations.real_fill_shares.mod(100).eq(0).all()
        assert allocations.credited.sub(allocations.exact_addition).abs().le(1 + 1e-7).all()


if __name__ == '__main__':
    run()
