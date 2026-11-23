"""Ex ante forecasts for a frozen stock book vs daily delta. See paired_theory.md."""
from pathlib import Path
import hashlib
import json
import numpy as np
import pandas as pd
from scipy.special import ndtr
from scipy.stats import spearmanr
from provider_audit import OUT
from split_policy import HERE


def load_panels(wrds_etf=True):
    data = []
    for manifest in sorted(OUT.glob("csmar_universe_*_manifest.json")):
        f = Path(str(manifest).replace("_manifest.json", ".csv"))
        assert hashlib.sha256(f.read_bytes()).hexdigest() == json.loads(manifest.read_text())["sha256"]
        data.append(pd.read_csv(f, dtype={"stkcd": str}, parse_dates=["trddt"],
            usecols=["stkcd","trddt","dnshrtrd","adjprcwd","clsprc","limitup","limitdown"]))
    data = pd.concat(data, ignore_index=True)
    assert data.stkcd.nunique() == 711 and not data.duplicated(["stkcd","trddt"]).any()
    data["traded"] = data.dnshrtrd.gt(0)
    data["bound"] = data.clsprc.eq(data.limitup) | data.clsprc.eq(data.limitdown)
    days = data.groupby("trddt").traded.any()
    dates = days.index[days]
    def panel(field):
        return data.pivot(index="trddt", columns="stkcd", values=field).reindex(dates)
    stock, traded, bound = panel("adjprcwd"), panel("traded").eq(True), panel("bound").eq(True)
    if wrds_etf:
        from etf_source_check import fetch
        q = fetch()
        used = q.symbol.isin(["510500","159915"]) & q.volume.gt(0) & q.comparableprice.gt(0)
        funds = q[used].pivot(index="tradingdate",columns="symbol",values="comparableprice")
        return stock,traded,bound,funds[["510500","159915"]].reindex(dates)
    funds = {}
    for symbol in ["510500.SS","159915.SZ"]:
        file = OUT / f"yahoo_{symbol}.csv"
        d = pd.read_csv(file, index_col=0, parse_dates=True)
        d.index = pd.DatetimeIndex(d.index).tz_localize(None).normalize()
        assert d.index.is_unique
        funds[symbol] = d["Adj Close"].where(d.Volume.gt(0))
    return stock, traded, bound, pd.DataFrame(funds).reindex(dates)


def forecast(S, F, H, sigma, cov, cross, fundcov, use_etf):
    n = len(sigma)
    annual = sigma * np.sqrt(252)
    d1 = .5 * annual * np.sqrt(30/252)
    gamma = np.exp(-.5*d1**2)/np.sqrt(2*np.pi)/(annual*np.sqrt(30/252))/n
    # B maps the current stock dollar exposure gap to optimal ETF dollar positions.
    B = np.linalg.solve(fundcov,cross.T) if use_etf else np.zeros_like(cross.T)
    K = cov-cross@B
    generated = gamma[:,None]*cov*gamma[None,:]
    risk = H*(H-1)/2 * np.sum(K*generated)
    assert risk >= -1e-16
    cstock, cetf = .0005, .0001
    expected_saving = (H-np.sqrt(H))*np.sqrt(2/np.pi)*cstock*np.dot(abs(gamma),sigma)
    efvol = np.sqrt(np.maximum(np.diag(B@generated@B.T),0.))
    expected_saving -= cetf*(H-1+np.sqrt(H-1))*np.sqrt(2/np.pi)*efvol.sum()
    # Market marks are normalized to one at issue; the initial hedge is shared.
    spots, funds = S[:H+1]/S[0], F[:H+1]/F[0]
    frozen = ndtr(d1)/n
    daily = frozen.copy()
    etf_units = np.zeros(F.shape[1])
    D, fee_daily, fee_slow = 0., 0., 0.
    cumulative_returns = np.zeros(n)
    linear_D = path_var = realized_squares = 0.
    for k in range(1,H+1):
        ret, fret = spots[k]/spots[k-1]-1, funds[k]/funds[k-1]-1
        gap = (daily-frozen)*spots[k-1]
        step_D = (daily-frozen)@(spots[k]-spots[k-1])-etf_units@(funds[k]-funds[k-1])
        np.testing.assert_allclose(step_D,gap@(ret-B.T@fret),atol=1e-13,rtol=0)
        D += step_D
        linear_D += (gamma*cumulative_returns)@(ret-B.T@fret)
        cumulative_returns += ret
        path_var += gap@K@gap
        realized_squares += step_D**2
        scale = annual*np.sqrt((30-k)/252)
        next_daily = ndtr(np.log(spots[k])/scale+.5*scale)/n
        fee_daily += cstock*np.dot(abs(next_daily-daily),spots[k])
        daily = next_daily
        if k==H:
            fee_slow += cstock*np.dot(abs(daily-frozen),spots[k])
            next_etf = np.zeros_like(etf_units)
        else:
            next_etf = (B@((daily-frozen)*spots[k]))/funds[k]
        fee_slow += cetf*np.dot(abs(next_etf-etf_units),funds[k])
        etf_units = next_etf
    if H==1:
        np.testing.assert_allclose([risk, expected_saving, D, fee_daily-fee_slow],0.,atol=1e-15)
    return dict(pred_var_bp2=risk*1e8, D_bp=D*1e4, linear_D_bp=linear_D*1e4,
                conditional_path_variance_bp2=path_var*1e8, sum_daily_squared_error_bp2=realized_squares*1e8,
                pred_fee_saved_bp=expected_saving*1e4,
                fee_saved_bp=(fee_daily-fee_slow)*1e4, paired_net_bp=(fee_daily-fee_slow-D)*1e4)


def summarize(d):
    rows = []
    for (n,h,e), group in d.groupby(["names","H","etf"]):
        g = group.sort_values("start")
        v, D = g.pred_var_bp2.to_numpy(), g.D_bp.to_numpy()
        rng = np.random.default_rng(2026112314)
        t = len(g)
        starts = rng.integers(0,t,(1999,(t+5)//6))
        draws = ((starts[:,:,None]+np.arange(6))%t).reshape(len(starts),-1)[:,:t]
        sample = (D**2)[draws].mean(1)/v[draws].mean(1)
        low,high = np.quantile(sample,[.025,.975])
        rows.append(dict(names=n,H=h,etf=e,windows=t,actual_rms_bp=np.sqrt(np.mean(D**2)),
            predicted_rms_bp=np.sqrt(v.mean()), mse_ratio=np.mean(D**2)/v.mean(),ratio_lo=low,ratio_hi=high,
            standardized_mse=np.mean(D**2/v),rho_pred_vs_abs=spearmanr(v,abs(D)).statistic,
            mean_gross_D_bp=D.mean(),mean_pred_fee_saved_bp=g.pred_fee_saved_bp.mean(),
            mean_fee_saved_bp=g.fee_saved_bp.mean(),mean_relative_net_bp=g.paired_net_bp.mean(),
            positive_volume_fraction=g.share_traded.mean(),bound_fraction=g.share_at_bound.mean()))
    return pd.DataFrame(rows)


def main():
    import argparse
    parser = argparse.ArgumentParser(description=__doc__)
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--yahoo-etf",action="store_true",help="replay original vendor sensitivity only")
    mode.add_argument("--wrds-etf",action="store_true",help="explicitly select the default WRDS source")
    wrds_etf = not parser.parse_args().yahoo_etf
    source = "paired_theory_wrds_" if wrds_etf else "paired_theory_"
    stock,traded,bound,etf = load_panels(wrds_etf)
    first = stock.index.searchsorted("2016-01-01")
    rows, skips = [], []
    for j in range(first, len(stock)-10,20):
        start = stock.index[j]
        history = stock.iloc[j-120:j+1]
        rets = history.pct_change(fill_method=None)
        elig = ((history>0).all() & (traded.iloc[j-119:j+1].sum()>=108) & traded.iloc[j] &
                rets.std().gt(1e-7))
        pool = np.flatnonzero(elig)
        if len(pool)<100:
            skips.append((str(start.date()),"eligible_under_100"))
            continue
        names = np.random.default_rng([20261123,13,start.toordinal()]).choice(pool,100,replace=False)
        eh = etf.iloc[j-120:j+1]
        if not np.isfinite(eh.to_numpy()).all():
            skips.append((str(start.date()),"missing_etf_history"))
            continue
        er = eh.pct_change(fill_method=None).iloc[1:].to_numpy()
        for n in (50,100):
            idx = names[:n]
            sr = rets.iloc[1:,idx].to_numpy()
            covariance = np.cov(np.column_stack((sr,er)),rowvar=False)
            cov, cross, fc = covariance[:n,:n],covariance[:n,n:],covariance[n:,n:]
            assert np.linalg.eigvalsh(fc).min() > 1e-10
            sigma = np.sqrt(np.diag(cov))
            for h in (2,5,10):
                S = stock.iloc[j:j+h+1,idx].to_numpy()
                F = etf.iloc[j:j+h+1].to_numpy()
                if not np.isfinite(S).all() or not np.isfinite(F).all():
                    skips.append((str(start.date()),f"missing_future_{n}_{h}"))
                    continue
                for e in (False,True):
                    if not rows:
                        forecast(S,F,1,sigma,cov,cross,fc,e)
                    row = forecast(S,F,h,sigma,cov,cross,fc,e)
                    row.update(start=str(start.date()),names=n,H=h,etf=e,
                        share_traded=traded.iloc[j+1:j+h+1,idx].to_numpy().mean(),
                        share_at_bound=bound.iloc[j+1:j+h+1,idx].to_numpy().mean())
                    rows.append(row)
    d = pd.DataFrame(rows)
    d.to_csv(HERE/(source+"windows.csv"),index=False)
    pd.DataFrame(skips,columns=["date","reason"]).to_csv(HERE/(source+"skips.csv"),index=False)
    s = summarize(d)
    s.to_csv(HERE/(source+"results.csv"),index=False)
    print(s[s.H.eq(5)].round(3).to_string(index=False))
    print("Skipped entries:",len(skips))


if __name__ == "__main__":
    main()
