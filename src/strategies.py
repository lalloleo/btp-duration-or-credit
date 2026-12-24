"""Module 4 - The four hypotheses of HYPOTHESES.md, tested once under the published rules."""
import cvxpy as cp
import numpy as np
import pandas as pd

import regimes
from common import BLUE, GREY, ORANGE, OUT, plt, read
from engine import BENCH, MATS, Market, benchmark, curve_at, par_coupon, price, simulate

TE_MAX, DUR_MAX, REPS, BLOCK_M, BLOCK_D = .02, 1.5, 10000, 3, 63


def limits(w, S, D):
    a = w - BENCH
    L = np.linalg.cholesky(S + 1e-12 * np.eye(4))
    return [w >= 0, cp.sum(w) <= 1, cp.norm(L.T @ a) <= TE_MAX], a


def carry_weights(mkt, i):
    D, S, h = mkt.durations(i), mkt.return_cov(i), 1 / 12
    on = mkt.cash[i] / mkt.cash[i - 1] - 1                # last overnight accrual
    on = on / (mkt.idx[i] - mkt.idx[i - 1]).days * 365.25 * h
    row = mkt.btp[i]
    gain = np.array([price(par_coupon(row[k]), curve_at(row, n - h), n - h) / 100 - 1 - on for k, n in enumerate(MATS)])
    vol = np.sqrt(np.diag(S))
    score = gain / vol
    alpha = (score - score.mean()) * vol
    w = cp.Variable(4)
    con, a = limits(w, S, D)
    prob = cp.Problem(cp.Maximize((alpha / np.abs(alpha).max()) @ a), con + [cp.abs(D @ a) <= DUR_MAX])
    prob.solve(solver=cp.CLARABEL)
    return np.clip(w.value, 0, None)


def duration_weights(mkt, i, target):
    """Lowest-tracking-error portfolio with the given active duration, scaled down if infeasible."""
    D, S = mkt.durations(i), mkt.return_cov(i)
    L = np.linalg.cholesky(S + 1e-12 * np.eye(4))
    for f in np.arange(1, 0, -.05):
        w = cp.Variable(4)
        con, a = limits(w, S, D)
        prob = cp.Problem(cp.Minimize(cp.norm(100 * L.T @ a)), con + [D @ a == f * target])
        prob.solve(solver=cp.CLARABEL)
        if prob.status in ("optimal", "optimal_inaccurate"):
            return np.clip(w.value, 0, None)
    return BENCH.copy()


def trend_target(mkt, i):
    past = mkt.idx.searchsorted(mkt.idx[i] - pd.DateOffset(months=12), side="right") - 1
    return DUR_MAX if mkt.btp[i, 2] < mkt.btp[past, 2] else -DUR_MAX


def hedge_weights(mkt, dynamic):
    out = []
    for i in mkt.decide:
        C = mkt.ewma_cov(i)
        h = C[2, 4] / C[4, 4] if dynamic else 1.0         # cov(BTP10, Bund10) / var(Bund10)
        n = 10.0
        c, y = par_coupon(mkt.b10[i]), mkt.b10[i]
        d = (price(c, y - .01, n) - price(c, y + .01, n)) / .02
        out.append(.5 * h * (BENCH @ mkt.durations(i)) / d)
    return np.array(out)


def value_rule():
    """Earlier project's z-score rule on the 10-year spread, with the real-time Bund share."""
    y = pd.concat([read("btp_benchmark")[10], read("bund10")["bund10"]], axis=1, keys=["y", "b"], join="inner").sort_index().dropna()
    s = (y.y - y.b) * 100
    z = (s - s.rolling(250).mean()) / s.rolling(250).std()
    pos, held = 0, []
    for v in z:
        if np.isnan(v):
            pos = 0
        else:
            if (pos == 1 and v <= 0) or (pos == -1 and v >= 0):
                pos = 0
            if pos == 0:
                pos = 1 if v > 2 else -1 if v < -2 else 0
        held.append(pos)
    held = pd.Series(held, s.index).shift(1).fillna(0)
    prev, days = held.shift(1).fillna(0), s.index.to_series().diff().dt.days.fillna(0)
    pnl = -prev * s.diff().fillna(0) + prev * s.shift(1).fillna(0) / 8.5 * days / 365 - .5 * held.diff().abs().fillna(0)
    f = regimes.simple_forecasts(regimes.weekly(), "ewma", .97)
    sh = regimes.share(f)                                 # label = week it applies to, data to the week before
    df = pd.DataFrame({"pnl": pnl, "pos": prev, "share": sh.reindex(s.index, method="bfill")}).loc["2005":].dropna()
    return df


def boot_index(n, block, reps, seed):
    rng = np.random.default_rng(seed)
    start = rng.integers(0, n, (reps, n // block + 1))
    return ((start[:, :, None] + np.arange(block)) % n).reshape(reps, -1)[:, :n]


def mean_test(x, seed=1):
    """Annualised mean of a monthly series, 90% interval, one-sided p-value for mean > 0."""
    x = np.asarray(x)
    b = x[boot_index(len(x), BLOCK_M, REPS, seed)].mean(1)
    return 12 * x.mean(), 12 * np.quantile(b, .05), 12 * np.quantile(b, .95), np.mean(b - x.mean() >= x.mean())


def max_dd(r):
    v = np.cumprod(1 + r, axis=-1)
    v = np.concatenate([np.ones((*v.shape[:-1], 1)), v], axis=-1)
    return (1 - v / np.maximum.accumulate(v, axis=-1)).max(-1)


def holm(p, level=.05):
    order, ok, out = np.argsort(p), True, [False] * len(p)
    for rank, k in enumerate(order):
        ok = ok and p[k] <= level / (len(p) - rank)
        out[k] = bool(ok)
    return out


def run(mkt, cost_mult=1.0):
    bnav, batt = benchmark(mkt)
    T = {"H1 Carry": np.array([carry_weights(mkt, i) for i in mkt.decide]),
         "H2 Trend": np.array([duration_weights(mkt, i, trend_target(mkt, i)) for i in mkt.decide])}
    res, rows = {"Benchmark": (bnav, batt)}, []
    Ds = np.array([mkt.durations(i) for i in mkt.decide])
    for name, w in T.items():
        nav, att = simulate(mkt, w, cost_mult)
        act = att.total - batt.total
        ad = ((w - BENCH) * Ds).sum(1)
        key = ("tilt", name)
        if key not in CACHE:
            CACHE[key] = np.array([duration_weights(mkt, i, ad.mean()) for i in mkt.decide])
        tilt = simulate(mkt, CACHE[key], cost_mult)[1].total - batt.total
        m, lo, hi, p = mean_test(act)
        te = act.std() * 12 ** .5
        rows.append(dict(test=name, active_return=m, ci_low=lo, ci_high=hi, p_value=p, tracking_error=te, info_ratio=m / te,
                         avg_active_duration=ad.mean(), return_over_constant_tilt=12 * (act - tilt).mean(),
                         turnover=12 * np.abs(np.diff(w, axis=0)).sum(1).mean() / 2, cost=-12 * att.cost.mean()))
        res[name] = (nav, att, w, ad)
    for name, dyn in (("Fixed hedge", False), ("Time-varying hedge", True)):
        b = hedge_weights(mkt, dyn)
        res[name] = (*simulate(mkt, np.tile(BENCH, (len(b), 1)), cost_mult, b), b)
    return res, pd.DataFrame(rows).set_index("test")


CACHE = {}


def hedge_test(res):
    f, d = res["Fixed hedge"][1].total.values, res["Time-varying hedge"][1].total.values
    idx = boot_index(len(f), BLOCK_M, REPS, 2)
    dv = d[idx].std(1) / f[idx].std(1) - 1
    dd = max_dd(d[idx]) - max_dd(f[idx])
    daily = {k: 1 - (v[0] / v[0].cummax()).min() for k, v in res.items()}
    out = dict(vol_fixed=f.std() * 12 ** .5, vol_dynamic=d.std() * 12 ** .5, vol_change=d.std() / f.std() - 1,
               vol_low=np.quantile(dv, .05), vol_high=np.quantile(dv, .95), p_vol=np.mean(dv >= 0),
               dd_fixed=daily["Fixed hedge"], dd_dynamic=daily["Time-varying hedge"], dd_benchmark=daily["Benchmark"],
               dd_low=np.quantile(dd, .05), dd_high=np.quantile(dd, .95), p_dd=np.mean(dd >= 0),
               return_fixed=12 * f.mean(), return_dynamic=12 * d.mean(), vol_benchmark=res["Benchmark"][1].total.std() * 12 ** .5)
    out["p_value"] = max(out["p_vol"], out["p_dd"])
    return out


def value_test(df):
    x, on, hi = df.pnl.values, (df.pos != 0).values, (df["share"] > .5).values

    def gap(i):
        X, O, H = x[i], on[i], hi[i]
        a = np.where(O & H, X, 0).sum(-1) / np.maximum((O & H).sum(-1), 1)
        b = np.where(O & ~H, X, 0).sum(-1) / np.maximum((O & ~H).sum(-1), 1)
        return a, b
    a, b = gap(np.arange(len(x)))
    ia, ib = gap(boot_index(len(x), BLOCK_D, REPS, 3))
    g = ia - ib
    return dict(high_share_bp_day=a, low_share_bp_day=b, gap=a - b, ci_low=np.quantile(g, .05), ci_high=np.quantile(g, .95),
                p_value=np.mean(g - (a - b) >= a - b), days_high=int((on & hi).sum()), days_low=int((on & ~hi).sum()),
                total_high=x[on & hi].sum(), total_low=x[on & ~hi].sum())


def main():
    mkt = Market()
    res, tab = run(mkt)
    h3, h4 = hedge_test(res), value_test(value_rule())
    p = [*tab.p_value, h3["p_value"], h4["p_value"]]
    names = ["H1 Carry", "H2 Trend", "H3 Regime hedge", "H4 Value needs calm"]
    summary = pd.DataFrame({"p_value": p, "supported": holm(p)}, names)
    print((tab * [100, 100, 100, 1, 100, 1, 1, 100, 1, 100]).round(3).T.to_string())
    print("\nH3", {k: round(float(v), 4) for k, v in h3.items()})
    print("\nH4", {k: round(float(v), 3) for k, v in h4.items()})
    print("\n", summary.to_string())
    _, dbl = run(mkt, 2.0)
    print("\nCosts doubled:\n", (dbl[["active_return", "info_ratio"]] * [100, 1]).round(3).to_string())
    save(mkt, res, tab, dbl, h3, h4, summary)


def exploratory(mkt, res):
    """Added after seeing the results. Explains H3; it is not a test of anything."""
    rows = []
    for size in (.5, 1.0):
        for name in ("Fixed hedge", "Time-varying hedge"):
            b = res[name][2] * size / .5
            nav, att = simulate(mkt, np.tile(BENCH, (len(b), 1)), 1.0, b)
            rows.append([size, name, 100 * att.total.std() * 12 ** .5, 100 * (1 - (nav / nav.cummax()).min()), 1200 * att.total.mean()])
    return pd.DataFrame(rows, columns=["share_of_duration_hedged", "hedge", "volatility", "max_drawdown", "return"])


def save(mkt, res, tab, dbl, h3, h4, summary):
    b = res["Benchmark"][1]
    tab.assign(active_return_double_costs=dbl.active_return).round(5).to_csv(OUT / "h1_h2_results.csv")
    pd.concat({"H3": pd.Series(h3), "H4": pd.Series(h4)}).astype(float).round(5).to_csv(OUT / "h3_h4_results.csv", header=["value"], index_label=["test", "item"])
    summary.round(4).to_csv(OUT / "hypotheses_summary.csv", index_label="hypothesis")
    att = pd.DataFrame({n: 12 * (res[n][1] - b).mean() for n in tab.index}).drop("bund_hedge")
    att.round(5).to_csv(OUT / "active_attribution.csv", index_label="source")
    exp = exploratory(mkt, res)
    exp.round(2).to_csv(OUT / "exploratory_hedge_size.csv", index=False)
    pd.DataFrame({n: r[1].total for n, r in res.items()}).round(6).to_csv(OUT / "monthly_returns.csv", index_label="date")
    print("\nActive return by source, % a year:\n", (100 * att).round(2).to_string())
    print("\nExploratory, hedge size:\n", exp.round(2).to_string(index=False))

    fig, ax = plt.subplots(2, 2, figsize=(13, 8.4))
    for n, c in (("H1 Carry", BLUE), ("H2 Trend", ORANGE)):
        ax[0, 0].plot(100 * (res[n][1].total - b.total).cumsum(), color=c, lw=1.6, label=n)
    ax[0, 0].axhline(0, color=GREY, lw=1)
    ax[0, 0].set(title="Cumulative active return after costs", ylabel="Percentage points"); ax[0, 0].legend()
    lab = ["Carry", "Roll", "Bund level", "Bund curve", "Italian spread", "Cash", "Costs"]
    x = np.arange(len(lab)); part = 100 * att.drop("total")
    for n, c, o in (("H1 Carry", BLUE, -.2), ("H2 Trend", ORANGE, .2)):
        ax[0, 1].bar(x + o, part[n], .37, color=c, label=n)
    ax[0, 1].axhline(0, color=GREY, lw=1); ax[0, 1].set_xticks(x, lab, rotation=25, ha="right")
    ax[0, 1].set(title="Where the active return came from", ylabel="% a year"); ax[0, 1].legend()
    for n, c in (("Benchmark", GREY), ("Fixed hedge", ORANGE), ("Time-varying hedge", BLUE)):
        v = res[n][0]
        ax[1, 0].plot(100 * (v / v.cummax() - 1), color=c, lw=1.3, label=n)
    ax[1, 0].set(title="H3: drawdowns with half the duration hedged", ylabel="%"); ax[1, 0].legend(loc="lower left")
    names, est = ["H1 Carry", "H2 Trend"], [100 * tab[c] for c in ("active_return", "ci_low", "ci_high")]
    y = np.array([1, 0])
    ax[1, 1].hlines(y, est[1], est[2], color=[BLUE, ORANGE], lw=3)
    ax[1, 1].scatter(est[0], y, color=[BLUE, ORANGE], s=70, zorder=3)
    ax[1, 1].axvline(0, color=GREY, lw=1); ax[1, 1].set_yticks(y, names); ax[1, 1].set_ylim(-.7, 1.7)
    for yy, n in zip(y, names):
        ax[1, 1].annotate(f"p = {tab.p_value[n]:.3f}, needed {'0.0125' if n == 'H1 Carry' else '0.0167'}", (est[2][n], yy), xytext=(8, -4), textcoords="offset points", color="#52514e")
    ax[1, 1].set(title="Active return with 90% interval, before Holm correction", xlabel="% a year", xlim=(-.4, 2.1))
    ax[1, 1].grid(axis="y", visible=False)
    fig.tight_layout(); fig.savefig(OUT / "portfolio.png"); plt.close(fig)


if __name__ == "__main__":
    main()
