"""Module 2 - Is the BTP trading as euro duration or as Italian credit?

Weekly changes in the 10-year Bund yield and the 10-year BTP-Bund spread follow a
Markov-switching normal model: each hidden state has its own covariance matrix.
In a state, the share of BTP yield variance that comes from Bunds is
    cov(BTP, Bund) / var(BTP),   BTP change = Bund change + spread change
A high share means duration, a low share means credit.

Only filtered probabilities, from parameters estimated on past data, are used in any
out-of-sample number. Smoothed probabilities see the future and are for charts only.
"""
import numpy as np
import pandas as pd
from numba import njit

from common import BLUE, GREEN, GREY, ORANGE, OUT, plt, read

START, FIRST_OOS, REFIT = "1999", "2005", 26


def weekly():
    both = pd.concat([read("bund10")["bund10"], read("btp_benchmark")[10]], axis=1, keys=["bund", "btp"], join="inner").sort_index().dropna()
    w = both.loc[START:].resample("W-FRI").last().dropna().diff().dropna() * 100
    w = w[w.index <= both.index[-1]]                        # drop an incomplete last week
    w["spread"] = w.btp - w.bund
    return w


@njit(cache=True)
def _filter(L, P, p0):
    """Hamilton filter. L = T x K densities. Returns predicted, filtered, log-likelihood."""
    T, K = L.shape
    pred, filt, ll = np.zeros((T + 1, K)), np.zeros((T, K)), np.zeros(T)
    pred[0] = p0
    for t in range(T):
        j = pred[t] * L[t]
        s = j.sum()
        ll[t], filt[t] = np.log(s), j / s
        pred[t + 1] = P.T @ filt[t]
    return pred, filt, ll


@njit(cache=True)
def _smooth(pred, filt, P):
    T, K = filt.shape
    sm, joint = filt.copy(), np.zeros((K, K))
    for t in range(T - 2, -1, -1):
        r = sm[t + 1] / pred[t + 1]
        for i in range(K):
            for j in range(K):
                joint[i, j] += filt[t, i] * P[i, j] * r[j]
        sm[t] = filt[t] * (P @ r)
    return sm, joint


def densities(x, mu, S):
    out = np.empty((len(x), len(mu)))
    for k in range(len(mu)):
        d = x - mu[k]
        out[:, k] = np.exp(-0.5 * np.sum(d @ np.linalg.inv(S[k]) * d, 1)) / (2 * np.pi * np.sqrt(np.linalg.det(S[k])))
    return np.maximum(out, 1e-300)


def fit(x, K, start=None, seeds=8, tol=1e-6, iters=500):
    """EM estimation. Several starting points unless `start` is given."""
    base, best = np.cov(x.T), None
    size = np.sqrt((x ** 2).sum(1))
    for s in range(1 if start else seeds):
        if start:
            P, mu, S = (a.copy() for a in start)
        else:
            rng = np.random.default_rng(s)
            P = np.full((K, K), 0.05 / max(K - 1, 1)); np.fill_diagonal(P, 0.95)
            mu = np.zeros((K, x.shape[1]))
            S = np.array([base * m * rng.uniform(.6, 1.4) for m in np.geomspace(.3, 3, K)])
        prev = -np.inf
        for _ in range(iters):
            L = densities(x, mu, S)
            pred, filt, ll = _filter(L, P, np.full(K, 1 / K))
            sm, joint = _smooth(pred, filt, P)
            P = joint + 1e-3; P /= P.sum(1, keepdims=True)
            for k in range(K):
                w = sm[:, k] / sm[:, k].sum()
                mu[k] = w @ x
                d = x - mu[k]
                S[k] = (d * w[:, None]).T @ d + 1e-3 * np.eye(x.shape[1])
            if ll.sum() - prev < tol * abs(prev):
                break
            prev = ll.sum()
        if best is None or ll.sum() > best[0]:
            best = ll.sum(), P, mu, S
    ll, P, mu, S = best
    order = np.argsort([btp_stats(c)["share"] for c in S])[::-1]          # duration first
    return ll, P[np.ix_(order, order)], mu[order], S[order]


def btp_stats(S):
    """S = covariance of (Bund, spread) changes."""
    vb, cv, vs = S[0, 0], S[0, 1], S[1, 1]
    var = vb + 2 * cv + vs
    return dict(sd_bund=vb ** .5, sd_spread=vs ** .5, corr=cv / (vb * vs) ** .5,
                sd_btp=var ** .5, beta=1 + cv / vb, share=(vb + cv) / var)


def mixture_cov(p, mu, S):
    m = p @ mu
    return sum(p[k] * (S[k] + np.outer(mu[k] - m, mu[k] - m)) for k in range(len(p)))


def forecasts(w, K):
    """One-week-ahead covariance and log score, using only past data."""
    x, dates = w[["bund", "spread"]].values, w.index
    i0, par, rows = dates.searchsorted(pd.Timestamp(FIRST_OOS)), None, []
    for i in range(i0, len(x)):
        if par is None or (i - i0) % REFIT == 0:
            cands = [fit(x[:i], K)] + ([fit(x[:i], K, start=par)] if par else [])
            par = max(cands, key=lambda c: c[0])[1:]
        P, mu, S = par
        pred, filt, _ = _filter(densities(x[:i], mu, S), P, np.full(K, 1 / K))
        p = pred[-1]
        C = mixture_cov(p, mu, S)
        rows.append([np.log(p @ densities(x[i:i + 1], mu, S)[0]), C[0, 0], C[0, 1], C[1, 1], *p])
    return pd.DataFrame(rows, dates[i0:], columns=["score", "vb", "cv", "vs", *[f"p{k}" for k in range(K)]])


def simple_forecasts(w, kind, par=None):
    """Competitors: expanding, rolling-window and exponentially weighted covariance."""
    x, i0, rows = w[["bund", "spread"]].values, w.index.searchsorted(pd.Timestamp(FIRST_OOS)), []
    for i in range(i0, len(x)):
        past = x[:i] if kind != "rolling" else x[i - par:i]
        wt = np.ones(len(past)) if kind != "ewma" else par ** np.arange(len(past))[::-1]
        C = (past * wt[:, None]).T @ past / wt.sum()
        L = densities(x[i:i + 1], np.zeros((1, 2)), C[None])[0, 0]
        rows.append([np.log(L), C[0, 0], C[0, 1], C[1, 1]])
    return pd.DataFrame(rows, w.index[i0:], columns=["score", "vb", "cv", "vs"])


def newey_west_t(d, lags=8):
    d = np.asarray(d); e = d - d.mean(); T = len(d)
    v = e @ e / T + 2 * sum((1 - l / (lags + 1)) * (e[l:] @ e[:-l]) / T for l in range(1, lags + 1))
    return d.mean() / np.sqrt(v / T)


def bootstrap_ratio(a, b, reps=3000, block=8, seed=1):
    """Change in standard deviation of a against b, with a 90% block-bootstrap interval."""
    H, rng = np.column_stack([a, b]), np.random.default_rng(seed)
    n, out = len(H), []
    for _ in range(reps):
        i = (rng.integers(0, n - block, n // block + 1)[:, None] + np.arange(block)).ravel()[:n]
        sd = H[i].std(0)
        out.append(sd[0] / sd[1] - 1)
    return H[:, 0].std() / H[:, 1].std() - 1, *np.quantile(out, [.05, .95])


def share(m):
    return (m.vb + m.cv) / (m.vb + 2 * m.cv + m.vs)


PERIODS = [("2005", "2007"), ("2008", "2010"), ("2011", "2013"), ("2014", "2017"),
           ("2018", "2020"), ("2021", "2023"), ("2024", "2026")]


def main():
    w = weekly()
    x = w[["bund", "spread"]].values
    print(f"{len(w)} weeks, {w.index[0].date()} to {w.index[-1].date()}")
    fits, tabs = {}, []
    for K in (1, 2, 3, 4):
        f = fits[K] = fit(x, K)
        n = K * (K - 1) + K * 5
        print(f"{K} states: log-likelihood {f[0]:.0f}, BIC {-2 * f[0] + n * np.log(len(x)):.0f}")
        if K > 1:
            t = pd.DataFrame([btp_stats(c) for c in f[3]])
            t["weeks"] = 1 / (1 - np.diag(f[1]))
            t.insert(0, "states", K)
            tabs.append(t)
    states = pd.concat(tabs).rename_axis("state")
    states.round(2).to_csv(OUT / "regime_states.csv")
    print(states.round(2).to_string())

    models = {f"{K}-state regimes": forecasts(w, K) for K in (2, 3)}
    models["Expanding window"] = simple_forecasts(w, "expanding")
    models["Rolling 52 weeks"] = simple_forecasts(w, "rolling", 52)
    models["EWMA 0.94"] = simple_forecasts(w, "ewma", .94)
    models["EWMA 0.97"] = simple_forecasts(w, "ewma", .97)
    oos, ref = w.loc[FIRST_OOS:], models["EWMA 0.97"]
    hedged = {"No hedge": oos.btp, "One-for-one DV01 hedge": oos.spread}
    hedged |= {k: oos.btp - (1 + m.cv / m.vb) * oos.bund for k, m in models.items()}
    rows = []
    for name, h in hedged.items():
        m = models.get(name)
        d, lo, hi = bootstrap_ratio(h, oos.btp)
        rows.append([name, m.score.mean() if m is not None else np.nan,
                     newey_west_t(m.score - ref.score) if m is not None and m is not ref else np.nan,
                     h.std(), d, lo, hi])
    t = pd.DataFrame(rows, columns=["model", "log_score", "t_vs_ewma97", "sd_bp", "sd_change", "ci_low", "ci_high"]).set_index("model")
    t.round(3).to_csv(OUT / "risk_forecasts.csv")
    print("\nOut of sample from", FIRST_OOS, "\n", t.round(3).to_string())
    r3 = models["3-state regimes"]
    print("3 states against EWMA 0.97, hedged volatility:", np.round(bootstrap_ratio(hedged["3-state regimes"], hedged["EWMA 0.97"]), 3))

    rows = []
    for a, b in PERIODS:
        q = oos.loc[a:b]
        rows.append([f"{a}-{b[2:]}", np.cov(q.btp, q.bund)[0, 1] / q.btp.var(), share(ref).loc[a:b].mean(), share(r3).loc[a:b].mean(),
                     (r3.score - ref.score).loc[a:b].mean(), q.btp.std(), q.spread.std(), hedged["EWMA 0.97"].loc[a:b].std()])
    p = pd.DataFrame(rows, columns=["period", "share_realised", "share_ewma", "share_regimes", "score_gap", "sd_btp", "sd_dv01_hedge", "sd_ewma_hedge"]).set_index("period")
    p.round(2).to_csv(OUT / "by_period.csv")
    print(p.round(2).to_string())
    out = pd.DataFrame({"share_ewma": share(ref), "beta_ewma": 1 + ref.cv / ref.vb, **{f"p_state{k}": r3[f"p{k}"] for k in range(3)}})
    out.round(3).to_csv(OUT / "regime_realtime.csv", index_label="date")
    print("Latest:", out.iloc[-1].round(2).to_dict())

    fig, ax = plt.subplots(3, 1, figsize=(11, 8.6), sharex=True, height_ratios=[1.2, 1, 1])
    ax[0].plot(100 * share(ref), color=BLUE, lw=1.6, label="EWMA 0.97")
    ax[0].plot(100 * share(r3), color=ORANGE, lw=1.1, label="3-state regimes")
    ax[0].axhline(0, color=GREY, lw=1)
    ax[0].set(title="Share of 10-year BTP yield variance explained by Bunds, estimated in real time", ylabel="%"); ax[0].legend(loc="lower left")
    ax[1].stackplot(out.index, *[out[f"p_state{k}"] for k in range(3)], colors=[BLUE, GREEN, ORANGE], alpha=.85,
                    labels=["Duration", "Mixed", "Credit stress"])
    ax[1].set(title="Real-time regime probabilities, 3-state model", ylabel="Probability", ylim=(0, 1)); ax[1].legend(loc="lower left", ncol=3, frameon=True)
    for n, c in (("No hedge", GREY), ("One-for-one DV01 hedge", ORANGE), ("EWMA 0.97", BLUE)):
        ax[2].plot(hedged[n].rolling(52).std(), color=c, lw=1.5, label=n if n != "EWMA 0.97" else "EWMA hedge")
    ax[2].set(title="Weekly volatility of a 10-year BTP position, trailing year", ylabel="bp"); ax[2].legend(loc="upper right")
    fig.tight_layout(); fig.savefig(OUT / "regimes.png"); plt.close(fig)


if __name__ == "__main__":
    main()
