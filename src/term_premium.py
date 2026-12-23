"""Module 1 - Split Bund yields into expected short rates and a term premium.

Three-step regression of Adrian, Crump and Moench (2013), monthly data from 1999.
  1. VAR(1) for K principal components of the yield curve
  2. excess bond returns on lagged factors and factor shocks
  3. prices of risk from the cross-section of those regressions
Setting the prices of risk to zero gives the yield investors would demand if they
only cared about expected short rates. The rest is the term premium.

A VAR on a short, persistent sample understates persistence, so expected rates
revert too fast and the premium absorbs too much. We therefore also report a version
with the analytical small-sample correction of Pope (1990) and Kilian (1998).
"""
import numpy as np
import pandas as pd

from common import BLUE, GREEN, GREY, ORANGE, OUT, overnight, plt, read, svensson

N = 120                                                   # months in 10 years
FACTOR_MATS = [6] + list(range(12, N + 1, 12))            # yields that build the factors
RETURN_MATS = [12, 24, 36, 48, 60, 72, 84, 96, 108, 120]  # bonds used in step 2


def monthly_yields(short="bund", start="1999"):
    """Month-end log yields (decimals) at 1..120 months; column 1 is the short rate.

    The curve is fitted to bonds, so its 1-month point is an extrapolation and is
    sometimes absurd. short='bund' limits it to within 25 bp of the 3-month yield;
    short='overnight' replaces it with the euro overnight rate.
    """
    p = read("bund_svensson_parameters").resample("ME").last()
    y = pd.DataFrame({m: svensson(p, m / 12) for m in range(1, N + 1)})
    if short == "bund":
        y[1] = y[1].clip(y[3] - 0.25, y[3] + 0.25)
    else:
        y[1] = overnight().resample("ME").last().reindex(y.index)
    return np.log1p(y / 100).loc[start:].dropna()


def bias_correct(Phi, S, T):
    """Pope's bias formula, with Kilian's shrinkage so the VAR stays stationary."""
    K, I = len(Phi), np.eye(len(Phi))
    G = np.linalg.solve(np.eye(K * K) - np.kron(Phi, Phi), S.ravel()).reshape(K, K)
    lam = np.linalg.eigvals(Phi)
    Pt = Phi.T
    total = np.linalg.inv(I - Pt) + Pt @ np.linalg.inv(I - Pt @ Pt)
    total = total + sum(l * np.linalg.inv(I - l * Pt) for l in lam)
    bias = -(S @ total @ np.linalg.inv(G)).real / T
    step, out = 1.0, Phi - bias
    while np.abs(np.linalg.eigvals(out)).max() >= 0.998 and step > 0:
        step -= 0.01
        out = Phi - step * bias
    return out


def acm(y, K=4, correct=False):
    """Return model yields, risk-neutral yields (both T x 120) and VAR persistence."""
    X = y[FACTOR_MATS].values
    X = X - X.mean(0)
    F = X @ np.linalg.eigh(np.cov(X.T))[1][:, ::-1][:, :K]
    F = F / F.std(0)
    T, r = len(F) - 1, y[1].values / 12
    price = -y.values * np.arange(1, N + 1) / 12          # log prices

    Z = np.c_[np.ones(T), F[:-1]]                         # step 1
    Phi = np.linalg.lstsq(Z, F[1:], rcond=None)[0][1:].T
    if correct:
        v0 = F[1:] - F[:-1] @ Phi.T
        Phi = bias_correct(Phi, np.cov(v0.T), T)
        mu = (np.eye(K) - Phi) @ F.mean(0)
    else:
        mu = (F[1:] - F[:-1] @ Phi.T).mean(0)
    v = F[1:] - mu - F[:-1] @ Phi.T
    S = v.T @ v / T

    rx = np.column_stack([price[1:, n - 2] - price[:-1, n - 1] - r[:-1] for n in RETURN_MATS])
    W = np.c_[np.ones(T), v, F[:-1]]                      # step 2
    q = np.linalg.lstsq(W, rx, rcond=None)[0]
    a, b, c = q[0], q[1:K + 1], q[K + 1:]
    s2 = ((rx - W @ q) ** 2).mean()

    BB = np.linalg.inv(b @ b.T) @ b                       # step 3
    quad = np.array([x @ S @ x for x in b.T])
    lam0, lam1 = BB @ (a + 0.5 * (quad + s2)), BB @ c.T
    d = np.linalg.lstsq(np.c_[np.ones(T + 1), F], r, rcond=None)[0]

    def yields(l0, l1):
        A, B, out = 0.0, np.zeros(K), []
        for n in range(1, N + 1):
            if n == 1:
                A, B = -d[0], -d[1:]
            else:
                A = A + B @ (mu - l0) + 0.5 * (B @ S @ B + s2) - d[0]
                B = (Phi - l1).T @ B - d[1:]
            out.append(-(A + F @ B) * 12 / n)
        return np.array(out).T

    return yields(lam0, lam1), yields(0 * lam0, 0 * lam1), np.abs(np.linalg.eigvals(Phi)).max()


def premium(y, m=120, **kw):
    """Observed yield minus risk-neutral yield, in %."""
    return pd.Series((y[m].values - acm(y, **kw)[1][:, m - 1]) * 100, y.index)


def realtime_premium(first="2008-12", m=120, K=4):
    """Premium at each month-end using only data up to that month. For later use as a signal."""
    y = monthly_yields()
    return pd.Series({t: premium(y.loc[:t], m, K=K).iloc[-1] for t in y.loc[first:].index})


def decompose():
    """10-year BTP yield = expected euro short rates + Bund term premium + Italian spread."""
    y = monthly_yields()
    rn = np.expm1(acm(y, 4)[1][:, 119]) * 100
    last = lambda s: s.dropna().resample("ME").last()
    df = pd.DataFrame({"btp": last(read("btp_benchmark")[10]), "bund": last(read("bund10")["bund10"])})
    df["expected"] = pd.Series(rn, y.index)
    df = df.dropna()
    df["premium"], df["spread"] = df.bund - df.expected, df.btp - df.bund
    return df


def main():
    specs, rows = {}, []
    for short in ("bund", "overnight"):
        y = monthly_yields(short)
        for K in (3, 4, 5):
            for cor in (False, True):
                fit, rn, eig = acm(y, K, cor)
                tp = pd.Series((y[120].values - rn[:, 119]) * 100, y.index)
                specs[short, K, cor] = tp
                rmse = [np.sqrt(np.mean((fit[:, m - 1] - y[m]) ** 2)) * 1e4 for m in (24, 60, 120)]
                rows.append([f"{short}, {K} factors" + (", bias-corrected" if cor else ""),
                             *np.round(rmse, 1), round(eig, 4), round(tp.loc[:"2026-05"].mean(), 2),
                             *[round(tp.loc[d].iloc[-1], 2) for d in ("2008-06", "2012-07", "2020-12", "2023-10", "2026-12")]])
    table = pd.DataFrame(rows, columns=["specification", "rmse_2y", "rmse_5y", "rmse_10y", "persistence", "mean_to_may26",
                                        "2008-06", "2012-07", "2020-12", "2023-10", "2026-12"]).set_index("specification")
    table.to_csv(OUT / "term_premium_specifications.csv")
    print(table.to_string())

    raw = pd.DataFrame({k: v for k, v in specs.items() if not k[2]})
    base = specs["bund", 4, False]
    df = decompose()
    df.round(3).to_csv(OUT / "btp_decomposition.csv", index_label="date")
    rt = realtime_premium()
    rt.round(3).rename("premium").to_csv(OUT / "term_premium_realtime.csv", index_label="date")
    print("\nBTP 10y decomposition (%):\n", df.loc[df.index.month.isin([12]) | (df.index == df.index[-1])].tail(8).round(2).to_string())
    print(f"\nReal-time against full-sample premium: correlation {rt.corr(base):.2f}, "
          f"mean absolute gap {(rt - base).abs().mean() * 100:.0f} bp")

    fig, (a, b) = plt.subplots(1, 2, figsize=(13, 4.8))
    a.fill_between(raw.index, raw.min(axis=1), raw.max(axis=1), color=BLUE, alpha=.18, lw=0, label="Range, 6 specifications")
    a.plot(base, color=BLUE, lw=1.8, label="Base case")
    a.plot(rt, color=ORANGE, lw=1.4, label="Real time (past data only)")
    a.axhline(0, color=GREY, lw=1)
    a.set(title="10-year Bund term premium", ylabel="%"); a.legend()
    for c, col, lab in (("expected", BLUE, "Expected short rates"), ("premium", ORANGE, "Bund term premium"), ("spread", GREEN, "Italian spread")):
        b.plot(df[c], color=col, lw=1.6, label=lab)
    b.axhline(0, color=GREY, lw=1)
    b.set(title="What makes up the 10-year BTP yield", ylabel="%"); b.legend()
    fig.tight_layout(); fig.savefig(OUT / "term_premium.png"); plt.close(fig)


if __name__ == "__main__":
    main()
