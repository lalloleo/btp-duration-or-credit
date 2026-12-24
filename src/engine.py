"""Module 3 - Total returns of constant-maturity BTPs, benchmark, costs and attribution."""
import numpy as np
import pandas as pd

from common import overnight, read, svensson

MATS = np.array([3, 5, 10, 30])
BENCH = 0.95 * np.array([.30, .25, .30, .15])            # the remaining 5% is cash
COST = np.array([.0002, .0002, .0003, .0008])
COST_BUND = .0001
FIRST = "2005-01"
PARTS = ["carry", "roll", "bund_level", "bund_curve", "italy_spread"]


def price(coupon, y, n):
    """Full price of a semi-annual bond: coupon and yield in % a year, n years left."""
    k = np.arange(np.ceil(n * 2 - 1e-9))
    t = n - k / 2                                         # cash-flow times
    cf = np.full(len(t), coupon / 2)
    cf[0] += 100
    return float(cf @ (1 + y / 100) ** -t)


def par_coupon(y):
    return 200 * ((1 + y / 100) ** .5 - 1)


def mod_duration(y, n):
    c = par_coupon(y)
    return (price(c, y - .01, n) - price(c, y + .01, n)) / (2 * .01 * price(c, y, n)) * 100


def curve_at(row, n):
    """BTP yield at maturity n by linear interpolation, extended below 3 years."""
    if n < 3:
        return row[0] + (n - 3) * (row[1] - row[0]) / 2
    return float(np.interp(n, MATS, row))


class Market:
    """Aligned daily data plus the monthly calendar of decision and trade dates."""

    def __init__(self):
        btp, b10 = read("btp_benchmark").dropna(), read("bund10")["bund10"]
        p = read("bund_svensson_parameters")
        bund = pd.DataFrame({m: svensson(p, m) for m in (*MATS, 9)})
        idx = btp.index.intersection(b10.index).intersection(bund.dropna().index)
        idx = idx[idx >= "1999-01-04"]
        self.idx, self.btp = idx, btp.loc[idx, list(MATS)].values
        self.b10, self.bund = b10.loc[idx].values, bund.loc[idx].values
        on = overnight()
        cal = pd.date_range(idx[0], idx[-1])
        daily = (1 + on.reindex(cal, method="ffill").bfill() / 36000).cumprod().shift(1, fill_value=1.0)
        self.cash = daily.loc[idx].values
        month = pd.Series(range(len(idx)), idx).groupby(idx.to_period("M")).last()
        dec = [i for m, i in month.items() if str(m) >= FIRST and i + 1 < len(idx)]
        # The last month-end may be the last observation: it closes the final holding period
        self.decide = np.array(dec)
        self.trade = self.decide + 1
        self.end = np.r_[self.trade[1:], len(idx) - 1]
        keep = self.end > self.trade
        self.decide, self.trade, self.end = self.decide[keep], self.trade[keep], self.end[keep]

    def weekly_changes(self, i):
        """Weekly (Friday) changes in bp up to day i: four BTP yields and the 10-year Bund."""
        if not hasattr(self, "_w"):
            df = pd.DataFrame(np.c_[self.btp, self.b10], self.idx)
            df["day"] = self.idx
            w = df.resample("W-FRI").last().dropna()
            self._wd, self._w = w["day"].values, w.drop(columns="day").diff().values * 100
        return self._w[1:][self._wd[1:] <= self.idx[i].to_datetime64()]

    def ewma_cov(self, i, lam=.97):
        x = self.weekly_changes(i)
        w = lam ** np.arange(len(x))[::-1]
        return (x * w[:, None]).T @ x / w.sum()           # bp^2 a week

    def durations(self, i):
        return np.array([mod_duration(self.btp[i, k], n) for k, n in enumerate(MATS)])

    def return_cov(self, i):
        D = self.durations(i) / 1e4
        return self.ewma_cov(i)[:4, :4] * np.outer(D, D) * 52

    def years(self, i, j):
        return (self.idx[j] - self.idx[i]).days / 365.25

    def bond_path(self, k, i, j):
        """Growth of 1 in a par bond of maturity MATS[k] bought on day i, for days i..j."""
        n, c = MATS[k], par_coupon(self.btp[i, k])
        return np.array([price(c, curve_at(self.btp[t], n - self.years(i, t)), n - self.years(i, t)) / 100
                         for t in range(i, j + 1)])

    def bund_path(self, i, j):
        c = par_coupon(self.b10[i])
        out = []
        for t in range(i, j + 1):
            dt = self.years(i, t)
            y = self.b10[t] - (self.bund[t, 2] - self.bund[t, 4]) * dt
            out.append(price(c, y, 10 - dt) / 100)
        return np.array(out)

    def split(self, k, i, j):
        """Exact split of one bond's holding-period return by repricing one step at a time."""
        n, dt = MATS[k], self.years(i, j)
        y0, c = self.btp[i, k], par_coupon(self.btp[i, k])
        level = self.b10[j] - self.b10[i]
        steps = [y0, curve_at(self.btp[i], n - dt)]
        steps.append(steps[-1] + level)
        steps.append(steps[-1] + (self.bund[j, k] - self.bund[i, k]) - level)
        steps.append(curve_at(self.btp[j], n - dt))
        p = [100.0] + [price(c, y, n - dt) for y in steps]
        return np.diff(p) / 100


def simulate(mkt, targets, cost_mult=1.0, bund_w=None):
    """Daily NAV and monthly attribution for monthly target weights (rows: decision dates).

    bund_w: short Bund weight (positive = short) at each date, financed at the overnight rate.
    """
    nav, prev, prev_b, navs, rows = 1.0, None, 0.0, [], []
    for m, (i, j) in enumerate(zip(mkt.trade, mkt.end)):
        w = targets[m]
        b = 0.0 if bund_w is None else bund_w[m]
        cost = 0.0 if prev is None else cost_mult * (COST @ np.abs(w - prev) + COST_BUND * abs(b - prev_b))
        cash = mkt.cash[i:j + 1] / mkt.cash[i]
        paths = np.array([PATHS.setdefault((k, i, j), mkt.bond_path(k, i, j)) for k in range(4)])
        g = w @ paths + (1 - w.sum()) * cash
        if b:
            bp = PATHS.setdefault(("b", i, j), mkt.bund_path(i, j))
            g = g - b * (bp - cash)
        g = g - cost
        navs.append(pd.Series(nav * g[1:], mkt.idx[i + 1:j + 1]))
        parts = np.array([SPLITS.setdefault((k, i, j), mkt.split(k, i, j)) for k in range(4)])
        rows.append([mkt.idx[j], g[-1] - 1, *(w @ parts), (1 - w.sum()) * (cash[-1] - 1),
                     -b * (bp[-1] - cash[-1]) if b else 0.0, -cost])
        prev = w * paths[:, -1] / g[-1]
        prev_b = b * bp[-1] / g[-1] if b else 0.0
        nav *= g[-1]
    att = pd.DataFrame(rows, columns=["date", "total", *PARTS, "cash", "bund_hedge", "cost"]).set_index("date")
    daily = pd.concat([pd.Series([1.0], [mkt.idx[mkt.trade[0]]]), *navs])
    return daily, att


PATHS, SPLITS = {}, {}


def benchmark(mkt):
    return simulate(mkt, np.tile(BENCH, (len(mkt.trade), 1)), cost_mult=0.0)


if __name__ == "__main__":
    mkt = Market()
    nav, att = benchmark(mkt)
    print(f"{len(mkt.trade)} months, decisions {mkt.idx[mkt.decide[0]].date()} to {mkt.idx[mkt.decide[-1]].date()}, "
          f"ends {mkt.idx[mkt.end[-1]].date()}")
    y = nav.resample("YE").last()
    print((100 * (y / y.shift(1, fill_value=1) - 1)).round(2).to_string())
    print("largest attribution gap (bp):", (att.drop(columns="total").sum(axis=1) - att.total).abs().max() * 1e4)
    print("sum of parts, % :", (100 * att.sum()).round(1).to_dict())
    print("durations now", mkt.durations(len(mkt.idx) - 1).round(2), "benchmark", (BENCH @ mkt.durations(len(mkt.idx) - 1)).round(2))
