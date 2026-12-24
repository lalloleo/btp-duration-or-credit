"""Check bond arithmetic by hand and the engine on simple cases."""
import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
import numpy as np
from engine import BENCH, MATS, Market, benchmark, mod_duration, par_coupon, price, simulate


def test_price_by_hand():
    # 2-year bond, 4% coupon paid semi-annually, 5% yield (annual compounding)
    hand = 2 / 1.05 ** .5 + 2 / 1.05 + 2 / 1.05 ** 1.5 + 102 / 1.05 ** 2
    assert abs(price(4, 5, 2) - hand) < 1e-10
    for y in (-.2, 0.5, 4, 7):
        assert abs(price(par_coupon(y), y, 10) - 100) < 1e-9
    # unchanged yield: the full price grows at the yield, through a coupon date too
    assert abs(price(par_coupon(4), 4, 10 - .25) / 100 - 1.04 ** .25) < 1e-10
    # duration of a par bond: closed form with semi-annual coupons
    s = 1.04 ** .5 - 1
    macaulay = (1 + s) / s * (1 - (1 + s) ** -20) / 2
    assert abs(mod_duration(4, 10) - macaulay / 1.04) < 1e-3


def test_engine():
    m = Market()
    assert all(m.trade == m.decide + 1) and all(m.end[:-1] == m.trade[1:])
    assert all(m.idx[m.decide].month != m.idx[m.trade].month)
    nav, att = benchmark(m)
    assert (att.drop(columns="total").sum(axis=1) - att.total).abs().max() < 1e-12
    assert abs((1 + att.total).prod() / nav.iloc[-1] - 1) < 1e-12
    cash, _ = simulate(m, np.zeros((len(m.trade), 4)))
    assert abs(cash.iloc[-1] - m.cash[m.end[-1]] / m.cash[m.trade[0]]) < 1e-12
    # the risk model must not see the future
    i = m.decide[100]
    before = m.ewma_cov(i).copy()
    n = Market(); n.btp = n.btp.copy(); n.btp[i + 1:] *= 3
    assert np.allclose(before, n.ewma_cov(i))


if __name__ == "__main__":
    test_price_by_hand(); test_engine(); print("engine: all passed")
