"""Check the published limits, the absence of look-ahead and the statistics."""
import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
import numpy as np
from engine import BENCH, Market
from strategies import DUR_MAX, TE_MAX, boot_index, carry_weights, duration_weights, holm, max_dd, mean_test, trend_target


def test_limits_and_look_ahead():
    m, f = Market(), Market()
    cut = m.decide[150]
    f.btp, f.b10, f.cash = f.btp.copy(), f.b10.copy(), f.cash.copy()
    f.btp[cut + 1:] *= 2; f.b10[cut + 1:] += 5; f.cash[cut + 1:] *= 1.5          # corrupt the future
    for i in m.decide[::15]:
        D, S = m.durations(i), m.return_cov(i)
        for w in (carry_weights(m, i), duration_weights(m, i, trend_target(m, i))):
            a = w - BENCH
            assert w.min() >= 0 and w.sum() <= 1 + 1e-6
            assert (a @ S @ a) ** .5 <= TE_MAX + 1e-5 and abs(D @ a) <= DUR_MAX + 1e-4
    for i in (m.decide[149], cut):
        assert np.allclose(carry_weights(m, i), carry_weights(f, i), atol=1e-5)
        assert np.allclose(duration_weights(m, i, trend_target(m, i)), duration_weights(f, i, trend_target(f, i)), atol=1e-5)


def test_statistics():
    assert holm([.01, .04, .03, .005]) == [True, False, False, True]
    assert abs(max_dd(np.array([.1, -.2, .05, -.1])) - (1 - .8 * 1.05 * .9)) < 1e-12
    rng = np.random.default_rng(0)                       # false-positive rate with no true effect
    hits = np.mean([mean_test(rng.normal(0, .004, 262), seed=s)[3] < .05 for s in range(400)])
    print("false-positive rate at 5%:", hits)
    assert hits < .09


if __name__ == "__main__":
    test_limits_and_look_ahead(); test_statistics(); print("strategies: all passed")
