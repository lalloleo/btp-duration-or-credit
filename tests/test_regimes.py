"""Check the regime code on simulated data and check that forecasts never use the future."""
import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
import numpy as np
from regimes import _filter, btp_stats, densities, fit, forecasts, simple_forecasts, weekly

P = np.array([[.98, .02, 0], [.02, .95, .03], [0, .06, .94]])
S = np.array([[[77, -7], [-7, 12]], [[65, -17], [-17, 88]], [[203, -150], [-150, 690]]], float)


def test_recovers_known_regimes():
    rng, s, z, x = np.random.default_rng(0), 0, [], []
    for _ in range(6000):
        s = rng.choice(3, p=P[s]); z.append(s); x.append(rng.multivariate_normal([0, 0], S[s]))
    x = np.array(x)
    _, Ph, mu, Sh = fit(x, 3)
    true, est = [btp_stats(c)["share"] for c in S], [btp_stats(c)["share"] for c in Sh]
    hit = (_filter(densities(x, mu, Sh), Ph, np.full(3, 1 / 3))[1].argmax(1) == np.array(z)).mean()
    print("Bund share, true", np.round(true, 2), "estimated", np.round(est, 2), "| state hit rate", round(hit, 2))
    assert np.allclose(true, est, atol=.08) and hit > .85


def test_no_look_ahead():
    w = weekly().loc[:"2007-06"]
    changed = w.copy(); changed.iloc[-20:] *= 50          # corrupt the future
    cols = ["vb", "cv", "vs"]
    for f in (lambda d: forecasts(d, 3), lambda d: simple_forecasts(d, "ewma", .97)):
        assert np.allclose(f(w)[cols].iloc[:-19], f(changed)[cols].iloc[:-19])
    print("no look-ahead: passed")


if __name__ == "__main__":
    test_recovers_known_regimes(); test_no_look_ahead()
