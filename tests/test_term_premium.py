"""Check the term premium code on simulated data, where the right answer is known."""
import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
import numpy as np
import pandas as pd
from term_premium import N, acm, bias_correct

PHI = np.array([[0.985, 0.01, 0.0], [0.0, 0.95, 0.02], [0.0, 0.0, 0.90]])
SIG = np.diag([0.17, 0.30, 0.42])
D0, D1 = 0.02 / 12, np.array([0.012, -0.006, 0.003]) / 12
L0 = np.array([-0.012, 0.006, 0.0])
L1 = np.array([[0.004, 0.0, 0.0], [0.01, -0.02, 0.0], [0.0, 0.0, 0.0]])


def simulate(T, seed):
    rng = np.random.default_rng(seed)
    F = np.zeros((T + 300, 3))
    for t in range(1, len(F)):
        F[t] = PHI @ F[t - 1] + SIG @ rng.standard_normal(3)
    F, S = F[300:], SIG @ SIG

    def curve(l0, l1):
        A, B, out = -D0, -D1, []
        for n in range(1, N + 1):
            if n > 1:
                A = A - B @ l0 + 0.5 * B @ S @ B - D0
                B = (PHI - l1).T @ B - D1
            out.append(-(A + F @ B) * 12 / n)
        return np.array(out).T
    y, rn = curve(L0, L1), curve(0 * L0, 0 * L1)
    noise = rng.standard_normal(y.shape) * 2e-5
    return pd.DataFrame(y + noise, columns=range(1, N + 1)), rn


def test_recovers_known_premium_in_long_sample():
    y, rn = simulate(12000, 1)
    err = (acm(y, 3)[1][:, 119] - rn[:, 119]) * 1e4
    print(f"long sample: mean error {err.mean():.1f} bp, sd {err.std():.1f} bp; yields sd {y[120].std()*1e4:.0f} bp")
    assert abs(err.mean()) < 15 and err.std() < 15


def test_bias_correction_moves_persistence_up():
    raw, cor = [], []
    for s in range(200):
        rng = np.random.default_rng(s); F = np.zeros((636, 3))
        for t in range(1, 636):
            F[t] = PHI @ F[t - 1] + SIG @ rng.standard_normal(3)
        F = F[300:]; X = np.c_[np.ones(335), F[:-1]]
        P = np.linalg.lstsq(X, F[1:], rcond=None)[0][1:].T
        v = F[1:] - X @ np.linalg.lstsq(X, F[1:], rcond=None)[0]
        raw.append(np.trace(P)); cor.append(np.trace(bias_correct(P, np.cov(v.T), 335)))
    print(f"trace of VAR matrix: true {np.trace(PHI):.3f}, raw {np.mean(raw):.3f}, corrected {np.mean(cor):.3f}")
    assert abs(np.mean(cor) - np.trace(PHI)) < 0.5 * abs(np.mean(raw) - np.trace(PHI))


if __name__ == "__main__":
    test_recovers_known_premium_in_long_sample()
    test_bias_correction_moves_persistence_up()
    for cor in (False, True):       # small sample, same length as ours
        e = []
        for s in range(60):
            y, rn = simulate(336, s); a = acm(y, 3, cor)[1][:, 119]; e.append((a - rn[:, 119]) * 1e4)
        e = np.array(e); print("336 months, corrected" if cor else "336 months, raw", "| typical error in premium:", round(np.sqrt((e**2).mean())), "bp; after removing each sample's mean error:", round(np.sqrt(((e-e.mean(1,keepdims=True))**2).mean())), "bp")
    print("all passed")
