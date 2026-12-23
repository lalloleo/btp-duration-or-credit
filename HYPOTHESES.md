# Hypotheses and rules, fixed before any portfolio test

Written on 23 December 2026. No portfolio return has been computed for this project at the time of writing. Later changes will be listed at the bottom with a date and a reason.

**What has already been seen.** An earlier project tested a z-score rule on the 10-year BTP-Bund spread over 2010-2026 and found a loss of 314 bp. Modules 1 and 2 used the same yields to study risk. This is therefore not an untouched sample. Only results after publication are.

## Setup
- **Universe:** constant-maturity par BTPs at 3, 5, 10 and 30 years, cash at the euro overnight rate, and a 10-year Bund short used only in H3.
- **Benchmark (a proxy, not an index):** 5% cash and 95% BTPs, split 30/25/30/15 across 3/5/10/30 years. Duration is about 6.4 at November 2026 yields.
- **Dates:** monthly decisions, January 2005 to November 2026. Decide at month-end, trade on the next business day.
- **Risk model:** exponentially weighted weekly covariance, decay 0.97, as selected in module 2.
- **Limits:** tracking error up to 2% a year, active duration within +/-1.5 years, no BTP weight below zero, no leverage.
- **Costs:** price cost of 0.02% per unit traded at 3 and 5 years, 0.03% at 10, 0.08% at 30; 0.01% for Bunds. Results are repeated with costs doubled.

## Hypotheses
- **H1 Carry.** Tilting towards the BTP maturities with the highest carry and roll per unit of risk earns a positive active return.
- **H2 Trend.** Holding more duration when 10-year BTP yields have fallen over the past 12 months, and less when they have risen, earns a positive active return.
- **H3 Regime hedge.** Hedging half of the portfolio's BTP duration with Bunds at the time-varying ratio leaves lower volatility and a smaller maximum drawdown than the one-for-one hedge, after costs.
- **H4 Value needs calm.** The spread z-score rule from the earlier project earns more when Bunds explain over 50% of BTP variance than when they explain less.

The term premium is not used as a signal, because module 1 showed that real-time estimates are unreliable.

## How they are judged
- **Pass:** the 90% block-bootstrap interval (three-month blocks) excludes zero in the stated direction, after a Holm correction across the four hypotheses. Otherwise it is reported as not supported.
- **Power:** with about 22 years of data, only an information ratio of roughly 0.4 or more is likely to pass. "Not supported" does not mean "false".
- **Baselines:** the benchmark, and a constant tilt with the same average active duration.
- **Reporting:** all four results are published, including failures, with the number of variants tried.
- **No second chances:** no parameter is changed after seeing a result. Any extra analysis is labelled exploratory.

## Changes
None.
