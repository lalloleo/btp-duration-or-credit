# Duration or Credit?

What does an investor in Italian government bonds really own: euro interest-rate risk or Italian credit risk? This project measures the answer in real time with free central-bank data, then tests whether it improves active decisions against a benchmark.

The tests were fixed in [`HYPOTHESES.md`](HYPOTHESES.md) and published before any portfolio return was computed. **None of the four hypotheses passed.** They are all reported below.

## Findings

**1. BTPs change nature.** Bunds explained essentially all of the weekly variance of 10-year BTP yields in 2005-07, none of it in 2011-13 and 68% in 2024-26. The latest real-time estimate, for November 2026, is 56%.

**2. A one-for-one Bund hedge has not reduced BTP risk.** Since 2005 it cut weekly volatility by 2%, not distinguishable from zero. In 2011-13 it *raised* volatility by 22%, because Bunds rallied while BTPs sold off. A hedge ratio updated each week with an exponentially weighted covariance cut volatility by 13.5% (90% interval: 9% to 18%), before trading costs. That is for weekly 10-year yields. In a monthly portfolio measured on total returns, the volatility gain almost disappeared (finding 5).

**3. The sophisticated model lost to the simple one.** A three-state Markov-switching model describes history well, but out of sample its hedges leave 8% more volatility than the exponentially weighted ones (90% interval: 4% to 13%). It fails when the market enters a state it has never seen: the 2008-10 crisis, then 2022, when Bund volatility was as high as in a crisis but BTPs still traded as duration. The portfolio module therefore uses the simple estimate.

**4. The term premium is known only with hindsight.** The 10-year Bund premium is about 1.1% in December 2026 (0.9% to 1.2% across six specifications). Estimates made with past data only differed from today's estimates for the same dates by 80 bp on average. That makes the level a poor trading signal.

**5. Four active ideas, none proven.** January 2005 to November 2026, after costs, against a proxy benchmark:

| Hypothesis | Result | p-value | Supported? |
|---|---|---|---|
| H1 Carry and roll tilt | +0.65% a year, information ratio 0.43 | 0.021 (needed 0.0125) | No |
| H2 12-month trend | +0.32% a year, information ratio 0.26 | 0.117 | No |
| H3 Time-varying hedge beats a fixed one | Volatility 2.8% higher, maximum drawdown 14.7% against 18.7% | 0.808 | No |
| H4 Spread value works better in calm regimes | Lost money in both regimes | 0.585 | No |

- **Carry is the closest call.** On its own it would pass a 5% test, but not after correcting for four attempts. Most of its gain, 0.56 of 0.65 points, came from the Italian spread and not from carry and roll, and 2010-14 was by far its best period. It looks partly like a bet on Italian credit risk.
- **H3 was badly designed, and that is worth knowing.** The hedge covered only half of the duration. At that size any hedge is too small, so scaling it down further usually adds risk. An exploratory check with the full duration hedged gives 2% lower volatility, still not distinguishable from zero, and a drawdown of 14% against 25%.

![Portfolio](output/portfolio.png)
![Regimes](output/regimes.png)
![Term premium](output/term_premium.png)

## Run it
```bash
pip install -r requirements.txt
python src/run_all.py
python tests/test_term_premium.py
python tests/test_regimes.py
python tests/test_engine.py
python tests/test_strategies.py
```

## Method
- **Term premium:** three-step regression of Adrian, Crump and Moench (2013), monthly from 1999, four principal components. Model yields match observed ones within 1 bp at 2, 5 and 10 years. On simulated data the code recovers the true premium with a mean error of 3.5 bp in a very long sample. With a sample as short as ours, the typical error is about 45 bp.
- **Small-sample bias:** the Pope-Kilian correction is reported as a sensitivity. In simulations of our sample length it made the premium estimate worse, so it is not the base case.
- **Regimes:** two-variable Markov-switching normal model on weekly changes in the Bund yield and the BTP-Bund spread, estimated by EM. Re-estimated every 26 weeks on past data; only filtered probabilities are used.
- **Comparison:** one-week-ahead covariance forecasts scored by log-likelihood and by the volatility left after hedging. Intervals come from a block bootstrap.
- **Returns and attribution:** par BTPs repriced daily at full price. Each holding-period return is split exactly into carry, roll, Bund level, Bund curve and Italian spread. Details in [`IMPLEMENTATION.md`](IMPLEMENTATION.md).
- **Tests** check both models on simulated data and confirm that forecasts do not change when future data are corrupted.

## Data
| Series | Source |
|---|---|
| Bund curve parameters, 10y coupon yield | Deutsche Bundesbank |
| BTP benchmark yields, 3, 5, 10 and 30 years | Banca d'Italia, table BMK0200 (to 30 Nov 2026) |
| EONIA, EURSTR, deposit facility rate | European Central Bank |

## Limitations
- The Bund curve is a smooth fit. Its 1-month point is an extrapolation, limited here to within 25 bp of the 3-month yield. Using the overnight rate instead lowers the premium by about 0.1 points.
- BTP yields refer to benchmark bonds that change over time.
- The spread includes liquidity and convenience effects as well as credit risk. "Credit" is shorthand for everything specific to Italy.
- A four-state model fits the full sample better and does separate the 2022 regime. That is hindsight, so it was not used to replace the three-state result.
- The benchmark is a proxy with fixed weights, not a published index. Repo specialness and futures basis are ignored.
- Module 2 measures hedges on 10-year yields, before costs; the portfolio tests use total returns after costs.
- The sample is not untouched: an earlier project had already used part of it. With 22 years of data, only an information ratio of about 0.4 or more could pass.

*For education only. Not investment advice.*
