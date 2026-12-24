# Details that HYPOTHESES.md left open

Written before running any strategy. Errors found later are listed at the end.

**Returns.** Each month the portfolio holds new par bonds at 3, 5, 10 and 30 years with semi-annual coupons, valued daily at full price as they age. Yields between benchmark maturities are interpolated linearly; below 3 years the 3-5 year slope is extended. Cash and short-Bund financing earn or pay the overnight rate (act/360).

**Timing.** Decide on the last business day of the month with data up to that day. Trade at the next business day's yields. First decision: end of January 2005. Last holding period ends on 30 November 2026.

**Costs.** Charged on the change between drifted and target weights. The benchmark is an index, so it pays none. Replacing aged bonds with new par bonds is not charged, because it is the same for all portfolios.

**Risk.** Covariance of weekly changes in the four BTP yields, exponentially weighted (0.97), turned into returns with modified durations and annualised by 52.

**H1 Carry.** Score = one-month carry plus roll over cash, divided by the forecast volatility of that bond. Scores are demeaned across the four bonds and multiplied by volatility to give expected returns. The portfolio maximises expected active return subject to the published limits.

**H2 Trend.** Target active duration is +1.5 years if the 10-year BTP yield is below its level 12 months earlier, -1.5 if above. Among portfolios with that duration, take the one with the lowest tracking error. If the limits do not allow the full target, take the largest feasible fraction, in steps of 5%.

**H3 Hedge.** Benchmark plus a short 10-year Bund. Bund DV01 = half of the BTP DV01, times the hedge ratio (1 for the fixed hedge; 1 + cov(Bund, spread)/var(Bund) for the time-varying one, 10-year yields). Both conditions, lower volatility and smaller maximum drawdown, must hold, so the p-value is the larger of the two.

**H4 Value.** The earlier project's rule, unchanged: 250-day z-score, enter at +/-2, exit at zero, trade a day later, 0.5 bp per change. Compare average P&L per day in the market when the real-time Bund share is above 50% and when it is not.

**Tests.** 10,000 circular block-bootstrap samples, three-month blocks. One-sided 5% level, which matches a 90% interval, with Holm's correction over four tests.

**Constant-tilt baseline.** Lowest-tracking-error portfolio with the strategy's average active duration, held in every month.

## Corrections after the first run
No rule or parameter was changed and each hypothesis was run once. After the results were known:
- result tables, charts and extra tests were added;
- one exploratory analysis was added to explain H3 (hedge size), and is labelled as such;
- a simulation showed that the bootstrap rejects a true null about 7% of the time at the 5% level with this sample size, so the tests are slightly generous. This only strengthens the negative results.
