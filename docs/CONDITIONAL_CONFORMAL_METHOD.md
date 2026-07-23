# Conditional conformal method

The deployment-valid regime variable is based only on information available at forecast issuance: current node depth, forecast node depth, full depth, and positive forecast rise. Future surcharge and overflow labels are never used to select an interval; they are used only to evaluate conditional coverage.

Three split-conformal approaches are compared:

1. pooled symmetric marginal intervals;
2. nodewise symmetric intervals;
3. nodewise, forecast-risk-stratified, asymmetric intervals.

The third approach uses per-node calibration risk cut points at the 50th, 80th, and 95th percentiles. Signed calibration residuals are used to estimate separate lower and upper offsets. Groups with fewer than 100 calibration values fall back first to a nodewise interval and then to the pooled interval. Quantiles use the conservative finite-sample split-conformal order statistic.

Truth-defined surcharge, overflow, extreme-depth, and rapid-rise conditions are retained exclusively as diagnostic evaluation strata. Therefore, any improvement in those strata is achieved without using future event labels at inference.
