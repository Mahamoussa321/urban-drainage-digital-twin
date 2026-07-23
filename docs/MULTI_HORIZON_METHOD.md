# Direct multi-horizon conservation formulation

For a forecast issued at hydraulic record index \(a\) and verified at index
\(t=a+h\), define the elapsed horizon

\[
\Delta T_{a,t}=\tau_t-\tau_a.
\]

The endpoint storage target is \(v_t\). The link-flow and net external-source
targets are time-weighted interval averages,

\[
\bar q_{a,t}
=\frac{1}{\Delta T_{a,t}}
\sum_{k=a+1}^{t}\Delta t_k q_k,
\qquad
\bar s_{a,t}
=\frac{1}{\Delta T_{a,t}}
\sum_{k=a+1}^{t}\Delta t_k s_k.
\]

The exact integrated continuity constraint is therefore

\[
v_t=v_a+\Delta T_{a,t}\left(B\bar q_{a,t}+\bar s_{a,t}\right).
\]

This avoids the physically incorrect alternative of applying a one-step
continuity equation to a 15--120 minute endpoint forecast. The exact neural
model and the post-hoc projection ablation both project onto this affine
constraint set.

## Publication experiments

The final multi-horizon stage evaluates direct forecasts at 15, 30, 60, and
120 minutes. It reports:

- endpoint depth and volume error;
- interval-average link-flow and source error;
- integrated continuity residual;
- calibration-thresholded extreme-depth, rising-limb, rapid-rise, overflow,
  surcharge, and high-flow metrics;
- surcharge classification;
- event peak magnitude and time-to-peak errors;
- marginal and conditional split-conformal coverage;
- parameter counts, training time, inference throughput, and projection cost;
- five-seed robustness at the 60-minute primary horizon.

## Ablations

The comparison includes:

1. horizon-matched persistence;
2. unconstrained GNN;
3. soft continuity-penalty GNN;
4. end-to-end exact-conservation GNN;
5. the trained unconstrained GNN followed by post-hoc exact projection.

The fifth model isolates the effect of projection from the effect of retraining.
