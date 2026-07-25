# Urban Drainage Publication Upgrade v1.0.0

This patch adds independent predictive baselines and publication-focused diagnostics without altering the verified v1.0.0 workflow.

## New training experiments

- Temporal GRU: a topology-free recurrent baseline.
- GCN-GRU: a recurrent graph-convolution baseline distinct from the main flattened-history directional GNN.
- Weighted post-hoc exact-continuity projection for both baselines.
- One-seed `quick` mode and five-seed `full` mode at the primary 60-minute horizon.

## New saved-prediction analyses

- Accuracy-conservation Pareto analysis.
- Event-level peak-depth fidelity.
- Projection-correction attribution.
- Conditional-coverage heatmap.
- Empirical depth-storage consistency diagnostic.
- Phase-offset thinning sensitivity for temporal dependence.
- High-severity locked-test event hydrograph with risk-adaptive intervals.

## Claim boundary

The thinning analysis is a dependence-sensitivity diagnostic. It should not be described as a universal finite-sample coverage guarantee for dependent time series.

## v2.2.0 depth--storage strengthening

- Added a no-training reviewer-response diagnostic using existing frozen predictions.
- Added a training-only monotone empirical depth--storage curve for each node.
- Added a SWMM-target approximation floor and bound-preserving pathway comparisons.
- Added manuscript-ready CSV, PDF/PNG figure, and generated LaTeX subsections.
- Added a one-command PowerShell wrapper that accepts the existing project root.
