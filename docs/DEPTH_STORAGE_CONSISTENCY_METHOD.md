# Depth--Storage Consistency Audit

## Purpose

The mass-continuity projection constrains storage, flow, and reconstructed source, while depth is predicted separately. The bound-preserving repair removes negative depth and storage but does not impose the node-specific SWMM storage geometry. This diagnostic quantifies the remaining disagreement without claiming complete hydraulic feasibility.

## Training-only empirical curve

For each node, the method uses only training-state depth and storage pairs. Depth is divided into quantile bins, and median depth and median storage are calculated in each populated bin. The median storage sequence is made nondecreasing and joined by piecewise-linear interpolation. Predictions outside the observed training depth range are evaluated at the nearest endpoint and are reported separately through an out-of-range fraction.

## Locked-test metrics

For each forecast, the predicted depth is mapped to an implied storage value using the training-derived curve. The difference between predicted storage and implied storage is summarized by:

- RMSE and MAE in cubic metres;
- mean signed bias;
- 95th percentile absolute disagreement;
- node-scaled relative MAE and 95th percentile error;
- fraction of predicted depths outside the training curve range.

The same diagnostic is applied to the locked-test SWMM target states. This target result is an empirical-curve approximation floor, not an expectation of zero disagreement.

## Variants

The primary seed is evaluated at 15, 30, 60, and 120 minutes for persistence, unconstrained GNN, trained affine-exact GNN, trained bound-preserving GNN, post-hoc affine projection, and post-hoc bound-preserving projection.

## Claim boundary

This is an audit of depth--storage agreement. It does not enforce the original SWMM storage curve, capacity constraints, actuator regions, momentum relations, or full hydraulic feasibility.
