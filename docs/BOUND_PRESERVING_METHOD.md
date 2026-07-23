# Bound-Preserving Exact Projection

Let the existing forecast be predicted storage `V`, link flow `q`, external source `s`, current storage `V0`, report interval `dt`, and node-edge incidence matrix `B`.

The repair first imposes the lower bounds

`V+ = max(V, 0)` and `d+ = max(d, 0)`.

It then chooses flow and source corrections by

`min ||dq / sigma_q||^2 + ||ds / sigma_s||^2`

subject to

`B dq + ds = (V+ - V0)/dt - (Bq + s)`.

The closed-form solution is

`lambda = (sigma_q^2 B B^T + sigma_s^2 I)^(-1) r`,

`dq = sigma_q^2 B^T lambda`, and `ds = sigma_s^2 lambda`.

Thus, the repaired forecast satisfies the discrete continuity equation exactly up to floating-point precision and contains no negative predicted depth or storage. The method is a post-processing repair and does not impose every hydraulic inequality, actuator constraint, or a geometric depth-volume relation. The manuscript should therefore use the precise phrase **mass-conserving with nonnegative state predictions**, not **fully physics-feasible**.
