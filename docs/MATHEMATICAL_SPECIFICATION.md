# Exact Weighted Conservation Projection

## Discrete node-wise continuity

Let \(B\in\mathbb R^{n\times m}\) be a directed node-edge incidence matrix,
using \(-1\) at an edge source and \(+1\) at its destination. Then \(Bq\) is
net internal inflow. The balance equation is

\[
v_{t+1}
=
v_t+\Delta t(r_t+Bq_{t+1}-d_t-u_t).
\]

Define

\[
z=
\begin{bmatrix}
v_{t+1}\\
q_{t+1}
\end{bmatrix},
\qquad
A=
\begin{bmatrix}
I_n&-\Delta tB
\end{bmatrix},
\qquad
b=v_t+\Delta t(r_t-d_t-u_t).
\]

Physical feasibility requires \(Az=b\).

## Projection optimization

For raw neural prediction \(\widetilde z\),

\[
z^\star
=
\arg\min_z
\frac12(z-\widetilde z)^\mathsf TW(z-\widetilde z)
\]

subject to \(Az=b\), where \(W\succ0\) is diagonal.

The Lagrangian first-order conditions give

\[
\boxed{
z^\star
=
\widetilde z-
W^{-1}A^\mathsf T
(AW^{-1}A^\mathsf T)^{-1}
(A\widetilde z-b)
}.
\]

## Proposition 1: exact feasibility

Substitution gives \(Az^\star=b\), up to floating-point error.

## Proposition 2: unique minimum correction

Because \(W\succ0\), the objective is strictly convex. The affine feasible set is
convex, so the solution is the unique closest feasible point in the \(W\)-norm.

## Proposition 3: non-expansiveness

For fixed \(A,b,W\), the map is an orthogonal projection in the weighted inner
product. Therefore

\[
\|\Pi(\widetilde z_1)-\Pi(\widetilde z_2)\|_W
\le
\|\widetilde z_1-\widetilde z_2\|_W.
\]

## Differentiability

The projection is affine in \(\widetilde z\) and \(b\) whenever
\(AW^{-1}A^\mathsf T\) is nonsingular. The identity block in
\(A=[I,-\Delta tB]\) gives full row rank for this formulation.

## Boundaries of version 0.1

The first package enforces linear discrete continuity only. The publication
implementation must later address:

- depth-to-volume conversion;
- nonnegative storage;
- pipe capacity;
- pumps, weirs, orifices, and valves;
- dynamic-wave behavior represented by SWMM;
- numerical conditioning on large networks;
- inequality constraints through a differentiable quadratic-program layer or a
  feasible parameterization.
