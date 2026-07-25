# Changes made in v2.1.1

1. Reduced the abstract to 229 words and distinguished the differentiable affine projection from the closed-form bound-preserving repair.
2. Added exact calendar timestamps for training, validation, calibration, purge gaps, and locked testing.
3. Added Temporal GRU and GCN-GRU parameter counts and clarified that the comparison uses identical optimization budgets but is not parameter matched.
4. Reframed the five repetitions as random initializations on one fixed dataset rather than independent datasets.
5. Replaced the topology wording from “confirming” to “supporting.”
6. Clarified that affine projection retains depth RMSE by construction because depth is outside the affine correction vector.
7. Added an explicit overlapping-window/exchangeability caveat and phase-offset thinning sensitivity protocol.
8. Added a raw-to-affine attribution subsection requiring physical-unit and standardized storage, flow, and source corrections plus source RMSE.
9. Moved the long primary-seed horizon table to separate Supplementary Information.
10. Split the appendices and extended records into a separate supplementary manuscript.
11. Rebuilt Figure 1 with larger readable text and improved the accuracy–conservation label layout.
12. Moved the generative-AI statement into the Declarations section.
13. Added a tested no-training finalizer that creates the two exact result tables and supplementary diagnostics directly from frozen saved outputs.

14. Integrated the completed 12-row temporal-thinning and four-row affine-attribution diagnostics.
15. Reformatted Supplementary Table S5 to eliminate overlapping runtime values and improved percentage formatting in the thinning table.
16. Compiled and visually preflighted the final 34-page main manuscript and 16-page supplement.

## Changes added in v2.2.0

17. Added a no-training, training-only empirical depth--storage consistency audit for the SWMM target, unconstrained GNN, affine exact pathways, and both bound-preserving pathways across 15--120 minutes.
18. Added a locked-test empirical-curve approximation floor so model disagreement is not compared with an artificial zero-error reference.
19. Added RMSE, MAE, bias, 95th-percentile absolute disagreement, node-scaled relative errors, and out-of-training-depth-range diagnostics.
20. Added conditional LaTeX integration for a new main-text result subsection and a complete supplementary table/figure.
21. Added workflows/RUN_DEPTH_STORAGE_STRENGTHENING.ps1, which uses existing saved outputs and performs no retraining or SWMM rerun.

## Final corrections in v2.2.2

22. Completed the real locked-test depth--storage audit and integrated the resulting 28-row table and Figure 11.
23. Replaced unstable node-wise relative-error percentages in the publication table with the 95th-percentile absolute disagreement in cubic metres.
24. Added an explicit explanation that persistence is omitted from the figure/table because it repeats an observed depth--storage pair and lies essentially on the empirical-curve floor.
25. Added the post-hoc affine pathway to Figure 11 so both affine-to-bound-preserving changes are visible.
26. Recompiled and visually preflighted the 36-page main manuscript and 19-page supplement.
