# Results in Engineering submission package v2.2.2

## Submission-ready contents

- `main.tex`: strengthened 36-page main manuscript.
- `supplementary.tex`: 19-page Supplementary Information.
- `figures/`: final high-resolution PNG and vector-PDF figures.
- `revision_data/`: machine-readable diagnostics and generated LaTeX tables.
- `references.bib`: complete bibliography.

## Final strengthening completed

The no-training depth--storage consistency audit was completed on the frozen saved predictions for 15, 30, 60, and 120 minutes. It produced 28 diagnostic rows, a new main-text subsection, Supplementary Table S10, and Figure 11/Figure S6. No SWMM rerun or neural-model retraining was used.

The publication table emphasizes RMSE, MAE, 95th-percentile absolute disagreement, and out-of-training-range depth. Node-wise percentage normalization is not used in the manuscript because nearly dry nodes can have training-storage scales close to zero and therefore produce unstable percentages.

Both LaTeX manuscripts were compiled and visually preflighted after the final correction.

## Author-controlled checks before submission

- Confirm the author order: Maha Moussa, Yan Sun.
- Obtain Yan Sun's approval of the final files.
- Confirm the funding and competing-interest declarations.
- Confirm the public GitHub release contains the publication-upgrade scripts and final diagnostic tables.
