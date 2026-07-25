URBAN DRAINAGE PUBLICATION-UPGRADE CODE CLEANUP v1.0.1

Purpose
- Removes the PyTorch warning caused by passing nonzero recurrent dropout to a one-layer GRU.
- Does not change the completed numerical study: PyTorch ignored that recurrent dropout during the verified runs.
- Dropout in the node/edge prediction heads remains unchanged at the configured value.

Installation
Copy the src and tests folders into:
D:\Maha\Urban_Drainage
and merge with the existing folders.

Verification
Set-Location "D:\Maha\Urban_Drainage"
& ".\.venv\Scripts\python.exe" -m pytest tests\test_publication_baselines.py -q

Do not rerun the frozen five-seed study solely for this warning cleanup.
