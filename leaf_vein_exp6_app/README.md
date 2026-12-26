# Leaf Vein Segmentation

A local Streamlit application for comparing Experiment 6 and Experiment 7A. It detects primary, secondary and tertiary leaf veins, displays predicted masks side by side, and supports mask downloads. Inference runs on CPU; no retraining is required.

## How to Start

1. Download or clone this repository.
2. Install Python 3.10 or 3.11.
3. Ensure `best_exp6.pt` and `best_exp7a.pt` are in the `models/` folder.
4. Double-click `setup_windows.bat` to install dependencies (first time only).
5. Double-click `run_windows.bat` to start the application.
6. Open http://localhost:8501 if the browser does not open automatically.
7. Upload a leaf image and click **Compare both models**.

For future use, simply run `run_windows.bat`.
