# Leaf Vein Segmentation — Experiment 6

Local Streamlit utility for Biomindz's Experiment 6 checkpoint. No cloud inference or file upload to a third-party service; app binds to localhost. First installation needs internet access. No weights are bundled.

## Windows setup

1. Extract this application ZIP to a folder.
2. Extract the already downloaded Experiment_6.zip. Copy only `best_exp6.pt` (epoch 16) into this app's `models` directory.
3. Double-click `setup_windows.bat` to create a Python virtual environment and install CPU PyTorch and dependencies.
4. Double-click `run_windows.bat`. Visit the localhost URL shown in the terminal, normally http://localhost:8501.
5. Upload a leaf photograph and select Run segmentation. Use class/view filters without repeating model inference.

Python 3.10 or 3.11 recommended. If you prefer VS Code: open this folder and execute the batch scripts in its terminal. On Windows PowerShell use `.\setup_windows.bat` and `.\run_windows.bat`. Or manually run `python -m venv .venv`, `.venv\Scripts\python.exe -m pip install torch torchvision --index-url https://download.pytorch.org/whl/cpu`, `.venv\Scripts\python.exe -m pip install -r requirements.txt`, then `.venv\Scripts\python.exe -m streamlit run app.py`.

The setup installs CPU PyTorch. Optional CUDA requires a compatible NVIDIA GPU, driver and CUDA-enabled PyTorch build; install the appropriate official PyTorch packages yourself if needed.

## Model and preprocessing

- SMP U-Net++ / ResNet34; 4 classes; strict weight loading.
- RGB with EXIF transpose, float /255, ImageNet mean (0.485, 0.456, 0.406), std (0.229, 0.224, 0.225).
- Three horizontal core strips, default 64 pixels additional context at each interior boundary; pad bottom/right with normalized zeros to multiples of 32; crop and stitch. No resizing during inference; previews may be smaller.
- Class IDs follow experiment code: 0 background, 1 primary, 2 secondary, 3 tertiary. Display colors are intentionally more distinct than original CVAT colors.
- CPU float32; GPU autocast fp16 matches notebook inference. Minor device/precision differences possible.
- User-reported historical test Dice: 0.5848; validation Dice with 64 context: 0.6455805967. Not a fresh independent benchmark.
- Reconstructed mask filenames encode selected class. Binary export is 0/255; class-ID export is 0–3. Actual masks are not resized.
- The application can compare predictions to an optional aligned ground-truth PNG. RGB mask decoding follows the training notebook mapping; verify against authoritative CVAT labels if annotation definitions change.

## Version compatibility / limits

Exact training versions were not supplied. Run in the original Kaggle notebook:
```python
import torch, segmentation_models_pytorch as smp
print(torch.__version__, smp.__version__)
```
Match these versions locally if strict load fails, without using `strict=False`. The app does not download pretrained encoder weights: the checkpoint already contains the trained weights.

The 388 MB training archive also contains the last checkpoint and training artifacts. Only best_exp6.pt is needed for inference. Streamlit is the interface; PyTorch does the computation. CPU memory and speed depend on local hardware. The app measures actual per-leaf inference time and sampled process RSS, not GPU memory. It keeps the last image and predictions in session memory and computes the model once per explicit run. CPU can be substantially slower than GPU. A local model checkpoint, GPU and Streamlit were not available in the build environment: actual inference and GUI have not been executed here. Synthetic strip, mask and metric logic tests were run.

## Tests

`python -m unittest test_segmentation.py` checks crop stitching, filtering, annotation decoding and metrics without loading model weights.
