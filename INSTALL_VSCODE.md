# Install & Run in VS Code (Windows)

This guide walks you through opening and running the **LDM-SR Super-Resolution & Image Restoration Tool** in **Visual Studio Code** on Windows.

## Prerequisites

- **Python 3.10+** installed (project tested on Python 3.14)
- **Visual Studio Code**: https://code.visualstudio.com/
- **Git** (optional, for cloning)
- ~2 GB free disk space for pretrained model weights (downloaded on first run)
- (Recommended) NVIDIA GPU with a CUDA-compatible PyTorch build

## 1. Get the project

**Option A — Clone from GitHub (recommended):**
```powershell
git clone https://github.com/AungPyaeSoneUCS/Super-Resolution-Image-Restoration-Tool.git
cd Super-Resolution-Image-Restoration-Tool
code .
```

**Option B — Open an existing local folder:**
1. Open VS Code.
2. **File → Open Folder...**
3. Select `C:\Users\ASUS\Desktop\CV\SuperResolutionImageRestorationTool` (or your clone location).

## 2. Install recommended VS Code extensions

Open the Extensions view (`Ctrl+Shift+X`) and install:

- **Python** (`ms-python.python`) — required
- **Pylance** (`ms-python.vscode-pylance`) — recommended (language server)
- **Jupyter** (`ms-toolsai.jupyter`) — optional (only if you use notebooks)

VS Code may prompt you to install the Python extension automatically when you open a `.py` file.

## 3. Create & select a virtual environment

1. Open a terminal in VS Code: **Terminal → New Terminal** (PowerShell).
2. Create the venv:
   ```powershell
   python -m venv .venv
   ```
3. Allow script activation (if PowerShell blocks it, run once as your user):
   ```powershell
   Set-ExecutionPolicy -ExecutionPolicy RemoteSigned -Scope CurrentUser
   ```
4. Activate the venv:
   ```powershell
   .\.venv\Scripts\Activate.ps1
   ```
5. Select the interpreter in VS Code:
   - Press `Ctrl+Shift+P` → **Python: Select Interpreter**
   - Choose `.\.venv\Scripts\python.exe`

> After this, new VS Code terminals should auto-activate the `.venv` (if "Python: Terminal Activate Environment" is enabled).

## 4. Install PyTorch (match your hardware)

In the activated VS Code terminal (`(.venv)` visible):

- **CPU only:**
  ```powershell
  pip install torch torchvision --index-url https://download.pytorch.org/whl/cpu
  ```
- **NVIDIA CUDA (example: CUDA 12.1 wheels):**
  ```powershell
  pip install torch torchvision --index-url https://download.pytorch.org/whl/cu121
  ```

Pick the correct command for your system from: https://pytorch.org/get-started/locally/

## 5. Install project dependencies

```powershell
pip install -r requirements.txt
```

Optional (NVIDIA GPU, faster attention):
```powershell
pip install xformers
```
Then set `project.enable_xformers: true` in `configs/config.yaml`.

## 6. Configure VS Code settings (recommended)

Create `.vscode/settings.json` in the project with:

```json
{
  "python.defaultInterpreterPath": "${workspaceFolder}\\.venv\\Scripts\\python.exe",
  "python.terminal.activateEnvironment": true,
  "python.analysis.extraPaths": [
    "${workspaceFolder}"
  ],
  "terminal.integrated.cwd": "${workspaceFolder}"
}
```

This ensures the terminal, imports, and Pylance resolve the `src/` package from the project root.

## 7. Configure datasets (optional)

Edit `configs/config.yaml`:
- `data.dataset_a.source_train_hr` / `source_val_hr` — e.g. DIV2K HR folders
- `data.dataset_b.source_test_hr` — e.g. Set5 / Set14 / Urban100
- `data.degradation.mode` — `bicubic` or `bsr`

Leave sources as `null` to use the built-in **synthetic** demo images (no download needed).

## 8. Run the pipeline (terminal)

Run from the project root (the VS Code terminal opens there by default):

```powershell
# 1) Prepare data
python scripts/prepare_data.py

# 2) Baseline evaluation
python scripts/baseline_eval.py --steps 20 50 100

# 3) Fine-tune (LoRA, VQ-VAE frozen)
python scripts/train_finetune.py --mode lora --epochs 10 --lr 1e-4

# 4) Cross-dataset benchmark (Baseline vs Fine-Tuned)
python scripts/evaluate_cross_dataset.py --checkpoint outputs/checkpoints/best --steps 20 50 100
```

### Quick smoke test (no real dataset)
```powershell
python scripts/prepare_data.py --num-train 2 --num-val 1 --num-test-b 1
python scripts/baseline_eval.py --steps 20 --num-samples 1
python scripts/train_finetune.py --epochs 1 --val-samples 1
python scripts/evaluate_cross_dataset.py --steps 20 --num-samples 1
```

## 9. Run / debug with VS Code (launch.json)

Create `.vscode/launch.json` for one-click Run/Debug (`F5`):

```json
{
  "version": "0.2.0",
  "configurations": [
    {
      "name": "Prepare Data",
      "type": "debugpy",
      "request": "launch",
      "program": "${workspaceFolder}/scripts/prepare_data.py",
      "args": ["--mode", "bicubic"],
      "cwd": "${workspaceFolder}",
      "console": "integratedTerminal",
      "justMyCode": true
    },
    {
      "name": "Baseline Eval",
      "type": "debugpy",
      "request": "launch",
      "program": "${workspaceFolder}/scripts/baseline_eval.py",
      "args": ["--steps", "20", "--num-samples", "1"],
      "cwd": "${workspaceFolder}",
      "console": "integratedTerminal",
      "justMyCode": true
    },
    {
      "name": "Fine-Tune (LoRA)",
      "type": "debugpy",
      "request": "launch",
      "program": "${workspaceFolder}/scripts/train_finetune.py",
      "args": ["--mode", "lora", "--epochs", "1", "--steps", "20", "--val-samples", "1"],
      "cwd": "${workspaceFolder}",
      "console": "integratedTerminal",
      "justMyCode": true
    },
    {
      "name": "Cross-Dataset Eval",
      "type": "debugpy",
      "request": "launch",
      "program": "${workspaceFolder}/scripts/evaluate_cross_dataset.py",
      "args": ["--steps", "20", "--num-samples", "1"],
      "cwd": "${workspaceFolder}",
      "console": "integratedTerminal",
      "justMyCode": true
    },
    {
      "name": "Streamlit App",
      "type": "debugpy",
      "request": "launch",
      "module": "streamlit",
      "args": ["run", "app.py"],
      "cwd": "${workspaceFolder}",
      "console": "integratedTerminal",
      "justMyCode": true
    }
  ]
}
```

Then pick a configuration from the **Run and Debug** panel and press `F5` (or `Ctrl+F5` to run without debugging).

## 10. Run the Streamlit UI

```powershell
streamlit run app.py
```

Open the URL shown in the terminal (usually http://localhost:8501).

## 11. Verify

```powershell
python -c "import torch, diffusers, lpips, streamlit; print('OK', torch.__version__)"
```

## Troubleshooting

- **`ModuleNotFoundError: No module named 'src'`** — run commands from the project root and make sure `"cwd": "${workspaceFolder}"` is set (or use the provided `launch.json`).
- **Wrong interpreter / packages not found** — `Ctrl+Shift+P` → *Python: Select Interpreter* → pick `.venv`. Confirm with `where python`.
- **PowerShell activation blocked** — run `Set-ExecutionPolicy -ExecutionPolicy RemoteSigned -Scope CurrentUser` once, then re-activate.
- **CUDA out of memory** — lower `--steps` (e.g. 20), use LoRA mode, reduce `hr_size` in `configs/config.yaml`, or run on CPU with small `--num-samples`.
- **Slow on CPU** — expected for diffusion; start with `--steps 20 --num-samples 1`.
- **Model download fails / offline** — allow the first-run download from Hugging Face, or pre-download `CompVis/ldm-super-resolution-4x-openimages` and set `project.hf_cache_dir` in `configs/config.yaml`.
- **Pylance import warnings** — ensure `python.analysis.extraPaths` includes `${workspaceFolder}` (see settings above) and the correct interpreter is selected.
