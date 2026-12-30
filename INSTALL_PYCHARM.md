# Install & Run in PyCharm (Windows)

This guide walks you through opening and running the **LDM-SR Super-Resolution & Image Restoration Tool** in **PyCharm** on Windows.

## Prerequisites

- **Python 3.10+** installed (project tested on Python 3.14)
- **PyCharm** (Community or Professional)
- **Git** (optional, for cloning)
- ~2 GB free disk space for pretrained model weights (downloaded on first run)
- (Recommended) NVIDIA GPU with a CUDA-compatible PyTorch build

## 1. Get the project

**Option A — Clone from GitHub (recommended):**
```powershell
git clone https://github.com/AungPyaeSoneUCS/Super-Resolution-Image-Restoration-Tool.git
```

**Option B — Use an existing local folder:**  
Use your project folder, e.g. `C:\Users\ASUS\Desktop\CV\SuperResolutionImageRestorationTool`.

## 2. Open the project in PyCharm

1. Open PyCharm.
2. Click **File → Open...**
3. Select the project folder (`Super-Resolution-Image-Restoration-Tool`) and click **OK**.
4. If prompted, choose **Trust Project**.

## 3. Create a Python interpreter (virtual environment)

1. Go to **File → Settings → Project: Super-Resolution-Image-Restoration-Tool → Python Interpreter**.
2. Click **Add Interpreter → Add Local Interpreter...**
3. Select **Virtualenv Environment** → **New**.
   - **Location:** `<project>\.venv`
   - **Base interpreter:** your Python 3.10+ installation
4. Click **OK** and wait for PyCharm to create the environment.

> Tip: Make sure the new `.venv` interpreter is selected for the project.

## 4. Install PyTorch (match your hardware)

Open the PyCharm **Terminal** (bottom panel). Confirm it shows `(.venv)`, then install PyTorch first.

- **CPU only:**
  ```powershell
  pip install torch torchvision --index-url https://download.pytorch.org/whl/cpu
  ```
- **NVIDIA CUDA (example: CUDA 12.1 wheels):**
  ```powershell
  pip install torch torchvision --index-url https://download.pytorch.org/whl/cu121
  ```

Use the official selector for your exact setup: https://pytorch.org/get-started/locally/

## 5. Install project dependencies

In the PyCharm Terminal:

```powershell
pip install -r requirements.txt
```

Optional (NVIDIA GPU, faster attention):
```powershell
pip install xformers
```
Then set `project.enable_xformers: true` in `configs/config.yaml`.

## 6. Mark the project root (important)

So imports like `from src.model import ...` resolve correctly:

1. In the **Project** tool window, right-click the project root folder.
2. Select **Mark Directory as → Sources Root** (if not already).

Also ensure run configurations use the project root as the working directory (see below).

## 7. Configure datasets (optional)

Edit `configs/config.yaml`:
- Set `data.dataset_a.source_train_hr` / `source_val_hr` to your HR folders (e.g., DIV2K). 
- Set `data.dataset_b.source_test_hr` to your test set (e.g., Set14 / Urban100).
- Leave them `null` to use the built-in **synthetic** demo images (works out of the box).

## 8. Run the pipeline (Run Configurations)

Create run configurations via **Run → Edit Configurations... → + → Python**:

| Name | Script | Script parameters | Working directory |
|---|---|---|---|
| Prepare Data | `scripts/prepare_data.py` | *(empty, or)* `--mode bicubic` | `$ProjectFileDir$` |
| Baseline Eval | `scripts/baseline_eval.py` | `--steps 20 --num-samples 1` | `$ProjectFileDir$` |
| Fine-Tune (LoRA) | `scripts/train_finetune.py` | `--epochs 1 --steps 20 --val-samples 1` | `$ProjectFileDir$` |
| Cross-Dataset Eval | `scripts/evaluate_cross_dataset.py` | `--steps 20 --num-samples 1` | `$ProjectFileDir$` |

For each configuration:
- **Python interpreter:** the project `.venv`
- **Working directory:** `$ProjectFileDir$` (project root)

Then run them in order from the Run menu.

### Quick smoke test (Terminal)
```powershell
python scripts/prepare_data.py --num-train 2 --num-val 1 --num-test-b 1
python scripts/baseline_eval.py --steps 20 --num-samples 1
python scripts/train_finetune.py --epochs 1 --val-samples 1
python scripts/evaluate_cross_dataset.py --steps 20 --num-samples 1
```

## 9. Run the Streamlit UI in PyCharm

**Option A — Terminal (simplest):**
```powershell
streamlit run app.py
```
Open the URL shown (usually http://localhost:8501).

**Option B — Run Configuration:**
1. **Run → Edit Configurations... → + → Python** (or *Shell Script*).
2. For a Python config: set **Module name** to `streamlit` (instead of Script path) and **Parameters** to `run app.py`, working directory `$ProjectFileDir$`.
3. Or use a Shell Script config with: `streamlit run app.py`.

## 10. Verify

```powershell
python -c "import torch, diffusers, lpips, streamlit; print('OK')"
```

## Troubleshooting

- **`ModuleNotFoundError: No module named 'src'`** — set Working directory to the project root (`$ProjectFileDir$`) and/or mark the root as *Sources Root*.
- **CUDA out of memory** — use `--steps 20`, smaller `hr_size` in `configs/config.yaml`, or LoRA mode (`--mode lora`). On CPU, keep `--num-samples` small.
- **Slow on CPU** — expected for diffusion models. Start with `--steps 20 --num-samples 1`.
- **Model download fails / offline** — ensure internet access for the first run, or pre-download `CompVis/ldm-super-resolution-4x-openimages` and set `project.hf_cache_dir` in `configs/config.yaml`.
- **`KMP_DUPLICATE_LIB_OK` / OpenMP warning on Windows** — handled in `src/__init__.py`; if you see it in a custom script, set the env var `KMP_DUPLICATE_LIB_OK=TRUE`.
- **PyCharm uses the wrong interpreter** — recheck **Settings → Python Interpreter** and the interpreter selected in your Run Configuration.
