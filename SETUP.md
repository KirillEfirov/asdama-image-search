# Setup guide

Installing takes about 10 minutes, most of it downloading.

## What you need

- **Python 3.11 or newer** (developed and tested on 3.11)
- **Git**
- About **3 GB of free disk space** (more with an NVIDIA GPU build)
- An internet connection for the installation and the first run

A graphics card is not required. Wildberries access and API keys are not
required either: the catalog is included in the repository.

Check your Python version:

```bash
python3 --version     # Windows: py --version
```

If it is older than 3.11, install a newer one from
[python.org](https://www.python.org/downloads/).

## 1. Download the project

```bash
git clone https://github.com/KirillEfirov/asdama-image-search.git
cd asdama-image-search
```

## 2. Create a virtual environment

**Linux / macOS**

```bash
python3.11 -m venv .venv
source .venv/bin/activate
```

**Windows (PowerShell)**

```powershell
py -3.11 -m venv .venv
.venv\Scripts\Activate.ps1
```

`(.venv)` appears at the start of the command line. Activate the environment
again each time you open a new terminal.

## 3. Install PyTorch

Choose one option.

**No NVIDIA graphics card, or not sure** (Linux, Windows):

```bash
pip install torch==2.16.0 torchvision==0.29.2 --index-url https://download.pytorch.org/whl/cpu
```

**NVIDIA graphics card** (Linux, Windows; needs a driver that supports CUDA 13.2):

```bash
pip install torch==2.16.0 torchvision==0.29.2 --index-url https://download.pytorch.org/whl/cu132
```

**macOS:** skip this step, the next one installs PyTorch.

## 4. Install the other packages

```bash
pip install -r requirements.txt
```

## 5. Build the search index

This is needed once. It downloads the DINOv2 model (about 90 MB) and processes
the catalog photos: about 2 minutes on a CPU, a few seconds on a GPU.

```bash
python scripts/build_index.py
```

It should end with `Products: 115, photos: 345`.

## 6. Start the application

```bash
streamlit run app.py
```

The browser opens at <http://localhost:8501>. Press `Ctrl+C` in the terminal to
stop the application.

## 7. Check that it works

Click one of the example photos on the left, or upload your own photo of an
ASDAMA toy.

You can also run the automated tests:

```bash
python -m pytest
```

## Optional: your own example photos

The one-click examples in the interface are the images in `data/demo_photos/`.
Add your own JPG, PNG or WebP photos there and reload the page.

## Problems

| Problem | Solution |
|---|---|
| `Индекс каталога недоступен` in the browser | Run `python scripts/build_index.py`, then restart the application |
| `No matching distribution found` for torch or numpy | Python is older than 3.11, or the computer is an Intel Mac, which current PyTorch does not support |
| `ModuleNotFoundError` | Activate the virtual environment (step 2) and repeat steps 3 and 4 |
| PowerShell refuses to run `Activate.ps1` | Run `Set-ExecutionPolicy -Scope Process RemoteSigned`, then activate again |
| `CUDA out of memory` or other GPU errors | Use the CPU: `ASDAMA_DEVICE=cpu streamlit run app.py`. In PowerShell: `$env:ASDAMA_DEVICE="cpu"`, then `streamlit run app.py` |
| Port 8501 is already in use | `streamlit run app.py --server.port 8502` |
| The model download fails | Check access to github.com and dl.fbaipublicfiles.com, then repeat step 5 |
| Warnings about xFormers | Harmless, ignore them |

## Update to a new version

```bash
git pull
pip install -r requirements.txt
python scripts/build_index.py
```
