"""Builds Colab-only copies of the two notebooks in notebooks/colab/ (outputs cleared).
The experiment code is taken unchanged from the executed notebooks; only setup, download and loading cells differ."""
import nbformat as nbf
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / 'notebooks' / 'colab'
OUT.mkdir(exist_ok=True)

HOWTO = r"""
### How to run on Google Colab
1. **Runtime → Change runtime type → T4 GPU → Save**
2. **Runtime → Run all**. Allow Google Drive access when asked: results are saved to `MyDrive/tree-count-identification`, so nothing is lost if Colab disconnects. Running the notebook again continues from where it stopped.
3. The data is downloaded from Kaggle automatically. If the download fails, open the **🔑 Secrets** panel on the left, add `KAGGLE_USERNAME` and `KAGGLE_KEY` (from kaggle.com → Settings → API → Create New Token), switch on notebook access, and run again.
4. When the notebook finishes, the last cell downloads `results` and `figures` as a zip file.
"""

def setup_cell(pip, extra_imports, extra_cfg):
    return rf"""
# ---- Setup (Google Colab) ----
SAVE_TO_DRIVE = True        # False: keep everything in /content (lost when the runtime is closed)

import os, sys, json, random, re, time, shutil
!pip -q install {pip}
if SAVE_TO_DRIVE:
    from google.colab import drive
    drive.mount('/content/drive')
    ROOT = '/content/drive/MyDrive/tree-count-identification'
else:
    ROOT = '/content/tree-count-identification'
os.makedirs(ROOT, exist_ok=True); os.chdir(ROOT)
for d in ['results', 'figures', 'runs', 'features']:
    os.makedirs(d, exist_ok=True)

import numpy as np, pandas as pd, matplotlib.pyplot as plt, torch
from pathlib import Path
{extra_imports}
SEED = 42
random.seed(SEED); np.random.seed(SEED); torch.manual_seed(SEED)
if torch.cuda.is_available():
    print('GPU:', torch.cuda.get_device_name(0))
else:
    print('WARNING: no GPU. Runtime -> Change runtime type -> T4 GPU, then run again (on CPU this takes many hours).')
{extra_cfg}
print('ROOT =', ROOT, '| torch', torch.__version__)
"""

KAGGLE = r"""
def kaggle_download(ref):
    import kagglehub
    try:
        return Path(kagglehub.dataset_download(ref))
    except Exception as e:
        print('Download without a key failed (%s). Trying the Kaggle key from Colab Secrets...' % type(e).__name__)
        from google.colab import userdata
        os.environ['KAGGLE_USERNAME'] = userdata.get('KAGGLE_USERNAME')
        os.environ['KAGGLE_KEY'] = userdata.get('KAGGLE_KEY')
        return Path(kagglehub.dataset_download(ref))
"""

DOWNLOAD = r"""
# ---- Download results and figures as one zip file ----
import zipfile
zp = '/content/{name}.zip'
with zipfile.ZipFile(zp, 'w', zipfile.ZIP_DEFLATED) as z:
    for d in ['results', 'figures']:
        for f in Path(d).glob('*'):
            z.write(f, f'{{d}}/{{f.name}}')
print('zip:', zp, '| also saved in', ROOT)
from google.colab import files
files.download(zp)
"""

def find(cells, text):
    hits = [i for i, c in enumerate(cells) if c.cell_type == 'code' and text in c.source]
    assert len(hits) == 1, (text, hits)
    return hits[0]

def build(src, dst, setup, data_cell_marker, data_code, replace=(), zipname='results'):
    nb = nbf.read(ROOT / 'notebooks' / 'local' / src, 4)
    for c in nb.cells:
        if c.cell_type == 'code':
            c.outputs, c.execution_count = [], None
    cells = nb.cells
    cells[find(cells, "IN_COLAB = 'google.colab'")].source = setup.strip()
    cells[find(cells, data_cell_marker)].source = data_code.strip()
    for marker, new in replace:
        cells[find(cells, marker)].source = new.strip()
    cells.insert(1, nbf.v4.new_markdown_cell(HOWTO.strip()))
    cells.append(nbf.v4.new_markdown_cell('## Download the results'))
    cells.append(nbf.v4.new_code_cell(DOWNLOAD.format(name=zipname).strip()))
    for c in cells:
        assert 'D:/Project' not in c.source and 'IN_COLAB' not in c.source, c.source[:200]
    nb.metadata = {'colab': {'provenance': [], 'gpuType': 'T4', 'name': dst}, 'accelerator': 'GPU',
                   'kernelspec': {'name': 'python3', 'display_name': 'Python 3'},
                   'language_info': {'name': 'python'}}
    nbf.validate(nb)
    nbf.write(nb, OUT / dst)
    print('wrote', OUT / dst, '|', len(cells), 'cells')

# ---------------- Part A: counting ----------------
build('01_tree_counting.ipynb', '01_tree_counting_colab.ipynb',
      setup_cell('ultralytics kagglehub', 'import cv2\nfrom ultralytics import YOLO\n',
                 "DEVICE = 0 if torch.cuda.is_available() else 'cpu'\n"
                 "EPOCHS_MAIN = 50      # official split (same as the paper)\n"
                 "EPOCHS_CV = 25        # each fold of the leakage experiment (same as the paper)\n"
                 "IMGSZ, BATCH, MAX_DET = 640, 8, 1000\n"
                 "RUNS = Path(ROOT) / 'runs'\n"),
      "kagglehub.dataset_download('mskorski/tree-counting-image-dataset')",
      "# ---- Data download from Kaggle ----\n" + KAGGLE + "\nDATA = kaggle_download('mskorski/tree-counting-image-dataset')\n"
      "assert (DATA / 'train' / 'images').exists(), list(DATA.iterdir())\nprint('DATA =', DATA)",
      zipname='tree_counting_results')

# ---------------- Part B: species ----------------
EXTRACT = r"""
BACKBONES = {'effnet_b0': dict(name='efficientnet_b0.ra_in1k', kw={}),
             'dinov2_vits14': dict(name='vit_small_patch14_dinov2.lvd142m', kw=dict(img_size=224))}

def load_img(p, size=256):
    im = Image.open(p); im.draft('RGB', (size * 2, size * 2))     # fast JPEG decode
    return im.convert('RGB')

class Imgs(torch.utils.data.Dataset):
    def __init__(self, paths, tf): self.paths, self.tf = paths, tf
    def __len__(self): return len(self.paths)
    def __getitem__(self, i): return self.tf(load_img(self.paths[i]))

def extract(key, paths, bs=64):
    fn = Path('features') / f'{key}.npy'
    if fn.exists():
        return np.load(fn)
    cfg = BACKBONES[key]
    m = timm.create_model(cfg['name'], pretrained=True, num_classes=0, **cfg['kw']).eval().to(DEV)
    dc = timm.data.resolve_data_config({}, model=m); dc['input_size'] = (3, 224, 224); dc['crop_pct'] = 1.0
    tf = timm.data.create_transform(**dc)
    part = Path('features') / f'{key}.part.npy'                    # partial features: an interrupted run continues from here
    feats = [np.load(part)] if part.exists() else []
    start = len(feats[0]) if feats else 0
    dl = torch.utils.data.DataLoader(Imgs(paths[start:], tf), batch_size=bs, num_workers=2, shuffle=False)
    t0 = time.time()
    with torch.inference_mode():
        for b, x in enumerate(dl):
            feats.append(m(x.to(DEV)).float().cpu().numpy())
            if b % 50 == 49:
                np.save(part, np.concatenate(feats))
                print(f'{key}: {sum(len(f) for f in feats)}/{len(paths)}  {(time.time() - t0) / 60:.1f} min', flush=True)
    F = np.concatenate(feats).astype(np.float32); np.save(fn, F); part.unlink(missing_ok=True)
    print(key, F.shape, 'in %.1f min' % ((time.time() - t0) / 60))
    return F

FEATS = {k: extract(k, idx.path.tolist()) for k in BACKBONES}
"""

nb2 = nbf.read(ROOT / 'notebooks' / 'local' / '02_tree_species_identification.ipynb', 4)
data_src = next(c.source for c in nb2.cells if c.cell_type == 'code' and "kagglehub.dataset_download('xhlulu/leafsnap-dataset')" in c.source)
head, rest = data_src.split("idx = pd.read_csv(LS / 'leafsnap-dataset-images.txt'", 1)
species_data = ("# ---- Data download from Kaggle (about 0.9 GB) ----\n" + KAGGLE +
                "\nLS = kaggle_download('xhlulu/leafsnap-dataset')\n"
                "assert (LS / 'leafsnap-dataset-images.txt').exists(), list(LS.iterdir())\n"
                "idx = pd.read_csv(LS / 'leafsnap-dataset-images.txt'" + rest)

build('02_tree_species_identification.ipynb', '02_tree_species_identification_colab.ipynb',
      setup_cell('timm kagglehub', 'import timm\nfrom PIL import Image\n'
                 'from sklearn.model_selection import StratifiedKFold, StratifiedGroupKFold\nfrom sklearn.metrics import f1_score\n',
                 "DEV = 'cuda' if torch.cuda.is_available() else 'cpu'\n"),
      "kagglehub.dataset_download('xhlulu/leafsnap-dataset')", species_data,
      replace=[("FEATS = {k: extract(k, idx.path.tolist()) for k in BACKBONES}", EXTRACT)],
      zipname='tree_species_results')
