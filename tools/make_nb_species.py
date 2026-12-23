"""Generates notebooks/02_tree_species_identification.ipynb (Colab-ready)."""
import nbformat as nbf
from pathlib import Path

nb = nbf.v4.new_notebook()
C = []
md = lambda s: C.append(nbf.v4.new_markdown_cell(s.strip()))
code = lambda s: C.append(nbf.v4.new_code_cell(s.strip()))

md(r"""
# Part B: Tree Species Identification from Leaf Images (LeafSnap, 185 species)

**Paper:** *Counting and Identifying Trees with Deep Learning: A Leakage-Aware Benchmark on Public Kaggle Data*

Dataset: Kaggle [`xhlulu/leafsnap-dataset`](https://www.kaggle.com/datasets/xhlulu/leafsnap-dataset) (Kumar et al., ECCV 2012): 185 tree species of the north-eastern USA.
* **lab**: 23,147 high-quality photos of pressed leaves (≈4 photos per leaf, several leaves per specimen)
* **field**: 7,719 smartphone photos taken outdoors

Protocol: frozen pretrained backbones (EfficientNet-B0 trained on ImageNet; DINOv2 ViT-S/14, self-supervised) + a linear softmax probe.
This runs on a CPU. On Colab a GPU makes feature extraction take about 5 minutes.

Experiments
* **B1**: field → field (5-fold stratified CV)
* **B2**: lab → field (domain shift: train on herbarium-style photos, test on smartphone photos)
* **B3**: lab + field → field (does lab data help?)
* **B4**: leakage inside lab data: random-image vs leaf-grouped vs specimen-grouped splits
* **B5**: near-duplicate audit of the field split
""")

code(r"""
import os, sys, json, random, time
IN_COLAB = 'google.colab' in sys.modules
if IN_COLAB:
    !pip -q install timm kagglehub
ROOT = '/content/tree-count-identification' if IN_COLAB else 'D:/Project/tree-count-identification'
os.makedirs(ROOT, exist_ok=True); os.chdir(ROOT)
for d in ['results', 'figures', 'features']:
    os.makedirs(d, exist_ok=True)

import numpy as np, pandas as pd, matplotlib.pyplot as plt, torch, timm
from pathlib import Path
from PIL import Image
from sklearn.model_selection import StratifiedKFold, StratifiedGroupKFold
from sklearn.metrics import f1_score

SEED = 42
random.seed(SEED); np.random.seed(SEED); torch.manual_seed(SEED)
DEV = 'cuda' if torch.cuda.is_available() else 'cpu'
print('Colab:', IN_COLAB, '| device:', DEV, '| timm', timm.__version__)
""")

code(r"""
LOCAL = Path(ROOT) / 'data' / 'leafsnap'
if (LOCAL / 'leafsnap-dataset-images.txt').exists():
    LS = LOCAL
else:
    import kagglehub
    LS = Path(kagglehub.dataset_download('xhlulu/leafsnap-dataset'))
idx = pd.read_csv(LS / 'leafsnap-dataset-images.txt', sep='\t')
idx['path'] = [str(LS / 'leafsnap-dataset' / p) for p in idx.image_path]
stem = idx.image_path.str.split('/').str[-1].str.replace('.jpg', '', regex=False)
idx['specimen'] = np.where(idx.source == 'lab', stem.str.extract(r'^([a-z]+\d+)')[0], None)
idx['leaf'] = np.where(idx.source == 'lab', stem.str.extract(r'^([a-z]+\d+-\d+)')[0], None)
N_LAB_RAW = int((idx.source == 'lab').sum())
# CPU budget: keep the first 2 photos of every lab leaf (all leaves, specimens and species are kept;
# 2 photos per leaf are enough to measure same-leaf leakage). Fixed for reproducibility.
LAB_PHOTOS_PER_LEAF = 2
idx = idx.sort_values('image_path')
rank = idx.groupby('leaf').cumcount()
idx = idx[(idx.source == 'field') | (rank < LAB_PHOTOS_PER_LEAF)].reset_index(drop=True)
species = sorted(idx.species.unique()); sp2i = {s: i for i, s in enumerate(species)}
idx['y'] = idx.species.map(sp2i)
assert all(Path(p).exists() for p in idx.path.sample(200, random_state=0))

lab, field = idx[idx.source == 'lab'], idx[idx.source == 'field']
stats = dict(n_lab_raw=N_LAB_RAW, lab_photos_per_leaf_kept=LAB_PHOTOS_PER_LEAF,
             n_images=len(idx), n_species=len(species), n_lab=len(lab), n_field=len(field),
             lab_leaves=int(lab.leaf.nunique()), lab_specimens=int(lab.specimen.nunique()),
             photos_per_leaf=lab.groupby('leaf').size().value_counts().to_dict(),
             species_with_field=int(field.species.nunique()),
             field_per_species=field.groupby('species').size().describe().round(1).to_dict(),
             specimens_per_species=lab.groupby('species').specimen.nunique().describe().round(2).to_dict())
stats['photos_per_leaf'] = {int(k): int(v) for k, v in stats['photos_per_leaf'].items()}
print(json.dumps(stats, indent=1))
json.dump(stats, open('results/species_dataset_stats.json', 'w'), indent=2)
""")

code(r"""
# Figure: the same species in lab vs field conditions
show = ['Acer rubrum', 'Quercus alba', 'Ginkgo biloba', 'Pinus strobus']
fig, ax = plt.subplots(2, 4, figsize=(11, 5.6))
for j, s in enumerate(show):
    for i, src in enumerate(['lab', 'field']):
        p = idx[(idx.species == s) & (idx.source == src)].path.iloc[0]
        ax[i, j].imshow(Image.open(p).convert('RGB')); ax[i, j].axis('off')
        ax[i, j].set_title(f'{s}\n({src})', fontsize=9, style='italic')
plt.tight_layout(); plt.savefig('figures/fig_species_examples.png', dpi=200); plt.show()
""")

md("## Feature extraction (cached in `features/`)")
code(r"""
BACKBONES = {'effnet_b0': dict(name='efficientnet_b0.ra_in1k', kw={}),
             'dinov2_vits14': dict(name='vit_small_patch14_dinov2.lvd142m', kw=dict(img_size=224))}

def load_img(p, size=256):
    im = Image.open(p); im.draft('RGB', (size * 2, size * 2))     # fast JPEG decode
    return im.convert('RGB')

def extract(key, paths, bs=32):
    fn = Path('features') / f'{key}.npy'
    if fn.exists():
        return np.load(fn)
    cfg = BACKBONES[key]
    m = timm.create_model(cfg['name'], pretrained=True, num_classes=0, **cfg['kw']).eval().to(DEV)
    dc = timm.data.resolve_data_config({}, model=m); dc['input_size'] = (3, 224, 224); dc['crop_pct'] = 1.0
    tf = timm.data.create_transform(**dc)
    part = Path('features') / f'{key}.part.npy'                    # partial features: an interrupted run continues from here
    feats, t0 = ([np.load(part)] if part.exists() else []), time.time()
    start = len(feats[0]) if feats else 0
    with torch.inference_mode():
        for i in range(start, len(paths), bs):
            x = torch.stack([tf(load_img(p)) for p in paths[i:i + bs]]).to(DEV)
            feats.append(m(x).float().cpu().numpy())
            if (i // bs) % 50 == 49:
                np.save(part, np.concatenate(feats))
                print(f'{key}: {i + len(x)}/{len(paths)}  {(time.time() - t0) / 60:.1f} min', flush=True)
    F = np.concatenate(feats).astype(np.float32); np.save(fn, F); part.unlink(missing_ok=True)
    print(key, F.shape, 'in %.1f min' % ((time.time() - t0) / 60))
    return F

FEATS = {k: extract(k, idx.path.tolist()) for k in BACKBONES}
""")

md("## Linear probe and metrics")
code(r"""
def fit_probe(X, y, n_cls=len(species), wd=1e-4, iters=300):
    # Multinomial logistic regression: full-batch L-BFGS on standardised features
    mu, sd = X.mean(0), X.std(0) + 1e-6
    Xt = torch.tensor((X - mu) / sd); yt = torch.tensor(y)
    torch.manual_seed(SEED)
    lin = torch.nn.Linear(X.shape[1], n_cls)
    opt = torch.optim.LBFGS(lin.parameters(), lr=1, max_iter=iters, history_size=20, line_search_fn='strong_wolfe')
    def closure():
        opt.zero_grad()
        loss = torch.nn.functional.cross_entropy(lin(Xt), yt) + wd * (lin.weight ** 2).sum()
        loss.backward(); return loss
    opt.step(closure)
    return lambda Z: lin(torch.tensor((Z - mu) / sd)).detach().numpy()

def metrics(logits, y):
    top5 = np.argsort(-logits, 1)[:, :5]; pred = top5[:, 0]
    return dict(top1=float((pred == y).mean()), top5=float((top5 == y[:, None]).any(1).mean()),
                macro_f1=float(f1_score(y, pred, average='macro', labels=np.unique(y))), n_test=int(len(y)))

def run_cv(F, tr_te_pairs, extra_train=None):
    out = []
    for tr, te in tr_te_pairs:
        Xtr, ytr = F[tr], idx.y.values[tr]
        if extra_train is not None:
            Xtr = np.concatenate([Xtr, F[extra_train]]); ytr = np.concatenate([ytr, idx.y.values[extra_train]])
        out.append(metrics(fit_probe(Xtr, ytr)(F[te]), idx.y.values[te]))
    return out

def summarise(folds):
    return {k: [float(np.mean([f[k] for f in folds])), float(np.std([f[k] for f in folds]))] for k in ['top1', 'top5', 'macro_f1']}
""")

md("## B1 / B3: field → field and lab + field → field (5-fold CV over field images)")
code(r"""
fi = np.where(idx.source == 'field')[0]; li = np.where(idx.source == 'lab')[0]
ok = idx.iloc[fi].groupby('species').size(); ok = ok[ok >= 5].index      # species with >= 5 field photos
fi5 = fi[np.isin(idx.species.values[fi], ok)]
skf = StratifiedKFold(5, shuffle=True, random_state=SEED)
field_folds = [(fi5[a], fi5[b]) for a, b in skf.split(fi5, idx.y.values[fi5])]

RES = {}
for k, F in FEATS.items():
    t0 = time.time()
    RES[f'B1_field_to_field/{k}'] = run_cv(F, field_folds)
    RES[f'B3_lab+field_to_field/{k}'] = run_cv(F, field_folds, extra_train=li)
    print(k, 'B1', summarise(RES[f'B1_field_to_field/{k}']), '| B3', summarise(RES[f'B3_lab+field_to_field/{k}']),
          '| %.1f min' % ((time.time() - t0) / 60))
print('field images used:', len(fi5), 'species:', len(ok))
""")

md("## B2: lab → field (domain shift)")
code(r"""
for k, F in FEATS.items():
    RES[f'B2_lab_to_field/{k}'] = [metrics(fit_probe(F[li], idx.y.values[li])(F[fi5]), idx.y.values[fi5])]
    print(k, RES[f'B2_lab_to_field/{k}'][0])
""")

md(r"""
## B4: leakage inside the lab images

Every lab leaf is photographed about 4 times, and each specimen contributes several leaves. We compare three 3-fold protocols on the same images
(species with ≥3 specimens, so that every species can appear in every training fold):
* **random-image**: photos of one leaf can be in both train and test
* **leaf-grouped**: all photos of a leaf stay in one fold
* **specimen-grouped**: all leaves of a specimen (tree) stay in one fold
""")
code(r"""
nspec = idx.iloc[li].groupby('species').specimen.nunique()
keep = nspec[nspec >= 3].index
L = li[np.isin(idx.species.values[li], keep)]
yL = idx.y.values[L]
protocols = {
    'random_image': StratifiedKFold(3, shuffle=True, random_state=SEED).split(L, yL),
    'leaf_grouped': StratifiedGroupKFold(3, shuffle=True, random_state=SEED).split(L, yL, idx.leaf.values[L]),
    'specimen_grouped': StratifiedGroupKFold(3, shuffle=True, random_state=SEED).split(L, yL, idx.specimen.values[L]),
}
protocols = {p: [(L[a], L[b]) for a, b in s] for p, s in protocols.items()}
for p, fl in protocols.items():   # sanity: how many test photos share a leaf / specimen with training?
    tr, te = fl[0]
    print(p, '| fold0 test photos whose leaf is in train: %.1f%%, specimen in train: %.1f%%' % (
        100 * np.isin(idx.leaf.values[te], idx.leaf.values[tr]).mean(), 100 * np.isin(idx.specimen.values[te], idx.specimen.values[tr]).mean()))
for k, F in FEATS.items():
    for p, fl in protocols.items():
        RES[f'B4_lab_{p}/{k}'] = run_cv(F, fl)
        print(k, p, summarise(RES[f'B4_lab_{p}/{k}']))
print('B4 images:', len(L), 'species:', len(keep))
""")

md("## B5: near-duplicate audit of the field split (DINOv2 cosine similarity)")
code(r"""
F = FEATS['dinov2_vits14']; Fn = F / np.linalg.norm(F, axis=1, keepdims=True)
probe_logits = {}
rows = []
for f, (tr, te) in enumerate(field_folds):
    sim = (Fn[te] @ Fn[tr].T); j = sim.argmax(1); s = sim.max(1)
    pred = fit_probe(F[tr], idx.y.values[tr])(F[te]).argmax(1)
    for a in range(len(te)):
        rows.append(dict(fold=f, max_sim=float(s[a]), nn_same_species=bool(idx.y.values[tr][j[a]] == idx.y.values[te][a]),
                         correct=bool(pred[a] == idx.y.values[te][a])))
nd = pd.DataFrame(rows)
nd['bin'] = pd.cut(nd.max_sim, [0, 0.8, 0.9, 0.95, 1.01], labels=['<0.80', '0.80-0.90', '0.90-0.95', '>=0.95'])
tab = nd.groupby('bin', observed=False).agg(n=('correct', 'size'), probe_acc=('correct', 'mean'), nn_acc=('nn_same_species', 'mean')).round(3)
print(tab)
dup = dict(frac_ge_095=float((nd.max_sim >= 0.95).mean()), frac_ge_090=float((nd.max_sim >= 0.90).mean()),
           table=tab.reset_index().astype({'bin': str}).to_dict('records'))
print(dup)
""")

code(r"""
summary = {k: summarise(v) for k, v in RES.items()}
tbl = pd.DataFrame({k: {m: f'{v[m][0]*100:.1f} ± {v[m][1]*100:.1f}' for m in v} for k, v in summary.items()}).T
print(tbl)
json.dump(dict(summary=summary, folds=RES, near_duplicates=dup, n_field_used=int(len(fi5)), n_field_species=int(len(ok)),
               n_lab_B4=int(len(L)), n_species_B4=int(len(keep))),
          open('results/species_results.json', 'w'), indent=2)

fig, ax = plt.subplots(1, 2, figsize=(11, 3.8))
labels = ['B1\nfield→field', 'B2\nlab→field', 'B3\nlab+field→field']
keys = ['B1_field_to_field', 'B2_lab_to_field', 'B3_lab+field_to_field']
for o, (k, c) in enumerate([('effnet_b0', '#90a4ae'), ('dinov2_vits14', '#2e7d32')]):
    ax[0].bar(np.arange(3) + o * 0.38, [summary[f'{x}/{k}']['top1'][0] * 100 for x in keys], 0.38,
              yerr=[summary[f'{x}/{k}']['top1'][1] * 100 for x in keys], capsize=3, color=c, label=k)
    p4 = ['random_image', 'leaf_grouped', 'specimen_grouped']
    ax[1].bar(np.arange(3) + o * 0.38, [summary[f'B4_lab_{p}/{k}']['top1'][0] * 100 for p in p4], 0.38,
              yerr=[summary[f'B4_lab_{p}/{k}']['top1'][1] * 100 for p in p4], capsize=3, color=c, label=k)
ax[0].set_xticks(np.arange(3) + 0.19, labels); ax[0].set_ylabel('Top-1 accuracy (%)'); ax[0].set_title('Field evaluation')
ax[1].set_xticks(np.arange(3) + 0.19, ['random\nimage', 'leaf\ngrouped', 'specimen\ngrouped']); ax[1].set_title('Lab split protocols (B4)')
ax[0].legend(fontsize=8); ax[0].set_ylim(0, 100); ax[1].set_ylim(0, 100)
plt.tight_layout(); plt.savefig('figures/fig_species_results.png', dpi=200); plt.show()
""")

nb['cells'] = C
nb['metadata'] = {'colab': {'provenance': []}, 'accelerator': 'GPU',
                  'kernelspec': {'name': 'python3', 'display_name': 'Python 3'}}
out = Path(__file__).resolve().parents[1] / 'notebooks' / 'local' / '02_tree_species_identification.ipynb'
nbf.write(nb, out)
print('wrote', out)
