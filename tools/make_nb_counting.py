"""Generates notebooks/01_tree_counting.ipynb (Colab-ready)."""
import nbformat as nbf
from pathlib import Path

nb = nbf.v4.new_notebook()
C = []
md = lambda s: C.append(nbf.v4.new_markdown_cell(s.strip()))
code = lambda s: C.append(nbf.v4.new_code_cell(s.strip()))

md(r"""
# Part A: Tree Counting from Aerial Imagery (YOLO11n)

**Paper:** *Counting and Identifying Trees with Deep Learning: A Leakage-Aware Benchmark on Public Kaggle Data*

Dataset: Kaggle [`mskorski/tree-counting-image-dataset`](https://www.kaggle.com/datasets/mskorski/tree-counting-image-dataset) (Roboflow export, CC BY 4.0): 91 aerial tiles of 640×640 px with one class (`tree`), in YOLO format.

Contents
1. Data audit: site structure of the official split, plus the **red annotation dots burned into every image**
2. Cleaning: dots removed by inpainting, giving a cleaned copy of the dataset
3. Baselines: mean count, and counting the red dots (no learning)
4. YOLO11n trained on the original (marked) images, tested on marked **and** cleaned images
5. YOLO11n trained and tested on cleaned images
6. Leakage experiment on cleaned images: random-tile vs site-grouped 3-fold CV
7. Decoy test: do the models detect trees or annotation residue?

> Colab: `Runtime → Change runtime type → GPU`, then `Run all`. Results go to `results/`, figures to `figures/`.
> Interrupted runs resume automatically from `runs/<name>/weights/last.pt`.
""")

code(r"""
# ---- Setup (works on Google Colab and locally) ----
import os, sys, json, random, re, time, shutil
IN_COLAB = 'google.colab' in sys.modules
if IN_COLAB:
    !pip -q install ultralytics kagglehub
ROOT = '/content/tree-count-identification' if IN_COLAB else 'D:/Project/tree-count-identification'
os.makedirs(ROOT, exist_ok=True); os.chdir(ROOT)
for d in ['results', 'figures', 'runs']:
    os.makedirs(d, exist_ok=True)

import numpy as np, pandas as pd, matplotlib.pyplot as plt, torch, cv2
from pathlib import Path
from ultralytics import YOLO

SEED = 42
random.seed(SEED); np.random.seed(SEED); torch.manual_seed(SEED)
DEVICE = 0 if torch.cuda.is_available() else 'cpu'
EPOCHS_MAIN = 50      # official split
EPOCHS_CV = 25        # each fold of the leakage experiment (kept small for CPU)
IMGSZ, BATCH, MAX_DET = 640, 8, 1000
RUNS = Path(ROOT) / 'runs'
print('Colab:', IN_COLAB, '| device:', DEVICE, '| torch', torch.__version__)
""")

code(r"""
# ---- Data download ----
LOCAL = Path(ROOT) / 'data' / 'raw'
if (LOCAL / 'train' / 'images').exists():
    DATA = LOCAL
else:
    import kagglehub
    DATA = Path(kagglehub.dataset_download('mskorski/tree-counting-image-dataset'))
print('DATA =', DATA)
""")

md("## 1. Dataset audit: split structure")
code(r"""
# File names encode the source site and the map-tile coordinates, e.g. bp_262118_4_174541_4_19_jpg...
rows = []
for split in ['train', 'valid', 'test']:
    for img in sorted((DATA / split / 'images').glob('*')):
        stem = img.stem.split('.rf.')[0]
        m = re.match(r'([a-z]+)_(\d+)_\d+_(\d+)_\d+_(\d+)', stem)
        lab = DATA / split / 'labels' / (img.stem + '.txt')
        boxes = np.loadtxt(lab, ndmin=2) if lab.stat().st_size else np.zeros((0, 5))
        rows.append(dict(split=split, image=str(img), label=str(lab), site=m.group(1),
                         tile_x=int(m.group(2)), tile_y=int(m.group(3)), count=len(boxes),
                         mean_box_w=float(boxes[:, 3].mean() * 640) if len(boxes) else np.nan,
                         mean_box_h=float(boxes[:, 4].mean() * 640) if len(boxes) else np.nan))
df = pd.DataFrame(rows)

summary = df.groupby('split').agg(images=('image', 'size'), trees=('count', 'sum'),
                                  mean=('count', 'mean'), std=('count', 'std'),
                                  min=('count', 'min'), max=('count', 'max')).round(1)
print(summary)
print('\nSites:', df.site.nunique(), '| tiles per site:', df.groupby('site').size().value_counts().to_dict())
print('Mean box size (px): %.1f x %.1f' % (df.mean_box_w.mean(), df.mean_box_h.mean()))
train_sites = set(df[df.split == 'train'].site)
leak = {s: int(df[(df.split == s)].site.isin(train_sites).sum()) for s in ['valid', 'test']}
print('Tiles whose site also appears in TRAIN:', leak)
""")

md(r"""
## 1b. Dataset audit: red annotation dots inside the pixels

Every image carries small red dots at tree positions, probably left by the annotator's point-marking tool. A detector can learn to find the dots instead of the trees.
We detect the dots as saturated red pixels, measure how well they line up with the box centres, and try **counting dots** as a no-learning baseline.
""")
code(r"""
def red_seed(bgr):
    hsv = cv2.cvtColor(bgr, cv2.COLOR_BGR2HSV); g, r = bgr[..., 1].astype(int), bgr[..., 2].astype(int)
    return ((((hsv[..., 0] <= 15) | (hsv[..., 0] >= 170)) & (hsv[..., 1] >= 80) & (hsv[..., 2] >= 80) & (r - g >= 50))).astype(np.uint8)

def red_blobs(bgr, min_area=3):
    n, lab, st, cen = cv2.connectedComponentsWithStats(red_seed(bgr))
    return cen[1:][st[1:, cv2.CC_STAT_AREA] >= min_area]

hit_box = hit_blob = n_box = n_blob = 0
dots = []
for _, r in df.iterrows():
    bl = red_blobs(cv2.imread(r.image)); dots.append(len(bl))
    bc = np.loadtxt(r.label, ndmin=2)[:, 1:3] * 640
    if len(bl):
        d = np.linalg.norm(bc[:, None] - bl[None], axis=2)
        hit_box += int((d.min(1) <= 8).sum()); hit_blob += int((d.min(0) <= 8).sum())
    n_box += len(bc); n_blob += len(bl)
df['red_dots'] = dots
marker = dict(images_with_dots=int((df.red_dots > 0).sum()), n_images=len(df), n_dots=n_blob, n_boxes=n_box,
              box_centres_with_dot_8px=hit_box / n_box, dots_near_box_centre_8px=hit_blob / n_blob,
              pearson_r_dots_vs_count=float(np.corrcoef(df.red_dots, df['count'])[0, 1]))
print(json.dumps(marker, indent=1))
df.to_csv('results/counting_images.csv', index=False)
""")

md("## 2. Cleaning: remove the dots by inpainting")
code(r"""
CLEAN = Path(ROOT) / 'data' / 'clean'
def clean_img(bgr, k=11):
    m = cv2.dilate(red_seed(bgr), cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (k, k)))
    return cv2.inpaint(bgr, m, 7, cv2.INPAINT_TELEA), m

mask_frac, residual = [], []
for _, r in df.iterrows():
    out = CLEAN / r.split / 'images' / Path(r.image).name
    out_l = CLEAN / r.split / 'labels' / Path(r.label).name
    if not out.exists():
        out.parent.mkdir(parents=True, exist_ok=True); out_l.parent.mkdir(parents=True, exist_ok=True)
        cl, m = clean_img(cv2.imread(r.image))
        cv2.imwrite(str(out), cl, [cv2.IMWRITE_JPEG_QUALITY, 95]); shutil.copy(r.label, out_l)
    im = cv2.imread(r.image); _, m = clean_img(im)
    mask_frac.append(float(m.mean())); residual.append(len(red_blobs(cv2.imread(str(out)))))
df['clean_image'] = [str(CLEAN / s / 'images' / Path(p).name) for s, p in zip(df.split, df.image)]
marker.update(inpainted_area_frac_mean=float(np.mean(mask_frac)), inpainted_area_frac_max=float(np.max(mask_frac)),
              residual_dots_after_cleaning=int(np.sum(residual)))
print('inpainted area: mean %.1f%% of pixels, max %.1f%% | red dots left after cleaning: %d'
      % (100 * np.mean(mask_frac), 100 * np.max(mask_frac), np.sum(residual)))

stats = dict(n_images=len(df), n_trees=int(df['count'].sum()), n_sites=int(df.site.nunique()),
             per_split=summary.reset_index().to_dict('records'), leaking_tiles=leak,
             mean_box_px=[round(df.mean_box_w.mean(), 1), round(df.mean_box_h.mean(), 1)], red_markers=marker)
json.dump(stats, open('results/counting_dataset_stats.json', 'w'), indent=2)
""")

code(r"""
# Figure: count distribution, an annotated tile, and a dot-removal close-up
import matplotlib.patches as patches
fig, ax = plt.subplots(1, 4, figsize=(16, 4))
ax[0].hist(df['count'], bins=20, color='#2e7d32', edgecolor='white')
ax[0].set_xlabel('Trees per 640×640 tile'); ax[0].set_ylabel('Tiles'); ax[0].set_title('(a) Count distribution (n=91)')
ex = df[df.image.str.contains('kg_261733_4_174522')].iloc[0]
ax[1].imshow(cv2.imread(ex.image)[..., ::-1])
for c, x, y, w, h in np.loadtxt(ex.label, ndmin=2):
    ax[1].add_patch(patches.Rectangle(((x - w / 2) * 640, (y - h / 2) * 640), w * 640, h * 640, fill=False, lw=0.7, ec='yellow'))
ax[1].set_title(f'(b) Tile with boxes ({ex["count"]} trees)'); ax[1].axis('off')
ax[2].imshow(cv2.imread(ex.image)[380:640, 380:640, ::-1]); ax[2].set_title('(c) Original: red dots in the pixels'); ax[2].axis('off')
ax[3].imshow(cv2.imread(ex.clean_image)[380:640, 380:640, ::-1]); ax[3].set_title('(d) After inpainting'); ax[3].axis('off')
plt.tight_layout(); plt.savefig('figures/fig_counting_data.png', dpi=200); plt.show()
""")

md("## 3. Baselines (no detector)")
code(r"""
def count_metrics(y, p):
    y, p = np.asarray(y, float), np.asarray(p, float)
    e = p - y
    return dict(MAE=float(np.abs(e).mean()), RMSE=float(np.sqrt((e ** 2).mean())),
                rMAE=float((np.abs(e) / np.maximum(y, 1)).mean()), bias=float(e.mean()),
                total_true=int(y.sum()), total_pred=float(p.sum()))

test_df = df[df.split == 'test'].reset_index(drop=True)
val_df = df[df.split == 'valid'].reset_index(drop=True)
mean_train = df[df.split == 'train']['count'].mean()
baselines = {'mean_count': count_metrics(test_df['count'], np.full(len(test_df), mean_train)),
             'red_dot_count': count_metrics(test_df['count'], test_df.red_dots),
             'red_dot_count_all91': count_metrics(df['count'], df.red_dots)}
for k, v in baselines.items(): print(k, {a: round(b, 3) for a, b in v.items()})
""")

md("## 4–5. YOLO11n on the official split: trained on marked (M) vs cleaned (C) images")
code(r"""
def train(name, data_yaml, epochs, val=True):
    # train, or resume an interrupted run, or skip a finished one
    d = RUNS / name; last = d / 'weights' / 'last.pt'; done = d / 'DONE'
    if not done.exists():
        t0 = time.time()
        if last.exists():
            try:
                YOLO(str(last)).train(resume=True)
            except Exception as e:      # a finished run cannot be resumed
                print('resume skipped:', e)
        else:
            YOLO('yolo11n.pt').train(data=str(data_yaml), epochs=epochs, imgsz=IMGSZ, batch=BATCH, device=DEVICE, workers=2,
                                     seed=SEED, deterministic=True, val=val, project=str(RUNS), name=name, exist_ok=True,
                                     max_det=MAX_DET, plots=val, verbose=False)
        done.write_text('%.1f min' % ((time.time() - t0) / 60))
    return YOLO(str(d / 'weights' / ('best.pt' if val else 'last.pt')))

def predict_scores(m, paths):
    return [m.predict(p, conf=0.01, imgsz=IMGSZ, device=DEVICE, max_det=MAX_DET, verbose=False)[0].boxes.conf.cpu().numpy() for p in paths]

GRID = np.round(np.arange(0.05, 0.80, 0.025), 3)
def tune_threshold(scores, counts):
    mae = [np.mean([abs((s >= t).sum() - c) for s, c in zip(scores, counts)]) for t in GRID]
    return float(GRID[int(np.argmin(mae))])

def evaluate(m, data_yaml, val_paths, test_paths, tag):
    r = m.val(data=str(data_yaml), split='test', imgsz=IMGSZ, batch=BATCH, device=DEVICE, max_det=MAX_DET,
              plots=False, verbose=False, project=str(RUNS), name=f'val_{tag}', exist_ok=True)
    t = tune_threshold(predict_scores(m, val_paths), val_df['count'])          # threshold chosen on VALID only
    st = predict_scores(m, test_paths)
    pred = np.array([(s >= t).sum() for s in st])
    err = np.abs(pred - test_df['count'].values)
    rng = np.random.default_rng(SEED); boots = [err[rng.integers(0, len(err), len(err))].mean() for _ in range(5000)]
    return dict(P=float(r.box.mp), R=float(r.box.mr), mAP50=float(r.box.map50), mAP50_95=float(r.box.map),
                threshold=t, **count_metrics(test_df['count'], pred),
                MAE_ci95=[float(np.percentile(boots, 2.5)), float(np.percentile(boots, 97.5))],
                count_conf025=count_metrics(test_df['count'], [(s >= 0.25).sum() for s in st]),
                per_image_pred=pred.tolist())

yaml_m = RUNS / 'official.yaml'
yaml_m.write_text(f"path: {DATA.as_posix()}\ntrain: train/images\nval: valid/images\ntest: test/images\nnc: 1\nnames: ['tree']\n")
yaml_c = RUNS / 'official_clean.yaml'
yaml_c.write_text(f"path: {CLEAN.as_posix()}\ntrain: train/images\nval: valid/images\ntest: test/images\nnc: 1\nnames: ['tree']\n")

model_M = train('official', yaml_m, EPOCHS_MAIN)
model_C = train('official_clean', yaml_c, EPOCHS_MAIN)

OFF = {}
OFF['M->M'] = evaluate(model_M, yaml_m, val_df.image, test_df.image, 'M_on_M')
OFF['M->C'] = evaluate(model_M, yaml_c, val_df.clean_image, test_df.clean_image, 'M_on_C')
OFF['C->C'] = evaluate(model_C, yaml_c, val_df.clean_image, test_df.clean_image, 'C_on_C')
OFF['C->M'] = evaluate(model_C, yaml_m, val_df.image, test_df.image, 'C_on_M')
tab = pd.DataFrame({k: {m: v[m] for m in ['mAP50', 'mAP50_95', 'P', 'R', 'threshold', 'MAE', 'RMSE', 'rMAE', 'bias']} for k, v in OFF.items()}).T
print(tab.round(3))
json.dump(dict(baselines=baselines, models=OFF, epochs=EPOCHS_MAIN, test_counts=test_df['count'].tolist(),
               test_sites=test_df.site.tolist()), open('results/counting_official.json', 'w'), indent=2)
""")

code(r"""
# Figure: predicted vs true counts (official test split) + detections on a cleaned test tile
fig, ax = plt.subplots(1, 3, figsize=(15, 4.6))
mx = max(test_df['count'].max(), max(max(v['per_image_pred']) for v in OFF.values())) * 1.08
ax[0].plot([0, mx], [0, mx], 'k--', lw=1)
for k, c, mk in [('M->M', '#d32f2f', 'o'), ('M->C', '#ff9800', 's'), ('C->C', '#2e7d32', '^')]:
    ax[0].scatter(test_df['count'], OFF[k]['per_image_pred'], c=c, marker=mk, s=36, label=f'{k} (MAE {OFF[k]["MAE"]:.1f})')
ax[0].scatter(test_df['count'], test_df.red_dots, facecolors='none', edgecolors='k', s=36, label=f'red-dot count (MAE {baselines["red_dot_count"]["MAE"]:.1f})')
ax[0].set_xlabel('True count'); ax[0].set_ylabel('Predicted count'); ax[0].legend(fontsize=8); ax[0].set_title('(a) Official test split (9 tiles)')
k = int(np.argmax(test_df['count']))
for j, (m, p, key, ttl) in enumerate([(model_M, test_df.clean_image[k], 'M->C', '(b) Trained on marked, tested on cleaned'),
                                      (model_C, test_df.clean_image[k], 'C->C', '(c) Trained and tested on cleaned')]):
    r = m.predict(p, conf=OFF[key]['threshold'], imgsz=IMGSZ, device=DEVICE, max_det=MAX_DET, verbose=False)[0]
    ax[j + 1].imshow(r.plot(labels=False, conf=False, line_width=1)[..., ::-1]); ax[j + 1].axis('off')
    ax[j + 1].set_title(f'{ttl}\ntrue {test_df["count"][k]}, predicted {len(r.boxes)}', fontsize=10)
plt.tight_layout(); plt.savefig('figures/fig_counting_results.png', dpi=200); plt.show()
""")

md(r"""
## 6. Leakage experiment (cleaned images): random-tile vs site-grouped cross-validation

Each site contributes a 2×2 block of **adjacent** tiles, so a random split puts neighbouring tiles of one site into both train and test.
We pool all 91 cleaned tiles and compare two 3-fold protocols with the same model, epochs and fold sizes:
* **Random-tile CV**: tiles are shuffled independently (like the official split)
* **Site-grouped CV**: all tiles of a site go to the same fold, so the model never sees the test site

Counting uses a fixed confidence of 0.25, because these folds have no separate validation set.
""")
code(r"""
from sklearn.model_selection import KFold, GroupKFold
K = 3
folds = {'random': list(KFold(K, shuffle=True, random_state=SEED).split(df)),
         'site_grouped': list(GroupKFold(K).split(df, groups=df.site))}

def write_list(paths, fn):
    Path(fn).write_text('\n'.join(str(Path(p)) for p in paths) + '\n'); return str(Path(fn).resolve())

cv_rows = []
for proto, splits in folds.items():
    for f, (tr, te) in enumerate(splits):
        name = f'cv_clean_{proto}_f{f}'
        tr_txt = write_list(df.clean_image[tr], RUNS / f'{name}_train.txt')
        te_txt = write_list(df.clean_image[te], RUNS / f'{name}_test.txt')
        y = RUNS / f'{name}.yaml'; y.write_text(f"train: {tr_txt}\nval: {te_txt}\ntest: {te_txt}\nnc: 1\nnames: ['tree']\n")
        m = train(name, y, EPOCHS_CV, val=False)
        r = m.val(data=str(y), split='test', imgsz=IMGSZ, batch=BATCH, device=DEVICE, max_det=MAX_DET,
                  plots=False, verbose=False, project=str(RUNS), name=f'val_{name}', exist_ok=True)
        te_df = df.iloc[te]
        pred = [(s >= 0.25).sum() for s in predict_scores(m, te_df.clean_image)]
        cm = count_metrics(te_df['count'], pred)
        overlap = int(te_df.site.isin(set(df.site.iloc[tr])).sum())
        cv_rows.append(dict(protocol=proto, fold=f, n_train=len(tr), n_test=len(te), test_tiles_with_seen_site=overlap,
                            P=float(r.box.mp), R=float(r.box.mr), mAP50=float(r.box.map50), mAP50_95=float(r.box.map), **cm))
        print({k: (round(v, 3) if isinstance(v, float) else v) for k, v in cv_rows[-1].items()})

cv = pd.DataFrame(cv_rows); cv.to_csv('results/counting_cv_folds.csv', index=False)
print(cv.groupby('protocol')[['mAP50', 'mAP50_95', 'MAE', 'RMSE', 'rMAE']].agg(['mean', 'std']).round(3))
json.dump(dict(folds=cv_rows, epochs=EPOCHS_CV, k=K,
               summary={p: {m: [float(cv[cv.protocol == p][m].mean()), float(cv[cv.protocol == p][m].std())]
                            for m in ['P', 'R', 'mAP50', 'mAP50_95', 'MAE', 'RMSE', 'rMAE']} for p in folds}),
          open('results/counting_cv.json', 'w'), indent=2)
""")

code(r"""
fig, ax = plt.subplots(1, 2, figsize=(9, 3.6))
for i, met in enumerate(['mAP50', 'MAE']):
    g = cv.groupby('protocol')[met]
    ax[i].bar(['Random-tile', 'Site-grouped'], g.mean()[['random', 'site_grouped']], yerr=g.std()[['random', 'site_grouped']],
              color=['#90a4ae', '#2e7d32'], capsize=5)
    for j, p in enumerate(['random', 'site_grouped']):
        ax[i].scatter([j] * K, cv[cv.protocol == p][met], color='k', s=12, zorder=3)
    ax[i].set_title(met + (' (higher is better)' if met == 'mAP50' else ' (trees per tile, lower is better)'))
plt.tight_layout(); plt.savefig('figures/fig_counting_leakage.png', dpi=200); plt.show()
""")

md(r"""
## 7. Decoy test: do the detectors look for trees or for annotation residue?

Inpainting leaves a small smooth patch where each dot was. To test whether the models react to the marks themselves, we place marks at
**decoy** positions on the cleaned test tiles, at least 20 px from every box centre and every original dot:
* model M (trained on marked images): copies of real red dots
* model C (trained on cleaned images): inpainted patches made with the same masks and settings as the cleaning step

The control is the same model on the same tiles and positions *without* the decoys. A decoy is "hit" when a detection centre lies within 8 px.
We also compare recall for trees whose box centre had a dot within 8 px and trees without one.
""")
code(r"""
KER = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (11, 11))

def dot_masks(bgr, half=8):
    # small binary masks (and pixels) of the real dots in a tile, centred on the dot
    seed, out = red_seed(bgr), []
    for cx, cy in red_blobs(bgr, min_area=8):
        x, y = int(round(cx)), int(round(cy))
        if half <= x < 640 - half and half <= y < 640 - half:
            win = (slice(y - half, y + half + 1), slice(x - half, x + half + 1))
            out.append((seed[win], bgr[win]))
    return out

def decoy_sites(avoid, n, rng, dmin=20, tries=20000):
    pts = []
    for _ in range(tries):
        if len(pts) == n: break
        q = rng.integers(dmin, 640 - dmin, 2)
        if np.linalg.norm(avoid - q, axis=1).min() >= dmin and (not pts or np.linalg.norm(np.array(pts) - q, axis=1).min() >= dmin):
            pts.append(q)
    return np.array(pts).reshape(-1, 2)

def det_centres(m, im, thr):
    b = m.predict(im, conf=0.01, imgsz=IMGSZ, device=DEVICE, max_det=MAX_DET, verbose=False)[0].boxes
    return b.xywh.cpu().numpy()[b.conf.cpu().numpy() >= thr][:, :2]

def hits(points, det, r=8):
    if not len(points) or not len(det): return np.zeros(len(points), bool)
    return np.linalg.norm(points[:, None] - det[None], axis=2).min(1) <= r

rng = np.random.default_rng(SEED)
T_M, T_C = OFF['M->M']['threshold'], OFF['C->C']['threshold']
dec = {k: [] for k in ['M_decoy', 'M_control', 'C_decoy', 'C_control']}
rec = {k: [] for k in ['M_dot', 'M_nodot', 'C_dot', 'C_nodot']}
cnt = {k: [] for k in ['M_clean', 'M_clean+decoy', 'C_clean', 'C_clean+decoy']}
for _, r in test_df.iterrows():
    orig, clean = cv2.imread(r.image), cv2.imread(r.clean_image)
    bc, bl, dm = np.loadtxt(r.label, ndmin=2)[:, 1:3] * 640, red_blobs(orig), dot_masks(orig)
    sites = decoy_sites(np.vstack([bc, bl]), len(dm), rng)
    red, mask = clean.copy(), np.zeros((640, 640), np.uint8)
    for (x, y), (sd, px) in zip(sites, dm):
        win = (slice(y - 8, y + 9), slice(x - 8, x + 9))
        red[win][sd > 0] = px[sd > 0]; mask[win] |= sd
    smooth = cv2.inpaint(clean, cv2.dilate(mask, KER), 7, cv2.INPAINT_TELEA)
    for tag, m, t, dimg in [('M', model_M, T_M, red), ('C', model_C, T_C, smooth)]:
        a, b = det_centres(m, dimg, t), det_centres(m, clean, t)
        dec[f'{tag}_decoy'] += hits(sites, a).tolist(); dec[f'{tag}_control'] += hits(sites, b).tolist()
        cnt[f'{tag}_clean'].append(len(b)); cnt[f'{tag}_clean+decoy'].append(len(a))
    has = hits(bc, bl)
    for tag, d in [('M', det_centres(model_M, orig, T_M)), ('C', det_centres(model_C, clean, T_C))]:
        h = hits(bc, d); rec[f'{tag}_dot'] += h[has].tolist(); rec[f'{tag}_nodot'] += h[~has].tolist()

decoy = dict(n_decoys=len(dec['M_decoy']), decoy_hit_rate={k: float(np.mean(v)) for k, v in dec.items()},
             centre_recall_8px={k: dict(recall=float(np.mean(v)), n=len(v)) for k, v in rec.items()},
             mean_count={k: float(np.mean(v)) for k, v in cnt.items()}, thresholds=dict(M=T_M, C=T_C))
print(json.dumps(decoy, indent=1))
json.dump(decoy, open('results/counting_decoy.json', 'w'), indent=2)

fig, ax = plt.subplots(figsize=(5.2, 3.4))
v = [100 * decoy['decoy_hit_rate'][k] for k in ['M_control', 'M_decoy', 'C_control', 'C_decoy']]
bars = ax.bar(range(4), v, color=['#90a4ae', '#d32f2f', '#90a4ae', '#2e7d32'])
ax.bar_label(bars, fmt='%.1f%%', padding=2); ax.set_ylim(0, max(v) * 1.2 + 1)
ax.set_xticks(range(4), ['Model M\nno mark', 'Model M\nred dot', 'Model C\nno mark', 'Model C\nsmooth patch'])
ax.set_ylabel('Decoys detected as trees (%)')
plt.tight_layout(); plt.savefig('figures/fig_counting_decoy.png', dpi=200); plt.show()
""")

nb['cells'] = C
nb['metadata'] = {'colab': {'provenance': []}, 'accelerator': 'GPU',
                  'kernelspec': {'name': 'python3', 'display_name': 'Python 3'}}
out = Path(__file__).resolve().parents[1] / 'notebooks' / 'local' / '01_tree_counting.ipynb'
out.parent.mkdir(exist_ok=True)
nbf.write(nb, out)
print('wrote', out)
