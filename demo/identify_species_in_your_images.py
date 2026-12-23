# ===================== Identify the species from your own leaf photo(s) =====================
# Paste image paths and/or folder paths below. Leave the list empty to use random field photos from LeafSnap.
MY_IMAGES = []        # e.g. ['/content/drive/MyDrive/leaves/leaf1.jpg', '/content/drive/MyDrive/leaves/']
UPLOAD = False        # True = an upload button appears and you choose photos from your computer
N_RANDOM = 3          # how many random field photos to use when MY_IMAGES is empty
TOP_K = 5

import os, glob, random, numpy as np, matplotlib.pyplot as plt, torch, timm
from pathlib import Path
from PIL import Image, ImageOps

assert 'FEATS' in globals() and 'fit_probe' in globals(), \
    'Run the whole notebook first (Runtime -> Run all). Features are cached in features/, so a second run is quick.'
EXT = ('.jpg', '.jpeg', '.png', '.tif', '.tiff', '.bmp', '.webp')

def collect(items):
    out = []
    for p in items:
        p = str(p)
        if os.path.isdir(p):
            out += sorted(f for f in glob.glob(os.path.join(p, '*')) if f.lower().endswith(EXT))
        elif os.path.isfile(p):
            out.append(p)
        else:
            print('not found, skipped:', p)
    return out

paths = collect(MY_IMAGES)
if UPLOAD:
    from google.colab import files
    up = files.upload()
    paths += [os.path.abspath(n) for n in up]

KEY = 'dinov2_vits14'                      # the better backbone in the paper
keep = np.ones(len(idx), bool)
truth = {}
if not paths:
    pick = random.sample(list(np.where(idx.source.values == 'field')[0]), N_RANDOM)
    keep[pick] = False                     # the random photos are left out of training, so this is a fair check
    paths = [idx.path.values[i] for i in pick]
    truth = {idx.path.values[i]: idx.species.values[i] for i in pick}
    print('No image given: using random LeafSnap field photos (left out of training).')

print('Training the final classifier on all lab + field images (185 species)...')
clf = fit_probe(FEATS[KEY][keep], idx.y.values[keep])
cfg = BACKBONES[KEY]
bb = timm.create_model(cfg['name'], pretrained=True, num_classes=0, **cfg['kw']).eval().to(DEV)
dc = timm.data.resolve_data_config({}, model=bb); dc['input_size'] = (3, 224, 224); dc['crop_pct'] = 1.0
tf = timm.data.create_transform(**dc)

for p in paths:
    try:
        im = ImageOps.exif_transpose(Image.open(p)).convert('RGB')
    except Exception as e:
        print('cannot read, skipped:', p, e); continue
    with torch.inference_mode():
        f = bb(tf(im)[None].to(DEV)).float().cpu().numpy()
    prob = torch.softmax(torch.tensor(clf(f)[0]), 0).numpy()
    top = np.argsort(-prob)[:TOP_K]
    lines = [f'{k + 1}. {species[j]}  ({100 * prob[j]:.1f}%)' for k, j in enumerate(top)]
    title = Path(p).name + (f'\ntrue species: {truth[p]}' if p in truth else '')
    fig, ax = plt.subplots(1, 2, figsize=(10, 4), gridspec_kw=dict(width_ratios=[1, 1.1]))
    ax[0].imshow(im); ax[0].axis('off'); ax[0].set_title(title, fontsize=10)
    ax[1].barh(range(TOP_K)[::-1], [100 * prob[j] for j in top], color='#2e7d32')
    ax[1].set_yticks(range(TOP_K)[::-1], [species[j] for j in top], fontsize=9, style='italic')
    ax[1].set_xlabel('probability (%)'); ax[1].set_xlim(0, 100)
    plt.tight_layout(); plt.show()
    print(Path(p).name, '->', lines[0], ('| correct' if truth.get(p) == species[top[0]] else '| wrong') if p in truth else '')

print('\nNote: the model knows only the 185 LeafSnap tree species (north-eastern USA) and expects ONE leaf on a plain, light background. '
      'For other species it will still pick the closest of the 185, so check the probability before trusting the answer.')
