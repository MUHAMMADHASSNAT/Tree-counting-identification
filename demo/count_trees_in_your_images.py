# ===================== Count trees in your own image(s) =====================
# Paste image paths and/or folder paths below. Leave the list empty to use a random test tile.
MY_IMAGES = []        # e.g. ['/content/drive/MyDrive/my_images/tile1.jpg', '/content/drive/MyDrive/my_images/']
UPLOAD = False        # True = an upload button appears and you choose images from your computer
N_RANDOM = 1          # how many random test tiles to use when MY_IMAGES is empty

import os, glob, json, random, cv2, numpy as np, matplotlib.pyplot as plt, torch
from pathlib import Path
from ultralytics import YOLO

ROOT = globals().get('ROOT', '/content/drive/MyDrive/tree-count-identification')
DEV_C = 0 if torch.cuda.is_available() else 'cpu'
W = Path(ROOT) / 'runs' / 'official_clean' / 'weights' / 'best.pt'          # model trained on cleaned images
assert W.exists(), f'{W} not found: run the whole notebook first (Runtime -> Run all).'
THR = json.load(open(Path(ROOT) / 'results' / 'counting_official.json'))['models']['C->C']['threshold']
counter = YOLO(str(W))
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
random_mode = not paths
if random_mode:
    pool = sorted(glob.glob(str(Path(ROOT) / 'data' / 'clean' / 'test' / 'images' / '*')))
    paths = random.sample(pool, min(N_RANDOM, len(pool)))
    print('No image given: using random test tile(s) from the dataset.')

def count_trees(bgr, tile=640):
    # Small images go in whole; large ones are cut into 640x640 tiles (trees on tile borders may be split or counted twice)
    h, w = bgr.shape[:2]
    if max(h, w) <= int(1.5 * tile):
        return counter.predict(bgr, conf=THR, imgsz=640, device=DEV_C, max_det=1000, verbose=False)[0].boxes.xyxy.cpu().numpy()
    boxes = []
    for y in range(0, h, tile):
        for x in range(0, w, tile):
            crop = bgr[y:y + tile, x:x + tile]
            if min(crop.shape[:2]) < 64: continue
            b = counter.predict(crop, conf=THR, imgsz=640, device=DEV_C, max_det=1000, verbose=False)[0].boxes.xyxy.cpu().numpy()
            boxes.append(b + [x, y, x, y])
    return np.concatenate(boxes) if boxes else np.zeros((0, 4))

for p in paths:
    bgr = cv2.imread(p)
    if bgr is None:
        print('cannot read, skipped:', p); continue
    b = count_trees(bgr)
    title = f'{Path(p).name}\npredicted trees: {len(b)}'
    lab = Path(p).parent.parent / 'labels' / (Path(p).stem + '.txt')
    if random_mode and lab.exists():
        title += f'   |   annotated trees: {sum(1 for l in open(lab) if l.strip())}'
    img = bgr[..., ::-1].copy()
    for x1, y1, x2, y2 in b.astype(int):
        cv2.rectangle(img, (x1, y1), (x2, y2), (255, 255, 0), max(1, img.shape[1] // 600))
    plt.figure(figsize=(7, 7)); plt.imshow(img); plt.axis('off'); plt.title(title); plt.show()
    print(f'{Path(p).name}: {len(b)} trees')

print('\nNote: the model learned from 640x640 aerial tiles in which a tree is about 40 px wide. It will not work on ground-level photos, '
      'and images with a very different scale give unreliable counts. The paper shows that it also partly reacts to inpainting marks.')
