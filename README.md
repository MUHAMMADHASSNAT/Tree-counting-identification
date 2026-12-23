# Tree Counting and Tree Species Identification

Code for two experiments on public Kaggle data, written as Google Colab notebooks:

| Notebook | Task | Dataset | Model |
|---|---|---|---|
| `01_tree_counting_colab.ipynb` | Count trees in 640×640 aerial tiles | [mskorski/tree-counting-image-dataset](https://www.kaggle.com/datasets/mskorski/tree-counting-image-dataset) (91 tiles) | YOLO11n |
| `02_tree_species_identification_colab.ipynb` | Identify the tree species from a leaf photo | [xhlulu/leafsnap-dataset](https://www.kaggle.com/datasets/xhlulu/leafsnap-dataset) (185 species) | Frozen EfficientNet-B0 / DINOv2 ViT-S/14 + linear classifier |

Both notebooks also audit their dataset and compare several ways of splitting the data into training and test sets.

## Run on Google Colab
1. Open [colab.research.google.com](https://colab.research.google.com) → **File → Upload notebook** → choose a notebook from `notebooks/colab/`.
2. **Runtime → Change runtime type → T4 GPU**.
3. **Runtime → Run all**. Allow Google Drive access: results are saved to `MyDrive/tree-count-identification`, and an interrupted run continues from where it stopped.
4. The data is downloaded from Kaggle automatically. If that fails, add `KAGGLE_USERNAME` and `KAGGLE_KEY` in Colab's **Secrets** panel and run again.

## Try the models on your own images
After a notebook has finished, paste the matching file from `demo/` into a new cell at the end and run it:
- `demo/count_trees_in_your_images.py` (notebook 01): counts trees in your aerial images
- `demo/identify_species_in_your_images.py` (notebook 02): ranks the 185 species for your leaf photos

Set `MY_IMAGES` to image or folder paths, or set `UPLOAD = True`. With neither, a random image from the dataset is used.

Limits: the counter only works on aerial images at a similar scale (a tree is about 40 px wide). The species model only knows the 185 LeafSnap species from north-eastern North America and expects one leaf on a plain background.

## Run locally
```bash
pip install -r requirements.txt
python tools/make_nb_counting.py        # writes notebooks/local/01_tree_counting.ipynb
python tools/make_nb_species.py         # writes notebooks/local/02_tree_species_identification.ipynb
python tools/make_colab.py              # rebuilds notebooks/colab/ from notebooks/local/
```
The local notebooks expect the data under `data/` in the project folder (edit `ROOT` in the setup cell). On a CPU the full runs take several hours.

## Data licences
The tree-counting dataset is a Roboflow export under CC BY 4.0. LeafSnap is described in Kumar et al., *Leafsnap: A computer vision system for automatic plant species identification*, ECCV 2012. Check each dataset page on Kaggle for its terms before reusing the data.
