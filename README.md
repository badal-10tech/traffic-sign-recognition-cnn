# Traffic Sign Recognition (PRAICP-1002-TrafSignDetc)

Deep-learning classifier that recognises **43 classes of traffic signs** (German Traffic Sign Recognition Benchmark layout). Built as a DataMites Project Mentoring capstone (PR-0019) with TensorFlow/Keras, delivered as a single Jupyter notebook plus a small Streamlit demo.

## Results

| Version | Setup | Test accuracy | Misclassified (of 12,630) | Train–Test gap |
|---|---|---|---|---|
| v1 | 32×32, random validation split | 0.9856 | 182 | 0.0140 |
| v2 | 32×32, track-aware split, regularised CNN | 0.9894 | 134 | 0.0091 |
| **v3 (final)** | 48×48, 60 epochs, 3-model ensemble | **0.9935** | **82** | **0.0062** |

Final model: macro F1 0.991, weighted F1 0.994. A baseline CNN trained under the same setup reached 0.9560 test accuracy with a train–test gap of 0.0427, which shows the overfitting the regularised model removes.

## Dataset

43 classes, 39,209 training images and 12,630 test images, with `Meta.csv`, `Train.csv` and `Test.csv` describing them. The data is **not stored in this repository**. Download it from the project brief link and extract it into a `data/` folder:

<https://d3ilbtxij3aepc.cloudfront.net/projects/AI-Capstone-Projects/PRAICP-1002-TrafSignDetc.zip>

Expected layout:

```
data/
├── Meta/              (reference sign icons)
├── Meta.csv
├── Train/             (one sub-folder per class: Train/0 ... Train/42)
├── Train.csv
├── Test/
└── Test.csv
```

## Method

1. **Preprocessing:** crop each image to its sign region (ROI from the CSV), resize to 48×48, equalise brightness on the luminance channel only (colour is kept).
2. **Honest validation:** train/validation split **by physical-sign track** (about 30 near-identical frames per sign), stratified by class. A random split leaked frames of the same sign into both sides and made validation look better than the test set.
3. **Training:** augmentation (rotation, zoom, shift, contrast, brightness; no flips), class weights, label smoothing, AdamW weight decay, BatchNorm, SpatialDropout and Dropout, global average pooling, learning-rate reduction, early stopping on validation loss.
4. **Final predictor:** average of three identical CNNs trained with seeds 42, 7 and 2024. The ensemble-vs-single-model choice and the test-time-augmentation choice were made on validation data.

The notebook also contains the EDA, the baseline comparison, the overfitting diagnosis, error analysis by class and the full project documentation (Section 18).

## Setup and usage

```bash
# 1. create an environment (Python 3.11)
conda create -n tf_env python=3.11 -y
conda activate tf_env

# 2. install dependencies
pip install -r requirements.txt

# 3. put the dataset in ./data (see above), then open the notebook
jupyter notebook PRAICP-1002-TrafSignDetc_FINAL.ipynb
```

Set `CANDIDATE_DIRS` in the configuration cell to your data folder if it is not `./data`, then run all cells top to bottom. The first run builds a 48×48 image cache; each ensemble model trains for 60 epochs (about 100–150 s per epoch on a MacBook). Trained models are saved next to the notebook and reloaded on later runs (`RETRAIN = False`).

### Demo app

Section 15 of the notebook writes `app.py` (a copy is included in this repository). After the notebook has produced the model files, `v3_48px_final_config.json` and `class_names.json`, run:

```bash
streamlit run app.py
```

Upload a tightly cropped sign image; the app applies the same resize and brightness equalisation as the notebook and shows the top-3 predictions from the ensemble.

## Repository contents

| File | Purpose |
|---|---|
| `PRAICP-1002-TrafSignDetc_FINAL.ipynb` | Complete project notebook with outputs and documentation |
| `app.py` | Streamlit demo for the trained ensemble |
| `requirements.txt` | Python dependencies |
| `.gitignore` | Excludes data, caches, checkpoints and OS files |
| `v3_48px_member*.keras`, `*_history.json` | Trained ensemble members and their training histories (produced by the notebook; the notebook reloads them instead of retraining) |
| `v3_48px_final_config.json`, `class_names.json` | Settings and label names read by the app (produced by the notebook) |

## Limitations

- One data split and three seeds; differences of a few images between versions are within normal variation between seeds.
- Design choices across versions were informed by validation and test errors, so the final test accuracy is a slightly optimistic estimate for completely new data.
- The task is classification of cropped signs, not detection of signs inside a full road scene.

## Author

Badal Singh Dashmer
