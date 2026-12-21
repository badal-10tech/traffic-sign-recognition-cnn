
### 17.1 Objective
Recognise the traffic sign in an image (43 classes) including the image preprocessing (PR-0019, PRAICP-1002-TrafSignDetc).

### 17.2 Data
39,209 training and 12,630 test images, 43 classes, no missing values; class imbalance 10.7x; original sizes 25-243 px; 1,307 physical-sign tracks (about 30 frames each).

### 17.3 Method
ROI crop, resize to 48x48, luminance equalisation; track-aware stratified 80/20 train/validation split; augmentation (rotation, zoom, shift, contrast, brightness; no flips); class weights; regularised CNN (BatchNorm, SpatialDropout, Dropout, global average pooling, AdamW weight decay, label smoothing 0.1, LR reduction, early stopping on validation loss) trained 3 time(s) with seeds [42, 7, 2024]. Final predictor chosen on validation: **Ensemble**; TTA used: **False**.

### 17.4 Results
| Model | Train acc | Val acc | Test acc | Train-Test gap | Val-Test gap |
|---|---|---|---|---|---|
| v1 Improved CNN (random split, 32px) | 0.9996 | 0.9989 | 0.9856 | 0.0140 | 0.0133 |
| v2 Baseline CNN (32px) | 0.9951 | 0.9618 | 0.9459 | 0.0492 | 0.0159 |
| v2 Regularised CNN (32px) | 0.9985 | 0.9952 | 0.9894 | 0.0091 | 0.0058 |
| Baseline CNN (v3) | 0.9987 | 0.9720 | 0.9560 | 0.0427 | 0.0160 |
| Member 1 (seed 42) | 0.9994 | 0.9947 | 0.9914 | 0.0079 | 0.0032 |
| Member 2 (seed 7) | 0.9993 | 0.9959 | 0.9909 | 0.0084 | 0.0050 |
| Member 3 (seed 2024) | 0.9995 | 0.9955 | 0.9920 | 0.0075 | 0.0035 |
| Ensemble (mean of members) | 0.9997 | 0.9962 | 0.9935 | 0.0062 | 0.0027 |

- **Final test accuracy: 0.9935**, 82 of 12,630 test images misclassified, macro F1 0.991.
- v2 for reference: test accuracy 0.9894, 134 errors, macro F1 0.985.
- TTA on the final predictor: test 0.9935 without vs 0.9930 with.
- Training length: member 1: 60 epochs (best val loss at epoch 52), member 2: 60 epochs (best val loss at epoch 59), member 3: 60 epochs (best val loss at epoch 60).

### 17.5 Remaining errors
Lowest recall: *End of speed limit (80km/h)* (recall 0.907); *Bumpy road* (recall 0.942); *General caution* (recall 0.972); *Double curve* (recall 0.978); *Speed limit (60km/h)* (recall 0.982).
Most frequent confusions: *End of speed limit (80km/h)* -> *End of no passing by vehicles over 3.5 tons* (11x); *General caution* -> *Traffic signals* (9x); *Speed limit (60km/h)* -> *Speed limit (80km/h)* (8x); *Bumpy road* -> *Road work* (7x).

### 17.6 Limitations
Single data split and one training run per seed; differences of a few images between versions are within run-to-run variation. Inputs are 48x48; new images must go through the same resize and equalisation steps, and the demo app does not crop the sign.

### 17.7 Files
Saved models `v3_48px_*.keras` with their `*_history.json`, `v3_48px_final_config.json`, `class_names.json`, `app.py`, raw cache `cache_48px_roi1.npz`. TensorFlow 2.20.0.
