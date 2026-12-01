# Cross-Corpus Facial Emotion Recognition using Spatio-Temporal DCNN-BiLSTM

This project implements a deep learning pipeline for Facial Emotion Recognition from short 3 frame video sequences across three datasets: CK+, RAVDESS, and CREMA-D.

The architecture combines a TimeDistributed Deep Convolutional Neural Network (DCNN) to extract spatial facial features from each frame with stacked Bidirectional LSTMs (BiLSTM) to model temporal expression dynamics, evaluated under subject-independent 5-fold cross-validation.

---

## Datasets and Preprocessing

Firstly, while the first analyses on CK+ and RAVDESS also included `surprise`, the final analysis uses the four primary emotions shared across all three datasets (`happy`, `anger`, `sadness`, `fear`), as CREMA-D does not include `surprise`, resulting in 1,663 three-frame sequences (`4,989` total frames):
| Dataset | Recording Setting | Sequences | Emotion Distribution |
| :--- | :--- | :---: | :--- |
| CK+| Silent, posed lab sequences | 167 | Subset of 4 shared emotions |
| RAVDESS | Professional actors, studio speech | 768 | 192 per emotion (4 emotions) |
| CREMA-D | Diverse actors, natural speech | 728 | 182 per emotion (4 emotions) |
| Total Merged Dataset | Subject-Grouped | 1,663 | `happy`: 443, `anger`: 419, `sadness`: 402, `fear`: 399 |


1. **Face Detection & Standardized Naming:** Faces were cropped into square bounding boxes using OpenCV YuNet and standardized to the CK+ naming convention (`<SubjectID>_<SessionID>_<FrameIdx>.png`, e.g., `S011_003_00000012.png`, `A01_001_00000000.png`, `C1001_001_00000000.png`) so that every session is grouped accurately while preserving actor and dataset identity.
2. **Progressive Resolution Standardization (up to `128x128`):** Across the experimental iterations, input resolution was progressively increased to capture finer facial muscle cues without losing detail:
   | Stage / Experiment | Resolution & Channels | Interpolation & Preprocessing | Rationale |
   | :--- | :---: | :--- | :--- |
   | **Face Extraction (YuNet)** | Native RGB (`IMG_SIZE = None`) | Square face crops saved at original resolution | Avoided premature quality loss before training |
   | **Experiments 1–4** | `48x48x1` (Grayscale) | Standard resize / `INTER_AREA` for downscaling | Matched classic CK+ dimensions |
   | **Experiments 5–6** | `64x64x1` (Grayscale) | `INTER_AREA` for downscaling | Preserved more detail after adding CREMA-D |
   | **Experiment 7** | `128x128x3` (RGB) | `INTER_LANCZOS4` (upscale) / `INTER_AREA` (downscale) | Increased spatial detail but sensitive to lighting/color shifts |
   | **Final Model** | **`128x128x1` (Grayscale)** | `INTER_LANCZOS4` (CK+) / `INTER_AREA` (RAVDESS, CREMA-D) + **CLAHE** | Combined high spatial resolution with lighting normalization |
4. **Illumination Normalization:** Converted frames to grayscale and applied Contrast Limited Adaptive Histogram Equalization (`clipLimit=2.0`, `tileGridSize=(8, 8)`) to harmonize contrast and lighting variations across the three recording environments.
5. **Sequence-Consistent Data Augmentation:** During training, identical random transformations (horizontal flip, rotation, translation and brightness shifts) are applied across all 3 frames of a sequence to preserve temporal coherence.

---

## Model Architecture (`CNN-BiLSTM`)
The network is designed to capture both local facial muscle configurations and temporal evolution across the 3 frames (with `recurrent_activation="hard_sigmoid"` for GPU compatibility). It combines a TimeDistributed 4-Block DCN* for spatial feature extraction with stacked Bidirectional LSTMs for temporal sequence modeling. Every architectural choice and hyperparameter was calibrated across all the experiments to maximize generalization:

* **Spatial Feature Extractor (`TimeDistributed` 4-Block DCNN):**
  * **Filter Hierarchy (`32 -> 64 -> 128 -> 256`):** Progressively doubles channel depth from low-level edges to high-level facial features (eyebrows, eyes, mouth corners). Reduced from the initial `64 -> 512` baseline to cut parameter count and prevent memorizing actor-specific identities.
  * **Double `3x3` `Conv2D` (`padding="same"`):** Two stacked `3x3` kernels achieve the receptive field of a `5x5` convolution with fewer parameters and stronger non-linearity, while `"same"` padding preserves border features.
  * **`ELU` Activation, `he_normal` Initialization, `BatchNormalization`:** `ELU` avoids dying gradients by allowing smooth negative activations, paired with variance-preserving `he_normal` initialization and `BatchNormalization` after every convolution to stabilize training across heterogeneous datasets.
  * **`L2(1e-4)` Weight Decay:** Penalizes large weights across convolutional, recurrent, and dense layers to not have overfitting on the training subjects.
  * **Calibrated `Dropout` (`0.15 -> 0.20 -> 0.25 -> 0.25` after `MaxPooling2D(2, 2)`):** Regularizes feature maps while avoiding the underfitting observed in Experiment 07 when heavy dropout (`0.30–0.35`) was placed directly before global pooling.
  * **`GlobalAveragePooling2D()`:** Replaces `GlobalMaxPool2D()` so spatial maps are aggregated rather than letting single extreme local peaks (such as open-mouth speech frames) dominate the representation.

* **Temporal Sequence Encoder:**
  * **`Bidirectional(LSTM(64, return_sequences=True))`, `Dropout(0.25)`:** Processes the 3 chronological frames both forward (onset $\rightarrow$ apex) and backward (apex $\rightarrow$ onset), preserving all 3 time steps for the second recurrent layer.
  * **`Bidirectional(LSTM(32, return_sequences=False))`, `Dropout(0.25)`:** Compresses the spatio-temporal sequence into a compact 64-dimensional context vector (`32` forward + `32` backward). Both LSTMs use `recurrent_activation="hard_sigmoid"` for hardware compatibility with DirectML GPU execution.

* **Classification Head & Training Calibration:**
  * **`Dense(64, activation="elu")`, `BatchNormalization`, `Dropout(0.35)`, `Dense(4, activation="softmax")`:** Mixes spatio-temporal features non-linearly before outputting class probabilities.
  * **Optimization & Loss Calibration:** Trained with `Adam(lr=0.0008)`, `CategoricalCrossentropy(label_smoothing=0.03)`, `ReduceLROnPlateau(factor=0.7, patience=8, min_lr=1e-6)`, `EarlyStopping(patience=35)`, and balanced class weights with a `1.12x` multiplier on `fear` to prevent minority-class collapse into `sadness`.

---

## Experimental Progression

The final pipeline was developed iteratively across eight controlled experiments:

| Step | Script / Stage | Datasets | Key Methodology & Changes | Outcome / Findings |
| :---: | :--- | :--- | :--- | :--- |
| **1** | `experiments/01_baseline_ck_ravdess.py` | CK+ + RAVDESS | `48x48x1`, heavy DCNN (`64->512`), `GlobalMaxPool2D`, random 70/15/15 split | High apparent accuracy caused by subject leakage across train and test splits |
| **2** | `experiments/02_baseline_with_cremad.py` | CK+ + RAVDESS + CREMA-D | Added CREMA-D (`48x48x1` grayscale), same random split | Highlighted the need for subject independent evaluation on multi-speaker speech data |
| **3** | `experiments/03_subject_split_ck_ravdess.py` | CK+ + RAVDESS | Introduced `StratifiedGroupKFold` (80/20 subject-grouped), class undersampling | Eliminated actor leakage, exposed high variance and overfitting on unseen subjects |
| **4** | `experiments/04_regularized_aug_ck_ravdess.py` | CK+ + RAVDESS | Improved face crops, compact DCNN (`32->256`), `L2(1e-4)`, sequence consistent augmentation | Stabilized training curves and improved generalization on unseen actors |
| **5** | `experiments/05_regularized_aug_with_cremad.py` | CK+ + RAVDESS + CREMA-D | Standardized on 4 shared emotions at `64x64x1`, replaced undersampling with balanced class weights in the loss | Retained 100% of available data without discarding majority-class clips and evaluated on full unclipped test splits |
| **6** | `experiments/06_stratified_datasets_split.py` | CK+ + RAVDESS + CREMA-D | Joint `dataset + emotion` stratification inside `StratifiedGroupKFold` | Guaranteed proportional 80/20 train/test distribution for every dataset and emotion with zero actor overlap. Single fold evaluation remained sensitive to which subjects landed in the 20% test split and has limited fine muscle discrimination |
| **7** | `experiments/07_5Fold_rgb.py` | CK+ + RAVDESS + CREMA-D | Full 5-Fold CV, `128x128x3` RGB (`INTER_LANCZOS4` / `INTER_AREA`), `GlobalMaxPool2D`, heavy dropout (`0.30–0.50`), `label_smoothing=0.05` | RGB lighting shifts and excessive dropout caused underfitting and `fear` collapse |
| **8** | `train_final_5fold.py` | CK+ + RAVDESS + CREMA-D | 5-Fold CV, `128x128x1`, CLAHE, `GlobalAveragePooling2D`, reduced dropout (`0.15–0.35`), `Adam(lr=8e-4)`, `label_smoothing=0.03`, `1.12x` `fear` weight | **74.01% (± 3.05%)** mean accuracy across all 1,663 sequences |

---

## Final Results
Evaluated across all 5 subject-independent folds:

* **Mean 5-Fold Test Accuracy:** `74.01% (+/- 3.05%)`
* **Best Fold Accuracy (Fold 3):** `78.99%`

### Classification Report

```text
              precision    recall  f1-score   support

       happy       0.85      0.90      0.87       443
       anger       0.79      0.74      0.77       419
     sadness       0.66      0.64      0.65       402
        fear       0.63      0.66      0.65       399

    accuracy                           0.74      1663
   macro avg       0.73      0.73      0.73      1663
weighted avg       0.74      0.74      0.74      1663
```

### Confusion Matrix (`rows = True`, `cols = Predicted`)

| True \ Predicted | `happy` | `anger` | `sadness` | `fear` |
| :--- | :---: | :---: | :---: | :---: |
| **`happy`** | **397** | 14 | 20 | 12 |
| **`anger`** | 21 | **310** | 31 | 57 |
| **`sadness`** | 32 | 29 | **259** | 82 |
| **`fear`** | 15 | 37 | 85 | **262** |

---

## 5. How to Run

1. **Install dependencies:**
   ```bash
   pip install tensorflow opencv-python numpy scikit-learn matplotlib seaborn
   ```
2. **Verify dataset directory structure:**
   Ensure all extracted PNG frames are placed under `datasets/emotions/<emotion>/` (`happy`, `anger`, `sadness`, `fear`) following the `<SubjectID>_<SessionID>_<FrameIdx>.png` naming format.
3. **Run the final 5-fold training and evaluation:**
   ```bash
   python train_final_5fold.py
   ```
   All outputs—including the best model weights (`cnn_bilstm_best_fold.keras`), learning curves (`training_history_best_fold.png`), confusion matrix (`confusion_matrix_5fold.png`), and full text report (`evaluation_report.txt`)—will be saved automatically in `results/`.
