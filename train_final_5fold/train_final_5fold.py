import os
import cv2
import numpy as np
import seaborn as sns
import matplotlib.pyplot as plt
from collections import defaultdict

import tensorflow as tf
from tensorflow.keras import optimizers
from tensorflow.keras.regularizers import l2
from tensorflow.keras.models import Sequential
from tensorflow.keras.layers import (
    Dense, Conv2D, MaxPooling2D, GlobalAveragePooling2D,
    TimeDistributed, LSTM, Bidirectional,
    Dropout, BatchNormalization
)
from tensorflow.keras.callbacks import ReduceLROnPlateau, EarlyStopping
from tensorflow.keras.utils import to_categorical
from sklearn.model_selection import StratifiedGroupKFold
from sklearn.utils.class_weight import compute_class_weight
from sklearn.metrics import classification_report, confusion_matrix

# paths and configuration
BASE_DIR = os.path.dirname(os.path.abspath(__file__))
DATA_PATH = os.path.join(BASE_DIR, "datasets", "emotions")
RESULTS_DIR = os.path.join(BASE_DIR, "results")
os.makedirs(RESULTS_DIR, exist_ok=True)

BEST_MODEL_FILE = os.path.join(RESULTS_DIR, "cnn_bilstm_best_fold.keras")
REPORT_FILE = os.path.join(RESULTS_DIR, "evaluation_report.txt")
HISTORY_PLOT_FILE = os.path.join(RESULTS_DIR, "training_history_best_fold.png")
CM_PLOT_FILE = os.path.join(RESULTS_DIR, "confusion_matrix_5fold.png")

CLASSES = ["happy", "anger", "sadness", "fear"]
DATASETS = ["CK+", "RAVDESS", "CREMA-D"]

SEQ_LENGTH = 3 #frames
IMG_SIZE = 128 #images
INPUT_SHAPE = (SEQ_LENGTH, IMG_SIZE, IMG_SIZE, 1) #1 channel for grayscale

BATCH_SIZE = 32 #standard fast and for generalization
EPOCHS = 100
N_SPLITS = 5  # 80% Train / 20% Test grouped by person
PATIENCE = 35
USE_AUGMENTATION = True # to reduce overfitting on actors
L2_REG = 1e-4 # keeps weights small to not memorize specific faces
SEED = 42 # for reproducibility

np.random.seed(SEED)
tf.random.set_seed(SEED)

# dataset loading and person id extraction
def get_frame_number(filename):
    try:
        name_without_ext = os.path.splitext(filename)[0]
        parts = name_without_ext.split("_")
        return int(parts[2])
    except (IndexError, ValueError):
        return 0

def get_dataset_source(person_id):
    # Identifies the source dataset from the sequence prefix
    if person_id.startswith("A"):
        return "RAVDESS"
    if person_id.startswith("C"):
        return "CREMA-D"
    return "CK+"

def load_sequence(files, emotion_dir):
    # Loads 3 grayscale frames in order, resizes to 128x128, applies CLAHE, and normalizes to [0, 1]
    ordered_files = sorted(files, key=get_frame_number)
    # Local contrast equalization harmonizes lighting differences across datasets
    clahe = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8, 8))
    frames = []

    for fname in ordered_files[:SEQ_LENGTH]:
        img_path = os.path.join(emotion_dir, fname)
        img = cv2.imread(img_path, cv2.IMREAD_GRAYSCALE)

        if img is None:
            # Fallback black frame if an image is unreadable
            frames.append(np.zeros((IMG_SIZE, IMG_SIZE), dtype="float32"))
            continue

        h, w = img.shape[:2]
        if h != IMG_SIZE or w != IMG_SIZE:
            # Lanczos4 preserves sharpness when upscaling CK+; Area avoids aliasing when downscaling HD crops
            interp = cv2.INTER_LANCZOS4 if (h < IMG_SIZE or w < IMG_SIZE) else cv2.INTER_AREA
            img = cv2.resize(img, (IMG_SIZE, IMG_SIZE), interpolation=interp)
        img = clahe.apply(img)
        # Divide by 255.0 so pixel values are between 0 and 1 (helps neural network training)        
        frames.append(img.astype("float32") / 255.0)
    # black frames if a sequence has fewer than 3 images
    while len(frames) < SEQ_LENGTH:
        frames.append(np.zeros((IMG_SIZE, IMG_SIZE), dtype="float32"))

    # added channel dimension
    return np.stack(frames, axis=0)[..., np.newaxis]

def load_dataset(dataset_dir):
    # Loads all 3 frame sequences, integer labels, and person IDs from the merged folder
    if not os.path.exists(dataset_dir):
        raise FileNotFoundError(f"Dataset directory not found: {dataset_dir}")

    grouped_files = defaultdict(lambda: defaultdict(list))

    for emotion in CLASSES:
        emo_dir = os.path.join(dataset_dir, emotion)
        if not os.path.isdir(emo_dir):
            continue
        for fname in os.listdir(emo_dir):
            if fname.lower().endswith((".png", ".jpg", ".jpeg")):
                parts = os.path.splitext(fname)[0].split("_")
                # Group by SubjectID_SessionID so each video clip stays separate
                seq_id = f"{parts[0]}_{parts[1]}" if len(parts) >= 3 else parts[0]
                grouped_files[emotion][seq_id].append(fname)

    X_list, y_list, groups_list, sources_list = [], [], [], []

    for class_idx, emotion in enumerate(CLASSES):
        emo_dir = os.path.join(dataset_dir, emotion)
        seq_ids = sorted(grouped_files[emotion].keys())
        print(f"Class '{emotion}': {len(seq_ids)} sequences")

        for seq_id in seq_ids:
            seq = load_sequence(grouped_files[emotion][seq_id], emo_dir)
            person_id = seq_id.split("_")[0]

            X_list.append(seq)
            y_list.append(class_idx)
            groups_list.append(person_id)
            sources_list.append(get_dataset_source(person_id))

    X = np.array(X_list, dtype="float32")
    y_int = np.array(y_list)
    groups = np.array(groups_list)
    sources = np.array(sources_list)

    unique_persons = np.unique(groups)
    ravdess_cnt = sum(p.startswith("A") for p in unique_persons)
    cremad_cnt = sum(p.startswith("C") for p in unique_persons)
    ck_cnt = sum(p.startswith("S") for p in unique_persons)

    print(f"\nDataset loaded: X={X.shape}")
    print(f"Unique subjects: {len(unique_persons)} (RAVDESS: {ravdess_cnt}, CREMA-D: {cremad_cnt}, CK+: {ck_cnt})")
    return X, y_int, groups, sources

# Data augmentation consistent across the 3 frames
def augment_sequence(seq):
    # Applies identical geometric and brightness augmentations to all frames in a sequence
    out = seq.copy()
    # 50% chance to mirror horizontally (faces are symmetric, so emotion stays the same)
    flip = np.random.rand() < 0.5
    # rotation (-8 to +8 deg) simulates natural head tilt
    angle = np.random.uniform(-8.0, 8.0)
    # zoom (0.94x to 1.06x) simulates minor camera distance variations
    scale = np.random.uniform(0.94, 1.06)
    # shift (-4 to +4 px on 128x128) stops the CNN from relying on fixed pixel positions
    tx = np.random.uniform(-4.0, 4.0)
    ty = np.random.uniform(-4.0, 4.0)
    # brightness offset (-0.06 to +0.06) handles residual lighting differences after CLAHE
    brightness = np.random.uniform(-0.06, 0.06)

    M = cv2.getRotationMatrix2D((IMG_SIZE / 2, IMG_SIZE / 2), angle, scale)
    M[0, 2] += tx
    M[1, 2] += ty

    for t in range(SEQ_LENGTH):
        frame = out[t, :, :, 0]
        if flip:
            frame = cv2.flip(frame, 1)
        # Mirrors border pixels smoothly instead of adding black bars
        frame = cv2.warpAffine(frame, M, (IMG_SIZE, IMG_SIZE), borderMode=cv2.BORDER_REFLECT_101)
        out[t, :, :, 0] = np.clip(frame + brightness, 0.0, 1.0)

    return out

def train_batch_generator(X_data, y_data, batch_size, class_weights):
    # Yields augmented mini-batches with per-sample class weights
    n_samples = len(X_data)
    y_classes = np.argmax(y_data, axis=1)

    while True:
        indices = np.random.permutation(n_samples)
        for start in range(0, n_samples, batch_size):
            batch_idx = indices[start:start + batch_size]

            if USE_AUGMENTATION:
                X_batch = np.array([augment_sequence(X_data[i]) for i in batch_idx])
            else:
                X_batch = X_data[batch_idx]

            y_batch = y_data[batch_idx]
            sample_weights = np.array([class_weights[c] for c in y_classes[batch_idx]], dtype="float32")
            yield X_batch, y_batch, sample_weights

# DCNN + BiLSTM model
def build_dcnn(frame_shape=(IMG_SIZE, IMG_SIZE, 1)):
    # Builds the 4-block spatial DCNN (32 -> 64 -> 128 -> 256) with L2 regularization
    reg = l2(L2_REG)
    # Frame_shape is now 128x128x1 to capture subtle facial movements while keeping 1 grayscale channel to avoid color bias
    # L2(1e-4) weight decay penalizes large weights so filters do not memorize actor identities
    cnn = Sequential(name="DCNN")

    # (3, 3) filters capture local facial details with few parameters; 'same' keeps border pixels
    # 'elu' + 'he_normal' avoid dead neurons,  BatchNormalization stabilizes training across the 3 datasets
    # Compared to Script 06 (64x64), input is now 128x128x1 to catch finer facial muscle movements,
    # and dropout is lowered (0.15 -> 0.25 vs 0.30 -> 0.35) to prevent underfitting

    # Block 1: 128x128 -> 64x64 (32 filters extract basic edges and textures)
    cnn.add(Conv2D(32, (3, 3), activation="elu", padding="same", kernel_initializer="he_normal", kernel_regularizer=reg, input_shape=frame_shape))
    cnn.add(BatchNormalization())
    cnn.add(Conv2D(32, (3, 3), activation="elu", padding="same", kernel_initializer="he_normal", kernel_regularizer=reg))
    cnn.add(BatchNormalization())
    cnn.add(MaxPooling2D((2, 2)))
    cnn.add(Dropout(0.15))

    # Block 2: 64x64 -> 32x32 (64 filters combine edges into simple shapes)
    cnn.add(Conv2D(64, (3, 3), activation="elu", padding="same", kernel_initializer="he_normal", kernel_regularizer=reg))
    cnn.add(BatchNormalization())
    cnn.add(Conv2D(64, (3, 3), activation="elu", padding="same", kernel_initializer="he_normal", kernel_regularizer=reg))
    cnn.add(BatchNormalization())
    cnn.add(MaxPooling2D((2, 2)))
    cnn.add(Dropout(0.20))

    # Block 3: 32x32 -> 16x16 (128 filters detect eyes, eyebrows, and mouth parts)
    cnn.add(Conv2D(128, (3, 3), activation="elu", padding="same", kernel_initializer="he_normal", kernel_regularizer=reg))
    cnn.add(BatchNormalization())
    cnn.add(Conv2D(128, (3, 3), activation="elu", padding="same", kernel_initializer="he_normal", kernel_regularizer=reg))
    cnn.add(BatchNormalization())
    cnn.add(MaxPooling2D((2, 2)))
    cnn.add(Dropout(0.25))

    # Block 4: 16x16 -> 8x8 (256 filters capture high-level expression features)
    # Added MaxPooling2D so 128x128 images scale down to 8x8
    cnn.add(Conv2D(256, (3, 3), activation="elu", padding="same", kernel_initializer="he_normal", kernel_regularizer=reg))
    cnn.add(BatchNormalization())
    cnn.add(Conv2D(256, (3, 3), activation="elu", padding="same", kernel_initializer="he_normal", kernel_regularizer=reg))
    cnn.add(BatchNormalization())
    cnn.add(MaxPooling2D((2, 2)))
    cnn.add(Dropout(0.25))

    # averages each 8x8 map into 256 features instead of picking only the single brightest pixel
    cnn.add(GlobalAveragePooling2D())
    return cnn


def build_cnn_bilstm(input_shape=INPUT_SHAPE, num_classes=4):
    # Combines TimeDistributed DCNN with stacked Bidirectional LSTMs
    # L2(1e-4) penalizes large weights in recurrent and dense layers to prevent overfitting on training actors
    reg = l2(L2_REG)
    dcnn = build_dcnn(input_shape[1:])
    model = Sequential(name="CNN_BiLSTM")

# TimeDistributed applies the exact same DCNN independently to each of the 3 frames
    model.add(TimeDistributed(dcnn, input_shape=input_shape))

    # Bidirectional LSTMs read the 3-frame sequence forward (onset -> apex) and backward
    # 64 units + return_sequences=True pass all 3 time steps to the second LSTM layer
    # hard_sigmoid ensures compatibility and fast execution on DirectML GPUs
    model.add(Bidirectional(LSTM(64, return_sequences=True, recurrent_activation="hard_sigmoid", kernel_regularizer=reg)))
    # Recurrent dropout lowered to avoid underfitting temporal cues
    model.add(Dropout(0.25))

    # 32 units + return_sequences=False compress the sequence into a single 64-D summary vector
    model.add(Bidirectional(LSTM(32, return_sequences=False, recurrent_activation="hard_sigmoid", kernel_regularizer=reg)))
    # Recurrent dropout lowered
    model.add(Dropout(0.25))

    # Dense(64) with ELU + he_normal mixes spatio-temporal features non-linearly before classification
    # BatchNormalization stabilizes activations before the final decision layer
    model.add(Dense(64, activation="elu", kernel_initializer="he_normal", kernel_regularizer=reg))
    model.add(BatchNormalization())
    # Classifier dropout for smoother gradient flow
    model.add(Dropout(0.35))

    # Softmax turns the 4 logits into emotion probabilities summing to 1
    model.add(Dense(num_classes, activation="softmax"))
    return model

# main
if __name__ == "__main__":
# Load all 3-frame sequences, integer labels, actor IDs, and source corpus tags
    X, y_int, groups, sources = load_dataset(DATA_PATH)
    y_cat = to_categorical(y_int, num_classes=len(CLASSES))

    # Joint stratification key (corpus + emotion) keeps dataset and class ratios balanced in every fold
    strat_labels = [f"{s}_{c}" for s, c in zip(sources, y_int)]
    sgkf = StratifiedGroupKFold(n_splits=N_SPLITS, shuffle=True, random_state=SEED)

    fold_accs, fold_losses = [], []
    all_true, all_pred = [], []
    best_acc = -1.0
    best_history = None
    best_fold = 1

    # Iterate through all 5 folds so every subject is evaluated once in the test set
    for fold, (train_idx, test_idx) in enumerate(sgkf.split(X, strat_labels, groups), start=1):
        # Clear previous fold graph from memory and set a fold-specific random seed
        tf.keras.backend.clear_session()
        tf.random.set_seed(SEED + fold)
        np.random.seed(SEED + fold)

        # Verify zero actor overlap between Train and Test in this fold
        assert set(groups[train_idx]).isdisjoint(set(groups[test_idx])), f"Person overlap in fold {fold}!"

        X_train, y_train = X[train_idx], y_cat[train_idx]
        X_test, y_test = X[test_idx], y_cat[test_idx]

        print(f"\nFold {fold}/{N_SPLITS}")
        for ds in DATASETS:
            n_tr = np.sum(sources[train_idx] == ds)
            n_te = np.sum(sources[test_idx] == ds)
            print(f"{ds}: {n_tr} train / {n_te} test")

        # Balanced class weights compensate for slight sample count differences across emotions
        weights = compute_class_weight("balanced", classes=np.arange(len(CLASSES)), y=y_int[train_idx])
        class_weights = {i: float(w) for i, w in enumerate(weights)}
        # 1.12x boost on fear prevents it from collapsing into sadness without dominating other classes
        class_weights[CLASSES.index("fear")] *= 1.12

        # Switched to Adam(0.0008) with label_smoothing=0.03
        # Lower lr stabilizes 128x128 training, while label smoothing prevents overconfident predictions
        model = build_cnn_bilstm(INPUT_SHAPE, num_classes=len(CLASSES))
        model.compile(
            optimizer=optimizers.Adam(learning_rate=0.0008),
            loss=tf.keras.losses.CategoricalCrossentropy(label_smoothing=0.03),
            metrics=["accuracy"]
        )

        if fold == 1:
            model.summary()

        # ReduceLROnPlateau cuts lr by 30% (factor=0.7) after 8 stagnant epochs
        # EarlyStopping halts after 35 stagnant epochs and keeps the best weights in RAM
        callbacks = [
            ReduceLROnPlateau(monitor="val_accuracy", factor=0.7, patience=8, min_lr=1e-6, verbose=1),
            EarlyStopping(monitor="val_accuracy", patience=PATIENCE, restore_best_weights=True, verbose=1)
        ]

        steps = int(np.ceil(len(X_train) / BATCH_SIZE))
        history = model.fit(
            train_batch_generator(X_train, y_train, BATCH_SIZE, class_weights),
            steps_per_epoch=steps,
            validation_data=(X_test, y_test),
            epochs=EPOCHS,
            callbacks=callbacks,
            verbose=1
        )

        # Evaluate fold performance on unseen actors and collect predictions for the matrix
        loss, acc = model.evaluate(X_test, y_test, verbose=0)
        preds = np.argmax(model.predict(X_test, verbose=0), axis=1)
        trues = np.argmax(y_test, axis=1)

        fold_accs.append(acc * 100)
        fold_losses.append(loss)
        all_true.extend(trues)
        all_pred.extend(preds)

        print(f"Fold {fold} Result Accuracy: {acc * 100:.2f}% | Loss: {loss:.4f}")

        # Save only the best-performing fold model to disk
        if acc > best_acc:
            best_acc = acc
            best_history = history.history
            best_fold = fold
            model.save(os.path.join(RESULTS_DIR, "cnn_bilstm_best_fold.keras"))

    # Plot training history of the best fold
    sns.set_style("whitegrid")
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12, 4))
    ax1.plot(best_history["accuracy"], label="Train")
    ax1.plot(best_history["val_accuracy"], label="Validation")
    ax1.set_title(f"Accuracy (Best Fold {best_fold})")
    ax1.set_xlabel("Epoch")
    ax1.set_ylabel("Accuracy")
    ax1.legend()

    ax2.plot(best_history["loss"], label="Train")
    ax2.plot(best_history["val_loss"], label="Validation")
    ax2.set_title(f"Loss (Best Fold {best_fold})")
    ax2.set_xlabel("Epoch")
    ax2.set_ylabel("Loss")
    ax2.legend()

    plt.tight_layout()
    plt.savefig(os.path.join(RESULTS_DIR, "training_history_best_fold.png"), dpi=150)
    plt.close()

    # Save cumulative 5-fold report and confusion matrix
    mean_acc, std_acc = np.mean(fold_accs), np.std(fold_accs)
    report = classification_report(all_true, all_pred, target_names=CLASSES, zero_division=0)
    cm = confusion_matrix(all_true, all_pred)

    summary_text = (
        f"5-Fold Cross-Validation Results\n"
        f"Mean Accuracy: {mean_acc:.2f}% (+/- {std_acc:.2f}%)\n"
        f"Best Fold: {best_fold} ({best_acc * 100:.2f}%)\n\n"
        f"Classification Report:\n{report}\n"
        f"Confusion Matrix:\n{cm}\n"
    )
    print("\n" + summary_text)

    with open(os.path.join(RESULTS_DIR, "evaluation_report.txt"), "w", encoding="utf-8") as f:
        f.write(summary_text)

    plt.figure(figsize=(6, 5))
    sns.heatmap(cm, annot=True, fmt="d", cmap="Blues", xticklabels=CLASSES, yticklabels=CLASSES)
    plt.title(f"Confusion Matrix (Mean Acc: {mean_acc:.2f}%)")
    plt.xlabel("Predicted")
    plt.ylabel("True")
    plt.tight_layout()
    plt.savefig(os.path.join(RESULTS_DIR, "confusion_matrix_5fold.png"), dpi=150)
    plt.close()