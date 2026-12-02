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
    Dense, Conv2D, MaxPooling2D, GlobalMaxPool2D,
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

MODEL_FILE = os.path.join(RESULTS_DIR, "cnn_bilstm_model.keras")
REPORT_FILE = os.path.join(RESULTS_DIR, "evaluation_report.txt")
HISTORY_PLOT_FILE = os.path.join(RESULTS_DIR, "training_history.png")
CM_PLOT_FILE = os.path.join(RESULTS_DIR, "confusion_matrix.png")

CLASSES = ["happy", "anger", "sadness", "fear"]
DATASETS = ["CK+", "RAVDESS", "CREMA-D"]
SEQ_LENGTH = 3 #frames
IMG_SIZE = 64 #images
INPUT_SHAPE = (SEQ_LENGTH, IMG_SIZE, IMG_SIZE, 1) #1 channel for grayscale

BATCH_SIZE = 32 #standard fast and for generalization
EPOCHS = 100
N_SPLITS = 5  # 80% Train / 20% Test grouped by person
EARLY_STOP_PATIENCE = 45
USE_AUGMENTATION = True # to reduce overfitting on actors
L2_REG = 1e-4 # keeps weights small to not memorize specific faces
RANDOM_SEED = 42 # for reproducibility

np.random.seed(RANDOM_SEED)
tf.random.set_seed(RANDOM_SEED)

# dataset loading and person id extraction
def get_frame_number(filename):
    # Extracts the chronological frame number from the filename
    try:
        name_without_ext = os.path.splitext(filename)[0]
        parts = name_without_ext.split("_")
        return int(parts[2])
    except (IndexError, ValueError):
        return 0

def get_person_id(seq_id):
    # Extracts the actor/subject ID so the same person never appears in both train and test
    seq_id = str(seq_id).strip()

    if seq_id.startswith("A") and "V" in seq_id:
        # RAVDESS: 'A01V01' -> 'A01'
        return seq_id.split("V", 1)[0]

    if seq_id.startswith("C") and "V" in seq_id:
        # CREMA-D: 'C1001V0000' -> 'C1001'
        return seq_id.split("V", 1)[0]

    if seq_id.startswith("S"):
        # CK+: 'S010' stays 'S010'
        return seq_id.split("V", 1)[0] if "V" in seq_id else seq_id

    # Fallback for any other naming format
    return seq_id.split("V", 1)[0] if "V" in seq_id else seq_id

def get_dataset_source(seq_id):
    # Identifies the source dataset from the sequence prefix
    seq_id = str(seq_id).strip()
    if seq_id.startswith("A"):
        return "RAVDESS"
    if seq_id.startswith("C"):
        return "CREMA-D"
    if seq_id.startswith("S"):
        return "CK+"
    return "OTHER"

def load_sequence(files, emotion_dir):
    # Loads 3 grayscale frames, resizes them to 64x64, and normalizes pixels to [0, 1]
    ordered_files = sorted(files, key=get_frame_number)
    frames = []

    for fname in ordered_files[:SEQ_LENGTH]:
        img_path = os.path.join(emotion_dir, fname)
        img = cv2.imread(img_path, cv2.IMREAD_GRAYSCALE)

        if img is None:
            # Fallback black frame if an image is unreadable
            frames.append(np.zeros((IMG_SIZE, IMG_SIZE), dtype="float32"))
        else:
            # avoids aliasing artifacts when resizing images cleanly
            img = cv2.resize(img, (IMG_SIZE, IMG_SIZE), interpolation=cv2.INTER_AREA)
            # Divide by 255.0 so pixel values are between 0 and 1 (helps neural network training)
            frames.append(img.astype("float32") / 255.0)

    # black frames if a sequence has fewer than 3 images
    while len(frames) < SEQ_LENGTH:
        frames.append(np.zeros((IMG_SIZE, IMG_SIZE), dtype="float32"))

    # Stack into shape (3, 64, 64)
    return np.stack(frames, axis=0)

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
                seq_id = fname.split("_")[0]
                grouped_files[emotion][seq_id].append(fname)

    X_list, y_list, groups_list, sources_list = [], [], [], []

    for class_idx, emotion in enumerate(CLASSES):
        emo_dir = os.path.join(dataset_dir, emotion)
        seq_ids = sorted(grouped_files[emotion].keys())
        print(f"Class '{emotion}': {len(seq_ids)} sequences")

        for seq_id in seq_ids:
            seq = load_sequence(grouped_files[emotion][seq_id], emo_dir)
            # Add channel dimension -> (3, 64, 64, 1)
            X_list.append(seq[..., np.newaxis])
            y_list.append(class_idx)
            groups_list.append(get_person_id(seq_id))
            sources_list.append(get_dataset_source(seq_id))

    X = np.stack(X_list, axis=0)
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

def print_split_summary(train_idx, test_idx, y_int, groups, sources):
    # Builds a summary table verifying the 80/20 split across datasets and emotions
    lines = ["Dataset and Class Split (Train vs Test)"]
    for ds in DATASETS:
        tr = train_idx[sources[train_idx] == ds]
        te = test_idx[sources[test_idx] == ds]
        total = len(tr) + len(te)
        if total == 0:
            continue

        tr_pct = (len(tr) / total) * 100
        te_pct = (len(te) / total) * 100
        tr_subj = len(np.unique(groups[tr]))
        te_subj = len(np.unique(groups[te]))

        per_class = ", ".join(
            f"{emo}: {np.sum(y_int[tr] == i)}/{np.sum(y_int[te] == i)}"
            for i, emo in enumerate(CLASSES)
        )
        lines.append(
            f"{ds:<8} Train: {len(tr):4d} ({tr_pct:4.1f}%, {tr_subj:2d} subj) | "
            f"Test: {len(te):3d} ({te_pct:4.1f}%, {te_subj:2d} subj) | [{per_class}]"
        )
    return "\n".join(lines)

# Data augmentation consistent across the 3 frames
def augment_sequence(seq, rng):
    #Applies identical geometric and brightness augmentations to all frames in a sequence
    out = seq.copy()
    # 50% chance to mirror horizontally (faces are symmetric, so emotion stays the same)
    do_flip = rng.random() < 0.5
    # Small rotation (-8 to +8 deg) simulates natural head tilt
    angle = float(rng.uniform(-8.0, 8.0))
    # no zoom
    scale = 1.0
    # Small shift (-2 to +2 px) stops the CNN from relying on fixed pixel positions
    tx = float(rng.uniform(-2.0, 2.0))
    ty = float(rng.uniform(-2.0, 2.0))
    # Brightness offset (-0.08 to +0.08) handles lighting differences across datasets
    bright_delta = float(rng.uniform(-0.08, 0.08))

    center = (IMG_SIZE / 2.0, IMG_SIZE / 2.0)
    rot_mat = cv2.getRotationMatrix2D(center, angle, scale)
    rot_mat[0, 2] += tx
    rot_mat[1, 2] += ty

    for t in range(SEQ_LENGTH):
        frame = out[t, :, :, 0]
        if do_flip:
            frame = cv2.flip(frame, 1)
        # mirrors border pixels smoothly instead of adding black bars
        frame = cv2.warpAffine(
            frame, rot_mat, (IMG_SIZE, IMG_SIZE),
            flags=cv2.INTER_LINEAR,
            borderMode=cv2.BORDER_REFLECT_101
        )
        frame = np.clip(frame + bright_delta, 0.0, 1.0).astype("float32")
        out[t, :, :, 0] = frame

    return out

def train_batch_generator(X_data, y_data, batch_size, class_weights, seed=42):
    #augmented training batches (with per-sample class weights)
    rng = np.random.default_rng(seed)
    n_samples = len(X_data)
    y_classes = np.argmax(y_data, axis=-1)
    
    while True:
        indices = rng.permutation(n_samples)
        for start in range(0, n_samples, batch_size):
            batch_idx = indices[start:start + batch_size]

            if USE_AUGMENTATION:
                X_batch = np.stack([augment_sequence(X_data[i], rng) for i in batch_idx], axis=0)
            else:
                X_batch = X_data[batch_idx]

            y_batch = y_data[batch_idx]
            sample_weights = np.array([class_weights[int(c)] for c in y_classes[batch_idx]], dtype="float32")
            yield X_batch, y_batch, sample_weights

# DCNN + BiLSTM 
def build_dcnn(frame_shape=(IMG_SIZE, IMG_SIZE, 1)):
    #Builds a 4-block spatial DCNN (32 -> 64 -> 128 -> 256) with L2 regularization
    reg = l2(L2_REG)
    cnn = Sequential(name="DCNN")

    # (3, 3) kernels capture local details with few parameters; 'same' keeps border pixels
    # 'elu' avoids dead neurons; 'he_normal' initializes weights properly for ELU
    # BatchNormalization stabilizes layer outputs; MaxPooling2D((2, 2)) halves image size
    # Dropout (0.30 -> 0.35) randomly disables neurons so the CNN cannot memorize actors

    # Block 1: 64x64 -> 32x32
    cnn.add(Conv2D(32, (3, 3), activation="elu", padding="same", kernel_initializer="he_normal",
                   kernel_regularizer=reg, input_shape=frame_shape))
    cnn.add(BatchNormalization())
    cnn.add(Conv2D(32, (3, 3), activation="elu", padding="same", kernel_initializer="he_normal",
                   kernel_regularizer=reg))
    cnn.add(BatchNormalization())
    cnn.add(MaxPooling2D((2, 2)))
    cnn.add(Dropout(0.30))

    # Block 2: 32x32 -> 16x16
    cnn.add(Conv2D(64, (3, 3), activation="elu", padding="same", kernel_initializer="he_normal",
                   kernel_regularizer=reg))
    cnn.add(BatchNormalization())
    cnn.add(Conv2D(64, (3, 3), activation="elu", padding="same", kernel_initializer="he_normal",
                   kernel_regularizer=reg))
    cnn.add(BatchNormalization())
    cnn.add(MaxPooling2D((2, 2)))
    cnn.add(Dropout(0.35))

    # Block 3: 16x16 -> 8x8
    cnn.add(Conv2D(128, (3, 3), activation="elu", padding="same", kernel_initializer="he_normal",
                   kernel_regularizer=reg))
    cnn.add(BatchNormalization())
    cnn.add(Conv2D(128, (3, 3), activation="elu", padding="same", kernel_initializer="he_normal",
                   kernel_regularizer=reg))
    cnn.add(BatchNormalization())
    cnn.add(MaxPooling2D((2, 2)))
    cnn.add(Dropout(0.35))

    # Block 4: 8x8 feature maps -> 256 strongest features via GlobalMaxPool2D
    cnn.add(Conv2D(256, (3, 3), activation="elu", padding="same", kernel_initializer="he_normal",
                   kernel_regularizer=reg))
    cnn.add(BatchNormalization())
    cnn.add(Conv2D(256, (3, 3), activation="elu", padding="same", kernel_initializer="he_normal",
                   kernel_regularizer=reg))
    cnn.add(BatchNormalization())
    cnn.add(Dropout(0.35))

    # Keeps the strongest activation from each of the 256 feature maps
    cnn.add(GlobalMaxPool2D())
    return cnn

def build_cnn_bilstm(input_shape=INPUT_SHAPE, num_classes=4):
    #Combines TimeDistributed compact DCNN with stacked Bidirectional LSTMs
    reg = l2(L2_REG)
    dcnn = build_dcnn(input_shape[1:])
    model = Sequential(name="CNN_BiLSTM")

    # TimeDistributed applies the exact same DCNN to each of the 3 frames independently
    model.add(TimeDistributed(dcnn, input_shape=input_shape))

    # Bidirectional LSTMs read the 3-frame sequence forward and backward in time
    # hard_sigmoid speeds up gate computation; 64 to 32 units compress temporal features
    # return_sequences=True passes all 3 time steps to the second LSTM layer
    model.add(Bidirectional(LSTM(64, return_sequences=True, recurrent_activation="hard_sigmoid",
                                 kernel_regularizer=reg)))
    model.add(Dropout(0.30))

    # return_sequences=False outputs a single summary vector for the whole sequence
    model.add(Bidirectional(LSTM(32, return_sequences=False, recurrent_activation="hard_sigmoid",
                                 kernel_regularizer=reg)))
    model.add(Dropout(0.35))

    # Dense(64) mixes spatio-temporal features; Dropout(0.50) strongly regularizes the classifier head
    model.add(Dense(64, activation="elu", kernel_initializer="he_normal", kernel_regularizer=reg))
    model.add(BatchNormalization())
    model.add(Dropout(0.50))

    # Softmax turns the 4 final logits into emotion probabilities summing to 1
    model.add(Dense(num_classes, activation="softmax"))
    return model

# main
if __name__ == "__main__":
    # Load data
    X, y_int, groups, sources = load_dataset(DATA_PATH)

    # Split 80% Train 20% Test grouped by person and stratified by dataset and emotion
    strat_key = np.array([f"{src}_{emo}" for src, emo in zip(sources, y_int)])
    sgkf = StratifiedGroupKFold(n_splits=N_SPLITS, shuffle=True, random_state=RANDOM_SEED)
    train_idx, test_idx = next(sgkf.split(X, strat_key, groups))

    # Verify zero subject overlap between Train and Test
    assert set(groups[train_idx]).isdisjoint(set(groups[test_idx])), "Person overlap detected"

    y_cat = to_categorical(y_int, num_classes=len(CLASSES))
    X_train, y_train = X[train_idx], y_cat[train_idx]
    X_test, y_test = X[test_idx], y_cat[test_idx]

    total_seqs = len(train_idx) + len(test_idx)
    print(f"Train sequences: {len(train_idx)} ({len(train_idx)/total_seqs*100:.1f}%), persons: {len(np.unique(groups[train_idx]))}")
    print(f"Test sequences: {len(test_idx)} ({len(test_idx)/total_seqs*100:.1f}%), persons: {len(np.unique(groups[test_idx]))}")

    split_summary = print_split_summary(train_idx, test_idx, y_int, groups, sources)
    print("\n" + split_summary + "\n")

    # Compute balanced class weights so minority emotions are not ignored during training
    weights = compute_class_weight("balanced", classes=np.arange(len(CLASSES)), y=y_int[train_idx])
    class_weights = {int(i): float(w) for i, w in enumerate(weights)}
    print("Class weights:", {CLASSES[k]: round(v, 3) for k, v in class_weights.items()})

    # Build and compile the model
    # Nadam (lr=0.001) combines Adam with Nesterov momentum for smooth convergence
    # categorical_crossentropy is the standard loss for multi-class one-hot classification
    model = build_cnn_bilstm(INPUT_SHAPE, num_classes=len(CLASSES))
    model.compile(
        loss="categorical_crossentropy",
        optimizer=optimizers.Nadam(learning_rate=0.001),
        metrics=["accuracy"]
    )
    model.summary()

    # Training
    # ReduceLROnPlateau lowers learning rate by 20% (factor=0.8) if val_accuracy stalls for 7 epochs
    # EarlyStopping stops if val_accuracy does not improve for 45 epochs and keeps the best weights in RAM
    callbacks = [
        ReduceLROnPlateau(monitor="val_accuracy", factor=0.8, patience=7, min_lr=1e-7, verbose=1),
        EarlyStopping(monitor="val_accuracy", patience=EARLY_STOP_PATIENCE, restore_best_weights=True, verbose=1)
    ]

    steps_per_epoch = int(np.ceil(len(X_train) / BATCH_SIZE))
    train_gen = train_batch_generator(X_train, y_train, BATCH_SIZE, class_weights, seed=RANDOM_SEED)

    history = model.fit(
        train_gen,
        steps_per_epoch=steps_per_epoch,
        validation_data=(X_test, y_test),
        epochs=EPOCHS,
        callbacks=callbacks,
        verbose=1
    )

    # Save the final best model once training finishes
    model.save(MODEL_FILE)

    # Plot accuracy and loss curves
    hist_dict = history.history
    epochs_range = range(1, len(hist_dict["accuracy"]) + 1)
    sns.set_style("whitegrid")
    fig, axes = plt.subplots(1, 2, figsize=(12, 4))

    axes[0].plot(epochs_range, hist_dict["accuracy"], label="Train")
    axes[0].plot(epochs_range, hist_dict["val_accuracy"], label="Test")
    axes[0].set_title("Model Accuracy")
    axes[0].set_xlabel("Epoch")
    axes[0].set_ylabel("Accuracy")
    axes[0].legend()

    axes[1].plot(epochs_range, hist_dict["loss"], label="Train")
    axes[1].plot(epochs_range, hist_dict["val_loss"], label="Test")
    axes[1].set_title("Model Loss")
    axes[1].set_xlabel("Epoch")
    axes[1].set_ylabel("Loss")
    axes[1].legend()

    plt.tight_layout()
    plt.savefig(HISTORY_PLOT_FILE, dpi=150)
    plt.close()

    # Final evaluation on unseen actors
    test_loss, test_acc = model.evaluate(X_test, y_test, verbose=0)
    y_pred = np.argmax(model.predict(X_test), axis=-1)
    y_true = np.argmax(y_test, axis=-1)

    report_str = classification_report(y_true, y_pred, target_names=CLASSES, zero_division=0)
    cm = confusion_matrix(y_true, y_pred)

    report_lines = [
        "EVALUATION REPORT",
        f"Classes: {CLASSES} | Input shape: {INPUT_SHAPE}",
        f"Train sequences: {len(train_idx)} ({len(np.unique(groups[train_idx]))} persons)",
        f"Test sequences:  {len(test_idx)} ({len(np.unique(groups[test_idx]))} persons)",
        "",
        split_summary,
        "",
        f"Test Accuracy: {test_acc * 100:.2f}% | Test Loss: {test_loss:.4f}",
        "",
        "Classification Report",
        report_str,
        "Confusion Matrix",
        np.array2string(cm),
        ""
    ]
    full_report = "\n".join(report_lines)
    print("\n" + full_report)

    with open(REPORT_FILE, "w", encoding="utf-8") as f:
        f.write(full_report)

    plt.figure(figsize=(6, 5))
    sns.heatmap(cm, annot=True, fmt="d", cmap="Blues", xticklabels=CLASSES, yticklabels=CLASSES)
    plt.title("Confusion Matrix (Test Set)")
    plt.xlabel("Predicted Emotion")
    plt.ylabel("True Emotion")
    plt.tight_layout()
    plt.savefig(CM_PLOT_FILE, dpi=150)
    plt.close()

    print(f"Saved model, plots, and report in: {RESULTS_DIR}")