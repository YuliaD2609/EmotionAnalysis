import os
import cv2
import numpy as np
import seaborn as sns
import matplotlib.pyplot as plt
from collections import defaultdict

import tensorflow as tf
from tensorflow.keras import optimizers
# Added L2 weight decay to penalize large weights and stop convolutional
# filters from memorizing actor specific facial traits in the training set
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

MODEL_PATH = os.path.join(RESULTS_DIR, "cnn_bilstm_model.keras")
REPORT_TXT_FILE = os.path.join(RESULTS_DIR, "evaluation_report.txt")
HISTORY_PLOT_FILE = os.path.join(RESULTS_DIR, "training_history.png")
CM_PLOT_FILE = os.path.join(RESULTS_DIR, "confusion_matrix.png")

# Added 'surprise' (present in both CK+ and RAVDESS) to evaluate 5-class discrimination
# on improved face crops before standardizing on the 4 emotions shared with CREMA-D.
CLASSES = ["surprise", "happy", "anger", "sadness", "fear"]
SEQ_LENGTH = 3
IMG_SIZE = 48
INPUT_SHAPE = (SEQ_LENGTH, IMG_SIZE, IMG_SIZE, 1)

BATCH_SIZE = 32
EPOCHS = 100
N_SPLITS = 5  # 80% Train / 20% Test grouped by person
EARLY_STOP_PATIENCE = 45
# Balanced undersampling inside both Train and Test so every emotion has an equal sample count
BALANCE_CLASSES = True
# Enables data augmentation to artificially expand pose, head tilt, and lighting diversity across training subjects
USE_AUGMENTATION = True
# added L2 regularization factor (0.0001). Strong enough to not have cross subject
# overfitting without preventing feature learning
L2_REG = 1e-4
RANDOM_SEED = 42 #for reproducibility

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
        # CK+: 'S010' stays 'S010' (strip 'V...' if present)
        return seq_id.split("V", 1)[0] if "V" in seq_id else seq_id

    # Fallback for any other naming format
    return seq_id.split("V", 1)[0] if "V" in seq_id else seq_id


def sort_by_frame(files):
    # Sorts frame filenames in chronological order
    return sorted(files, key=get_frame_number)

def load_3frame_sequence(files, root_dir, class_name):
    # Loads 3 grayscale frames, resizes them to 48x48, and normalizes pixels to [0, 1]
    class_dir = os.path.join(root_dir, class_name)
    frames = []

    for f in files[:SEQ_LENGTH]:
        img_path = os.path.join(class_dir, f)
        img = cv2.imread(img_path, cv2.IMREAD_GRAYSCALE)
        if img is None:
            frames.append(np.zeros((IMG_SIZE, IMG_SIZE), dtype="float32"))
        else:
            img = cv2.resize(img, (IMG_SIZE, IMG_SIZE))
            frames.append(img.astype("float32") / 255.0)

    # black frames if a sequence has less than 3 frames
    while len(frames) < SEQ_LENGTH:
        frames.append(np.zeros((IMG_SIZE, IMG_SIZE), dtype="float32"))

    return np.stack(frames, axis=0)

def load_dataset(dataset_dir):
    # Loads all 3-frame sequences, integer labels, and person IDs from the merged folder
    if not os.path.exists(dataset_dir):
        raise FileNotFoundError(f"Dataset directory not found: {dataset_dir}")

    data_filenames = defaultdict(lambda: defaultdict(list))

    for emotion in os.listdir(dataset_dir):
        emo_dir = os.path.join(dataset_dir, emotion)
        if os.path.isdir(emo_dir) and emotion in CLASSES:
            for f in os.listdir(emo_dir):
                if f.lower().endswith((".png", ".jpg", ".jpeg")):
                    seq_id = f.split("_")[0]
                    data_filenames[emotion][seq_id].append(f)

    X_list, y_list, groups_list = [], [], []
    for idx, emo in enumerate(CLASSES):
        seq_ids = sorted(data_filenames[emo].keys())
        print(f"Class '{emo}': {len(seq_ids)} sequences found")

        for seq_id in seq_ids:
            sorted_files = sort_by_frame(data_filenames[emo][seq_id])
            seq_array = load_3frame_sequence(sorted_files, dataset_dir, emo)[..., np.newaxis]
            X_list.append(seq_array)
            y_list.append(idx)
            groups_list.append(get_person_id(seq_id))

    X = np.stack(X_list, axis=0)
    y_int = np.array(y_list)
    groups = np.array(groups_list)

    # Prints unique subject counts per dataset to verify dataset composition
    unique_persons = np.unique(groups)
    ravdess_cnt = sum(p.startswith("A") for p in unique_persons)
    cremad_cnt = sum(p.startswith("C") for p in unique_persons)
    ck_cnt = sum(p.startswith("S") for p in unique_persons)

    print(f"\nDataset loaded: X={X.shape}")
    print(f"Unique subjects: {len(unique_persons)} (RAVDESS: {ravdess_cnt}, CREMA-D: {cremad_cnt}, CK+: {ck_cnt})")
    return X, y_int, groups

def balance_split_indices(indices, y_int, seed=42):
    # Undersamples each class to the same count within a split without mixing subjects
    rng = np.random.default_rng(seed)
    class_indices = [indices[y_int[indices] == c] for c in range(len(CLASSES))]
    min_per_class = min(len(c_idx) for c_idx in class_indices)

    balanced = [rng.choice(c_idx, size=min_per_class, replace=False) for c_idx in class_indices]
    merged = np.concatenate(balanced)
    rng.shuffle(merged)
    return merged, min_per_class

# Data augemntation consistent across the 3 frames
def augment_sequence(seq, rng):
    # Applies identical geometric and brightness augmentations to all frames in a sequence
    # Keeping parameters identical across the frames preserves temporal motion coherence
    out = seq.copy()
    # 50% horizontal flip: faces are symmetric, doubling effective pose variety
    do_flip = bool(rng.random() < 0.5)
    # rotation (-8 to +8 deg): simulates natural head tilt without distorting facial geometry
    angle = float(rng.uniform(-8.0, 8.0))
    # zoom (0.94x to 1.06x): simulates small variations in camera distance
    scale = float(rng.uniform(0.94, 1.06))
    # translation (-2 to +2 px on 48px): stops filters from relying on fixed coordinates
    tx = float(rng.uniform(-2.0, 2.0))
    ty = float(rng.uniform(-2.0, 2.0))
    # Brightness offset (-0.08 to +0.08): improves robustness to studio vs lab lighting differences
    bright_delta = float(rng.uniform(-0.08, 0.08))

    center = (IMG_SIZE / 2.0, IMG_SIZE / 2.0)
    rot_mat = cv2.getRotationMatrix2D(center, angle, scale)
    rot_mat[0, 2] += tx
    rot_mat[1, 2] += ty

    for t in range(out.shape[0]):
        frame = out[t, :, :, 0]
        if do_flip:
            frame = cv2.flip(frame, 1)
        # mirrors edge pixels smoothly instead of creating artificial black borders
        frame = cv2.warpAffine(
            frame, rot_mat, (IMG_SIZE, IMG_SIZE),
            flags=cv2.INTER_LINEAR,
            borderMode=cv2.BORDER_REFLECT_101
        )
        frame = np.clip(frame + bright_delta, 0.0, 1.0).astype("float32")
        out[t, :, :, 0] = frame

    return out

def augmented_data_generator(X_data, y_data, batch_size=32, class_weight_dict=None, seed=42):
    # augmented training batches (with sample weights if class_weight_dict is provided)
    rng = np.random.default_rng(seed)
    n_samples = len(X_data)
    y_classes = np.argmax(y_data, axis=-1)

    while True:
        indices = rng.permutation(n_samples)
        for start in range(0, n_samples, batch_size):
            batch_idx = indices[start:start + batch_size]
            X_batch = np.stack([augment_sequence(X_data[i], rng) for i in batch_idx], axis=0)
            y_batch = y_data[batch_idx]

            if class_weight_dict is not None:
                sample_weights = np.array([class_weight_dict[int(c)] for c in y_classes[batch_idx]], dtype="float32")
                yield X_batch, y_batch, sample_weights
            else:
                yield X_batch, y_batch

# DCNN + BiLSTM Architecture
# All filter depths (32->64->128->256) and recurrent units (64->32) are halved and regularized with L2
def build_dcnn(input_shape=(48, 48, 1)):
    # Builds a compact 4-block spatial DCNN (32 -> 64 -> 128 -> 256) with L2 regularization
    reg = l2(L2_REG)
    net = Sequential(name="DCNN")

    # Block 1: 32 filters + L2(1e-4)
    # Dropout lowered from 0.45 to 0.30 because L2 weight decay and augmentation share regularization
    net.add(Conv2D(32, (3, 3), activation="elu", padding="same", kernel_initializer="he_normal", kernel_regularizer=reg, input_shape=input_shape))
    net.add(BatchNormalization())
    net.add(Conv2D(32, (3, 3), activation="elu", padding="same", kernel_initializer="he_normal", kernel_regularizer=reg))
    net.add(BatchNormalization())
    net.add(MaxPooling2D((2, 2)))
    net.add(Dropout(0.30))

    # Block 2: 64 filters, Dropout lowered from 0.45 to 0.35
    net.add(Conv2D(64, (3, 3), activation="elu", padding="same", kernel_initializer="he_normal", kernel_regularizer=reg))
    net.add(BatchNormalization())
    net.add(Conv2D(64, (3, 3), activation="elu", padding="same", kernel_initializer="he_normal", kernel_regularizer=reg))
    net.add(BatchNormalization())
    net.add(MaxPooling2D((2, 2)))
    net.add(Dropout(0.35))

    # Block 3: 128 filters (halved from 256), Dropout lowered from 0.40 to 0.35
    net.add(Conv2D(128, (3, 3), activation="elu", padding="same", kernel_initializer="he_normal", kernel_regularizer=reg))
    net.add(BatchNormalization())
    net.add(Conv2D(128, (3, 3), activation="elu", padding="same", kernel_initializer="he_normal", kernel_regularizer=reg))
    net.add(BatchNormalization())
    net.add(MaxPooling2D((2, 2)))
    net.add(Dropout(0.35))

    # Block 4: 256 filters, Dropout lowered from 0.40 to 0.35
    net.add(Conv2D(256, (3, 3), activation="elu", padding="same", kernel_initializer="he_normal", kernel_regularizer=reg))
    net.add(BatchNormalization())
    net.add(Conv2D(256, (3, 3), activation="elu", padding="same", kernel_initializer="he_normal", kernel_regularizer=reg))
    net.add(BatchNormalization())
    net.add(Dropout(0.35))

    # Extracts the peak activation from each of the 256 6x6 feature maps
    net.add(GlobalMaxPool2D())
    return net

def build_cnn_bilstm(input_shape=(3, 48, 48, 1), num_classes=5):
    #Combines TimeDistributed compact DCNN with stacked Bidirectional LSTMs
    reg = l2(L2_REG)
    dcnn = build_dcnn(input_shape[1:])
    model = Sequential(name="convolutional_Bidirectional_LSTM")

    # BiLSTM units halved (128->64 and 64->32) + L2 to prevent temporal overfitting
    # Dropout slightly reduced,  hard_sigmoid for DirectML GPU support
    model.add(TimeDistributed(dcnn, input_shape=input_shape, name="time_distributed"))
    model.add(Bidirectional(LSTM(64, return_sequences=True, recurrent_activation="hard_sigmoid", kernel_regularizer=reg, name="bidirect_lstm_1")))
    model.add(Dropout(0.30))
    model.add(Bidirectional(LSTM(32, return_sequences=False, recurrent_activation="hard_sigmoid", kernel_regularizer=reg, name="bidirect_lstm_2")))
    model.add(Dropout(0.35))

    # Classifier head reduced from Dense(128) + Dropout(0.70) to Dense(64) + Dropout(0.50)
    # with a smaller feature extractor, 70% dropout would give probblems to the gradient flow
    model.add(Dense(64, activation="elu", kernel_initializer="he_normal", kernel_regularizer=reg))
    model.add(BatchNormalization())
    model.add(Dropout(0.50))
    model.add(Dense(num_classes, activation="softmax", name="out_layer"))
    return model

# main
if __name__ == "__main__":
    X, y_int, groups = load_dataset(DATA_PATH)

    # Subject independent 80% Train / 20% Test split grouped by person ID and stratified by class
    sgkf = StratifiedGroupKFold(n_splits=N_SPLITS)
    train_idx, test_idx = next(sgkf.split(X, y_int, groups))

    assert set(groups[train_idx]).isdisjoint(set(groups[test_idx])), "Person overlap detected between Train and Test!"

    if BALANCE_CLASSES:
        train_idx, train_per_class = balance_split_indices(train_idx, y_int, seed=RANDOM_SEED)
        test_idx, test_per_class = balance_split_indices(test_idx, y_int, seed=RANDOM_SEED + 1)
        print(f"Balanced classes {train_per_class} samples/class in Train ({len(train_idx)} total), "
              f"{test_per_class} samples/class in Test ({len(test_idx)} total)")

    y_cat = to_categorical(y_int, num_classes=len(CLASSES))
    X_train, y_train = X[train_idx], y_cat[train_idx]
    X_test, y_test = X[test_idx], y_cat[test_idx]
    y_train_int = y_int[train_idx]

    print(f"Train sequences: {len(train_idx)}, persons: {len(np.unique(groups[train_idx]))}")
    print(f"Test sequences: {len(test_idx)}, persons: {len(np.unique(groups[test_idx]))}")

    weights = compute_class_weight(
        class_weight="balanced",
        classes=np.arange(len(CLASSES)),
        y=y_train_int
    )
    class_weight_dict = {int(i): float(w) for i, w in enumerate(weights)}
    print("Computed Class Weights (Train):", {CLASSES[k]: round(v, 4) for k, v in class_weight_dict.items()})

    # Nadam(lr=0.001) and categorical_crossentropy kept identical to Script 03 for fair comparison.
    print("\n[START] Initializing compact model...")
    model = build_cnn_bilstm(INPUT_SHAPE, num_classes=len(CLASSES))
    model.compile(
        loss="categorical_crossentropy",
        optimizer=optimizers.Nadam(learning_rate=0.001),
        metrics=["accuracy"]
    )
    model.summary()

    callbacks = [
        ReduceLROnPlateau(monitor="val_accuracy", factor=0.8, patience=7, min_lr=1e-7, verbose=1),
        EarlyStopping(monitor="val_accuracy", patience=EARLY_STOP_PATIENCE, restore_best_weights=True, verbose=1)
    ]

    if USE_AUGMENTATION:
        steps_per_epoch = int(np.ceil(len(X_train) / BATCH_SIZE))
        train_gen = augmented_data_generator(
            X_train, y_train,
            batch_size=BATCH_SIZE,
            class_weight_dict=class_weight_dict,
            seed=RANDOM_SEED
        )
        history = model.fit(
            train_gen,
            steps_per_epoch=steps_per_epoch,
            validation_data=(X_test, y_test),
            epochs=EPOCHS,
            callbacks=callbacks,
            verbose=1
        )
    else:
        history = model.fit(
            X_train, y_train,
            validation_data=(X_test, y_test),
            batch_size=BATCH_SIZE,
            epochs=EPOCHS,
            class_weight=class_weight_dict,
            callbacks=callbacks,
            verbose=1
        )

    # Directly saves the best weights restored in RAM by EarlyStopping
    model.save(MODEL_PATH)
    hist_dict = history.history

    if "accuracy" in hist_dict and len(hist_dict["accuracy"]) > 0:
        epochs_range = list(range(1, len(hist_dict["accuracy"]) + 1))
        sns.set_style("whitegrid")
        fig, axes = plt.subplots(1, 2, figsize=(12, 4))

        sns.lineplot(x=epochs_range, y=hist_dict["accuracy"], label="Train", ax=axes[0])
        sns.lineplot(x=epochs_range, y=hist_dict["val_accuracy"], label="Test", ax=axes[0])
        axes[0].set_title("Model Accuracy (Augmented + Compact Subject-Grouped)")
        axes[0].set_xlabel("Epochs")
        axes[0].set_ylabel("Accuracy")

        sns.lineplot(x=epochs_range, y=hist_dict["loss"], label="Train", ax=axes[1])
        sns.lineplot(x=epochs_range, y=hist_dict["val_loss"], label="Test", ax=axes[1])
        axes[1].set_title("Model Loss (Augmented + Compact Subject-Grouped)")
        axes[1].set_xlabel("Epochs")
        axes[1].set_ylabel("Loss")

        plt.tight_layout()
        plt.savefig(HISTORY_PLOT_FILE, dpi=150)
        plt.close()

    test_loss, test_acc = model.evaluate(X_test, y_test, verbose=0)
    y_pred = np.argmax(model.predict(X_test), axis=-1)
    y_true = np.argmax(y_test, axis=-1)

    report_str = classification_report(y_true, y_pred, target_names=CLASSES, zero_division=0)
    cm = confusion_matrix(y_true, y_pred)

    summary_lines = [
        "EVALUATION REPORT",
        f"Balance Classes: {BALANCE_CLASSES} | Augmentation: {USE_AUGMENTATION} | L2: {L2_REG}",
        f"Train sequences: {len(train_idx)} (unique persons: {len(np.unique(groups[train_idx]))})",
        f"Test sequences:  {len(test_idx)} (unique persons: {len(np.unique(groups[test_idx]))})",
        f"Completed epochs: {len(hist_dict.get('accuracy', []))}/{EPOCHS}",
        f"Test Accuracy: {test_acc * 100:.2f}% | Test Loss: {test_loss:.4f}",
        "",
        "Classification Report",
        report_str,
        "Confusion Matrix (rows=true, cols=pred)",
        f"Classes: {CLASSES}",
        np.array2string(cm),
        ""
    ]
    full_report_text = "\n".join(summary_lines)

    print("\n" + full_report_text)
    with open(REPORT_TXT_FILE, "w", encoding="utf-8") as f:
        f.write(full_report_text)

    plt.figure(figsize=(6, 5))
    sns.heatmap(cm, annot=True, fmt="d", cmap="Blues", xticklabels=CLASSES, yticklabels=CLASSES)
    plt.title("Confusion Matrix - Augmented + Compact Subject-Grouped")
    plt.xlabel("Predicted Emotion")
    plt.ylabel("True Emotion")
    plt.tight_layout()
    plt.savefig(CM_PLOT_FILE, dpi=150)
    plt.close()

    print(f"All results and text report saved in: {RESULTS_DIR}")