import os
import json
import cv2
import numpy as np
import seaborn as sns
import matplotlib.pyplot as plt
from collections import defaultdict

import tensorflow as tf
from tensorflow.keras import optimizers
from tensorflow.keras.models import Sequential
from tensorflow.keras.layers import (
    Dense, Conv2D, MaxPooling2D, GlobalMaxPool2D,
    TimeDistributed, LSTM, Bidirectional,
    Dropout, BatchNormalization
)
from tensorflow.keras.callbacks import ReduceLROnPlateau, EarlyStopping, ModelCheckpoint
from tensorflow.keras.utils import to_categorical
# Replaced random train_test_split with StratifiedGroupKFold
# so all videos from the same actor stay strictly in either Train or Test (prevents subject data leakage).
from sklearn.model_selection import StratifiedGroupKFold
# Added to compute class weights inversely proportional to class frequency
from sklearn.utils.class_weight import compute_class_weight
from sklearn.metrics import classification_report, confusion_matrix

# paths and configurations
BASE_DIR = os.path.dirname(os.path.abspath(__file__))
DATA_PATH = os.path.join(BASE_DIR, "datasets", "emotions")
RESULTS_DIR = os.path.join(BASE_DIR, "results")
os.makedirs(RESULTS_DIR, exist_ok=True)

CHECKPOINT_LATEST = os.path.join(RESULTS_DIR, "checkpoint_latest.keras")
CHECKPOINT_BEST = os.path.join(RESULTS_DIR, "cnn_bilstm_model.keras")
STATE_FILE = os.path.join(RESULTS_DIR, "training_state.json")
REPORT_TXT_FILE = os.path.join(RESULTS_DIR, "evaluation_report.txt")

CLASSES = ["happy", "anger", "sadness", "fear"]
SEQ_LENGTH = 3
IMG_SIZE = 48
# Single sample tensor shape: (3 time steps, 48px height, 48px width, 1 grayscale channel)
INPUT_SHAPE = (SEQ_LENGTH, IMG_SIZE, IMG_SIZE, 1)

# Batch size 32: standard balance between GPU throughput and gradient noise for better generalization
BATCH_SIZE = 32
# Upper bound on training epochs (EarlyStopping stops training earlier once validation stalls)
EPOCHS = 100
N_SPLITS = 5  # the first fold is 80% train and 20% test
EARLY_STOP_PATIENCE = 45 # Increased patience from 20 to 45 epochs.
BALANCE_CLASSES = True  # Equal number of samples per class in Train and in Test
RANDOM_SEED = 42 # to be reproducible

# Dataset loading
def get_frame_number(filename):
    # Extracts the chronological frame number from the filename
    name_without_ext = os.path.splitext(filename)[0]
    parts = name_without_ext.split("_")  
    return int(parts[2])

def get_person_id(seq_id):
    #Extracts person ID for subject independent splitting:
    seq_id = str(seq_id).strip()

    if seq_id.startswith("A") and "V" in seq_id:
        # RAVDESS: 'A01V01' -> 'A01'
        return seq_id.split("V", 1)[0]

    if seq_id.startswith("C") and "V" in seq_id:
        # CREMA-D: 'C1001V0000' -> 'C1001'
        return seq_id.split("V", 1)[0]

    if seq_id.startswith("S"):
        # CK+: 'S010' stays 'S010'; if a video suffix like 'V...' is present, strip it
        return seq_id.split("V", 1)[0] if "V" in seq_id else seq_id

    # Fallback for any other naming convention
    return seq_id.split("V", 1)[0] if "V" in seq_id else seq_id

def sort_by_frame(files):
    #Sorts frame filenames in chronological order
    return sorted(files, key=get_frame_number)

def load_sequence(files, dataset_dir, emotion):
    # Loads 3 grayscale frames, resizes to 48x48, and normalizes pixels to [0.0, 1.0]
    emo_dir = os.path.join(dataset_dir, emotion)
    frames = []

    # Take at most SEQ_LENGTH sorted frames
    for fname in files[:SEQ_LENGTH]:
        img_path = os.path.join(emo_dir, fname)
        # Grayscale (1 channel)
        img = cv2.imread(img_path, cv2.IMREAD_GRAYSCALE)

        if img is None:
            # Use a black frame if an image cannot be read
            frames.append(np.zeros((IMG_SIZE, IMG_SIZE), dtype="float32"))
        else:
            img = cv2.resize(img, (IMG_SIZE, IMG_SIZE))
            # Normalize pixel values from [0, 255] to [0.0, 1.0] to stabilize neural network gradients
            frames.append(img.astype("float32") / 255.0)

    # black frames if there are fewer than SEQ_LENGTH images
    while len(frames) < SEQ_LENGTH:
        frames.append(np.zeros((IMG_SIZE, IMG_SIZE), dtype="float32"))

    # Output shape: (SEQ_LENGTH, IMG_SIZE, IMG_SIZE)
    return np.stack(frames, axis=0)

def load_dataset(dataset_dir):
    #Loads 3-frame sequences, integer labels, and person IDs
    if not os.path.exists(dataset_dir):
        raise FileNotFoundError(f"Dataset directory not found: {dataset_dir}")

    # Store filenames grouped by emotion and sequence ID
    files_by_emotion = defaultdict(lambda: defaultdict(list))

    for emotion in os.listdir(dataset_dir):
        emo_dir = os.path.join(dataset_dir, emotion)
        if os.path.isdir(emo_dir) and emotion in CLASSES:
            for fname in os.listdir(emo_dir):
                if fname.lower().endswith((".png", ".jpg", ".jpeg")):
                    seq_id = fname.split("_")[0]
                    files_by_emotion[emotion][seq_id].append(fname)

    X_list = []
    y_list = []
    groups_list = [] # person ID for every sequence

    for class_idx, emotion in enumerate(CLASSES):
        seq_ids = sorted(files_by_emotion[emotion].keys())
        print(f"Class '{emotion}': found {len(seq_ids)} sequences")

        for seq_id in seq_ids:
            ordered_files = sort_by_frame(files_by_emotion[emotion][seq_id])
            seq = load_sequence(ordered_files, dataset_dir, emotion)

            # Add channel dimension (1 = grayscale) (3, 48, 48, 1)
            X_list.append(seq[..., np.newaxis])
            y_list.append(class_idx)
            groups_list.append(get_person_id(seq_id))

    X = np.stack(X_list, axis=0)
    y_int = np.array(y_list)
    groups = np.array(groups_list)

    print(f"\nDataset loaded: X={X.shape}, unique persons={len(np.unique(groups))}, pixel range=[{X.min():.2f}, {X.max():.2f}]")
    return X, y_int, groups

def balance_indices(indices, y_int, seed=42):
    # Undersamples every emotion to the smallest class count in a given split.
    # Called after splitting subjects into Train and Test so persons are never mixed across splits.
    rng = np.random.default_rng(seed)

    per_class = [indices[y_int[indices] == c] for c in range(len(CLASSES))]
    min_count = min(len(c_idx) for c_idx in per_class)

    selected = []
    for c_idx in per_class:
        chosen = rng.choice(c_idx, size=min_count, replace=False)
        selected.append(chosen)

    merged = np.concatenate(selected)
    rng.shuffle(merged) # Shuffle indices so samples are not ordered by class
    return merged, min_count

# cnn + bilstm model
# The internal network layers and sizes are the same as before to observe the true performance by removing actor leakage,
# showing the overfitting when tested on unseen people.
def build_cnn(input_shape=(48, 48, 1)):
    # Builds the convolutional network that extracts visual features from each face frame
    model = Sequential(name="Face_CNN")

    # Block 1 (64 filters, 48x48 -> 24x24): extracts low-level edges and local contrast
    # Two stacked 3x3 Conv2D layers give the receptive field of a 5x5 filter with fewer parameters
    # padding="same" preserves border pixels around the face
    # activation="elu" + he_normal avoids dying gradients (unlike ReLU) by keeping smooth negative values
    # BatchNormalization stabilizes mini-batch activations and speeds up training
    # Dropout(0.45) randomly drops 45% of units to discourage memorizing actor-specific pixels
    model.add(Conv2D(64, (3, 3), activation="elu", padding="same", kernel_initializer="he_normal", input_shape=input_shape))
    model.add(BatchNormalization())
    model.add(Conv2D(64, (3, 3), activation="elu", padding="same", kernel_initializer="he_normal"))
    model.add(BatchNormalization())
    model.add(MaxPooling2D((2, 2)))
    model.add(Dropout(0.45))

    # Block 2 (128 filters, 24x24 -> 12x12): combines edges into basic facial textures
    model.add(Conv2D(128, (3, 3), activation="elu", padding="same", kernel_initializer="he_normal"))
    model.add(BatchNormalization())
    model.add(Conv2D(128, (3, 3), activation="elu", padding="same", kernel_initializer="he_normal"))
    model.add(BatchNormalization())
    model.add(MaxPooling2D((2, 2)))
    model.add(Dropout(0.45))

    # Block 3 (256 filters, 12x12 -> 6x6): captures mid-level facial parts (eyebrows, eyes, mouth)
    model.add(Conv2D(256, (3, 3), activation="elu", padding="same", kernel_initializer="he_normal"))
    model.add(BatchNormalization())
    model.add(Conv2D(256, (3, 3), activation="elu", padding="same", kernel_initializer="he_normal"))
    model.add(BatchNormalization())
    model.add(MaxPooling2D((2, 2)))
    model.add(Dropout(0.4))

    # Block 4 (512 filters on 6x6 maps): extracts high-level expression features
    model.add(Conv2D(512, (3, 3), activation="elu", padding="same", kernel_initializer="he_normal"))
    model.add(BatchNormalization())
    model.add(Conv2D(512, (3, 3), activation="elu", padding="same", kernel_initializer="he_normal"))
    model.add(BatchNormalization())
    model.add(Dropout(0.4))

    # GlobalMaxPool2D reduces each of the 512 feature maps to its strongest activation (512-D vector)
    model.add(GlobalMaxPool2D())
    return model

# divided in two functions for leggibility
def build_cnn_bilstm(input_shape=(3, 48, 48, 1), num_classes=5):
    # Applies the CNN across all 3 frames (TimeDistributed), then uses BiLSTM over time.
    cnn = build_cnn(input_shape[1:])
    model = Sequential(name="CNN_BiLSTM")

    # Run the same CNN independently on each frame in the sequence
    model.add(TimeDistributed(cnn, input_shape=input_shape, name="time_distributed_cnn"))

    # Stacked Bidirectional LSTMs to model temporal changes across the 3 frames
    # BiLSTM 1 (128 units per direction = 256 total):
    # Bidirectional reads the sequence both forward and backward
    # return_sequences=True keeps all 3 time steps to feed into the second BiLSTM layer
    # recurrent_activation="hard_sigmoid" for GPU compatibility
    model.add(Bidirectional(LSTM(128, return_sequences=True, recurrent_activation="hard_sigmoid")))
    model.add(Dropout(0.35))
    # BiLSTM 2 (64 units per direction = 128 total):
    # return_sequences=False outputs a single summary vector representing the 3-frame clip
    model.add(Bidirectional(LSTM(64, return_sequences=False, recurrent_activation="hard_sigmoid")))
    model.add(Dropout(0.45))

    # Final classification head
    model.add(Dense(128, activation="elu", kernel_initializer="he_normal"))
    model.add(BatchNormalization())
    model.add(Dropout(0.7))
    model.add(Dense(num_classes, activation="softmax"))

    return model

# main
if __name__ == "__main__":
    # Load dataset with person groups
    X, y_int, groups = load_dataset(DATA_PATH)

    # Subject-independent split (80% persons Train, 20% persons Test)
    sgkf = StratifiedGroupKFold(n_splits=N_SPLITS)
    train_idx, test_idx = next(sgkf.split(X, y_int, groups))

    # Verify that no person appears in both Train and Test
    assert set(groups[train_idx]).isdisjoint(set(groups[test_idx])), "Person overlap detected between Train and Test!"

    # class balancing inside Train and inside Test
    if BALANCE_CLASSES:
        train_idx, train_per_class = balance_indices(train_idx, y_int, seed=RANDOM_SEED)
        test_idx, test_per_class = balance_indices(test_idx, y_int, seed=RANDOM_SEED + 1)
        print(
            f"Balanced classes {train_per_class} samples/class in Train ({len(train_idx)} total), "
            f"{test_per_class} samples/class in Test ({len(test_idx)} total)"
        )

    # One-hot encode labels for categorical crossentropy
    y_cat = to_categorical(y_int, num_classes=len(CLASSES))
    X_train, y_train = X[train_idx], y_cat[train_idx]
    X_test, y_test = X[test_idx], y_cat[test_idx]
    y_train_int = y_int[train_idx]

    print(f"Train sequences: {len(train_idx)}, persons: {len(np.unique(groups[train_idx]))}")
    print(f"Test sequences: {len(test_idx)}, persons: {len(np.unique(groups[test_idx]))}")

    # Compute class weights on the training split
    weights = compute_class_weight(
        class_weight="balanced",
        classes=np.arange(len(CLASSES)),
        y=y_train_int
    )
    class_weight_dict = {int(i): float(w) for i, w in enumerate(weights)}
    print("Computed Class Weights (Train):", {CLASSES[k]: round(v, 4) for k, v in class_weight_dict.items()})

    # Build and compile the model
    # Nadam (lr=0.001): Adam optimizer with Nesterov momentum for smoother convergence
    # categorical_crossentropy: standard loss for mutually exclusive multi-class classification
    print("\nInitializing model...")
    model = build_cnn_bilstm(INPUT_SHAPE, num_classes=len(CLASSES))
    model.compile(
        loss="categorical_crossentropy",
        optimizer=optimizers.Nadam(learning_rate=0.001),
        metrics=["accuracy"]
    )
    model.summary()

    # Standard training callbacks
    # ModelCheckpoint: saves model weights only when val_accuracy hits a new best
    # ReduceLROnPlateau: multiplies learning rate by 0.8 if val_accuracy stalls for 7 epochs
    # EarlyStopping: stops after 45 epochs without improvement and restores the best weights
    callbacks = [
        ModelCheckpoint(CHECKPOINT_BEST, monitor="val_accuracy", save_best_only=True, verbose=1),
        ReduceLROnPlateau(monitor="val_accuracy", factor=0.8, patience=7, min_lr=1e-7, verbose=1),
        EarlyStopping(monitor="val_accuracy", patience=EARLY_STOP_PATIENCE, restore_best_weights=True, verbose=1)
    ]

    # Train
    history = model.fit(
        X_train, y_train,
        validation_data=(X_test, y_test),
        batch_size=BATCH_SIZE,
        epochs=EPOCHS,
        class_weight=class_weight_dict,
        callbacks=callbacks,
        verbose=1
    )

    # Plot and save Accuracy and Loss curves
    if "accuracy" in history.history and len(history.history["accuracy"]) > 0:
        epochs_range = list(range(1, len(history.history["accuracy"]) + 1))
        sns.set_style("whitegrid")
        fig, axes = plt.subplots(1, 2, figsize=(12, 4))

        sns.lineplot(x=epochs_range, y=history.history["accuracy"], label="Train", ax=axes[0])
        sns.lineplot(x=epochs_range, y=history.history["val_accuracy"], label="Test", ax=axes[0])
        axes[0].set_title("Model Accuracy (Balanced Subject-Grouped Split)")
        axes[0].set_xlabel("Epochs")
        axes[0].set_ylabel("Accuracy")

        sns.lineplot(x=epochs_range, y=history.history["loss"], label="Train", ax=axes[1])
        sns.lineplot(x=epochs_range, y=history.history["val_loss"], label="Test", ax=axes[1])
        axes[1].set_title("Model Loss (Balanced Subject-Grouped Split)")
        axes[1].set_xlabel("Epochs")
        axes[1].set_ylabel("Loss")

        plt.tight_layout()
        plt.savefig(os.path.join(RESULTS_DIR, "training_history.png"), dpi=150)
        plt.close()

    # Final evaluation and saving text report
    test_loss, test_acc = model.evaluate(X_test, y_test, verbose=0)
    y_pred = np.argmax(model.predict(X_test), axis=-1)
    y_true = np.argmax(y_test, axis=-1)

    report_str = classification_report(y_true, y_pred, target_names=CLASSES, zero_division=0)
    cm = confusion_matrix(y_true, y_pred)

    completed_epochs = len(history.history.get("accuracy", []))
    summary_lines = [
        "EVALUATION REPORT",
        f"Classes: {CLASSES}",
        f"Balance Classes: {BALANCE_CLASSES}",
        f"Train sequences: {len(train_idx)} (unique persons: {len(np.unique(groups[train_idx]))})",
        f"Test sequences:  {len(test_idx)} (unique persons: {len(np.unique(groups[test_idx]))})",
        f"Completed epochs: {completed_epochs}/{EPOCHS}",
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

    # Plot and save Confusion Matrix
    plt.figure(figsize=(6, 5))
    sns.heatmap(cm, annot=True, fmt="d", cmap="Blues", xticklabels=CLASSES, yticklabels=CLASSES)
    plt.title("Confusion Matrix - Balanced Subject-Grouped Test Set")
    plt.xlabel("Predicted Emotion")
    plt.ylabel("True Emotion")
    plt.tight_layout()
    plt.savefig(os.path.join(RESULTS_DIR, "confusion_matrix.png"), dpi=150)
    plt.close()

    print(f"All results and text report saved in: {RESULTS_DIR}")