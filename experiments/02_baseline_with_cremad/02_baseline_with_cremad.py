import os
import cv2
import numpy as np
import seaborn as sns
import matplotlib.pyplot as plt

import tensorflow as tf
from tensorflow.keras import optimizers
from tensorflow.keras.models import Sequential, load_model
from tensorflow.keras.layers import (
    Dense, Conv2D, MaxPooling2D, GlobalMaxPool2D,
    TimeDistributed, LSTM, Bidirectional,
    Dropout, BatchNormalization
)
from tensorflow.keras.callbacks import ReduceLROnPlateau, EarlyStopping, ModelCheckpoint
from tensorflow.keras.utils import to_categorical, set_random_seed
from sklearn.model_selection import train_test_split
from sklearn.utils.class_weight import compute_class_weight
from sklearn.metrics import classification_report, confusion_matrix

# paths and configuration
BASE_DIR = os.path.dirname(os.path.abspath(__file__))
DATA_PATH = os.path.join(BASE_DIR, "datasets", "emotions")
RESULTS_DIR = os.path.join(BASE_DIR, "results")
os.makedirs(RESULTS_DIR, exist_ok=True)
MODEL_PATH = os.path.join(RESULTS_DIR, "cnn_bilstm_model.keras")

CLASSES = ["happy", "anger", "sadness", "fear"]
SEQ_LENGTH = 3
IMG_SIZE = 48
INPUT_SHAPE = (SEQ_LENGTH, IMG_SIZE, IMG_SIZE, 1) #(3 frames, 48px, 48px, 1 grey channel)

BATCH_SIZE = 32
EPOCHS = 100
SEED = 42

PREPROCESS_IMAGES = True  # Resizes and saves grayscale 48x48 directly in DATA_PATH

# dataset loading
def get_frame_number(filename):
    #Extracts the last frame number from the filename
    name_without_ext = os.path.splitext(filename)[0]
    parts = name_without_ext.split("_")  
    return int(parts[2])

def preprocess_folder_images_in_place(data_dir):
    # Resizes all images in class folders to 48x48 grayscale and overwrites them on disk
    processed_count = 0
    for emotion in CLASSES:
        emotion_folder = os.path.join(data_dir, emotion)
        if not os.path.isdir(emotion_folder):
            continue
        for filename in os.listdir(emotion_folder):
            if filename.lower().endswith((".png", ".jpg", ".jpeg")):
                img_path = os.path.join(emotion_folder, filename)
                img = cv2.imread(img_path, cv2.IMREAD_GRAYSCALE)
                if img is not None:
                    resized = cv2.resize(img, (IMG_SIZE, IMG_SIZE), interpolation=cv2.INTER_AREA)
                    cv2.imwrite(img_path, resized)
                    processed_count += 1
    print(f"Preprocessed {processed_count} images in-place to {IMG_SIZE}x{IMG_SIZE} grayscale.")

def load_sequence(file_list, folder_path):
    # Orders the frames 
    file_list.sort(key=get_frame_number)
    # Loads 3 grayscale frames, resizes to 48x48, and normalizes pixels to [0.0, 1.0]
    frames = []
    for filename in file_list[:SEQ_LENGTH]:
        img_path = os.path.join(folder_path, filename)
        img = cv2.imread(img_path, cv2.IMREAD_GRAYSCALE) # reads the image as grayscale

        if img is None:
            # If a frame is corrupted insertes a black imago to not remove that sequence completely
            frames.append(np.zeros((IMG_SIZE, IMG_SIZE), dtype="float32"))
        else:
            img = cv2.resize(img, (IMG_SIZE, IMG_SIZE))  # 48x48 pixels
            frames.append(img.astype("float32") / 255.0) # Normalization of pixels from [0, 255] to [0.0, 1.0]

    # Same as before but if the sequence has less than 3 frames
    while len(frames) < SEQ_LENGTH:
        frames.append(np.zeros((IMG_SIZE, IMG_SIZE), dtype="float32"))

    # Frames stacked and added the last channel to have a 5D tensor
    sequence = np.stack(frames, axis=0)
    sequence = np.expand_dims(sequence, axis=-1)
    return sequence

def load_dataset(data_dir):
    if PREPROCESS_IMAGES:
        preprocess_folder_images_in_place(data_dir)

    X = [] # List of sequences
    y = [] # List of labels

    for class_index, emotion in enumerate(CLASSES):
        emotion_folder = os.path.join(data_dir, emotion)
        sequences = {}

        # File grouped for sequence id
        for filename in os.listdir(emotion_folder):
            if filename.lower().endswith((".png", ".jpg", ".jpeg")):
                seq_id = filename.split("_")[0]
                if seq_id not in sequences:
                    sequences[seq_id] = []
                sequences[seq_id].append(filename)

        print(f"Class '{emotion}': {len(sequences)} sequences")

        for seq_id in sorted(sequences.keys()):
            seq_data = load_sequence(sequences[seq_id], emotion_folder)
            X.append(seq_data)
            y.append(class_index)

    X = np.array(X)
    y = to_categorical(y, num_classes=len(CLASSES)) # One-Hot encoding of labels
    print(f"\nDataset X: {X.shape}, y: {y.shape}")
    return X, y

# DCNN and BiLSTM Architecture
def create_model():
    # DCNN to analyze the visual sequences of a single frame
    # from low level patterns to higher level and less abstract features
    # double to have more discrimination but less parameters (two 3x3 convolutions)
    cnn = Sequential(name="DCNN")

    #kernel (3,3) because the resolution of the images is low and padding same to analyze the whole image
    # activation elu instead of relu to not have zerp negative values and dying gradient problem. used with the kernel initializer he normal
    # Block 1 (64 filters)
    cnn.add(Conv2D(64, (3, 3), activation="elu", padding="same", kernel_initializer="he_normal", input_shape=INPUT_SHAPE[1:]))
    #to normalzie the output of each filter on each mini batch to reduce the covariate shift
    cnn.add(BatchNormalization())
    cnn.add(Conv2D(64, (3, 3), activation="elu", padding="same", kernel_initializer="he_normal"))
    cnn.add(BatchNormalization())
    cnn.add(MaxPooling2D((2, 2)))
    cnn.add(Dropout(0.45))

    # Block 2 (128 filters)
    cnn.add(Conv2D(128, (3, 3), activation="elu", padding="same", kernel_initializer="he_normal"))
    cnn.add(BatchNormalization())
    cnn.add(Conv2D(128, (3, 3), activation="elu", padding="same", kernel_initializer="he_normal"))
    cnn.add(BatchNormalization())
    cnn.add(MaxPooling2D((2, 2)))
    # to not make the network dependent on specific pixels (like actor specific features)
    cnn.add(Dropout(0.45))

    # Block 3 (256 filters)
    cnn.add(Conv2D(256, (3, 3), activation="elu", padding="same", kernel_initializer="he_normal"))
    cnn.add(BatchNormalization())
    cnn.add(Conv2D(256, (3, 3), activation="elu", padding="same", kernel_initializer="he_normal"))
    cnn.add(BatchNormalization())
    cnn.add(MaxPooling2D((2, 2)))
    cnn.add(Dropout(0.4))

    # Block 4 (512 filters)
    cnn.add(Conv2D(512, (3, 3), activation="elu", padding="same", kernel_initializer="he_normal"))
    cnn.add(BatchNormalization())
    cnn.add(Conv2D(512, (3, 3), activation="elu", padding="same", kernel_initializer="he_normal"))
    cnn.add(BatchNormalization())
    cnn.add(Dropout(0.4))

    #to reduce the activation maps extracting the strongest characteristics
    cnn.add(GlobalMaxPool2D())

    # BiLSTM to analyze the temporal sequence
    # bidirectional to analyze the sequence in both directions for a better understanding of the emotion
    model = Sequential(name="CNN_BiLSTM")
    model.add(TimeDistributed(cnn, input_shape=INPUT_SHAPE))

    # hard sigmoid to have a shorter computation and use GPU
    model.add(Bidirectional(LSTM(128, return_sequences=True, recurrent_activation="hard_sigmoid")))
    model.add(Dropout(0.35))

    # no return sequence because it's the last layer
    model.add(Bidirectional(LSTM(64, return_sequences=False, recurrent_activation="hard_sigmoid")))
    model.add(Dropout(0.45))

    # Final classification to combine non linearly the characteristics extracted to separate the classes before the decisional layer
    model.add(Dense(128, activation="elu", kernel_initializer="he_normal"))
    model.add(BatchNormalization())
    model.add(Dropout(0.7))
    # an output neuron for each emotion to transform the logits in a probability distribution
    model.add(Dense(len(CLASSES), activation="softmax"))

    return model

# principal execution
if __name__ == "__main__":
    # Load dataset and split into Train (70%), Validation (15%), Test (15%)
    X, y = load_dataset(DATA_PATH)

    X_train, X_temp, y_train, y_temp = train_test_split(
        X, y, test_size=0.30, stratify=y, random_state=SEED
    )
    X_valid, X_test, y_valid, y_test = train_test_split(
        X_temp, y_temp, test_size=0.50, stratify=y_temp, random_state=SEED
    )

    print(f"Dataset Split Train: {X_train.shape[0]} | Valid: {X_valid.shape[0]} | Test: {X_test.shape[0]}")

    #model creation
    model = create_model()
    model.compile(
        loss="categorical_crossentropy",
        optimizer=optimizers.Nadam(learning_rate=0.001),
        metrics=["accuracy"]
    )
    model.summary()

    # callback to save the best model and stop if the learning rate doesn't get better
    callbacks = [
        ModelCheckpoint(MODEL_PATH, monitor="val_accuracy", save_best_only=True, verbose=1),
        ReduceLROnPlateau(monitor="val_accuracy", factor=0.8, patience=7, min_lr=1e-7, verbose=1),
        EarlyStopping(monitor="val_accuracy", patience=20, restore_best_weights=True, verbose=1)
    ]

    # Train the model
    history = model.fit(
        X_train, y_train,
        validation_data=(X_valid, y_valid),
        batch_size=BATCH_SIZE,
        epochs=EPOCHS,
        callbacks=callbacks
    )

    # Load best model weights for final evaluation
    model = load_model(MODEL_PATH)

    # Plot and save Accuracy and Loss learning curves
    plt.figure(figsize=(12, 4))

    plt.subplot(1, 2, 1)
    plt.plot(history.history["accuracy"], label="Train")
    plt.plot(history.history["val_accuracy"], label="Validation")
    plt.title("Accuracy")
    plt.xlabel("Epochs")
    plt.ylabel("Accuracy")
    plt.legend()

    plt.subplot(1, 2, 2)
    plt.plot(history.history["loss"], label="Train")
    plt.plot(history.history["val_loss"], label="Validation")
    plt.title("Andamento Loss")
    plt.xlabel("Epoche")
    plt.ylabel("Loss")
    plt.legend()

    plt.tight_layout()
    plt.savefig(os.path.join(RESULTS_DIR, "training_history.png"))
    plt.close()

    # evaluation
    test_loss, test_acc = model.evaluate(X_test, y_test, verbose=0)
    print(f"\nResults Test Set: Accuracy: {test_acc * 100:.2f}% | Loss: {test_loss:.4f}\n")

    predictions = model.predict(X_test)
    y_pred = np.argmax(predictions, axis=1)
    y_true = np.argmax(y_test, axis=1)
    print(classification_report(y_true, y_pred, target_names=CLASSES))

    # confusion matrix
    cm = confusion_matrix(y_true, y_pred)
    plt.figure(figsize=(6, 5))
    sns.heatmap(cm, annot=True, fmt="d", cmap="Blues", xticklabels=CLASSES, yticklabels=CLASSES)
    plt.title("Confusion matrix on the Test Set")
    plt.xlabel("Predicted emotion")
    plt.ylabel("Real emotion")
    plt.tight_layout()
    plt.savefig(os.path.join(RESULTS_DIR, "confusion_matrix.png"))
    plt.close()

    print(f"Files in: {RESULTS_DIR}")