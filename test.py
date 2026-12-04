import os
import re
import cv2
import numpy as np
from tensorflow.keras.models import load_model

# Configuration matching train_final_5fold.py
BASE_DIR = os.path.dirname(os.path.abspath(__file__))
MODEL_PATH = os.path.join(BASE_DIR, "cnn_bilstm_best_fold.keras")
YUNET_PATH = os.path.join(BASE_DIR, "face_detection_yunet_2023mar.onnx")
DEFAULT_SAVE_DIR = os.path.join(BASE_DIR, "results", "preprocessed_test_frames")

CLASSES = ["happy", "anger", "sadness", "fear"]
SEQ_LENGTH = 3
IMG_SIZE = 128
IMAGE_EXTS = (".png", ".jpg", ".jpeg", ".bmp")


def natural_sort_key(text):
    # Sorts filenames numerically (e.g., 00001, 00002, ..., 00010)
    return [int(part) if part.isdigit() else part.lower() for part in re.split(r"(\d+)", text)]


def reposition_and_crop_face(frame_bgr, detector):
    # Detects the main face with YuNet, levels head tilt using eye landmarks,
    # and extracts a centered square crop matching the training dataset format
    h, w = frame_bgr.shape[:2]
    detector.setInputSize((w, h))
    _, faces = detector.detect(frame_bgr)

    if faces is None or len(faces) == 0:
        return None

    # Select the face with the highest detection confidence
    best_face = max(faces, key=lambda f: f[-1])
    x, y, fw, fh = best_face[:4]
    right_eye = best_face[4:6]
    left_eye = best_face[6:8]

    # Compute the roll angle (in degrees) between right and left eyes to check if the head is tilted
    dx = float(left_eye[0] - right_eye[0])
    dy = float(left_eye[1] - right_eye[1])
    angle = np.degrees(np.arctan2(dy, dx))

    # Original center of the detected face bounding box
    cx, cy = x + fw / 2.0, y + fh / 2.0

    # Apply affine rotation only if tilt exceeds 1 degree to avoid unnecessary interpolation blur
    if abs(angle) > 1.0:
        # Rotate around the midpoint between the two eyes so eye level becomes horizontal
        eyes_center = (
            float(right_eye[0] + left_eye[0]) / 2.0,
            float(right_eye[1] + left_eye[1]) / 2.0,
        )
        rot_mat = cv2.getRotationMatrix2D(eyes_center, angle, 1.0)
        # BORDER_REFLECT_101 mirrors edge pixels smoothly, avoiding black borders that could skew CLAHE
        frame_bgr = cv2.warpAffine(
            frame_bgr,
            rot_mat,
            (w, h),
            flags=cv2.INTER_LINEAR,
            borderMode=cv2.BORDER_REFLECT_101,
        )
        # Project the original bounding-box center through the 2x3 affine matrix to keep the crop centered
        new_cx = rot_mat[0, 0] * cx + rot_mat[0, 1] * cy + rot_mat[0, 2]
        new_cy = rot_mat[1, 0] * cx + rot_mat[1, 1] * cy + rot_mat[1, 2]
        cx, cy = new_cx, new_cy

    # Expand the bounding box to a square using the larger face dimension to preserve facial aspect ratio
    side = int(round(max(fw, fh)))

    # Clamp horizontal coordinates within image bounds [0, w] while keeping the square side fixed
    if side <= w:
        x1 = max(0, min(w - side, int(round(cx - side / 2.0))))
        x2 = x1 + side
    else:
        x1, x2 = 0, w

    # Clamp vertical coordinates within image bounds [0, h] while keeping the square side fixed
    if side <= h:
        y1 = max(0, min(h - side, int(round(cy - side / 2.0))))
        y2 = y1 + side
    else:
        y1, y2 = 0, h

    # Return the aligned square BGR face crop
    return frame_bgr[y1:y2, x1:x2]


def preprocess_frame(face_bgr, clahe):
    # Converts the aligned face crop to 128x128 grayscale + CLAHE (exact training format)
    # Convert to single-channel grayscale to remove camera color and white-balance bias across sources
    gray = cv2.cvtColor(face_bgr, cv2.COLOR_BGR2GRAY)
    h, w = gray.shape[:2]

    # Use Lanczos4 when upscaling small faces (<128px) for crisp edges, and Area when downscaling (>=128px)
    # to avoid aliasing artifacts (matching the adaptive interpolation used for CK+ vs RAVDESS/CREMA-D)
    interp = cv2.INTER_LANCZOS4 if (h < IMG_SIZE or w < IMG_SIZE) else cv2.INTER_AREA
    resized = cv2.resize(gray, (IMG_SIZE, IMG_SIZE), interpolation=interp)

    # Apply CLAHE (clipLimit=2.0, tileGridSize=8x8) to equalize local facial contrast under uneven lighting
    equalized = clahe.apply(resized)

    # Scale uint8 pixel intensities [0, 255] to float32 [0.0, 1.0] for neural network ingestion;
    # also return the uint8 image so it can be saved directly to disk as a PNG preview
    normalized = equalized.astype("float32") / 255.0
    return normalized, equalized

#Loads 3 raw BGR frames in chronological order from any of three input formats:
# (1) a list/tuple of 3 image paths, (2) a folder of numbered images, or (3) a video file.
def extract_raw_frames(input_source):
    # Case 1: List or tuple of 3 image file paths
    if isinstance(input_source, (list, tuple)):
        if len(input_source) != SEQ_LENGTH:
            raise ValueError(f"Expected {SEQ_LENGTH} frame paths, got {len(input_source)}.")
        frames = []
        for path in input_source:
            if not os.path.exists(path):
                raise FileNotFoundError(f"Frame image not found: {path}")
            img = cv2.imread(path)
            if img is None:
                raise RuntimeError(f"Could not read image: {path}")
            frames.append(img)
        return frames, "3-frame list"

    if not os.path.exists(input_source):
        raise FileNotFoundError(f"Input path not found: {input_source}")

    # Case 2: Folder containing numbered frames (e.g., 00001.png, 00002.png, 00003.png)
    if os.path.isdir(input_source):
        files = sorted(
            (
                os.path.join(input_source, f)
                for f in os.listdir(input_source)
                if f.lower().endswith(IMAGE_EXTS)
            ),
            key=natural_sort_key
        )
        if len(files) < SEQ_LENGTH:
            raise ValueError(f"Folder must contain at least {SEQ_LENGTH} images, found {len(files)}.")

        # If 3 frames are present, takes all 3; if more, samples onset -> mid -> apex evenly
        indices = np.linspace(0, len(files) - 1, SEQ_LENGTH, dtype=int)
        frames = []
        for idx in indices:
            img = cv2.imread(files[idx])
            if img is None:
                raise RuntimeError(f"Could not read image: {files[idx]}")
            frames.append(img)
        return frames, os.path.basename(os.path.normpath(input_source))

    # Case 3: Video file (.mp4, .avi, .mov, etc.)
    cap = cv2.VideoCapture(input_source)
    total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    if total_frames < SEQ_LENGTH:
        cap.release()
        raise ValueError("Video is too short to extract 3 frames.")
    # Sample 3 evenly spaced frame positions across the entire video duration
    indices = np.linspace(0, total_frames - 1, SEQ_LENGTH, dtype=int)
    frames = []
    for idx in indices:
        cap.set(cv2.CAP_PROP_POS_FRAMES, int(idx))
        ret, frame = cap.read()
        if ret and frame is not None:
            frames.append(frame)
    cap.release()

    if len(frames) < SEQ_LENGTH:
        raise RuntimeError("Could not extract 3 valid frames from the video.")

    return frames, os.path.basename(input_source)

#End-to-end inference pipeline: loads the trained DCNN-BiLSTM model, aligns and preprocesses
# each of the 3 frames, optionally saves the 128x128 inputs, and prints emotion probabilities
def predict_emotion(input_source, save_dir=DEFAULT_SAVE_DIR):
    if not os.path.exists(MODEL_PATH):
        raise FileNotFoundError(f"Trained model not found: {MODEL_PATH}")
    if not os.path.exists(YUNET_PATH):
        raise FileNotFoundError(f"YuNet weights not found: {YUNET_PATH}")
    
    # Initialize YuNet face detector (0.6 confidence threshold filters out false-positive background detections)
    detector = cv2.FaceDetectorYN.create(YUNET_PATH, "", (320, 320), score_threshold=0.6)
    # Load the trained CNN-BiLSTM model weights and architecture
    model = load_model(MODEL_PATH)
    # Initialize CLAHE with the exact same parameters used in train_final_5fold.py
    clahe = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8, 8))

    # Extract the 3 raw frames from the provided folder, image list, or video
    raw_frames, source_label = extract_raw_frames(input_source)
    processed_frames = []

    if save_dir:
        os.makedirs(save_dir, exist_ok=True)

    for i, frame in enumerate(raw_frames):
        # Always reposition/align on the face and convert to 128x128 grayscale + CLAHE
        face_crop = reposition_and_crop_face(frame, detector)
        if face_crop is None or face_crop.size == 0:
            raise RuntimeError(f"No face detected in frame {i + 1}.")

        norm_frame, uint8_frame = preprocess_frame(face_crop, clahe)
        processed_frames.append(norm_frame)

        if save_dir:
            out_path = os.path.join(save_dir, f"frame_{i + 1:02d}_128x128.png")
            cv2.imwrite(out_path, uint8_frame)

    # Build input tensor with shape (1, 3, 128, 128, 1)
    seq = np.stack(processed_frames, axis=0)[..., np.newaxis]
    batch_input = np.expand_dims(seq, axis=0)

    probs = model.predict(batch_input, verbose=0)[0]
    pred_idx = int(np.argmax(probs))

    print(f"\nSource: {source_label}")
    if save_dir:
        print(f"Aligned 128x128 frames saved to: {save_dir}")
    print(f"Predicted Emotion: {CLASSES[pred_idx].upper()} ({probs[pred_idx] * 100:.2f}%)\n")
    for emo, p in zip(CLASSES, probs):
        print(f"  {emo:<8}: {p * 100:5.2f}%")


if __name__ == "__main__":
    # Folder containing your raw numbered frames (00001, 00002, 00003, ...)
    FRAMES_FOLDER = os.path.join(BASE_DIR, "test_frames")
    predict_emotion(FRAMES_FOLDER)