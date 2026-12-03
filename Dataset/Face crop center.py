import os
import urllib.request
import cv2
import imageio.v3 as iio
import numpy as np

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
video_path = os.path.join(BASE_DIR, "01-01-04-01-01-02-01.mp4")
CROPS_DIR = os.path.join(BASE_DIR, "extracted_sequence_center")
#percentage of video to use
CENTER_RATIO = 0.5

#frames and final dimension
SEQ_LENGTH = 3
IMG_SIZE = 48

if not os.path.exists(video_path):
    raise FileNotFoundError(f"Video not found at: {video_path}")

#model of OpenCV to find faces
MODEL_URL = "https://github.com/opencv/opencv_zoo/raw/main/models/face_detection_yunet/face_detection_yunet_2023mar.onnx"
MODEL_PATH = os.path.join(BASE_DIR, "face_detection_yunet_2023mar.onnx")

if not os.path.exists(MODEL_PATH):
    print("Downloading YuNet face detector...")
    urllib.request.urlretrieve(MODEL_URL, MODEL_PATH)

#save only pictures that are surely faces
detector = cv2.FaceDetectorYN.create(MODEL_PATH, "", (320, 320), score_threshold=0.7)

def extract_center_frames(input_path):
    os.makedirs(CROPS_DIR, exist_ok=True)

    # Decode video frames via imageio-ffmpeg with rgb format
    all_frames = list(iio.imiter(input_path))
    total_frames = len(all_frames)

    # video problem
    if total_frames == 0:
        raise RuntimeError(f"Could not decode frames from: {input_path}")

    #dimensions of the first frame
    height, width, _ = all_frames[0].shape
    detector.setInputSize((width, height))

    # Define the central window boundaries (skipping neutral start/end tails)
    window_size = max(SEQ_LENGTH, int(total_frames * CENTER_RATIO))
    start_idx = max(0, (total_frames - window_size) // 2)
    end_idx = min(total_frames - 1, start_idx + window_size - 1)

    # Sample 3 evenly spaced (non-consecutive) frames inside the central window
    target_indices = np.linspace(start_idx, end_idx, SEQ_LENGTH, dtype=int)

    print(f"Total frames: {total_frames} | Sampling {SEQ_LENGTH} non-consecutive frames in range [{start_idx}, {end_idx}]:")
    print(f"Selected frame indices: {target_indices.tolist()}")

    saved_count = 0

    for seq_idx, frame_idx in enumerate(target_indices):
        # Converted from RGB (imageio) to BGR (OpenCV)
        frame = cv2.cvtColor(all_frames[frame_idx], cv2.COLOR_RGB2BGR)
        #face search
        _, faces = detector.detect(frame)

        if faces is not None and len(faces) > 0:
            #biggest face if there are more
            best_face = max(faces, key=lambda f: f[2] * f[3])
            x, y, w, h = map(int, best_face[:4])

            #not out of the image border
            x = max(0, x)
            y = max(0, y)
            w = min(width - x, w)
            h = min(height - y, h)

            #grayscale and cutting on the face
            gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
            face_roi = cv2.resize(gray[y:y+h, x:x+w], (IMG_SIZE, IMG_SIZE))

            crop_filename = os.path.join(CROPS_DIR, f"seq_{seq_idx:02d}_frame_{frame_idx:04d}.png")
            cv2.imwrite(crop_filename, face_roi)
            saved_count += 1
        else:
            print(f"No face in the frame {frame_idx}")

    print(f"Extracted {saved_count}/{SEQ_LENGTH} face crops.")
    print(f"Cropped faces saved in: {CROPS_DIR}")

extract_center_frames(video_path)