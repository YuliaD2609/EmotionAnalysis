import os
import re
import cv2

DATA_DIR = r"C:\Users\yulia\OneDrive\Desktop\Advanced tecniques of Machine Learning\Project\datasets\crema_d_64x64_rgb"
DRY_RUN = False  # set to True to test without modifying files

# Regex to extract sequence ID, frame number, and file extension (e.g., C1001V0000_frame_00.png)
pattern = re.compile(r"^(C\d+V\d+)(?:_[A-Za-z0-9]+)?_(\d+)(\.[a-zA-Z0-9]+)$")

if not os.path.exists(DATA_DIR):
    raise FileNotFoundError(f"Percorso non trovato: {DATA_DIR}")

processed_count = 0

# Walk through all subdirectories (emotion folders) in the dataset
for root, _, files in os.walk(DATA_DIR):
    if root == DATA_DIR:
        continue  # Skip the main parent folder

    emotion_name = os.path.basename(root)
    folder_count = 0

    for filename in sorted(files):
        match = pattern.match(filename)
        if not match:
            continue

        # Parse filename parts and format the new standardized name (8-digit zero-padded frame number)
        seq_id, frame_str, ext = match.groups()
        new_name = f"{seq_id}_001_{int(frame_str):08d}{ext.lower()}"

        old_path = os.path.join(root, filename)
        new_path = os.path.join(root, new_name)

        if DRY_RUN:
            # Print only the first 3 examples per folder during a test run
            if folder_count < 3:
                print(f"[{emotion_name}] {filename} -> {new_name} (grayscale)")
        else:
            # Load image in grayscale (1 channel)
            gray_img = cv2.imread(old_path, cv2.IMREAD_GRAYSCALE)
            if gray_img is None:
                print(f"[WARNING] Could not read image: {old_path}")
                continue

            # Save the grayscale image with the new filename and remove the old file if renamed
            cv2.imwrite(new_path, gray_img)
            if old_path != new_path:
                os.remove(old_path)

        folder_count += 1
        total_processed += 1

    print(f"{emotion_name}: {folder_count} files processed")

print(f"\nTotal files {'to process (DRY_RUN)' if DRY_RUN else 'renamed and converted'}: {total_processed}")