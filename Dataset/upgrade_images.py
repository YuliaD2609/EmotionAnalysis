import os
import shutil
import cv2
import numpy as np
from typing import Tuple

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
SOURCE_DIR = os.path.join(BASE_DIR, "datasets", "emotions")
BACKUP_DIR = os.path.join(BASE_DIR, "datasets", "emotions_backup_48x48")

TARGET_SIZE = 64  # Upgrade to 64x64x3 RGB
MAKE_BACKUP = True  # Saves an untouched copy before modifying images in place
CLASSES = ["happy", "anger", "sadness", "fear"]
VALID_EXTS = (".png", ".jpg", ".jpeg")


def upgrade_single_image(img_path: str, target_size: int = 64) -> Tuple[bool, str]:
    # Loads an image as 3-channel RGB, resizes cleanly to (target_size, target_size), and saves it back without altering native color info when already RGB
    raw = cv2.imread(img_path, cv2.IMREAD_UNCHANGED)
    if raw is None:
        return False, "unreadable"

    orig_h, orig_w = raw.shape[:2]
    orig_c = 1 if raw.ndim == 2 else raw.shape[2]

    # Convert to 3-channel BGR for OpenCV saving/resizing
    if raw.ndim == 2:
        bgr = cv2.cvtColor(raw, cv2.COLOR_GRAY2BGR)
    elif raw.shape[2] == 4:
        bgr = cv2.cvtColor(raw, cv2.COLOR_BGRA2BGR)
    else:
        bgr = raw[:, :, :3]

    # Use Lanczos4 when upscaling smaller crops (e.g., 48x48 CK+), INTER_AREA when downscaling
    if orig_h < target_size or orig_w < target_size:
        interp = cv2.INTER_LANCZOS4
    elif orig_h > target_size or orig_w > target_size:
        interp = cv2.INTER_AREA
    else:
        interp = cv2.INTER_LINEAR

    resized = cv2.resize(bgr, (target_size, target_size), interpolation=interp)

    # Preserve lossless PNG or high-quality JPEG
    ext = os.path.splitext(img_path)[1].lower()
    if ext == ".png":
        ok = cv2.imwrite(img_path, resized, [cv2.IMWRITE_PNG_COMPRESSION, 3])
    else:
        ok = cv2.imwrite(img_path, resized, [cv2.IMWRITE_JPEG_QUALITY, 95])

    info = f"{orig_w}x{orig_h}x{orig_c} -> {target_size}x{target_size}x3"
    return bool(ok), info


def upgrade_all_images(source_dir: str, target_size: int = 64, make_backup: bool = True):
    if not os.path.exists(source_dir):
        raise FileNotFoundError(f"Source directory not found: {source_dir}")

    if make_backup and not os.path.exists(BACKUP_DIR):
        print(f" Creating backup at: {BACKUP_DIR}")
        shutil.copytree(source_dir, BACKUP_DIR)
    elif make_backup and os.path.exists(BACKUP_DIR):
        print(f"Backup already exists at: {BACKUP_DIR} (skipping copy)")

    total_files = 0
    upgraded_files = 0
    failed_files = 0
    transition_counts = {}

    for emo in CLASSES:
        emo_dir = os.path.join(source_dir, emo)
        if not os.path.isdir(emo_dir):
            continue

        files = [f for f in os.listdir(emo_dir) if f.lower().endswith(VALID_EXTS)]
        for fname in files:
            total_files += 1
            fpath = os.path.join(emo_dir, fname)
            ok, desc = upgrade_single_image(fpath, target_size=target_size)
            if ok:
                upgraded_files += 1
                transition_counts[desc] = transition_counts.get(desc, 0) + 1
            else:
                failed_files += 1
                print(f"Could not upgrade {fpath} ({desc})")

    print("\nIMAGE UPGRADE SUMMARY")
    print(f"Total files scanned: {total_files}")
    print(f"Upgraded:            {upgraded_files}")
    print(f"Failed:              {failed_files}")
    print("Resolution/channel transitions:")
    for k, v in sorted(transition_counts.items()):
        print(f"  - {k}: {v} files")


if __name__ == "__main__":
    upgrade_all_images(SOURCE_DIR, target_size=TARGET_SIZE, make_backup=MAKE_BACKUP)