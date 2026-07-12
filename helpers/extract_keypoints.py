# extract_keypoints.py
# ---------------------------------------------------------------------------
# Extracts MediaPipe Holistic keypoints from raw sign videos.
#
# KEY DESIGN DECISION — pixel-coordinate conversion:
#   MediaPipe returns landmark (x, y) normalized independently by frame
#   width and height.  This means the same physical gesture filmed in
#   different aspect ratios (e.g. 16:9 vs 9:16) produces differently-
#   shaped skeletons in normalised coords.
#
#   To fix this, we convert to pixel coordinates BEFORE flattening:
#       x_px = lm.x * frame_width
#       y_px = lm.y * frame_height
#       z    = lm.z             (depth estimate, left as-is)
#
#   Now x and y share the same physical unit regardless of camera shape,
#   and the downstream shoulder-relative normalization works on real
#   geometry instead of distorted fractions.
#
# Folder structure expected:
#   raw_videos/
#       +-- GOOD/
#       |   +-- p1.mp4
#       |   +-- p2.mp4
#       +-- MORNING/
#       |   +-- ...
#       +-- ...
#
# Output (.npy files saved to data/keypoints/):
#   data/keypoints/
#       +-- GOOD/
#       |   +-- sample1.npy   -> shape: (SEQUENCE_LENGTH, 258)
#       |   +-- sample2.npy
#       +-- ...
# ---------------------------------------------------------------------------

import os
import sys
import cv2
import numpy as np
import mediapipe as mp
from scipy import interpolate
from tqdm import tqdm

from config import (
    RAW_VIDEO_DIR, KEYPOINT_DIR, SEQUENCE_LENGTH, VIDEO_EXTS, FEATURE_SIZE
)
from helpers.normalize_keypoints import normalize_sequence

def _get_holistic_module():
    if not hasattr(mp, "solutions") or not hasattr(mp.solutions, "holistic"):
        raise ImportError(
            "mediapipe.solutions.holistic is unavailable in this environment"
        )
    return mp.solutions.holistic


# ---------------------------------------------
# KEYPOINT EXTRACTION HELPERS
# ---------------------------------------------

def extract_keypoints(results, frame_width: int, frame_height: int):
    """
    Flatten MediaPipe holistic results into a single feature vector per frame.

    Coordinates are converted to PIXEL units before flattening:
        x_px = lm.x * frame_width
        y_px = lm.y * frame_height
        z    = lm.z             (depth, left as-is)

    Returns a numpy array of shape (258,):
        - Left  hand : 21 * 3 = 63
        - Right hand : 21 * 3 = 63
        - Pose       : 33 * 4 = 132  (x, y, z, visibility)
    Zeros are used when a landmark group is not detected.
    """
    lh = (
        np.array([[lm.x * frame_width, lm.y * frame_height, lm.z]
                  for lm in results.left_hand_landmarks.landmark]).flatten()
        if results.left_hand_landmarks else np.zeros(21 * 3)
    )

    rh = (
        np.array([[lm.x * frame_width, lm.y * frame_height, lm.z]
                  for lm in results.right_hand_landmarks.landmark]).flatten()
        if results.right_hand_landmarks else np.zeros(21 * 3)
    )

    pose = (
        np.array([[lm.x * frame_width, lm.y * frame_height, lm.z, lm.visibility]
                  for lm in results.pose_landmarks.landmark]).flatten()
        if results.pose_landmarks else np.zeros(33 * 4)
    )

    return np.concatenate([lh, rh, pose])   # (258,)


def resample_sequence(sequence, target_len):
    """
    Resample any sequence to exactly target_len frames using linear
    interpolation. Works for both short (stretch) and long (compress) videos.
    No padding, no trimming, no information loss.
    """
    T, F = sequence.shape

    if T == target_len:
        return sequence

    old_t = np.linspace(0, 1, T)
    new_t = np.linspace(0, 1, target_len)
    f     = interpolate.interp1d(old_t, sequence, axis=0)

    return f(new_t).astype(np.float32)


# ---------------------------------------------
# PROCESS A SINGLE VIDEO
# ---------------------------------------------

def process_video(video_path):
    """
    Run MediaPipe on every frame of a video.

    Pipeline:
        raw frames
          -> MediaPipe keypoints per frame       (T, 258)  pixel coords
          -> resample_sequence                   (SEQUENCE_LENGTH, 258)
          -> normalize_sequence                  (SEQUENCE_LENGTH, 258)  body-relative

    Returns numpy array of shape (SEQUENCE_LENGTH, 258) or None if video is unreadable.
    """
    cap = cv2.VideoCapture(video_path)

    # Read frame dimensions once -----------------------------------------------
    frame_width  = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    frame_height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))

    if frame_width == 0 or frame_height == 0:
        print(f"  WARNING  Cannot read dimensions from: {video_path}")
        cap.release()
        return None

    frames = []

    mp_holistic = _get_holistic_module()

    with mp_holistic.Holistic(
        static_image_mode=False,
        model_complexity=1,
        smooth_landmarks=True,
        min_detection_confidence=0.5,
        min_tracking_confidence=0.5
    ) as holistic:

        while cap.isOpened():
            ret, frame = cap.read()
            if not ret:
                break

            image               = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
            image.flags.writeable = False
            results             = holistic.process(image)
            image.flags.writeable = True

            frames.append(extract_keypoints(results, frame_width, frame_height))

    cap.release()

    if len(frames) == 0:
        print(f"  WARNING  No frames extracted from: {video_path}")
        return None

    sequence = np.array(frames, dtype=np.float32)       # (T, 258)
    sequence = resample_sequence(sequence, SEQUENCE_LENGTH)  # (120, 258)
    sequence = normalize_sequence(sequence)              # (120, 258) body-relative

    return sequence


# ---------------------------------------------
# PROCESS ALL VIDEOS
# ---------------------------------------------

def extract_all():
    """
    Walk through raw_videos/<sign>/*.mp4 and save normalized keypoints
    to data/keypoints/<sign>/<name>.npy
    """
    os.makedirs(KEYPOINT_DIR, exist_ok=True)

    signs = sorted([
        d for d in os.listdir(RAW_VIDEO_DIR)
        if os.path.isdir(os.path.join(RAW_VIDEO_DIR, d))
    ])

    if not signs:
        print(f"ERROR  No sign folders found in: {RAW_VIDEO_DIR}")
        return

    print(f"\nFound {len(signs)} signs: {signs}\n")
    total_saved   = 0
    total_skipped = 0

    for sign in signs:
        sign_video_dir    = os.path.join(RAW_VIDEO_DIR, sign)
        sign_keypoint_dir = os.path.join(KEYPOINT_DIR, sign)
        os.makedirs(sign_keypoint_dir, exist_ok=True)

        videos = [
            f for f in os.listdir(sign_video_dir)
            if f.lower().endswith(VIDEO_EXTS)
        ]

        print(f"Sign: '{sign}' -- {len(videos)} video(s)")

        for video_file in tqdm(videos, desc=f"  Processing '{sign}'"):
            video_path = os.path.join(sign_video_dir, video_file)
            name       = os.path.splitext(video_file)[0]
            save_path  = os.path.join(sign_keypoint_dir, f"{name}.npy")

            if os.path.exists(save_path):
                total_skipped += 1
                continue                     # skip already extracted

            sequence = process_video(video_path)
            if sequence is not None:
                np.save(save_path, sequence)
                total_saved += 1

    print(f"\nDone!")
    print(f"   Saved   : {total_saved} new keypoint files")
    print(f"   Skipped : {total_skipped} already extracted")
    print(f"   Location: {KEYPOINT_DIR}")


# ---------------------------------------------
# VISUALISE KEYPOINTS (DEBUG)
# ---------------------------------------------

def visualise_keypoints_live(sign_name):
    """
    Show MediaPipe landmarks on webcam in real-time.
    Press 'q' to quit.
    """
    mp_holistic = _get_holistic_module()
    mp_drawing = mp.solutions.drawing_utils
    cap        = cv2.VideoCapture(0)

    with mp_holistic.Holistic(
        min_detection_confidence=0.5,
        min_tracking_confidence=0.5
    ) as holistic:

        while cap.isOpened():
            ret, frame = cap.read()
            if not ret:
                break

            image   = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
            results = holistic.process(image)
            image   = cv2.cvtColor(image, cv2.COLOR_RGB2BGR)

            mp_drawing.draw_landmarks(image, results.left_hand_landmarks,
                                      mp_holistic.HAND_CONNECTIONS)
            mp_drawing.draw_landmarks(image, results.right_hand_landmarks,
                                      mp_holistic.HAND_CONNECTIONS)
            mp_drawing.draw_landmarks(image, results.pose_landmarks,
                                      mp_holistic.POSE_CONNECTIONS)

            cv2.putText(image, f"Sign: {sign_name}", (10, 30),
                        cv2.FONT_HERSHEY_SIMPLEX, 1, (0, 255, 0), 2)
            cv2.imshow("MediaPipe Keypoints", image)

            if cv2.waitKey(1) & 0xFF == ord('q'):
                break

    cap.release()
    cv2.destroyAllWindows()


# ---------------------------------------------
# ENTRY POINT
# ---------------------------------------------

if __name__ == "__main__":
    extract_all()
