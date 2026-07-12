"""
augment.py
----------
Augmentation for normalized ISL keypoint sequences.

Operates on the OUTPUT of helpers.extract_keypoints + helpers.normalize_keypoints,
i.e. arrays of shape (SEQUENCE_LENGTH, FEATURE_SIZE) already in shoulder-relative
normalized units -- not raw video or raw pixel coordinates.

Why these specific transforms:
  - add_noise            simulates landmark-detection jitter (MediaPipe's own
                          per-frame detection noise), not present in a clean clip.
  - random_scale/
    random_rotation/
    random_translation    simulate camera angle/distance/framing variation beyond
                          what shoulder-relative normalization already removes --
                          normalization fixes *where the signer stood*, these
                          simulate *how the camera happened to be aimed*.
  - time_warp             simulates the same sign performed faster or slower by
                          a different signer.
  - joint_dropout /
    frame_dropout          simulates brief hand-occlusion or a dropped video frame.
                          This is a deliberate COMPLEMENT to the hold-last-valid
                          fix in normalize_keypoints.py, not a duplicate of it: the
                          fallback fix stops a real dropout from corrupting the
                          anchor/scale; this augmentation exposes the model itself
                          to more dropout patterns than the training videos happen
                          to contain, so it learns to be robust to it directly.

Missing-vs-zero contract:
  A hand landmark group is "missing" for a frame when all 63 of its values are
  exactly zero (see normalize_keypoints.py -- undetected hands are deliberately
  left as literal zero, never transformed). Every function below preserves that
  contract: a transform must never turn an undetected hand into a nonzero value,
  and must never zero out a hand that was actually detected. This is enforced by
  recording a per-frame detection mask BEFORE each transform and re-zeroing
  masked-out entries AFTER it, rather than relying on exact-zero arithmetic
  surviving float operations (which floating-point noise could otherwise break).
"""

import os
import numpy as np
from tqdm import tqdm

from config import (
    KEYPOINT_DIR, AUGMENTED_DIR, TARGET_SAMPLES, SEQUENCE_LENGTH,
    NOISE_STD, SCALE_RANGE, TRANSLATE_RANGE, ROTATION_DEG, SPEED_RANGE,
    DROP_PROB, JOINT_DROP_PROB, RANDOM_SEED,
)
from helpers.normalize_keypoints import (
    LEFT_HAND_SLICE, RIGHT_HAND_SLICE, POSE_SLICE, HAND_LM, POSE_LM,
)
from helpers.extract_keypoints import resample_sequence


# ── Missing-vs-zero helpers ─────────────────────────────────────────────────────

def _hand_mask(seq: np.ndarray, sl: slice) -> np.ndarray:
    """(T,) boolean mask -- True where this hand WAS detected that frame."""
    hand = seq[:, sl].reshape(seq.shape[0], *HAND_LM)
    return np.any(hand != 0, axis=(1, 2))


def _restore_missing(seq_before: np.ndarray, seq_after: np.ndarray) -> np.ndarray:
    """
    Re-zero any hand landmark group in seq_after that was undetected in
    seq_before. Call this at the end of every transform that touches hand
    coordinates -- see module docstring for why this can't be skipped.
    """
    seq_after = seq_after.copy()
    for sl in (LEFT_HAND_SLICE, RIGHT_HAND_SLICE):
        missing = ~_hand_mask(seq_before, sl)
        if missing.any():
            seq_after[missing, sl] = 0.0
    return seq_after


# ── Individual augmentation transforms ──────────────────────────────────────────

def add_noise(seq: np.ndarray, std: float = NOISE_STD, rng=None) -> np.ndarray:
    """Gaussian jitter on every x/y/z coordinate (pose visibility left untouched)."""
    rng = rng or np.random.default_rng()
    out = seq.copy()
    for sl, lm_shape in ((LEFT_HAND_SLICE, HAND_LM), (RIGHT_HAND_SLICE, HAND_LM)):
        block = out[:, sl].reshape(-1, *lm_shape)
        block += rng.normal(0, std, block.shape).astype(np.float32)
        out[:, sl] = block.reshape(out.shape[0], -1)
    pose = out[:, POSE_SLICE].reshape(-1, *POSE_LM)
    pose[:, :, :3] += rng.normal(0, std, pose[:, :, :3].shape).astype(np.float32)
    out[:, POSE_SLICE] = pose.reshape(out.shape[0], -1)
    return _restore_missing(seq, out)


def random_scale(seq: np.ndarray, scale_range=SCALE_RANGE, rng=None) -> np.ndarray:
    """Multiply all x/y/z coordinates by one random isotropic factor for the whole clip."""
    rng = rng or np.random.default_rng()
    factor = rng.uniform(*scale_range)
    out = seq.copy()
    for sl in (LEFT_HAND_SLICE, RIGHT_HAND_SLICE):
        out[:, sl] *= factor
    pose = out[:, POSE_SLICE].reshape(-1, *POSE_LM)
    pose[:, :, :3] *= factor
    out[:, POSE_SLICE] = pose.reshape(out.shape[0], -1)
    return _restore_missing(seq, out)


def random_rotation(seq: np.ndarray, max_deg: float = ROTATION_DEG, rng=None) -> np.ndarray:
    """Rotate x/y coordinates around the origin by one random angle for the whole clip."""
    rng = rng or np.random.default_rng()
    theta = np.radians(rng.uniform(-max_deg, max_deg))
    cos_t, sin_t = np.cos(theta), np.sin(theta)
    rot = np.array([[cos_t, -sin_t], [sin_t, cos_t]], dtype=np.float32)

    out = seq.copy()
    for sl, lm_shape in ((LEFT_HAND_SLICE, HAND_LM), (RIGHT_HAND_SLICE, HAND_LM)):
        block = out[:, sl].reshape(-1, *lm_shape)   # (T, 21, 3)
        xy = block[:, :, :2]
        block[:, :, :2] = xy @ rot.T
        out[:, sl] = block.reshape(out.shape[0], -1)

    pose = out[:, POSE_SLICE].reshape(-1, *POSE_LM)  # (T, 33, 4)
    xy = pose[:, :, :2]
    pose[:, :, :2] = xy @ rot.T
    out[:, POSE_SLICE] = pose.reshape(out.shape[0], -1)

    return _restore_missing(seq, out)


def random_translation(seq: np.ndarray, translate_range=TRANSLATE_RANGE, rng=None) -> np.ndarray:
    """Shift x/y coordinates by one random constant offset for the whole clip."""
    rng = rng or np.random.default_rng()
    dx, dy = rng.uniform(*translate_range, size=2)

    out = seq.copy()
    for sl in (LEFT_HAND_SLICE, RIGHT_HAND_SLICE):
        block = out[:, sl].reshape(-1, *HAND_LM)
        block[:, :, 0] += dx
        block[:, :, 1] += dy
        out[:, sl] = block.reshape(out.shape[0], -1)

    pose = out[:, POSE_SLICE].reshape(-1, *POSE_LM)
    pose[:, :, 0] += dx
    pose[:, :, 1] += dy
    out[:, POSE_SLICE] = pose.reshape(out.shape[0], -1)

    return _restore_missing(seq, out)


def time_warp(seq: np.ndarray, speed_range=SPEED_RANGE,
              target_len: int = SEQUENCE_LENGTH, rng=None) -> np.ndarray:
    """
    Resample the clip to simulate a faster/slower signer, then resample back to
    target_len so every augmented sample still has a fixed shape. Reuses
    helpers.extract_keypoints.resample_sequence so both resampling steps use
    identical interpolation logic to the original extraction pipeline.
    """
    rng = rng or np.random.default_rng()
    speed = rng.uniform(*speed_range)
    T = seq.shape[0]
    warped_len = max(2, int(round(T / speed)))

    warped = resample_sequence(seq, warped_len)
    out = resample_sequence(warped, target_len)

    # Interpolation can smear a hand's zero-vector into small nonzero values right
    # at a missing/detected boundary -- restore the mask using a nearest-neighbour
    # resample of the ORIGINAL mask so "missing" stays binary through the warp.
    for sl in (LEFT_HAND_SLICE, RIGHT_HAND_SLICE):
        mask_f = _hand_mask(seq, sl).astype(np.float32)[:, None]
        mask_warped = resample_sequence(mask_f, warped_len)
        mask_back = resample_sequence(mask_warped, target_len)
        missing = mask_back[:, 0] < 0.5
        out[missing, sl] = 0.0

    return out


def joint_dropout(seq: np.ndarray, prob: float = JOINT_DROP_PROB, rng=None) -> np.ndarray:
    """With probability `prob` per frame, zero out one hand's landmarks for that
    frame -- simulates a hand briefly failing detection."""
    rng = rng or np.random.default_rng()
    out = seq.copy()
    for t in range(out.shape[0]):
        if rng.random() < prob:
            sl = LEFT_HAND_SLICE if rng.random() < 0.5 else RIGHT_HAND_SLICE
            out[t, sl] = 0.0
    return out


def frame_dropout(seq: np.ndarray, prob: float = DROP_PROB, rng=None) -> np.ndarray:
    """With probability `prob` per frame (after the first), freeze that frame to
    the previous frame's values -- simulates a dropped/duplicated video frame."""
    rng = rng or np.random.default_rng()
    out = seq.copy()
    for t in range(1, out.shape[0]):
        if rng.random() < prob:
            out[t] = out[t - 1]
    return out


# ── Composed augmentation ────────────────────────────────────────────────────────

def augment_sequence(seq: np.ndarray, rng=None) -> np.ndarray:
    """
    Produces one augmented copy of `seq` by composing the transforms above.
    Geometric transforms (noise/scale/rotation/translation) are always applied
    together at reduced individual strength; time-warp and dropout are applied
    probabilistically so not every augmented copy carries every distortion type.
    """
    rng = rng or np.random.default_rng()

    out = add_noise(seq, rng=rng)
    out = random_scale(out, rng=rng)
    out = random_rotation(out, rng=rng)
    out = random_translation(out, rng=rng)

    if rng.random() < 0.5:
        out = time_warp(out, rng=rng)
    if rng.random() < 0.4:
        out = joint_dropout(out, rng=rng)
    if rng.random() < 0.3:
        out = frame_dropout(out, rng=rng)

    return out.astype(np.float32)


# ── Top-level entry point ────────────────────────────────────────────────────────

def augment_all(target_samples: int = TARGET_SAMPLES, seed: int = RANDOM_SEED):
    """
    For every sign in KEYPOINT_DIR, generates enough augmented copies in
    AUGMENTED_DIR so that (real + augmented) reaches target_samples. Real clips
    in KEYPOINT_DIR are never modified -- this only adds new files to
    AUGMENTED_DIR, so it's safe to re-run after changing target_samples.
    """
    rng = np.random.default_rng(seed)
    os.makedirs(AUGMENTED_DIR, exist_ok=True)

    if not os.path.exists(KEYPOINT_DIR):
        print(f"ERROR  KEYPOINT_DIR not found: {KEYPOINT_DIR}")
        return

    signs = sorted([
        d for d in os.listdir(KEYPOINT_DIR)
        if os.path.isdir(os.path.join(KEYPOINT_DIR, d))
    ])

    if not signs:
        print(f"ERROR  No sign folders found in: {KEYPOINT_DIR}")
        return

    for sign in signs:
        src_dir = os.path.join(KEYPOINT_DIR, sign)
        dst_dir = os.path.join(AUGMENTED_DIR, sign)
        os.makedirs(dst_dir, exist_ok=True)

        real_files = sorted([f for f in os.listdir(src_dir) if f.endswith(".npy")])
        n_real = len(real_files)

        if n_real == 0:
            print(f"{sign}: no real samples found, skipping")
            continue

        n_needed = max(0, target_samples - n_real)
        if n_needed == 0:
            print(f"{sign}: {n_real} real samples >= target {target_samples}, skipping")
            continue

        print(f"{sign}: {n_real} real -> generating {n_needed} augmented")
        for i in tqdm(range(n_needed), desc=f"  Augmenting '{sign}'"):
            src_file = real_files[i % n_real]
            seq = np.load(os.path.join(src_dir, src_file))
            aug_seq = augment_sequence(seq, rng=rng)

            name = os.path.splitext(src_file)[0]
            save_path = os.path.join(dst_dir, f"{name}_aug{i + 1}.npy")
            np.save(save_path, aug_seq)

    print("\nDone.")


if __name__ == "__main__":
    augment_all()
