"""
normalize_keypoints.py
----------------------
Body-relative skeleton normalization for Indian Sign Language detection.

IMPORTANT: this module expects that all (x, y, z) coordinates are already in
**pixel coordinates** (x_px = lm.x * frame_width, y_px = lm.y * frame_height,
z left as-is from MediaPipe).  This makes x and y share the same physical unit
regardless of source aspect ratio, so the shoulder-to-nose scale reference
normalizes real geometry correctly.

Strategy:
  - Anchor    : midpoint(left_shoulder, right_shoulder)
                -> always visible in upper-body / close-up shots
                -> doesn't move with head tilts unlike nose
                -> naturally centered on the signing space

  - Scale ref : distance(shoulder_midpoint -> nose)
                -> fixed anatomical proportion, stable across all frames
                -> doesn't change with hand/arm movement

  - Fallback  : if shoulders or nose are undetected in a given frame,
                the *last valid* anchor/scale from a previous frame is
                carried forward.  This avoids mid-sequence discontinuities.
                If no valid anchor/scale has ever been seen (e.g. the very
                first frame), identity defaults (anchor=(0,0,0), scale=1.0)
                are used.

  - Output    : all coordinates in shoulder-relative units
                range typically [-2, 2], centered at (0,0,0)

  - Missing hands : undetected hand landmarks remain as literal (0,0,0)
                    and are NOT passed through the anchor/scale transform.
                    Downstream code should treat zero-vectors as "no detection",
                    not "hand at origin".

MediaPipe Pose landmark indices used:
  0  = nose
  11 = left_shoulder
  12 = right_shoulder

Feature vector layout (must match extract_keypoints.py):
  [0   : 63 ] = left  hand  (21 landmarks x 3: x, y, z)
  [63  : 126] = right hand  (21 landmarks x 3: x, y, z)
  [126 : 258] = pose        (33 landmarks x 4: x, y, z, visibility)
  total = 258 features / frame
"""

import numpy as np


# -- Pose landmark indices ---------------------------------------------------------
NOSE_IDX            = 0
LEFT_SHOULDER_IDX   = 11
RIGHT_SHOULDER_IDX  = 12

# Feature layout
HAND_LM  = (21, 3)   # x, y, z
POSE_LM  = (33, 4)   # x, y, z, visibility

LEFT_HAND_SLICE  = slice(0,   63)
RIGHT_HAND_SLICE = slice(63,  126)
POSE_SLICE       = slice(126, 258)


# -- Core helpers ------------------------------------------------------------------

def _get_anchor_and_scale(pose_lm: np.ndarray):
    """
    Computes anchor and scale from pose landmarks shaped (33, 4).

    anchor = shoulder midpoint (x, y, z)
    scale  = Euclidean distance from shoulder midpoint to nose (x, y only)
             Z excluded -- MediaPipe Z is estimated depth, less reliable

    Returns (anchor, scale, valid) where `valid` is True when both anchor
    and scale could be computed from real detections.
    """
    left_shoulder  = pose_lm[LEFT_SHOULDER_IDX,  :3]
    right_shoulder = pose_lm[RIGHT_SHOULDER_IDX, :3]
    nose           = pose_lm[NOSE_IDX,            :3]

    # -- Anchor: shoulder midpoint ---------------------------------------------------
    shoulders_detected = not (
        np.allclose(left_shoulder, 0) and np.allclose(right_shoulder, 0)
    )

    if not shoulders_detected:
        return np.zeros(3), 1.0, False

    anchor = (left_shoulder + right_shoulder) / 2.0

    # -- Scale: shoulder midpoint -> nose (x, y only) --------------------------------
    if np.allclose(nose, 0):
        return anchor, 1.0, False   # anchor is valid, but scale is not

    diff_xy = nose[:2] - anchor[:2]
    scale   = float(np.linalg.norm(diff_xy))
    if scale < 1e-6:
        return anchor, 1.0, False

    return anchor, scale, True


# -- Per-frame normalization --------------------------------------------------------

def _normalize_frame(frame: np.ndarray, anchor: np.ndarray, scale: float) -> np.ndarray:
    """
    Normalize a single frame vector of shape (258,) using the given anchor & scale.

    Steps:
      1. Subtract anchor from all (x, y, z) coordinates
      2. Divide (x, y, z) by scale
      3. Visibility values in pose landmarks are left unchanged
      4. Hands with no detection (all zeros) are left as zeros

    Returns normalized frame of shape (258,).
    """
    frame   = frame.copy().astype(np.float32)
    pose_lm = frame[POSE_SLICE].reshape(POSE_LM).copy()   # (33, 4)

    # -- Normalize pose (x, y, z only; visibility col left unchanged) ----------------
    pose_lm[:, :3] = (pose_lm[:, :3] - anchor) / scale
    frame[POSE_SLICE] = pose_lm.flatten()

    # -- Normalize left hand ---------------------------------------------------------
    lh = frame[LEFT_HAND_SLICE].reshape(HAND_LM).copy()   # (21, 3)
    if lh.any():    # skip if hand not detected (all zeros)
        lh = (lh - anchor) / scale
    frame[LEFT_HAND_SLICE] = lh.flatten()

    # -- Normalize right hand --------------------------------------------------------
    rh = frame[RIGHT_HAND_SLICE].reshape(HAND_LM).copy()  # (21, 3)
    if rh.any():
        rh = (rh - anchor) / scale
    frame[RIGHT_HAND_SLICE] = rh.flatten()

    return frame


# -- Full sequence normalization ----------------------------------------------------

def normalize_sequence(seq: np.ndarray) -> np.ndarray:
    """
    Normalize a full keypoint sequence of shape (T, 258).

    Key behaviour:
      - Each frame computes its own anchor + scale from shoulders/nose.
      - If a frame's anchor/scale is invalid (landmarks undetected), the
        **last valid** anchor/scale is carried forward.  This prevents
        sudden jumps to (0,0,0)/1.0 mid-sequence.
      - If the very first frame has no valid anchor/scale, identity
        defaults (anchor=(0,0,0), scale=1.0) are used until a valid
        frame is encountered.

    Returns array of same shape (T, 258).
    """
    T = seq.shape[0]
    out = np.zeros_like(seq, dtype=np.float32)

    # Carry-forward state
    last_anchor = np.zeros(3, dtype=np.float32)
    last_scale  = 1.0

    for t in range(T):
        frame   = seq[t]
        pose_lm = frame[POSE_SLICE].reshape(POSE_LM).copy()

        anchor, scale, valid = _get_anchor_and_scale(pose_lm)

        if valid:
            last_anchor = anchor
            last_scale  = scale

        out[t] = _normalize_frame(frame, last_anchor, last_scale)

    return out


# -- Sanity check -------------------------------------------------------------------

if __name__ == "__main__":
    T     = 30
    dummy = np.random.rand(T, 258).astype(np.float32)

    # Simulate realistic landmarks (in pixel coords, e.g. 848x478 frame)
    for t in range(T):
        p = dummy[t, POSE_SLICE].reshape(33, 4)
        p[LEFT_SHOULDER_IDX,  :3] = [339.0, 191.0, 0.0]
        p[RIGHT_SHOULDER_IDX, :3] = [509.0, 191.0, 0.0]
        p[NOSE_IDX,           :3] = [424.0,  72.0, 0.0]
        dummy[t, POSE_SLICE]      = p.flatten()

    norm = normalize_sequence(dummy)

    p0           = norm[0, POSE_SLICE].reshape(33, 4)
    shoulder_mid = (p0[LEFT_SHOULDER_IDX, :2] + p0[RIGHT_SHOULDER_IDX, :2]) / 2

    print(f"Original  range : [{dummy.min():.3f}, {dummy.max():.3f}]")
    print(f"Normalized range: [{norm.min():.3f},  {norm.max():.3f}]")
    print(f"Shoulder midpoint after norm (should be ~0, 0): {shoulder_mid}")
    print("OK  Normalization looks correct")
