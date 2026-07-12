# config.py
# ─────────────────────────────────────────────────────────────────────────────
import os

# ── Paths ──────────────────────────────────────────────────────────────────────
BASE_DIR         = r"D:\INDIAN SIGN LANGUAGE"
RAW_VIDEO_DIR    = os.path.join(BASE_DIR, "raw_videos")
DATA_DIR         = os.path.join(BASE_DIR, "data")
KEYPOINT_DIR     = os.path.join(DATA_DIR, "keypoints")
AUGMENTED_DIR    = os.path.join(DATA_DIR, "augmented")
CHECKPOINT_DIR   = os.path.join(BASE_DIR, "checkpoints")

# ── Checkpoint artifact paths ──────────────────────────────────────────────────
MODEL_PATH       = os.path.join(CHECKPOINT_DIR, "isl_model.pt")
LABEL_MAP_PATH   = os.path.join(CHECKPOINT_DIR, "label_map.npy")
NORM_STATS_PATH  = os.path.join(CHECKPOINT_DIR, "norm_stats.npy")

# ── Sequence settings ──────────────────────────────────────────────────────────
SEQUENCE_LENGTH = 120
FEATURE_SIZE    = 258

# ── Video settings ─────────────────────────────────────────────────────────────
VIDEO_EXTS = (".mp4", ".avi", ".mov", ".mkv")

# ── Augmentation settings ──────────────────────────────────────────────────────

MAX_AUG_COPIES   = 10
NOISE_STD        = 0.005
SCALE_RANGE      = (0.85, 1.15)
TRANSLATE_RANGE  = (-0.1, 0.1)
ROTATION_DEG     = 15
SPEED_RANGE      = (0.7, 1.3)
DROP_PROB        = 0.1
JOINT_DROP_PROB  = 0.1
TARGET_SAMPLES   = 80

# ── Model architecture settings ─────────────────────────────────────────────────
# Shared by all three comparison models (LSTM / 3D-CNN / Transformer)
DENSE_UNITS  = 32    # shared dense head width before the final classification layer
DROPOUT_RATE = 0.5

# LSTM (pure LSTM classifier)
LSTM_UNITS_1 = 128   # was 256 -- smaller model for 26 classes, less overfitting risk
LSTM_UNITS_2 = 64    # was 128

# 3D CNN (landmarks-as-volume classifier)
# Input is reshaped to (batch, C=3 [x,y,z], D=SEQUENCE_LENGTH, H=3 [body-part
# group: left hand / right hand / pose], W=33 [landmark index, zero-padded to
# the largest group]) -- see models.reshape_for_cnn3d(). This is a 3D conv over
# keypoints, NOT a video 3D-CNN (e.g. C3D/I3D) over raw pixels -- it shares the
# same MediaPipe keypoint input as the other two models, just laid out
# spatially instead of flattened into one vector per frame.
CNN3D_FILTERS_1   = 32
CNN3D_FILTERS_2   = 64
CNN3D_KERNEL_TIME = 3   # temporal extent of each 3D conv kernel

# Transformer (encoder-only classifier)
TRANSFORMER_D_MODEL   = 128   # projected embedding size per frame
TRANSFORMER_NHEAD     = 4     # attention heads
TRANSFORMER_LAYERS    = 2     # encoder layers
TRANSFORMER_FFN_MULT  = 2     # feed-forward width = d_model * this

BATCH_SIZE     = 16    # was 32 -- smaller batches for smaller dataset

LEARNING_RATE        = 1e-3

EPOCHS               = 100
PATIENCE             = 15
TRAIN_RATIO          = 0.70
VAL_RATIO            = 0.15
TEST_RATIO           = 0.15
CONFIDENCE_THRESHOLD = 0.75
RANDOM_SEED          = 42

# ── Auto-create dirs ───────────────────────────────────────────────────────────
os.makedirs(RAW_VIDEO_DIR,  exist_ok=True)
os.makedirs(KEYPOINT_DIR,   exist_ok=True)
os.makedirs(AUGMENTED_DIR,  exist_ok=True)
os.makedirs(CHECKPOINT_DIR, exist_ok=True)
