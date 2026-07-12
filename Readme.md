# ISL Word-Level Sign Recognition — Plan of Action

**Scope:** Task 1 — building and validating a 26-word isolated sign classifier from
video in `raw_videos/`. No external dataset merging. Task 2 (real-time continuous
signing → dynamic sentence formation) is a later phase this hands off to, not planned
in detail here.

---

## 1. Two-Phase Roadmap

```
PHASE 1 (this document)              PHASE 2 (future)
Isolated Word Classifier      →      Continuous Signing → Sentence Formation
one clip in, one word out            live stream in, dynamic sentence out
```

---

## 2. Project File Structure

```
Miniproject/
├── config.py                        # Paths, constants, hyperparameters — single source of truth
│
├── helpers/
│   ├── __init__.py
│   ├── extract_keypoints.py         # MediaPipe → per-frame feature vectors, pixel-coord conversion
│   ├── normalize_keypoints.py       # Shoulder-relative normalization, hold-last-valid fallback
│   └── augment.py                   # Noise / scale / rotation / time-warp / dropout augmentation
│
├── models/
│   ├── __init__.py
│   └── models.py                    # LSTM / LSTM+Attention / Transformer architectures
│
├── notebooks/
│   ├── 01_data_exploration.ipynb    # Raw video inventory, aspect-ratio audit, signer audit
│   ├── 02_keypoint_extraction.ipynb # Runs helpers/extract_keypoints.py + normalize_keypoints.py
│   ├── 03_augmentation.ipynb        # Runs helpers/augment.py
│   ├── 04_model_comparison.ipynb    # Dataset split + training loop + comparison (inline)
│   ├── 05_train_final.ipynb         # Final training run of the chosen architecture
│   └── 06_evaluate.ipynb            # Held-out evaluation, confusion matrix, latency benchmark
│
├── raw_videos/
│   └── <SIGN>/                      # UPPERCASE folder name, e.g. HOME/, GOOD/, HUNGRY/
│       └── p<N>.mp4                 # One clip per recording, N = signer number
│
├── data/
│   ├── keypoints/<SIGN>/<name>.npy       # (120, 258) extracted + normalized sequence
│   └── augmented/<SIGN>/<name>_aug#.npy  # (120, 258) augmented copies
│
└── checkpoints/
    ├── isl_model.pt                 # Trained weights
    ├── label_map.npy                # class index → sign name
    └── norm_stats.npy               # dataset-level normalization stats, if used
```

`helpers/` and `models/` are plain Python packages (`__init__.py` in each) so every
notebook imports them the same way — `from helpers.extract_keypoints import extract_all`,
`from models.models import LSTMClassifier`, etc. — instead of path-hacking `sys.path` per
notebook.

Note on naming: the folder holding architecture *code* is `models/`; the folder holding
trained *artifacts* (weights, label map) is `checkpoints/` — kept distinct on purpose so
"the models module" and "a saved model file" are never ambiguous.

---

## 3. Pipeline Flowchart (detailed)

```mermaid
flowchart TD
    RAW["raw_videos/&lt;SIGN&gt;/p&lt;N&gt;.mp4"]

    RAW --> NB1

    subgraph NB1["01_data_exploration.ipynb"]
        direction TB
        A1["Count videos per sign — flag imbalance"]
        A2["Probe width/height/fps per video —\nmeasure real aspect-ratio spread"]
        A3["Estimate distinct signers per sign\nfrom filename pattern p&lt;N&gt; —\nflag leakage risk if signer count is low"]
        A1 --> A2 --> A3
    end

    NB1 --> NB2

    subgraph NB2["02_keypoint_extraction.ipynb  (uses helpers/)"]
        direction TB

        subgraph EXTRACT["extract_keypoints.py"]
            direction TB
            B1["MediaPipe Holistic\nper-frame landmark detection"]
            B2["x_px = x_norm × frame_width\ny_px = y_norm × frame_height\n\nWHY: MediaPipe normalizes x by width and y\nby height independently — a gesture filmed\nportrait vs. landscape produces a differently\nSHAPED skeleton even though the physical\nmotion is identical. Converting to pixels puts\nboth axes on the same physical unit, removing\nthat camera-shape dependence before any\nfurther processing."]
            B3["Resample to exactly 120 frames\n(linear interpolation — stretch short\nclips, compress long ones, no padding)"]
            B1 --> B2 --> B3
        end

        subgraph NORMALIZE["normalize_keypoints.py"]
            direction TB
            C1["Anchor = midpoint(left_shoulder, right_shoulder)\n\nWHY this point: shoulders stay visible in\nclose-up framing (unlike hips, often cropped\nout) and don't shift with head tilts/nods\n(unlike the nose) — a stable center for the\nsigning space regardless of camera distance\nor framing."]
            C2["Scale = distance(shoulder-midpoint → nose)\n\nWHY this reference: it's a fixed anatomical\nproportion. Someone standing close to the\ncamera and someone standing far away produce\ndifferent absolute pixel distances, but the\nSAME shoulder→nose ratio — dividing by it\nmakes the features distance/zoom-invariant."]
            C3["Subtract anchor, divide by scale,\nfor every hand + pose coordinate"]
            C4["If shoulders/nose undetected this frame:\nreuse the LAST VALID anchor/scale instead of\nresetting to (0,0,0)/1.0\n\nWHY: brief occlusion or fast motion shouldn't\nmake the normalized skeleton 'teleport' —\nthat's a discontinuity the model would have to\nlearn to ignore, not real signal."]
            C1 --> C2 --> C3 --> C4
        end

        EXTRACT --> NORMALIZE
    end

    NORMALIZE --> KP["data/keypoints/&lt;SIGN&gt;/&lt;name&gt;.npy\nshape (120, 258), aspect-ratio- and\ndropout-robust"]

    KP --> NB3

    subgraph NB3["03_augmentation.ipynb  (uses helpers/augment.py)"]
        direction TB
        D1["Gaussian noise on coordinates\nWHY: simulate landmark-detection jitter"]
        D2["Random scale / rotation / translation\nWHY: simulate camera angle/distance variation\nnot already covered by normalization"]
        D3["Time-warp (speed variation)\nWHY: same sign performed faster/slower\nby different people"]
        D4["Joint dropout / frame dropout\nWHY: simulate brief occlusion, teach\nrobustness beyond the hold-last-valid fix"]
        D5["Track missing-vs-real-zero explicitly\nthrough every transform\nWHY: prevents 'no detection' being silently\nrelabeled as a real coordinate later"]
        D1 --> D2 --> D3 --> D4 --> D5
    end

    NB3 --> AUG["data/augmented/&lt;SIGN&gt;/*.npy\ntarget ~80 samples/sign"]

    AUG --> NB4

    subgraph NB4["04_model_comparison.ipynb  (uses models/models.py)"]
        direction TB
        E1["Signer-aware train/val/test split\nWHY: prevents the same person's clips\nappearing in both train and test"]
        E2["Train LSTM, LSTM+Attention, Transformer\n— identical training loop, different architecture"]
        E3["Compare accuracy, per-class F1,\nlatency/sample, parameter count"]
        E1 --> E2 --> E3
    end

    NB4 --> DECISION["Architecture decision"]

    DECISION --> NB5["05_train_final.ipynb\nTrain chosen architecture on full data,\nsave to checkpoints/"]

    NB5 --> CKPT["checkpoints/\nisl_model.pt, label_map.npy, norm_stats.npy"]

    CKPT --> NB6["06_evaluate.ipynb\nConfusion matrix, per-signer accuracy\nbreakdown, latency benchmark"]

    NB6 --> DONE{{"Phase 1 complete"}}
    DONE --> PHASE2["Phase 2: streaming segmentation +\nsentence formation (future)"]
```

---

## 4. File-by-File Reference

### `config.py`
Central definitions for `RAW_VIDEO_DIR`, `KEYPOINT_DIR`, `AUGMENTED_DIR`, `CHECKPOINT_DIR`,
`SEQUENCE_LENGTH=120`, `FEATURE_SIZE=258`, augmentation parameters, and training
hyperparameters. Every other file imports from here rather than hardcoding values.

### `helpers/extract_keypoints.py`
Runs MediaPipe Holistic on every frame of a video and builds a 258-dim feature vector
(63 left hand + 63 right hand + 132 pose). Converts MediaPipe's per-axis-normalized `x`/`y`
back to pixel coordinates using the source video's actual width/height *before* anything
else happens downstream — this is what makes the pipeline aspect-ratio-robust: a portrait
phone clip and a landscape webcam clip of the same gesture now produce the same shape of
skeleton, because both are expressed in the same physical unit rather than each axis being
squashed by a different frame dimension. After that, resamples every clip to exactly 120
frames via linear interpolation so clips of different lengths still produce equal-size
inputs with no padding or trimmed information.

### `helpers/normalize_keypoints.py`
Takes the pixel-coordinate sequence and makes it invariant to where the signer stood and
how close they were to the camera. Anchors every frame on the shoulder midpoint (stable,
rarely occluded, unaffected by head movement) and scales by the shoulder→nose distance
(a fixed body proportion, so it acts as a natural "zoom level" reference regardless of
camera distance). Critically, if shoulders or nose aren't detected in a given frame
(fast motion, brief occlusion), it reuses the last frame's valid anchor/scale instead of
resetting to a default — without this, a single bad detection would make the whole
skeleton jump to a different position for one frame, creating a discontinuity the model
has to explain away rather than a real gesture signal.

### `helpers/augment.py`
Expands each sign's sample count toward `TARGET_SAMPLES` by generating perturbed copies
of each real clip: coordinate noise (simulates landmark jitter), random scale/rotation/
translation (simulates camera angle and distance variation beyond what normalization
already handles), time-warping (simulates faster/slower signers), and joint/frame dropout
(simulates occlusion, complementing — not replacing — the hold-last-valid fix upstream).
Explicitly carries a missing-vs-real-zero distinction through every transform so an
undetected landmark is never silently treated as a legitimate coordinate at zero.

### `models/models.py`
Defines the candidate architectures on 120×258 input sequences for 26-class output:
a plain LSTM (simplest, fewest parameters, least overfitting risk for a modest dataset),
an LSTM with an attention layer (lets the model weight the frames that matter most for a
given sign rather than only using the final hidden state), and a Transformer encoder
(most expressive, most data-hungry, and the one to watch most carefully for overfitting
given ~80 samples/sign). Kept as one shared module so the comparison notebook and the
final training notebook use identical model code — no drift between "the version I tested"
and "the version I shipped."

### `notebooks/01_data_exploration.ipynb`
Inventories `raw_videos/`, audits real aspect-ratio spread across recorded clips, and
estimates how many distinct signers are behind each sign's clips from filename patterns —
surfacing both problems this rewrite exists to address, with actual data, before fixing
anything.

### `notebooks/02_keypoint_extraction.ipynb`
Rewrites and unit-tests `helpers/extract_keypoints.py` and `helpers/normalize_keypoints.py`
with synthetic before/after comparisons (a simulated aspect-ratio mismatch, a simulated
detection dropout) that prove each fix numerically, then runs full extraction over
`raw_videos/`.

### `notebooks/03_augmentation.ipynb`
Runs `helpers/augment.py` against `data/keypoints/`, confirms every sign reaches
`TARGET_SAMPLES`, and visually compares a few augmented sequences against their originals
to sanity-check the transforms aren't distorting the sign beyond recognition.

### `notebooks/04_model_comparison.ipynb`
Dataset loading, the signer-aware train/val/test split, and the training loop are written
directly in this notebook (not a shared module, since this stage is inherently
experimental/iterative). Trains all three `models/models.py` architectures under identical
conditions and compares them on accuracy, per-class F1, inference latency, and parameter
count to pick the Phase 1 architecture.

### `notebooks/05_train_final.ipynb`
Retrains the chosen architecture on the full dataset with final hyperparameters, saving
`isl_model.pt`, `label_map.npy`, and `norm_stats.npy` to `checkpoints/`.

### `notebooks/06_evaluate.ipynb`
Held-out test accuracy, confusion matrix, a per-signer accuracy breakdown (to catch any
remaining leakage-driven overfitting), and a per-sign latency benchmark — the sign-off
point for Phase 1 before Phase 2 planning begins.

---

## 5. Open Items Carried Forward

- [ ] Confirm whether `"No Sign"` is a legitimate 27th class or a stray folder.
- [ ] Decide the missing-vs-zero representation concretely before `augment.py` is written.
- [ ] Decide whether the Phase 1 architecture should be causal/streaming-compatible now,
      to reduce rework when Phase 2 (continuous signing) begins.
