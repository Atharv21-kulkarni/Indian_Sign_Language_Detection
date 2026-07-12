"""
models.py
---------
Three candidate architectures for 26-class ISL isolated-word classification on
(SEQUENCE_LENGTH, FEATURE_SIZE) = (120, 258) keypoint sequences, for
`04_model_comparison.ipynb` to evaluate against each other:

  LSTMClassifier        Simplest, fewest parameters. Processes the flat
                         258-dim feature vector per frame as a sequence.
                         Lowest overfitting risk on a modest dataset -- the
                         safe baseline.

  CNN3DClassifier        Reshapes each frame's landmarks into a small spatial
                         grid (body-part group x landmark-within-group) and
                         convolves across (time, group, landmark) jointly with
                         Conv3d. A meaningfully different inductive bias from
                         the other two: local spatial structure among nearby
                         landmarks, learned directly by the conv kernels,
                         rather than everything being flattened into one
                         opaque per-frame vector.

                         NOTE on naming: this is a 3D conv over MediaPipe
                         KEYPOINTS, not a video 3D-CNN (e.g. C3D/I3D) over raw
                         pixels -- it takes the same keypoint input as the
                         other two models, just laid out spatially. A literal
                         pixel-based 3D-CNN would need raw frames as input,
                         which defeats the point of extracting keypoints in
                         the first place (much higher compute cost, and loses
                         the aspect-ratio/normalization work already done
                         upstream).

  TransformerClassifier  Most expressive, most data-hungry -- self-attention
                         has no built-in notion of frame order (hence the
                         explicit positional encoding), and more capacity
                         means more risk of memorizing a small per-class
                         sample count rather than generalizing. Compare its
                         val/test gap carefully against the other two, not
                         just its raw accuracy.

All three share the same public interface: forward(x) where x is
(batch, SEQUENCE_LENGTH, FEATURE_SIZE), returning (batch, num_classes) logits --
CNN3DClassifier does its (batch, T, 258) -> (batch, 3, T, 3, 33) reshape
internally, so the training loop in 04_model_comparison.ipynb doesn't need to
special-case any model.
"""

import math
import torch
import torch.nn as nn

from config import (
    FEATURE_SIZE, SEQUENCE_LENGTH,
    LSTM_UNITS_1, LSTM_UNITS_2,
    CNN3D_FILTERS_1, CNN3D_FILTERS_2, CNN3D_KERNEL_TIME,
    TRANSFORMER_D_MODEL, TRANSFORMER_NHEAD, TRANSFORMER_LAYERS, TRANSFORMER_FFN_MULT,
    DENSE_UNITS, DROPOUT_RATE,
)
from helpers.normalize_keypoints import (
    LEFT_HAND_SLICE, RIGHT_HAND_SLICE, POSE_SLICE, HAND_LM, POSE_LM,
)


# ── Model A: pure LSTM ──────────────────────────────────────────────────────────

class LSTMClassifier(nn.Module):
    """Two-layer LSTM -> dense head, classifying from the final hidden state."""

    def __init__(self, num_classes, input_size=FEATURE_SIZE,
                 hidden1=LSTM_UNITS_1, hidden2=LSTM_UNITS_2,
                 dense=DENSE_UNITS, dropout=DROPOUT_RATE):
        super().__init__()
        self.lstm1 = nn.LSTM(input_size, hidden1, batch_first=True)
        self.dropout1 = nn.Dropout(dropout)
        self.lstm2 = nn.LSTM(hidden1, hidden2, batch_first=True)
        self.dropout2 = nn.Dropout(dropout)
        self.fc1 = nn.Linear(hidden2, dense)
        self.relu = nn.ReLU()
        self.fc2 = nn.Linear(dense, num_classes)

    def forward(self, x):
        out, _ = self.lstm1(x)
        out = self.dropout1(out)
        _, (h_n, _) = self.lstm2(out)
        out = self.dropout2(h_n[-1])           # final hidden state: (batch, hidden2)
        out = self.relu(self.fc1(out))
        return self.fc2(out)


# ── Model B: 3D CNN over the keypoint volume ────────────────────────────────────

_HAND_PAD = POSE_LM[0] - HAND_LM[0]   # 33 - 21 = 12, zero-pad hands up to pose's landmark count


def reshape_for_cnn3d(x: torch.Tensor) -> torch.Tensor:
    """
    (batch, T, 258) -> (batch, C=3, D=T, H=3, W=33) for CNN3DClassifier.

      C = x, y, z                         (pose visibility is dropped for this
                                            pathway only -- LSTM/Transformer
                                            still see it)
      D = time                            (the natural "depth" axis for a
                                            video-like 3D conv)
      H = body-part group                 [left hand, right hand, pose]
      W = landmark index within the group (hands zero-padded from 21 to 33
                                            to match pose's landmark count)
    """
    B, T, _ = x.shape

    lh = x[:, :, LEFT_HAND_SLICE].reshape(B, T, *HAND_LM)          # (B,T,21,3)
    rh = x[:, :, RIGHT_HAND_SLICE].reshape(B, T, *HAND_LM)         # (B,T,21,3)
    pose = x[:, :, POSE_SLICE].reshape(B, T, *POSE_LM)[..., :3]    # (B,T,33,3) -- drop visibility

    pad = torch.zeros(B, T, _HAND_PAD, 3, dtype=x.dtype, device=x.device)
    lh = torch.cat([lh, pad], dim=2)    # (B, T, 33, 3)
    rh = torch.cat([rh, pad], dim=2)    # (B, T, 33, 3)

    grid = torch.stack([lh, rh, pose], dim=2)     # (B, T, 3groups, 33, 3coords)
    grid = grid.permute(0, 4, 1, 2, 3).contiguous()  # (B, 3coords, T, 3groups, 33)
    return grid


class CNN3DClassifier(nn.Module):
    """3D-conv over the landmark volume described in reshape_for_cnn3d(), then a dense head."""

    def __init__(self, num_classes,
                 filters1=CNN3D_FILTERS_1, filters2=CNN3D_FILTERS_2,
                 kernel_time=CNN3D_KERNEL_TIME,
                 dense=DENSE_UNITS, dropout=DROPOUT_RATE):
        super().__init__()
        kt = kernel_time
        # kernel/padding on the H (body-part-group) axis is 1: with only 3
        # groups, cross-group mixing isn't done spatially here -- it's already
        # implicit in the shoulder-relative coordinates every group shares.
        self.conv1 = nn.Conv3d(3, filters1, kernel_size=(kt, 1, 3), padding=(kt // 2, 0, 1))
        self.bn1 = nn.BatchNorm3d(filters1)
        self.pool1 = nn.MaxPool3d(kernel_size=(2, 1, 2))

        self.conv2 = nn.Conv3d(filters1, filters2, kernel_size=(kt, 1, 3), padding=(kt // 2, 0, 1))
        self.bn2 = nn.BatchNorm3d(filters2)
        self.pool2 = nn.MaxPool3d(kernel_size=(2, 1, 2))

        self.relu = nn.ReLU()
        self.dropout = nn.Dropout(dropout)
        self.global_pool = nn.AdaptiveAvgPool3d(1)
        self.fc1 = nn.Linear(filters2, dense)
        self.fc2 = nn.Linear(dense, num_classes)

    def forward(self, x):
        # x: (batch, T, 258) -- same interface as every other model here
        vol = reshape_for_cnn3d(x)                 # (batch, 3, T, 3, 33)
        out = self.relu(self.bn1(self.conv1(vol)))
        out = self.pool1(out)
        out = self.relu(self.bn2(self.conv2(out)))
        out = self.pool2(out)
        out = self.dropout(out)
        out = self.global_pool(out).flatten(1)     # (batch, filters2)
        out = self.relu(self.fc1(out))
        return self.fc2(out)


# ── Model C: Transformer encoder ────────────────────────────────────────────────

class PositionalEncoding(nn.Module):
    """
    Standard sinusoidal positional encoding. A Transformer's self-attention has
    no inherent sense of frame order the way an LSTM's recurrence does -- without
    this, shuffling a clip's frames wouldn't change the model's output at all,
    which would throw away exactly the temporal information a sign depends on.
    """

    def __init__(self, d_model, max_len=SEQUENCE_LENGTH):
        super().__init__()
        pe = torch.zeros(max_len, d_model)
        position = torch.arange(0, max_len, dtype=torch.float32).unsqueeze(1)
        div_term = torch.exp(
            torch.arange(0, d_model, 2, dtype=torch.float32) * (-math.log(10000.0) / d_model)
        )
        pe[:, 0::2] = torch.sin(position * div_term)
        pe[:, 1::2] = torch.cos(position * div_term)
        self.register_buffer("pe", pe.unsqueeze(0))

    def forward(self, x):
        return x + self.pe[:, : x.size(1)]


class TransformerClassifier(nn.Module):
    """Transformer encoder over the frame sequence, mean-pooled, dense head."""

    def __init__(self, num_classes, input_size=FEATURE_SIZE,
                 d_model=TRANSFORMER_D_MODEL, nhead=TRANSFORMER_NHEAD,
                 num_layers=TRANSFORMER_LAYERS, ffn_mult=TRANSFORMER_FFN_MULT,
                 dense=DENSE_UNITS, dropout=DROPOUT_RATE):
        super().__init__()
        self.input_proj = nn.Linear(input_size, d_model)
        self.pos_encoding = PositionalEncoding(d_model)
        encoder_layer = nn.TransformerEncoderLayer(
            d_model=d_model, nhead=nhead, dim_feedforward=d_model * ffn_mult,
            dropout=dropout, batch_first=True,
        )
        self.encoder = nn.TransformerEncoder(encoder_layer, num_layers=num_layers)
        self.dropout = nn.Dropout(dropout)
        self.fc1 = nn.Linear(d_model, dense)
        self.relu = nn.ReLU()
        self.fc2 = nn.Linear(dense, num_classes)

    def forward(self, x):
        out = self.input_proj(x)
        out = self.pos_encoding(out)
        out = self.encoder(out)
        out = out.mean(dim=1)              # mean-pool over the time dimension
        out = self.dropout(out)
        out = self.relu(self.fc1(out))
        return self.fc2(out)


# ── Utilities ────────────────────────────────────────────────────────────────────

def count_parameters(model: nn.Module) -> int:
    return sum(p.numel() for p in model.parameters() if p.requires_grad)


MODEL_REGISTRY = {
    "lstm": LSTMClassifier,
    "cnn3d": CNN3DClassifier,
    "transformer": TransformerClassifier,
}
