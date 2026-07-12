from __future__ import annotations

from dataclasses import dataclass, field
from math import sqrt
from typing import Dict, Iterable, List, Optional


Vector = List[float]


def _euclidean_distance(left: Vector, right: Vector) -> float:
    return sqrt(sum((a - b) ** 2 for a, b in zip(left, right)))


@dataclass
class SignLanguageDetector:
    """A small nearest-centroid detector for sign language feature vectors."""

    _centroids: Dict[str, Vector] = field(default_factory=dict)
    _vector_size: Optional[int] = None

    def fit(self, examples: Dict[str, Iterable[Vector]]) -> None:
        if not examples:
            raise ValueError("examples must contain at least one sign label")

        centroids: Dict[str, Vector] = {}
        vector_size: Optional[int] = self._vector_size

        for label, vectors in examples.items():
            vectors = list(vectors)
            if not vectors:
                raise ValueError(f"label '{label}' must include at least one vector")

            if vector_size is None:
                vector_size = len(vectors[0])
                if vector_size == 0:
                    raise ValueError("feature vectors must not be empty")

            for vector in vectors:
                if len(vector) != vector_size:
                    raise ValueError("all feature vectors must have equal length")

            centroid = [
                sum(vector[index] for vector in vectors) / len(vectors)
                for index in range(vector_size)
            ]
            centroids[label] = centroid

        self._centroids = centroids
        self._vector_size = vector_size

    def predict(self, vector: Vector, max_distance: Optional[float] = None) -> Optional[str]:
        if not self._centroids:
            raise ValueError("detector is not trained; call fit first")
        if self._vector_size is None:
            raise ValueError("detector vector size is unknown")
        if len(vector) != self._vector_size:
            raise ValueError(
                f"input vector length {len(vector)} must be {self._vector_size}"
            )

        best_label: Optional[str] = None
        best_distance = float("inf")

        for label, centroid in self._centroids.items():
            distance = _euclidean_distance(vector, centroid)
            if distance < best_distance:
                best_label = label
                best_distance = distance

        if max_distance is not None and best_distance > max_distance:
            return None
        return best_label
