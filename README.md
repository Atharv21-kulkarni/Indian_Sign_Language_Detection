# Indian Sign Language Detection

This repository contains a small, testable baseline for sign language detection.

## What is included

- A lightweight `SignLanguageDetector` implementation based on feature vectors.
- Focused unit tests for training, prediction, and edge cases.

## Quick start

```bash
python -m unittest discover -v
```

## Example

```python
from sign_language_detection import SignLanguageDetector

detector = SignLanguageDetector()
detector.fit(
    {
        "HELLO": [[0.1, 0.2, 0.3], [0.11, 0.19, 0.31]],
        "THANK_YOU": [[0.8, 0.6, 0.4]],
    }
)

label = detector.predict([0.1, 0.2, 0.29], max_distance=0.1)
print(label)  # HELLO
```