import unittest

from sign_language_detection import SignLanguageDetector


class SignLanguageDetectorTests(unittest.TestCase):
    def test_predicts_nearest_label(self) -> None:
        detector = SignLanguageDetector()
        detector.fit(
            {
                "HELLO": [[0.1, 0.2, 0.3], [0.12, 0.19, 0.29]],
                "THANK_YOU": [[0.8, 0.7, 0.6]],
            }
        )

        self.assertEqual(detector.predict([0.11, 0.2, 0.28]), "HELLO")
        self.assertEqual(detector.predict([0.79, 0.7, 0.58]), "THANK_YOU")

    def test_returns_none_when_distance_is_too_large(self) -> None:
        detector = SignLanguageDetector()
        detector.fit({"HELLO": [[0.1, 0.2, 0.3]]})

        self.assertIsNone(detector.predict([0.9, 0.9, 0.9], max_distance=0.2))

    def test_fit_rejects_inconsistent_vector_lengths(self) -> None:
        detector = SignLanguageDetector()

        with self.assertRaises(ValueError):
            detector.fit({"HELLO": [[0.1, 0.2], [0.1, 0.2, 0.3]]})


if __name__ == "__main__":
    unittest.main()
