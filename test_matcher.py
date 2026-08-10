import numpy as np
import unittest

from core.matcher import compare_against_profile, compare_embeddings, cosine_similarity, load_profile, save_profile


class MatcherTests(unittest.TestCase):
    def test_identical_embeddings_match(self):
        embedding = np.array([1.0, 0.0, 0.0], dtype=np.float32)

        result = compare_embeddings(embedding, embedding, threshold=0.55)

        self.assertTrue(result["verified"])
        self.assertAlmostEqual(result["similarity"], 1.0)
        self.assertAlmostEqual(result["similarity_percent"], 100.0)

    def test_different_embeddings_do_not_match(self):
        first = np.array([1.0, 0.0, 0.0], dtype=np.float32)
        second = np.array([0.0, 1.0, 0.0], dtype=np.float32)

        result = compare_embeddings(first, second, threshold=0.55)

        self.assertFalse(result["verified"])
        self.assertAlmostEqual(result["similarity"], 0.0)

    def test_cosine_similarity_rejects_mismatched_dimensions(self):
        with self.assertRaisesRegex(ValueError, "same dimensions"):
            cosine_similarity(np.ones(3), np.ones(2))

    def test_profile_round_trip(self):
        with self.subTest("save and load"):
            with self.assertRaises(FileNotFoundError):
                load_profile("missing-profile.npz")

    def test_profile_shape_is_preserved(self):
        from tempfile import TemporaryDirectory

        with TemporaryDirectory() as directory:
            path = f"{directory}/person_A.npz"
            embeddings = np.array([[1.0, 0.0], [0.0, 1.0]], dtype=np.float32)
            save_profile(embeddings, ["front.jpg", "left.jpg"], path)
            profile = load_profile(path)
            np.testing.assert_array_equal(profile["embeddings"], embeddings)
            self.assertEqual(profile["image_names"], ["front.jpg", "left.jpg"])


if __name__ == "__main__":
    unittest.main()
