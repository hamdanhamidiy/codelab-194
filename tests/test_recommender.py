from pathlib import Path
import sys
import unittest

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'src'))
from recommender import load_data_and_model, recommend_movies, to_norm


class RecommenderTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.resources = load_data_and_model()

    def recommend(self, query, k=5):
        return recommend_movies(query, k, *self.resources)

    def test_data_alignment(self):
        df, X, nn, _ = self.resources
        self.assertEqual(len(df), 9724)
        self.assertEqual(df['title'].nunique(), 9446)
        self.assertEqual(X.shape, (9724, 8971))
        delta = X - nn._fit_X
        self.assertTrue(np.allclose(delta.data, 0, atol=1e-10))

    def test_recommendations(self):
        results, suggestions = self.recommend('Paranormal Activity')
        self.assertEqual(len(results), 5)
        self.assertEqual(results[0][0], 'Paranormal Activity 3')
        self.assertAlmostEqual(results[0][1], 0.89040167, places=6)
        self.assertFalse(suggestions)
        self.assertTrue(all(0 <= score <= 1 for _, score in results))
        self.assertNotIn('paranormal activity', [to_norm(title) for title, _ in results])

    def test_normalization_and_limit(self):
        results, _ = self.recommend('  TOY  STORY ', 20)
        self.assertEqual(len(results), 20)
        self.assertEqual(len({to_norm(title) for title, _ in results}), 20)
        self.assertEqual(results[0][0], 'Toy Story 2')

    def test_typo_suggestions(self):
        results, suggestions = self.recommend('Paranorml Activity')
        self.assertFalse(results)
        self.assertIn('Paranormal Activity', suggestions)

    def test_unknown_title(self):
        self.assertEqual(self.recommend('zzzzqqq'), ([], []))


if __name__ == '__main__':
    unittest.main()
