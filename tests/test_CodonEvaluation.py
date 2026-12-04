import random
import unittest

from CodonTransformer.CodonEvaluation import get_sequence_complexity


class TestCodonEvaluation(unittest.TestCase):
    def test_sequence_complexity_short_sequences(self):
        self.assertAlmostEqual(get_sequence_complexity("A"), 50.0)
        self.assertAlmostEqual(get_sequence_complexity("ATG"), 100.0)
        self.assertAlmostEqual(get_sequence_complexity("AAAA"), 40.0)

    def test_sequence_complexity_gene_length_sequence(self):
        # Most coding sequences are longer than 1 kb; this used to hit
        # Python's recursion limit.
        rng = random.Random(0)
        dna = "".join(rng.choice("ACGT") for _ in range(1500))
        score = get_sequence_complexity(dna)
        self.assertGreater(score, 90.0)
        self.assertLessEqual(score, 100.0)


if __name__ == "__main__":
    unittest.main()
