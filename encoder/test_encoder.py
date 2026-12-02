"""Small CPU-only checks that do not require a checkpoint."""
import unittest
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np

from codec import codebook_hist, pack_fields
from pack import Checkpoint


class EncoderTests(unittest.TestCase):
    def test_canonical_prefix_codes(self):
        histogram = np.zeros(65536, dtype=np.int64)
        histogram[[9, 33, 256, 300]] = [9, 4, 3, 2]
        cost, codes, lengths, symbols, metadata = codebook_hist(histogram)
        words = [format(codes[s], f"0{lengths[s]}b") for s in symbols]
        self.assertEqual(words, ["0", "10", "110", "111"])
        self.assertEqual(symbols.tolist(), [9, 33, 256, 300])
        self.assertEqual(cost, 32)
        self.assertEqual(metadata[3, 3], 65536)

    def test_directory_crosses_words(self):
        words = [0, 3, 0xABCDE, 1, 0xFFFFF]
        expected = sum(value << (20 * i) for i, value in enumerate(words))
        data = pack_fields(np.asarray(words, dtype="<u4"), 20).tobytes()
        self.assertEqual(int.from_bytes(data, "little"), expected)

    def test_rejects_other_checkpoint_index(self):
        with TemporaryDirectory() as folder:
            path = Path(folder)
            (path / "model.safetensors.index.json").write_text("{}", encoding="utf-8")
            with self.assertRaisesRegex(ValueError, "Checkpoint index"):
                Checkpoint(path)


if __name__ == "__main__":
    unittest.main()
