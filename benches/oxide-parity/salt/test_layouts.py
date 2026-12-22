"""Offline layout rejection, accounting and arithmetic. No CUDA context."""

import unittest

import numpy as np
from compare import names, pack, unpack


class LayoutTests(unittest.TestCase):
    def test_exhaustive_pair_groups(self):
        codes = np.ones((59049, 1, 2, 256), dtype=np.uint8)
        cases = np.arange(59049, dtype=np.uint32)
        for j in range(5):
            digit = cases // (9**j) % 9
            codes[:, 0, 0, j] = digit % 3
            codes[:, 0, 1, j] = digit // 3
        encoded = pack(codes, "b9")
        np.testing.assert_array_equal(encoded[:, 0, 0], cases)
        np.testing.assert_array_equal(codes, unpack(encoded, "b9", 2))

    def test_padded_windows_and_mixed_planes(self):
        rng = np.random.default_rng(311)
        for p in range(1, 5):
            codes = rng.integers(0, 3, (7, 8, p, 256), dtype=np.uint8)
            for name in names(p):
                with self.subTest(p=p, name=name):
                    w = pack(codes, name)
                    self.assertEqual(
                        w.nbytes, 7 * 8 * p * (64 if name in {"d2", "dot"} else 52)
                    )
                    np.testing.assert_array_equal(codes, unpack(w, name, p))
                    for t in [0, 7]:
                        for plane in range(p):
                            for word in range(13):
                                start = word * 20
                                v = codes[0, t, plane, start : start + 20]
                                if name in ("d2", "dot"):
                                    at = word * 5
                                    data = int.from_bytes(
                                        w[0, t, plane, at : at + 5].tobytes(), "little"
                                    )
                                    decoded = [
                                        data >> (2 * j) & 3 for j in range(len(v))
                                    ]
                                elif name == "b9":
                                    data = w[0, t, word * 4 : word * 4 + 4]
                                    decoded = [
                                        int(data[j // 5])
                                        // 9 ** (j % 5)
                                        // 3**plane
                                        % 3
                                        for j in range(len(v))
                                    ]
                                else:
                                    data = (
                                        w[0, t, word, plane]
                                        if name == "interleaved"
                                        else w[0, t, plane, word * 4 : word * 4 + 4]
                                    )
                                    decoded = [
                                        int(data[j // 5]) // 3 ** (j % 5) % 3
                                        for j in range(len(v))
                                    ]
                                np.testing.assert_array_equal(v, decoded)

    def test_rejects_bad_codes_and_tails(self):
        codes = np.ones((1, 1, 2, 256), dtype=np.uint8)
        for name in names(2):
            table = pack(codes, name)
            table.flat[0] = np.iinfo(table.dtype).max
            with self.assertRaises(ValueError):
                unpack(table, name, 2)
        for name in ["b9", "b3", "interleaved"]:
            table = pack(codes, name)
            table.flat[-1] = 0
            with self.assertRaises(ValueError):
                unpack(table, name, 2)
        with self.assertRaises(ValueError):
            pack(codes[:, :, :1], "b9")
        codes.flat[-1] = 3
        with self.assertRaises(ValueError):
            pack(codes, "d2")


if __name__ == "__main__":
    unittest.main()
