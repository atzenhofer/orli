import unittest

import torch

from orli.orli import is_repeat


def baseline(x0, x1, y):
    """A straight baseline of five points from x0 to x1 at height y."""
    return torch.stack([torch.linspace(x0, x1, 5), torch.full((5,), y)], dim=-1)


class RepeatGuard(unittest.TestCase):
    """The test the decoding guard applies to each predicted baseline."""

    def test_same_row_is_a_repeat(self):
        """A baseline overlapping a kept one in x at nearly its height is a repeat, even when it starts elsewhere."""
        self.assertTrue(is_repeat(baseline(0.54, 0.76, 0.159), [(0.34, 0.75, 0.158)], 0.01))

    def test_next_row_is_no_repeat(self):
        """A baseline a line spacing lower is a new line."""
        self.assertFalse(is_repeat(baseline(0.33, 0.77, 0.19), [(0.34, 0.75, 0.158)], 0.01))

    def test_other_column_is_no_repeat(self):
        """A baseline at the same height in another column does not overlap in x."""
        self.assertFalse(is_repeat(baseline(0.55, 0.9, 0.158), [(0.05, 0.45, 0.158)], 0.01))


if __name__ == "__main__":
    unittest.main()
