import unittest

import torch

from orli.orli import decodes_in_fp32


class InferencePrecision(unittest.TestCase):
    """The test that decides whether prediction warns about fp32 decoding."""

    def test_fp32_parameters_without_autocast_decode_in_fp32(self):
        """fp32 parameters outside autocast, as kraken's bf16-mixed ran before, decode in fp32."""
        self.assertTrue(decodes_in_fp32(torch.float32, False))

    def test_autocast_or_bfloat16_parameters_do_not(self):
        """Autocast (bf16-mixed) or bfloat16 parameters (bf16-true) keep the decoding in bfloat16."""
        self.assertFalse(decodes_in_fp32(torch.float32, True))
        self.assertFalse(decodes_in_fp32(torch.bfloat16, False))


if __name__ == "__main__":
    unittest.main()
