import unittest

import torch

from compute_salience import compute_hessian, concentration_metrics, group_salience
from quantize_rtn import channel_error_proxy, expected_output_mse, quantize_rtn


class CoreMathTests(unittest.TestCase):
    def setUp(self):
        torch.manual_seed(7)
        self.x = torch.randn(32, 8)
        self.weight = torch.randn(4, 8)
        self.hessian = compute_hessian(self.x)

    def test_hessian_is_symmetric_psd(self):
        self.assertTrue(torch.allclose(self.hessian, self.hessian.T, atol=1e-6))
        self.assertGreaterEqual(float(torch.linalg.eigvalsh(self.hessian).min()), -1e-5)

    def test_group_shapes(self):
        salience = self.weight.square()
        channels, groups = group_salience(salience, group_size=3)
        self.assertEqual(tuple(channels.shape), (8,))
        self.assertEqual(tuple(groups.shape), (3,))

    def test_metrics_are_finite(self):
        metrics = concentration_metrics(self.weight.square(), group_size=4)
        for value in metrics.values():
            self.assertTrue(torch.isfinite(torch.tensor(value)))
        self.assertGreaterEqual(metrics["gini"], 0)
        self.assertLessEqual(metrics["gini"], 1)

    def test_rtn_shape_and_error(self):
        quantized = quantize_rtn(self.weight, bits=4, group_size=4)
        self.assertEqual(quantized.shape, self.weight.shape)
        self.assertGreaterEqual(expected_output_mse(self.weight, quantized, self.hessian), 0)
        proxy = channel_error_proxy(self.weight, quantized, self.hessian)
        self.assertEqual(tuple(proxy.shape), (8,))
        self.assertTrue(torch.all(proxy >= 0))

    def test_invalid_quantization_arguments(self):
        with self.assertRaises(ValueError):
            quantize_rtn(self.weight, bits=1)
        with self.assertRaises(ValueError):
            quantize_rtn(self.weight, group_size=0)


if __name__ == "__main__":
    unittest.main()
