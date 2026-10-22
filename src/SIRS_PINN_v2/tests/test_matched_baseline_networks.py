from __future__ import annotations

import unittest

import torch

from SIRS_PINN_v2.models.matched_baseline_networks import (
    CalendarOnlyRawLogitBetaNet,
    FourierDateOnlyRawLogitBetaNet,
    UniformPoolingCalendarRawLogitBetaNet,
)


class MatchedBaselineNetworkTests(unittest.TestCase):
    def setUp(self):
        torch.manual_seed(7)
        self.x = torch.randn(9, 4, 7, dtype=torch.float64)
        day = torch.arange(9, dtype=torch.float64) + 17000.0
        phase = 2.0 * torch.pi * day / 365.2425
        self.calendar = torch.stack((torch.sin(phase), torch.cos(phase), torch.sin(2 * phase), torch.cos(2 * phase)), dim=1)

    def _assert_contract(self, model, expected_attention):
        model = model.to(dtype=torch.float64)
        eta, attention = model(self.x)
        self.assertEqual(tuple(eta.shape), (9, 3))
        self.assertEqual(tuple(attention.shape), (9, 3, 4))
        self.assertTrue(torch.isfinite(eta).all())
        self.assertTrue(torch.isfinite(attention).all())
        self.assertTrue(torch.allclose(attention, expected_attention, rtol=0.0, atol=1e-12))
        beta = torch.nn.functional.softplus(eta) + torch.finfo(eta.dtype).eps
        self.assertTrue(torch.all(beta > 0.0))

    def test_calendar_only_has_structural_zero_lag_weights(self):
        model = CalendarOnlyRawLogitBetaNet(calendar_basis=self.calendar)
        self._assert_contract(model, torch.zeros(9, 3, 4, dtype=torch.float64))

    def test_uniform_pooling_has_exact_uniform_weights(self):
        model = UniformPoolingCalendarRawLogitBetaNet(input_dim=7, calendar_basis=self.calendar)
        self._assert_contract(model, torch.full((9, 3, 4), 0.25, dtype=torch.float64))

    def test_date_only_fourier_has_structural_zero_lag_weights(self):
        model = FourierDateOnlyRawLogitBetaNet(dates=torch.arange(9, dtype=torch.float64) + 17000.0)
        self._assert_contract(model, torch.zeros(9, 3, 4, dtype=torch.float64))


if __name__ == "__main__":
    unittest.main()
