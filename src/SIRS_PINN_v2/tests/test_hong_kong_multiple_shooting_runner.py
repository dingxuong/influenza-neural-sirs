import unittest

import numpy as np

from SIRS_PINN_v2.scripts.run_hong_kong_multiple_shooting_reconstruction import (
    HongKongReconstructionRunConfig,
    HongKongReconstructionRunError,
    _initial_state_from_first_observation,
)


class GammaOmegaSensitivityRunnerTests(unittest.TestCase):
    def test_nondefault_fixed_rates_are_accepted_for_a_primary_rho_run(self):
        cfg = HongKongReconstructionRunConfig(gamma=1.0 / 4.0, omega=1.0 / 365.0)
        self.assertIs(cfg.validate(), cfg)

    def test_invalid_rate_values_are_rejected(self):
        with self.assertRaises(HongKongReconstructionRunError):
            HongKongReconstructionRunConfig(gamma=0.0).validate()
        with self.assertRaises(HongKongReconstructionRunError):
            HongKongReconstructionRunConfig(omega=-1.0e-3).validate()

    def test_first_week_state_uses_the_run_specific_gamma(self):
        target = np.array([[7.0e-3, 3.5e-3, 1.4e-3]], dtype=float)
        state_fast = _initial_state_from_first_observation(target, rho=1.62, gamma=1.0 / 3.0)
        state_slow = _initial_state_from_first_observation(target, rho=1.62, gamma=1.0 / 4.0)
        # A slower recovery rate maps the same observed proxy to greater initial I.
        np.testing.assert_array_less(state_fast[3:6], state_slow[3:6])
        np.testing.assert_allclose(state_fast[:3] + state_fast[3:6] + state_fast[6:9], np.ones(3))
        np.testing.assert_allclose(state_slow[:3] + state_slow[3:6] + state_slow[6:9], np.ones(3))


if __name__ == "__main__":
    unittest.main()
