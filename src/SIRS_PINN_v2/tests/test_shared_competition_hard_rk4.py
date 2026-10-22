import unittest

import torch

from SIRS_PINN_v2.models.hard_rk4 import rk4_week_step, sirs_rhs
from SIRS_PINN_v2.scripts.run_hong_kong_multiple_shooting_reconstruction import (
    HongKongReconstructionRunConfig, HongKongReconstructionRunError,
)


class SharedCompetitionHardRK4Tests(unittest.TestCase):
    def setUp(self):
        self.state = torch.tensor([
            0.90, 0.88, 0.91,
            0.03, 0.04, 0.02,
            0.07, 0.08, 0.07,
        ], dtype=torch.float64)
        self.beta = torch.tensor([0.3, 0.4, 0.35], dtype=torch.float64)

    def test_zero_competition_is_exact_m1_rhs_and_rk4(self):
        rhs_plain = sirs_rhs(self.state, self.beta, 1.0 / 3.0, 1.0 / 180.0)
        rhs_zero = sirs_rhs(self.state, self.beta, 1.0 / 3.0, 1.0 / 180.0, competition_kappa=0.0)
        torch.testing.assert_close(rhs_plain, rhs_zero, rtol=0.0, atol=0.0)
        step_plain = rk4_week_step(self.state, self.beta, 1.0 / 3.0, 1.0 / 180.0)
        step_zero = rk4_week_step(self.state, self.beta, 1.0 / 3.0, 1.0 / 180.0, competition_kappa=0.0)
        torch.testing.assert_close(step_plain, step_zero, rtol=0.0, atol=0.0)

    def test_shared_competition_preserves_each_strain_mass(self):
        next_state = rk4_week_step(
            self.state, self.beta, 1.0 / 3.0, 1.0 / 180.0, competition_kappa=0.5
        )
        mass = next_state[:3] + next_state[3:6] + next_state[6:9]
        torch.testing.assert_close(mass, torch.ones(3, dtype=torch.float64), rtol=0.0, atol=1e-12)

    def test_m2_config_requires_positive_fixed_kappa(self):
        cfg = HongKongReconstructionRunConfig(
            dynamics_variant='shared_heterologous_competition', competition_kappa=0.5
        )
        self.assertIs(cfg.validate(), cfg)
        with self.assertRaises(HongKongReconstructionRunError):
            HongKongReconstructionRunConfig(dynamics_variant='shared_heterologous_competition').validate()
        with self.assertRaises(HongKongReconstructionRunError):
            HongKongReconstructionRunConfig(competition_kappa=0.5).validate()


if __name__ == '__main__':
    unittest.main()
