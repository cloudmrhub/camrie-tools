"""Nonfinite rho must be rejected before it can disappear through selection."""
import numpy as np
import pytest

from camrie_tools import body_model as bm
from camrie_tools.errors import SimulationError


@pytest.mark.parametrize('rho', [np.nan, np.inf, -np.inf])
def test_nonfinite_rho_cannot_be_silently_discarded(rho):
    values = {'rho': np.array([0.0, rho, 1.0]), 't1': np.ones(3), 't2': np.ones(3), 'dw': np.zeros(3)}
    with pytest.raises(SimulationError, match='map rho.*not finite'):
        bm.BodyModel.kept(values)


def test_finite_selection_and_tissue_values_are_unchanged():
    rng = np.random.default_rng(12)
    values = {'rho': rng.uniform(0, 2, 10000), 't1': rng.uniform(.1, 2, 10000),
              't2': rng.uniform(.01, .2, 10000), 'dw': rng.normal(size=10000)}
    values['rho'][::3] = 0
    original = {key: value.copy() for key, value in values.items()}
    np.testing.assert_array_equal(bm.BodyModel.kept(values), original['rho'] > 0)
    for key in values:
        np.testing.assert_array_equal(values[key], original[key])
