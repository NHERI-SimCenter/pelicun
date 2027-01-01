# Copyright (c) 2018 Leland Stanford Junior University
# Copyright (c) 2018 The Regents of the University of California
#
# This file is part of pelicun.
#
# Redistribution and use in source and binary forms, with or without
# modification, are permitted provided that the following conditions are met:
#
# 1. Redistributions of source code must retain the above copyright notice,
# this list of conditions and the following disclaimer.
#
# 2. Redistributions in binary form must reproduce the above copyright notice,
# this list of conditions and the following disclaimer in the documentation
# and/or other materials provided with the distribution.
#
# 3. Neither the name of the copyright holder nor the names of its contributors
# may be used to endorse or promote products derived from this software without
# specific prior written permission.
#
# THIS SOFTWARE IS PROVIDED BY THE COPYRIGHT HOLDERS AND CONTRIBUTORS "AS IS"
# AND ANY EXPRESS OR IMPLIED WARRANTIES, INCLUDING, BUT NOT LIMITED TO, THE
# IMPLIED WARRANTIES OF MERCHANTABILITY AND FITNESS FOR A PARTICULAR PURPOSE
# ARE DISCLAIMED. IN NO EVENT SHALL THE COPYRIGHT HOLDER OR CONTRIBUTORS BE
# LIABLE FOR ANY DIRECT, INDIRECT, INCIDENTAL, SPECIAL, EXEMPLARY, OR
# CONSEQUENTIAL DAMAGES (INCLUDING, BUT NOT LIMITED TO, PROCUREMENT OF
# SUBSTITUTE GOODS OR SERVICES; LOSS OF USE, DATA, OR PROFITS; OR BUSINESS
# INTERRUPTION) HOWEVER CAUSED AND ON ANY THEORY OF LIABILITY, WHETHER IN
# CONTRACT, STRICT LIABILITY, OR TORT (INCLUDING NEGLIGENCE OR OTHERWISE)
# ARISING IN ANY WAY OUT OF THE USE OF THIS SOFTWARE, EVEN IF ADVISED OF THE
# POSSIBILITY OF SUCH DAMAGE.
#
# You should have received a copy of the BSD 3-Clause License along with
# pelicun. If not, see <http://www.opensource.org/licenses/>.

"""Regression tests for residual drift model sampling and reuse."""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from pelicun.assessment import DLCalculationAssessment
from pelicun.tools.residual_drift_trilinear_weibull import (
    Model_Trilinear_Weibull,
    ResidualDriftTrilinearWeibullModel,
)


def _training_data(locations: list[str]) -> pd.DataFrame:
    """Generate training data from a known residual drift model.

    Returns
    -------
    pd.DataFrame
        Synthetic PID and RID training observations.
    """
    rng = np.random.default_rng(123)
    index = pd.MultiIndex.from_product(
        [range(100), locations, ['1', '2']], names=['gm', 'loc', 'dir']
    )
    pid = np.repeat(np.linspace(0.001, 0.08, 100), 2 * len(locations))
    model = Model_Trilinear_Weibull()
    rid = np.minimum(
        pid, rng.weibull(model.obtain_kappa(pid)) * model.obtain_lambda(pid)
    )
    return pd.DataFrame({'PID': pid, 'RID': rid}, index=index)


def _pid_sample(size: int, locations: list[str]) -> pd.DataFrame:
    """Return equal PIDs in both directions at every location.

    Returns
    -------
    pd.DataFrame
        PID sample used for simulation.
    """
    return pd.DataFrame(
        0.03,
        index=pd.RangeIndex(size),
        columns=pd.MultiIndex.from_product(
            [locations, ['1', '2']], names=['loc', 'dir']
        ),
    )


def test_residual_drift_fresh_uniform_samples() -> None:
    model = Model_Trilinear_Weibull()
    pid = np.full(3, 0.03)
    first = model.generate_rid_samples(pid, rng=np.random.default_rng(15))
    expected = model.evaluate_inverse_cdf(
        np.random.default_rng(15).uniform(size=3), pid
    )
    np.testing.assert_array_equal(first, expected)

    replayed = model.generate_rid_samples(pid, rng=np.random.default_rng(15))
    np.testing.assert_array_equal(first, replayed)

    second = model.generate_rid_samples(pid, rng=np.random.default_rng(16))
    assert not np.array_equal(first, second)

    larger_pid = np.full(5, 0.03)
    larger = model.generate_rid_samples(larger_pid, rng=np.random.default_rng(17))
    expected = model.evaluate_inverse_cdf(
        np.random.default_rng(17).uniform(size=5), larger_pid
    )
    np.testing.assert_array_equal(larger, expected)


def test_residual_drift_explicit_uniform_samples() -> None:
    model = Model_Trilinear_Weibull()
    pid = np.full(3, 0.03)
    uniforms = np.array([0.1, 0.5, 0.9])
    expected = model.evaluate_inverse_cdf(uniforms, pid)
    actual = model.generate_rid_samples(pid, uniform_sample=uniforms)
    np.testing.assert_array_equal(actual, expected)
    np.testing.assert_array_equal(
        model.generate_rid_samples(pid, uniform_sample=uniforms), expected
    )

    with pytest.raises(ValueError, match='same shape'):
        model.generate_rid_samples(pid, uniform_sample=np.array([0.5]))


@pytest.mark.parametrize('pooled', [True, False])
def test_max_max_model_reuse(*, pooled: bool) -> None:
    config = {'approach': 'max_max', 'fit_directions_together': pooled}
    training = _training_data(['1'])
    model = ResidualDriftTrilinearWeibullModel(config)
    model.fit(training, rng=np.random.default_rng(123))

    # Direct calls must honor RNGs on each reuse, including sample-size changes.
    pid = _pid_sample(3, ['1']).loc[:, [('1', '1')]]
    first = model.sample(pid, rng=np.random.default_rng(15))
    replayed = model.sample(pid, rng=np.random.default_rng(15))
    pd.testing.assert_frame_equal(first, replayed)
    second = model.sample(pid, rng=np.random.default_rng(16))
    assert not first.equals(second)

    # Exercise the DemandModel entry point, which samples each direction.
    assessment = DLCalculationAssessment({'Seed': 15})
    first = assessment.demand.estimate_RID_trilinear_weibull(
        _pid_sample(3, ['1']), model=model
    )
    assert not np.array_equal(first['RID', '0', '1'], first['RID', '0', '2'])

    assessment.options.seed = 15
    replayed = assessment.demand.estimate_RID_trilinear_weibull(
        _pid_sample(3, ['1'])
    )
    pd.testing.assert_frame_equal(first, replayed)

    assessment.options.seed = 16
    larger = assessment.demand.estimate_RID_trilinear_weibull(_pid_sample(5, ['1']))
    assert larger.shape == (5, 2)
    assert np.isfinite(larger.to_numpy()).all()
    assert not np.array_equal(larger.iloc[:3].to_numpy(), first.to_numpy())


@pytest.mark.parametrize('pooled', [True, False])
def test_story_model_preserves_correlated_uniforms(*, pooled: bool) -> None:
    locations = ['1', '2']
    model = ResidualDriftTrilinearWeibullModel(
        {
            'approach': 'story',
            'fit_directions_together': pooled,
            'correlation_source': {
                'c1': 0.1,
                'c2': 1.0,
                'z_over_h': {'1': 0.5, '2': 1.0},
            },
        }
    )
    model.fit(_training_data(locations), rng=np.random.default_rng(123))
    pid = _pid_sample(2000, locations)
    rid = model.sample(pid, rng=np.random.default_rng(15))
    assert rid.shape == (2000, 4)
    # The same-direction story ranks should remain strongly correlated,
    # rather than drawing new independent uniforms in the low-level model.
    for direction in ['1', '2']:
        story_1 = rid['RID', '1', direction]
        story_2 = rid['RID', '2', direction]
        assert story_1.corr(story_2, method='spearman') > 0.9
    pd.testing.assert_frame_equal(
        rid, model.sample(pid, rng=np.random.default_rng(15))
    )
