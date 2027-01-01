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

"""Regression tests for residual drift inference in DL calculations."""

from __future__ import annotations

import json
from copy import deepcopy
from typing import TYPE_CHECKING
from unittest.mock import patch

import numpy as np
import pandas as pd
import pytest

from pelicun.assessment import DLCalculationAssessment
from pelicun.model.demand_model import DemandModel
from pelicun.tools.DL_calculation import run_pelicun
from pelicun.tools.residual_drift_trilinear_weibull import Model_Trilinear_Weibull

if TYPE_CHECKING:
    from pathlib import Path


def _run_demand_cli(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    inference: dict | None,
) -> pd.DataFrame:
    """Run the CLI's calculation entry point and read its demand output.

    Returns
    -------
    pd.DataFrame
        Demand sample saved by the CLI.
    """
    monkeypatch.chdir(tmp_path)
    demand_path = tmp_path / 'response.csv'
    pd.DataFrame(
        {
            'PID-1-1': ['unitless', 0.015, 0.016, 0.017],
            'PID-1-2': ['unitless', 0.015, 0.016, 0.017],
        },
        index=['Units', '0', '1', '2'],
    ).to_csv(demand_path)

    assignment_path = tmp_path / 'CMP_QNT.csv'
    assignment_path.write_text(
        ',Units,Location,Direction,Theta_0,Family\nB1011.001,ea,1,1,1,N/A\n',
        encoding='utf-8',
    )

    config = {
        'GeneralInformation': {'units': {'length': 'm'}},
        'DL': {
            'Demands': {'SampleSize': 3, 'CoupledDemands': True},
            'Asset': {
                'NumberOfStories': 1,
                'ComponentAssignmentFile': str(assignment_path),
            },
            'Options': {'Seed': 123},
            'Outputs': {'Demand': {'Sample': True}},
        },
    }
    if inference is not None:
        config['DL']['Demands']['InferResidualDrift'] = inference

    config_path = tmp_path / 'config.json'
    config_path.write_text(json.dumps(config), encoding='utf-8')

    run_pelicun(
        demand_file=str(demand_path),
        config_path=str(config_path),
        output_path=str(tmp_path),
        coupled_edp=True,
        realizations=3,
        auto_script_path=None,
        detailed_results=False,
        output_format=None,
        custom_model_dir=None,
    )

    output = pd.read_csv(tmp_path / 'DEM_sample.zip', index_col=0)
    units = output.loc['Units']
    assert isinstance(units, pd.Series)
    sample = output.drop(index='Units').astype(float)
    assert (sample['ONE-0-1'] == 1.0).all()
    assert (units == 'unitless').all()
    np.testing.assert_allclose(sample['PID-1-1'], [0.015, 0.016, 0.017])
    np.testing.assert_allclose(sample['PID-1-2'], sample['PID-1-1'])

    return sample


@pytest.mark.parametrize(
    ('inference', 'positive', 'zero'),
    [
        (None, (), ()),
        (
            {'method': 'FEMA P58', 'params': {'yield_drift': 0.01}},
            ('RID-1-1', 'RID-1-2'),
            (),
        ),
        (
            {'method': 'FEMA P-58', '1': 0.01, '2': '0.02'},
            ('RID-1-1',),
            ('RID-1-2',),
        ),
        (
            {'method': 'FEMA P-58', '2': 0.01},
            ('RID-1-2',),
            (),
        ),
    ],
    ids=['no-inference', 'scalar-fema', 'directional-fema', 'partial-fema'],
)
def test_cli_fema_residual_drift(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    inference: dict | None,
    positive: tuple[str, ...],
    zero: tuple[str, ...],
) -> None:
    sample = _run_demand_cli(tmp_path, monkeypatch, inference)
    assert set(sample.columns) == {'PID-1-1', 'PID-1-2', 'ONE-0-1', *positive, *zero}
    for column in positive:
        assert (sample[column] > 0.0).all()
    for column in zero:
        assert (sample[column] == 0.0).all()


def test_cli_weibull_residual_drift(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    # Isolate the sample handoff from Weibull model calibration and randomness.
    rid = pd.DataFrame(
        [[0.002, 0.003]] * 3,
        columns=pd.MultiIndex.from_tuples(
            [('RID', '0', '1'), ('RID', '0', '2')],
            names=['type', 'loc', 'dir'],
        ),
    )

    with patch.object(
        DemandModel, 'estimate_RID_trilinear_weibull', return_value=rid
    ) as estimate:
        sample = _run_demand_cli(
            tmp_path,
            monkeypatch,
            {
                'method': 'trilinear_weibull',
                'model_parameters': {'approach': 'max_max'},
                'training_data': str(tmp_path / 'training.parquet'),
            },
        )

    estimate.assert_called_once()
    assert set(sample.columns) == {
        'PID-1-1',
        'PID-1-2',
        'ONE-0-1',
        'RID-0-1',
        'RID-0-2',
    }
    np.testing.assert_allclose(sample['RID-0-1'], 0.002)
    np.testing.assert_allclose(sample['RID-0-2'], 0.003)


@pytest.mark.parametrize(
    'inference',
    [
        {'method': 'FEMA P-58', 'params': {'yield_drift': 0.01}},
        {'method': 'FEMA P-58', '1': 0.01, '2': 0.02},
    ],
)
def test_fema_inference_preserves_configuration(inference: dict) -> None:
    assessment = DLCalculationAssessment({'Seed': 123})
    assessment.demand.load_sample(
        pd.DataFrame(
            {
                'PID-1-1': ['unitless', 0.015, 0.016, 0.017],
                'PID-1-2': ['unitless', 0.015, 0.016, 0.017],
            },
            index=['Units', '0', '1', '2'],
        )
    )
    original = deepcopy(inference)
    assessment.demand.infer_residual_drift(inference)
    assert inference == original


def test_cli_fitted_weibull_residual_drift(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    pytest.importorskip('pyarrow')

    # A small training sample from a known trilinear Weibull model.
    rng = np.random.default_rng(123)
    index = pd.MultiIndex.from_product(
        [range(100), ['1'], ['1', '2']], names=['gm', 'loc', 'dir']
    )
    pid = np.repeat(np.linspace(0.001, 0.08, 100), 2)
    model = Model_Trilinear_Weibull()
    rid = np.minimum(
        pid, rng.weibull(model.obtain_kappa(pid)) * model.obtain_lambda(pid)
    )
    training_path = tmp_path / 'training.parquet'
    pd.DataFrame({'PID': pid, 'RID': rid}, index=index).to_parquet(training_path)

    inference = {
        'method': 'trilinear_weibull',
        'model_parameters': {
            'approach': 'max_max',
            'fit_directions_together': True,
        },
        'training_data': str(training_path),
    }
    # The assessment seed, not the global NumPy RNG, controls fitting
    # and sampling in both directions.
    random_state = np.random.get_state()
    try:
        np.random.seed(123)
        sample = _run_demand_cli(tmp_path, monkeypatch, inference)
        np.random.seed(456)
        repeated = _run_demand_cli(tmp_path, monkeypatch, inference)
    finally:
        np.random.set_state(random_state)
    pd.testing.assert_frame_equal(sample, repeated)
    assert not np.array_equal(sample['RID-0-1'], sample['RID-0-2'])

    assert set(sample.columns) == {
        'PID-1-1',
        'PID-1-2',
        'ONE-0-1',
        'RID-0-1',
        'RID-0-2',
    }
    assert np.isfinite(sample[['RID-0-1', 'RID-0-2']]).all().all()
    assert (sample[['RID-0-1', 'RID-0-2']] >= 0.0).all().all()
