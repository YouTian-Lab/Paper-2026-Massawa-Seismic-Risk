"""验证原始 PSHA 曲线读入和离散风险积分，采用合成数据。"""

import numpy as np
import pandas as pd
import pytest
from scipy.io import savemat

from single_building.seismic_risk_analysis import MODELS, PLOT_PERIODS_S, RISK_MIN_SA_G, RISK_PERIOD_S, _risk_integration_curve, calculate_damage_state_rates, load_discrete_hazard


def test_loads_native_period_points(tmp_path):
    """tmp_path 为测试目录。验证直接读取、固定超越率插值和缺少插值周期时的处理。"""
    path = tmp_path / "psha.mat"
    periods = np.asarray(PLOT_PERIODS_S + (RISK_PERIOD_S,))
    sa = np.array([0.1, 0.3, 0.6])[:, None] + periods
    data = {"T": periods, "F": [0.99, 0.998, 0.999], "prob_level": [475, 975, 2475]}
    for _, uhs, curve in MODELS.values():
        data[uhs] = data[curve] = sa
    savemat(path, data)
    points, curves = load_discrete_hazard(path)
    assert len(points) == len(MODELS) * len(periods) * 3
    np.testing.assert_allclose(curves["combined", RISK_PERIOD_S][0], [0.5, 0.7, 1.0])
    np.testing.assert_allclose(curves["combined", RISK_PERIOD_S][1], [0.01, 0.002, 0.001])

    data["T"] = np.where(periods == RISK_PERIOD_S, 0.5, periods)
    savemat(path, data)
    _, curves = load_discrete_hazard(path)
    weight = np.log(0.4 / 0.3) / np.log(0.5 / 0.3)
    expected_sa = np.exp((1.0 - weight) * np.log(sa[:, 1]) + weight * np.log(sa[:, -1]))
    np.testing.assert_allclose(curves["combined", RISK_PERIOD_S][0], expected_sa)
    np.testing.assert_allclose(curves["combined", RISK_PERIOD_S][1], [0.01, 0.002, 0.001])

    # 当数组中缺少高于 0.3 s 的周期时，只读取 0.4 s 风险周期应报缺少包围周期 T=0.5 s。
    short_periods = np.array([0.0, 0.1, 0.2, 0.3, 0.35])
    short_sa = np.array([0.1, 0.3, 0.6])[:, None] + short_periods
    short_data = {"T": short_periods, "F": [0.99, 0.998, 0.999], "prob_level": [475, 975, 2475]}
    for _, uhs, curve in MODELS.values():
        short_data[uhs] = short_data[curve] = short_sa
    savemat(path, short_data)
    with pytest.raises(ValueError, match="T=0.5 s"):
        load_discrete_hazard(path, periods_to_read=(RISK_PERIOD_S,))


def test_integrates_only_discrete_range():
    """验证低强度幂律外推和积分，近似必然超越时积分等于首尾超越率差。"""
    sa, rates = np.array([0.3, 0.5, 0.7]), np.array([0.01, 0.004, 0.001])
    curves = {(model, RISK_PERIOD_S): (sa, rates) for model in MODELS}
    fragilities = pd.DataFrame([{"damage_state": "DS1", "description": "test", "median_im_g": 0.01, "log_standard_deviation": 0.1}])
    result = calculate_damage_state_rates(curves, fragilities)
    np.testing.assert_allclose(result["annual_exceedance_rate"], 0.009)
    np.testing.assert_allclose(result["rate_above_max_hazard_sa"], 0.001)

    source_sa = np.array([0.04, 0.08, 0.16])
    source_rates = np.array([0.008, 0.004, 0.002])
    extended_sa, extended_rates, slope = _risk_integration_curve(source_sa, source_rates, RISK_MIN_SA_G)
    np.testing.assert_allclose(slope, -1.0)
    np.testing.assert_allclose(extended_sa[0], 0.02)
    np.testing.assert_allclose(extended_rates[0], 0.016)
    np.testing.assert_array_equal(extended_sa[-3:], source_sa)
    np.testing.assert_array_equal(extended_rates[-3:], source_rates)
    curves = {(model, RISK_PERIOD_S): (extended_sa, extended_rates) for model in MODELS}
    np.testing.assert_allclose(calculate_damage_state_rates(curves, fragilities)["annual_exceedance_rate"], 0.014)
