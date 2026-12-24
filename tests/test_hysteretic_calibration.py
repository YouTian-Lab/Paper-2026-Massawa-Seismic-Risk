"""MasonryShearMat、MasonryBendingMat 主标定流程与旧 Hysteretic 对照函数的单元测试。"""

from pathlib import Path

import numpy as np
import pandas as pd
import pytest
from openseespy import opensees as ops

from single_building.hysteretic_calibration import (
    BilinearBackbone,
    bilinearize_pushover,
    calibrate_masonry_bending_backbone,
    calibrate_masonry_shear_backbone,
    calibrate_masonry_shear_cyclic,
    calibrate_kappa,
    complete_damage_drift,
    load_cyclic_hysteresis,
    masonry_bending_monotonic_forces,
    masonry_shear_monotonic_forces,
    sample_hysteresis_points,
    simulate_hysteretic_forces,
    simulate_masonry_shear_forces,
    yield_acceleration_g,
    MasonryShearBackboneCalibration,
)


def _analytic_curve() -> tuple[np.ndarray, np.ndarray]:
    """构造一条解析双线性曲线：K0=1000 N/mm，Vy=50 kN、δy=50 mm，硬化段 500 N/mm 到 Vu=55 kN、δu=60 mm。"""
    displacement = np.concatenate((np.linspace(0.0, 50.0, 501), np.linspace(50.5, 60.0, 20)))
    force = np.where(displacement <= 50.0, 1000.0 * displacement, 50.0e3 + 500.0 * (displacement - 50.0))
    return displacement, force


def _analytic_backbone() -> BilinearBackbone:
    """给出与解析曲线对应的骨架，供 OpenSees 代理模型测试使用。"""
    return BilinearBackbone(
        k0_n_per_mm=1000.0,
        vy_n=50.0e3,
        delta_y_mm=50.0,
        vu_n=55.0e3,
        delta_u_mm=60.0,
        delta_c_mm=66.0,
        peak_force_n=55.0e3,
        end_displacement_mm=60.0,
    )


def test_bilinearize_recovers_analytic_backbone() -> None:
    """等面积双线性化应精确恢复解析曲线的 K0、Vy、δy、Vu、δu。"""
    displacement, force = _analytic_curve()
    backbone = bilinearize_pushover(displacement, force)

    assert backbone.k0_n_per_mm == pytest.approx(1000.0, rel=1e-3)
    assert backbone.vu_n == pytest.approx(55.0e3, rel=1e-3)
    assert backbone.delta_u_mm == pytest.approx(60.0, rel=1e-3)
    assert backbone.vy_n == pytest.approx(50.0e3, rel=1e-3)
    assert backbone.delta_y_mm == pytest.approx(50.0, rel=1e-3)
    # 曲线到 δu 就结束，刚度退化判据不触发，ΔC 按 1.1·δu 外推
    assert backbone.delta_c_mm == pytest.approx(66.0, rel=1e-3)
    assert any("外推" in note for note in backbone.notes)


def test_yield_acceleration_and_damage_drift() -> None:
    """SAy = Vy/(α1·W)，θC = ΔC/H × 放大系数。"""
    assert yield_acceleration_g(1.0e6, 8.0e6, 0.75) == pytest.approx(1.0 / 6.0)
    assert complete_damage_drift(126.0, 12600.0) == pytest.approx(0.01)
    assert complete_damage_drift(126.0, 12600.0, roof_to_story_factor=1.05) == pytest.approx(0.0105)


def test_masonry_bending_backbone_recovers_synthetic_parameters() -> None:
    """直接提取 K、Vmax，并由二参数最小二乘恢复合成曲线的 Vy 和 umax。"""
    displacement = np.linspace(0.0, 120.0, 1201)
    force = masonry_bending_monotonic_forces(displacement, 1000.0, 80.0e3, 0.625, 2.4)
    calibration = calibrate_masonry_bending_backbone(displacement, force)

    assert calibration.k0_n_per_mm == pytest.approx(1000.0, rel=1e-5)
    assert calibration.maximum_force_n == pytest.approx(80.0e3, rel=1e-5)
    assert calibration.yield_to_maximum_force_ratio == pytest.approx(0.625, rel=1e-4)
    assert calibration.ultimate_to_yield_displacement_ratio == pytest.approx(2.4, rel=1e-4)
    assert calibration.rmse_n == pytest.approx(0.0, abs=1.0)


def test_masonry_bending_backbone_keeps_measured_stiffness_and_peak() -> None:
    """即使后段曲线存在软化，优化也不能改变初段刚度和实测最大力。"""
    displacement = np.linspace(0.0, 200.0, 2001)
    force = masonry_bending_monotonic_forces(displacement, 1000.0, 80.0e3, 0.625, 2.4)
    force[displacement > 140.0] -= (displacement[displacement > 140.0] - 140.0) * 300.0
    calibration = calibrate_masonry_bending_backbone(displacement, force)
    assert calibration.k0_n_per_mm == pytest.approx(1000.0, rel=1.0e-12)
    assert calibration.maximum_force_n == float(np.max(force))


def test_masonry_shear_backbone_recovers_synthetic_parameters() -> None:
    """六参数联合最小二乘应恢复合成 MasonryShearMat 的三折线骨架。"""
    displacement = np.linspace(0.0, 120.0, 1201)
    force = masonry_shear_monotonic_forces(displacement, 1000.0, 50.0e3, 80.0e3, 40.0e3, 70.0, 120.0)
    calibration = calibrate_masonry_shear_backbone(displacement, force)

    assert calibration.k0_n_per_mm == pytest.approx(1000.0, rel=1e-4)
    assert calibration.yield_force_n == pytest.approx(50.0e3, rel=1e-4)
    assert calibration.maximum_force_n == pytest.approx(80.0e3, rel=1e-4)
    assert calibration.ultimate_force_n == pytest.approx(40.0e3, rel=1e-4)
    assert calibration.maximum_displacement_mm == pytest.approx(70.0, rel=1e-4)
    assert calibration.ultimate_displacement_mm == pytest.approx(120.0, rel=1e-4)
    assert calibration.rmse_n == pytest.approx(0.0, abs=1.0)


def test_masonry_shear_cyclic_recovers_synthetic_parameters() -> None:
    """全局最小二乘应从含分支中间点的合成曲线恢复 alpha、gamma 和 beta。"""
    backbone = MasonryShearBackboneCalibration(1000.0, 50.0e3, 80.0e3, 40.0e3, 50.0, 70.0, 120.0, 0.0, 100)
    targets = (0.0, 30.0, 0.0, -30.0, 0.0, 80.0, 0.0, -80.0, 0.0, 120.0, 0.0, -120.0, 0.0)
    displacement = np.concatenate([np.linspace(start, end, 11, endpoint=False) for start, end in zip(targets[:-1], targets[1:])] + [np.array([targets[-1]])])
    force = simulate_masonry_shear_forces(backbone, (0.9, 0.55, 0.12), displacement)
    calibration = calibrate_masonry_shear_cyclic(displacement, force, backbone)

    assert calibration.alpha == pytest.approx(0.9, abs=0.02)
    assert calibration.gamma == pytest.approx(0.55, abs=0.06)
    assert calibration.beta == pytest.approx(0.12, abs=0.02)
    assert calibration.rmse_n == pytest.approx(0.0, abs=1.0)


def test_sample_keeps_turning_points_and_thins_long_segments() -> None:
    """抽样必须保留转折点，长段内点数被压到上限。"""
    displacement = np.concatenate((np.linspace(0, 40, 41), np.linspace(39, -40, 80), np.linspace(-39, 0, 40)))
    force = displacement * 1000.0
    sampled_u, sampled_v = sample_hysteresis_points(displacement, force, points_per_segment=6)

    assert len(sampled_u) < len(displacement)
    # 三个转折点 40、-40、0 都保留
    for turning in (40.0, -40.0, 0.0):
        assert np.any(np.isclose(sampled_u, turning))
    # 每段最多 6 个点，共 3 段
    assert len(sampled_u) <= 18
    assert len(sampled_v) == len(sampled_u)


def test_load_cyclic_drops_incomplete_loop(tmp_path: Path) -> None:
    """四个分支不全的最后一个漂移幅值应被丢掉。"""
    rows = []
    for level, branches in ((0.05, ["positive_peak", "positive_zero", "negative_peak", "negative_zero"]), (0.5, ["positive_peak"])):
        for branch in branches:
            rows.append({"drift_level_percent": level, "branch": branch, "roof_displacement_mm": level, "base_shear_N": level * 1e3})
    csv_path = tmp_path / "cyclic.csv"
    pd.DataFrame(rows).to_csv(csv_path, index=False)

    displacement, force = load_cyclic_hysteresis(csv_path, keep_complete_loops_only=True)
    assert len(displacement) == 4
    assert force.tolist() == [50.0, 50.0, 50.0, 50.0]

    displacement_all, _ = load_cyclic_hysteresis(csv_path, keep_complete_loops_only=False)
    assert len(displacement_all) == 5


def test_calibrate_kappa_recovers_synthetic_value() -> None:
    """用已知 κ 生成合成滞回数据，标定应恢复该 κ 且残差接近零。"""
    backbone = _analytic_backbone()
    protocol = np.array([0.0, 30.0, 0.0, -30.0, 0.0, 55.0, 0.0, -55.0, 0.0])
    try:
        measured = simulate_hysteretic_forces(backbone, 100.0, 0.3, protocol)
        sampled_u, sampled_v = sample_hysteresis_points(protocol, measured, points_per_segment=6)
        assert sampled_u.tolist() == protocol.tolist()
        result = calibrate_kappa(sampled_u, sampled_v, backbone, 100.0, coarse_step=0.1, fine_step=0.05)
    finally:
        ops.wipe()

    assert result.kappa == pytest.approx(0.3, abs=0.05)
    assert result.rmse_n == pytest.approx(0.0, abs=1.0)
    assert result.num_points == len(protocol)
    # SSE 曲线应在真值处取到唯一极小
    assert min(result.sse_by_kappa, key=result.sse_by_kappa.get) == result.kappa
