"""验证 Rinaldin 宏单元参数的各个独立计算函数。"""

from math import sqrt

import pytest

from single_building import rinaldin_spring_parameters as rsp


ELASTIC_MODULUS_MPA = 1900.0
SHEAR_MODULUS_MPA = 570.0
COMPRESSIVE_STRENGTH_MPA = 6.3
COHESION_MPA = 0.23
DIAGONAL_TENSILE_STRENGTH_MPA = 0.345


def test_effective_height_and_stiffness_equations() -> None:
    """有效高度及式（4）至（6）应与手算一致。"""
    area_mm2 = 1150.0 * 250.0
    inertia_mm4 = 250.0 * 1150.0**3 / 12.0
    assert rsp.effective_pier_height_mm(2000.0, 3000.0, 1000.0) == pytest.approx(2166.6666667)
    assert rsp.axial_spring_stiffness_N_per_mm(1900.0, area_mm2, 1900.0) == pytest.approx(3.0 * 1900.0 * area_mm2 / 1900.0)
    assert rsp.flexural_spring_stiffness_Nmm_per_rad(1900.0, inertia_mm4, 1900.0) == pytest.approx(8.0 * 1900.0 * inertia_mm4 / 1900.0)
    assert rsp.shear_spring_stiffness_N_per_mm(570.0, area_mm2, 1900.0) == pytest.approx(570.0 * area_mm2 / (1.2 * 1900.0))
    assert rsp.pier_axial_stiffness_N_per_mm(1900.0, 1150.0, 250.0, 1900.0) == pytest.approx(3.0 * 1900.0 * area_mm2 / 1900.0)
    assert rsp.pier_flexural_stiffness_Nmm_per_rad(1900.0, 1150.0, 250.0, 1900.0) == pytest.approx(8.0 * 1900.0 * inertia_mm4 / 1900.0)
    assert rsp.pier_shear_stiffness_N_per_mm(570.0, 1150.0, 250.0, 1900.0) == pytest.approx(570.0 * area_mm2 / (1.2 * 1900.0))


def test_pier_capacity_functions() -> None:
    """pier 各项承载力函数应分别符合论文公式。"""
    expected_moment = 100_000.0 * 1150.0 / 2.0 * (1.0 - 100_000.0 / (0.85 * 1150.0 * 250.0 * 6.3))
    expected_sliding = (1.5 * 1150.0 * 250.0 * 0.23 + 0.4 * 100_000.0) / (1.0 + 3.0 * 950.0 * 250.0 * 0.23 / 100_000.0)
    tensile_area_force_N = 0.345 * 1150.0 * 250.0
    expected_diagonal = tensile_area_force_N / 1.5 * sqrt(1.0 + 100_000.0 / tensile_area_force_N)

    assert rsp.pier_moment_capacity_Nmm(100_000.0, 1150.0, 250.0, COMPRESSIVE_STRENGTH_MPA) == pytest.approx(expected_moment)
    assert rsp.pier_sliding_capacity_N(100_000.0, 1150.0, 250.0, COHESION_MPA, 950.0) == pytest.approx(expected_sliding)
    assert rsp.pier_diagonal_capacity_N(100_000.0, 1150.0, 250.0, 1900.0, DIAGONAL_TENSILE_STRENGTH_MPA) == pytest.approx(expected_diagonal)
    assert min(expected_sliding, expected_diagonal) == pytest.approx(expected_sliding)
    assert rsp.pier_shear_ultimate_deformation_mm(1900.0) == pytest.approx(0.004 * 1900.0)


def test_zero_axial_force_returns_zero_pier_capacity() -> None:
    """无轴压时 rocking 和滑移承载力为零。"""
    assert rsp.pier_moment_capacity_Nmm(0.0, 1150.0, 250.0, COMPRESSIVE_STRENGTH_MPA) == 0.0
    assert rsp.pier_sliding_capacity_N(0.0, 1150.0, 250.0, COHESION_MPA, 950.0) == 0.0


def test_spandrel_independent_functions() -> None:
    """spandrel 弯矩和剪力应符合论文公式。"""
    equivalent_tensile_MPa = 300.0 / 65.0 * (0.23 + 0.65 * 0.2)
    xi = 800.0 / (4.0 * 65.0)
    expected_moment = 2.0 / 3.0 * equivalent_tensile_MPa * 250.0 * 300.0 * 800.0 * xi
    expected_shear = 0.23 * 800.0 * 250.0 * 0.8

    assert rsp.spandrel_axial_stiffness_N_per_mm(ELASTIC_MODULUS_MPA, 1000.0, 800.0, 250.0) == pytest.approx(3.0 * ELASTIC_MODULUS_MPA * 800.0 * 250.0 / 1000.0)
    assert rsp.spandrel_flexural_stiffness_Nmm_per_rad(ELASTIC_MODULUS_MPA, 1000.0, 800.0, 250.0) == pytest.approx(8.0 * ELASTIC_MODULUS_MPA * (250.0 * 800.0**3 / 12.0) / 1000.0)
    assert rsp.spandrel_shear_stiffness_N_per_mm(SHEAR_MODULUS_MPA, 1000.0, 800.0, 250.0) == pytest.approx(SHEAR_MODULUS_MPA * 800.0 * 250.0 / 1200.0)
    assert rsp.spandrel_moment_capacity_Nmm(COHESION_MPA, 800.0, 250.0, 65.0, 300.0, 0.2) == pytest.approx(expected_moment)
    assert rsp.spandrel_shear_capacity_N(COHESION_MPA, 1000.0, 800.0, 250.0) == pytest.approx(expected_shear)
    assert rsp.spandrel_shear_ultimate_deformation_mm(1000.0) == pytest.approx(4.0)


def test_pier_shape_factor_is_limited_to_calibrated_range() -> None:
    """pier 形状系数应限制在 1.0 至 1.5。"""
    assert rsp.pier_shape_factor_xi(800.0, 1000.0) == pytest.approx(1.0)
    assert rsp.pier_shape_factor_xi(1350.0, 1000.0) == pytest.approx(1.35)
    assert rsp.pier_shape_factor_xi(2000.0, 1000.0) == pytest.approx(1.5)
