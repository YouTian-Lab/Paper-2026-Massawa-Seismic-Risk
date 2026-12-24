"""计算 Rinaldin 等（2016）URM pier 和 spandrel 宏单元参数。

功能：根据材料、几何和轴力分别计算 masonryMacro 所需的各项弹簧参数。
使用流程：pier 和 spandrel 均直接调用各个独立计算函数。
输入输出：统一采用 N-mm-MPa 单位制。
"""

from __future__ import annotations

from math import sqrt


# MasonryBendingMat 参数。
FLEXURAL_CRACKING_MOMENT_RATIO = 0.7
DEFAULT_FLEXURAL_MAXIMUM_ROTATION_RAD = 0.004
DEFAULT_FLEXURAL_ULTIMATE_ROTATION_RAD = 0.008
DEFAULT_FLEXURAL_GAMMA_1 = 0.8      # 刚度与弹性刚度比
DEFAULT_FLEXURAL_GAMMA_2 = 1.2      # 1.2 刚度与屈服后刚度比
DEFAULT_FLEXURAL_ALPHA_1 = 0.1    # 0.2  力下降比例
DEFAULT_FLEXURAL_CD = 1.2           # 0.1 位移比例
SECTION31_HW_FLEXURAL_ALPHA_1 = 0.1   # 0.2
SECTION31_HW_FLEXURAL_GAMMA_2 = 1.2   # 1.2

# MasonryShearMat 参数。
TRILINEAR_YIELD_STRENGTH_RATIO = 0.7
TRILINEAR_RESIDUAL_STRENGTH_RATIO = 0.8
TRILINEAR_PEAK_DEFORMATION_RATIO = 0.5
TRILINEAR_ULTIMATE_DRIFT = 0.004
TRILINEAR_UNLOADING_FORCE_RATIO_GAMMA = 0.7   # 0.6
TRILINEAR_STIFFNESS_DEGRADATION_ALPHA = 0.8
TRILINEAR_STRENGTH_DEGRADATION_BETA = 0.06


def effective_pier_height_mm(
    h_prime: float,
    H: float,
    width: float,
) -> float:
    """
    按论文式（1）计算 pier 有效变形高度。
        h_prime: 按照开口高度+2个30度斜角计算的有效高度
        H: 层高
        width: pier 宽度
    """
    calculated = h_prime + width * (H - h_prime) / (3.0 * h_prime)
    return min(calculated, H)


def rectangular_section_area_mm2(width_mm: float, thickness_mm: float) -> float:
    """计算矩形截面面积。"""
    return width_mm * thickness_mm


def rectangular_in_plane_inertia_mm4(width_mm: float, thickness_mm: float) -> float:
    """计算矩形截面面内惯性矩。"""
    return thickness_mm * width_mm**3 / 12.0


def pier_shape_factor_xi(deformable_height_mm: float, width_mm: float) -> float:
    """按论文式（14）计算 pier 形状系数。"""
    return min(max(deformable_height_mm / width_mm, 1.0), 1.5)


def axial_spring_stiffness_N_per_mm(
    elastic_modulus_MPa: float,
    area_mm2: float,
    length_mm: float,
) -> float:
    """按论文式（4）计算轴向刚度 3EA/h。"""
    return 3.0 * elastic_modulus_MPa * area_mm2 / length_mm


def flexural_spring_stiffness_Nmm_per_rad(
    elastic_modulus_MPa: float,
    inertia_mm4: float,
    length_mm: float,
) -> float:
    """按论文式（5）计算端部转动刚度 8EJ/h。"""
    return 8.0 * elastic_modulus_MPa * inertia_mm4 / length_mm


def shear_spring_stiffness_N_per_mm(
    shear_modulus_MPa: float,
    area_mm2: float,
    length_mm: float,
) -> float:
    """按论文式（6）计算中央剪切刚度 GA/(1.2h)。"""
    return shear_modulus_MPa * area_mm2 / (1.2 * length_mm)


def pier_axial_stiffness_N_per_mm(
    elastic_modulus_MPa: float,
    width_mm: float,
    thickness_mm: float,
    deformable_height_mm: float,
) -> float:
    """计算 pier 轴向弹簧刚度。"""
    area_mm2 = rectangular_section_area_mm2(width_mm, thickness_mm)
    return axial_spring_stiffness_N_per_mm(elastic_modulus_MPa, area_mm2, deformable_height_mm)


def pier_flexural_stiffness_Nmm_per_rad(
    elastic_modulus_MPa: float,
    width_mm: float,
    thickness_mm: float,
    deformable_height_mm: float,
) -> float:
    """计算 pier 端部弯曲弹簧刚度。"""
    inertia_mm4 = rectangular_in_plane_inertia_mm4(width_mm, thickness_mm)
    return flexural_spring_stiffness_Nmm_per_rad(elastic_modulus_MPa, inertia_mm4, deformable_height_mm)


def pier_shear_stiffness_N_per_mm(
    shear_modulus_MPa: float,
    width_mm: float,
    thickness_mm: float,
    deformable_height_mm: float,
) -> float:
    """计算 pier 中央剪切弹簧刚度。"""
    area_mm2 = rectangular_section_area_mm2(width_mm, thickness_mm)
    return shear_spring_stiffness_N_per_mm(shear_modulus_MPa, area_mm2, deformable_height_mm)


def pier_shear_ultimate_deformation_mm(
    deformable_height_mm: float,
    ultimate_drift: float = TRILINEAR_ULTIMATE_DRIFT,
) -> float:
    """根据极限漂移角计算 pier 剪切弹簧极限变形。"""
    return ultimate_drift * deformable_height_mm


def pier_moment_capacity_Nmm(
    axial_force_N: float,
    width_mm: float,
    thickness_mm: float,
    compressive_strength_MPa: float,
    stress_block_coefficient: float = 0.85,
) -> float:
    """按论文式（7）计算 pier 弯矩承载力。"""
    compression_capacity_N = stress_block_coefficient * width_mm * thickness_mm * compressive_strength_MPa
    return axial_force_N * width_mm / 2.0 * (1.0 - axial_force_N / compression_capacity_N)


def pier_sliding_capacity_N(
    axial_force_N: float,
    width_mm: float,
    thickness_mm: float,
    cohesion_MPa: float,
    contraflexure_distance_mm: float,
    friction_coefficient: float = 0.4,
) -> float:
    """按论文式（13）计算 pier 滑移承载力。"""
    if axial_force_N == 0.0:
        return 0.0
    numerator = 1.5 * width_mm * thickness_mm * cohesion_MPa + friction_coefficient * axial_force_N
    denominator = 1.0 + 3.0 * contraflexure_distance_mm * thickness_mm * cohesion_MPa / axial_force_N
    return numerator / denominator


def pier_diagonal_capacity_N(
    axial_force_N: float,
    width_mm: float,
    thickness_mm: float,
    deformable_height_mm: float,
    diagonal_tensile_strength_MPa: float,
) -> float:
    """按论文式（14）计算 pier 对角开裂承载力。"""
    tensile_area_force_N = diagonal_tensile_strength_MPa * width_mm * thickness_mm
    xi = pier_shape_factor_xi(deformable_height_mm, width_mm)
    return tensile_area_force_N / xi * sqrt(1.0 + axial_force_N / tensile_area_force_N)


def spandrel_axial_stiffness_N_per_mm(elastic_modulus_MPa: float, length_mm: float, depth_mm: float, thickness_mm: float) -> float:
    """计算 spandrel 轴向弹簧刚度。"""
    return axial_spring_stiffness_N_per_mm(elastic_modulus_MPa, rectangular_section_area_mm2(depth_mm, thickness_mm), length_mm)


def spandrel_flexural_stiffness_Nmm_per_rad(elastic_modulus_MPa: float, length_mm: float, depth_mm: float, thickness_mm: float) -> float:
    """计算 spandrel 端部弯曲弹簧刚度。"""
    return flexural_spring_stiffness_Nmm_per_rad(elastic_modulus_MPa, rectangular_in_plane_inertia_mm4(depth_mm, thickness_mm), length_mm)


def spandrel_shear_stiffness_N_per_mm(shear_modulus_MPa: float, length_mm: float, depth_mm: float, thickness_mm: float) -> float:
    """计算 spandrel 中央剪切弹簧刚度。"""
    return shear_spring_stiffness_N_per_mm(shear_modulus_MPa, rectangular_section_area_mm2(depth_mm, thickness_mm), length_mm)


def spandrel_shear_ultimate_deformation_mm(length_mm: float, ultimate_drift: float = TRILINEAR_ULTIMATE_DRIFT) -> float:
    """根据极限漂移角计算 spandrel 剪切弹簧极限变形。"""
    return ultimate_drift * length_mm


def spandrel_moment_capacity_Nmm(cohesion_MPa: float, depth_mm: float, thickness_mm: float, brick_course_height_mm: float, effective_interlocking_length_mm: float, adjacent_pier_vertical_stress_MPa: float, interlocking_reduction_alpha: float = 0.65) -> float:
    """按论文式（15）和（16）计算 spandrel 弯矩承载力。"""
    equivalent_tensile_strength_MPa = effective_interlocking_length_mm / brick_course_height_mm * (cohesion_MPa + interlocking_reduction_alpha * adjacent_pier_vertical_stress_MPa)
    xi = depth_mm / (4.0 * brick_course_height_mm)
    return 2.0 / 3.0 * equivalent_tensile_strength_MPa * thickness_mm * effective_interlocking_length_mm * depth_mm * xi


def spandrel_shear_capacity_N(cohesion_MPa: float, length_mm: float, depth_mm: float, thickness_mm: float, horizontal_compressive_stress_MPa: float = 0.0, diagonal_tensile_strength_MPa: float | None = None) -> float:
    """按论文式（17）计算 spandrel 剪切承载力。"""
    beta = max(0.67, min(depth_mm / length_mm, 1.0))
    tensile_strength_MPa = cohesion_MPa if diagonal_tensile_strength_MPa is None else diagonal_tensile_strength_MPa
    return tensile_strength_MPa * depth_mm * thickness_mm * beta * sqrt(1.0 + horizontal_compressive_stress_MPa / tensile_strength_MPa)


def main() -> None:
    """计算并打印一组 pier 和 spandrel 示例。"""
    elastic_modulus_MPa, shear_modulus_MPa, compressive_strength_MPa, cohesion_MPa, diagonal_tensile_strength_MPa = 1900.0, 570.0, 6.3, 0.23, 0.345
    width_mm, thickness_mm, height_mm, axial_force_N = 1150.0, 250.0, 1900.0, 100_000.0
    sliding_capacity_N = pier_sliding_capacity_N(axial_force_N, width_mm, thickness_mm, cohesion_MPa, height_mm / 2.0)
    diagonal_capacity_N = pier_diagonal_capacity_N(axial_force_N, width_mm, thickness_mm, height_mm, diagonal_tensile_strength_MPa)
    print(f"Pier: Kaxial={pier_axial_stiffness_N_per_mm(elastic_modulus_MPa, width_mm, thickness_mm, height_mm):.6g}, Kflexural={pier_flexural_stiffness_Nmm_per_rad(elastic_modulus_MPa, width_mm, thickness_mm, height_mm):.6g}, Kshear={pier_shear_stiffness_N_per_mm(shear_modulus_MPa, width_mm, thickness_mm, height_mm):.6g}, M={pier_moment_capacity_Nmm(axial_force_N, width_mm, thickness_mm, compressive_strength_MPa):.6g}, V={min(sliding_capacity_N, diagonal_capacity_N):.6g}")
    print(f"Spandrel: M={spandrel_moment_capacity_Nmm(cohesion_MPa, 800.0, 250.0, 65.0, 300.0, 0.2):.6g}, V={spandrel_shear_capacity_N(cohesion_MPa, 1000.0, 800.0, 250.0):.6g}")


if __name__ == "__main__":
    main()
