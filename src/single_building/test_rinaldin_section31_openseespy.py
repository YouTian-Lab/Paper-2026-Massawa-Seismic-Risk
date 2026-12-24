"""用 component_builder 复现 Rinaldin 等（2016）第 3.1 节构件试验。

流程：定义两个 pier 和一个 spandrel，建立两节点 masonryMacro，先施加轴压，
再执行循环位移分析，最后输出 CSV、JSON 和滞回曲线。
单位：N-mm-MPa。
"""

from __future__ import annotations

import csv
import json
import sys
from pathlib import Path
from typing import Iterable

import matplotlib.pyplot as plt
import numpy as np
import openseespy.opensees as ops

# 直接运行本文件时，将项目 src 目录加入模块搜索路径。
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from single_building.component_builder import create_pier_coupled_element, create_spandrel_coupled_element
from single_building import rinaldin_spring_parameters as rsp


# LW 和 HW 墙肢材料参数。
PIER_ELASTIC_MODULUS_MPA = 1900.0
PIER_SHEAR_MODULUS_MPA = 570.0
PIER_COMPRESSIVE_STRENGTH_MPA = 6.3
PIER_COHESION_MPA = 0.17
PIER_DIAGONAL_TENSILE_STRENGTH_MPA = 0.345
PIER_FRICTION_COEFFICIENT = 0.4

# 过梁材料参数。
SPANDREL_ELASTIC_MODULUS_MPA = 4820.0
SPANDREL_SHEAR_MODULUS_MPA = 1870.0
SPANDREL_MASS_DENSITY_KG_PER_M3 = 1900.0
SPANDREL_COMPRESSIVE_STRENGTH_MPA = 7.0
SPANDREL_COHESION_MPA = 0.19
SPANDREL_DIAGONAL_TENSILE_STRENGTH_MPA = 0.18

SECTION31_PIER_LOADING_PROTOCOLS_MM = {
    "pier_lw": ((1.5, 2), (3.0, 2), (4.5, 2), (6.0, 3), (8.0, 1)),
    "pier_hw": ((2.5, 2), (5.0, 2), (7.5, 2), (10.0, 2), (12.5, 2)),
}
SECTION31_DRIFT_AMPLITUDES = {"spandrel": (0.00025, 0.0005, 0.001, 0.002, 0.003, 0.004)}
DEFAULT_MAX_INCREMENT_MM = 0.01
DEFAULT_MIN_INCREMENT_MM = 0.0001
SPANDREL_SPECIMEN_HEIGHT_MM = 2600.0
SPANDREL_PIER_WIDTH_MM = 1500.0
SPANDREL_CLEAR_LENGTH_MM = 1000.0
SPANDREL_THICKNESS_MM = 380.0
SPANDREL_LEVEL_MM = SPANDREL_SPECIMEN_HEIGHT_MM / 2.0
SPANDREL_PIER_PRECOMPRESSION_MPA = 0.5
SPANDREL_ELEMENT_TAG = 201
SPANDREL_LEFT_END_NODE = 101
SPANDREL_RIGHT_END_NODE = 102


def create_section31_specimens() -> list[dict[str, object]]:
    """创建 LW pier、HW pier 和 spandrel 参数。"""
    specimens: list[dict[str, object]] = []
    for specimen_id, name, height_mm, alpha_1, gamma_2 in (
        ("pier_lw", "Pier LW", 1350.0, rsp.DEFAULT_FLEXURAL_ALPHA_1, rsp.DEFAULT_FLEXURAL_GAMMA_2),
        ("pier_hw", "Pier HW", 2000.0, rsp.SECTION31_HW_FLEXURAL_ALPHA_1, rsp.SECTION31_HW_FLEXURAL_GAMMA_2),
    ):
        width_mm = 1000.0
        thickness_mm = 250.0
        axial_force_N = 150_000.0
        sliding_capacity_N = rsp.pier_sliding_capacity_N(axial_force_N, width_mm, thickness_mm, PIER_COHESION_MPA, height_mm / 2.0, PIER_FRICTION_COEFFICIENT)
        diagonal_capacity_N = rsp.pier_diagonal_capacity_N(axial_force_N, width_mm, thickness_mm, height_mm, PIER_DIAGONAL_TENSILE_STRENGTH_MPA)
        specimens.append(
            {
                "id": specimen_id,
                "name": name,
                "type": "pier",
                "parameters": {
                    "elastic_modulus_MPa": PIER_ELASTIC_MODULUS_MPA,
                    "shear_modulus_MPa": PIER_SHEAR_MODULUS_MPA,
                    "compressive_strength_MPa": PIER_COMPRESSIVE_STRENGTH_MPA,
                    "cohesion_MPa": PIER_COHESION_MPA,
                    "diagonal_tensile_strength_MPa": PIER_DIAGONAL_TENSILE_STRENGTH_MPA,
                    "friction_coefficient": PIER_FRICTION_COEFFICIENT,
                    "deformable_length_mm": height_mm,
                    "width_mm": width_mm,
                    "thickness_mm": thickness_mm,
                    "axial_force_N": axial_force_N,
                    "axial_stiffness_N_per_mm": rsp.pier_axial_stiffness_N_per_mm(PIER_ELASTIC_MODULUS_MPA, width_mm, thickness_mm, height_mm),
                    "flexural_stiffness_Nmm_per_rad": rsp.pier_flexural_stiffness_Nmm_per_rad(PIER_ELASTIC_MODULUS_MPA, width_mm, thickness_mm, height_mm),
                    "flexural_capacity_Nmm": rsp.pier_moment_capacity_Nmm(axial_force_N, width_mm, thickness_mm, PIER_COMPRESSIVE_STRENGTH_MPA),
                    "flexural_maximum_rotation_rad": rsp.DEFAULT_FLEXURAL_MAXIMUM_ROTATION_RAD,
                    "flexural_ultimate_rotation_rad": rsp.DEFAULT_FLEXURAL_ULTIMATE_ROTATION_RAD,
                    "shear_stiffness_N_per_mm": rsp.pier_shear_stiffness_N_per_mm(PIER_SHEAR_MODULUS_MPA, width_mm, thickness_mm, height_mm),
                    "shear_capacity_N": min(sliding_capacity_N, diagonal_capacity_N),
                    "shear_ultimate_deformation_mm": rsp.pier_shear_ultimate_deformation_mm(height_mm),
                    "shear_sliding_capacity_N": sliding_capacity_N,
                    "shear_diagonal_capacity_N": diagonal_capacity_N,
                    "shear_failure_mode": "sliding" if sliding_capacity_N <= diagonal_capacity_N else "diagonal_cracking",
                    "shape_factor_kappa": rsp.pier_shape_factor_xi(height_mm, width_mm),
                },
                "flexural_alpha_1": alpha_1,
                "flexural_gamma_2": gamma_2,
            }
        )

    length_mm, depth_mm, thickness_mm = SPANDREL_CLEAR_LENGTH_MM, 1000.0, SPANDREL_THICKNESS_MM
    brick_course_height_mm, effective_interlocking_length_mm, vertical_stress_MPa = 75.0, 250.0, 0.2
    shear_capacity_N = rsp.spandrel_shear_capacity_N(SPANDREL_COHESION_MPA, length_mm, depth_mm, thickness_mm, diagonal_tensile_strength_MPa=SPANDREL_DIAGONAL_TENSILE_STRENGTH_MPA)
    specimens.append(
        {
            "id": "spandrel",
            "name": "Spandrel",
            "type": "spandrel",
            "parameters": {
                "elastic_modulus_MPa": SPANDREL_ELASTIC_MODULUS_MPA,
                "shear_modulus_MPa": SPANDREL_SHEAR_MODULUS_MPA,
                "mass_density_kg_per_m3": SPANDREL_MASS_DENSITY_KG_PER_M3,
                "compressive_strength_MPa": SPANDREL_COMPRESSIVE_STRENGTH_MPA,
                "cohesion_MPa": SPANDREL_COHESION_MPA,
                "diagonal_tensile_strength_MPa": SPANDREL_DIAGONAL_TENSILE_STRENGTH_MPA,
                "deformable_length_mm": length_mm,
                "width_mm": depth_mm,
                "thickness_mm": thickness_mm,
                "brick_course_height_mm": brick_course_height_mm,
                "effective_interlocking_length_mm": effective_interlocking_length_mm,
                "adjacent_pier_vertical_stress_MPa": vertical_stress_MPa,
                "axial_force_N": 0.0,
                "axial_stiffness_N_per_mm": rsp.spandrel_axial_stiffness_N_per_mm(SPANDREL_ELASTIC_MODULUS_MPA, length_mm, depth_mm, thickness_mm),
                "flexural_stiffness_Nmm_per_rad": rsp.spandrel_flexural_stiffness_Nmm_per_rad(SPANDREL_ELASTIC_MODULUS_MPA, length_mm, depth_mm, thickness_mm),
                "flexural_capacity_Nmm": rsp.spandrel_moment_capacity_Nmm(SPANDREL_COHESION_MPA, depth_mm, thickness_mm, brick_course_height_mm, effective_interlocking_length_mm, vertical_stress_MPa),
                "flexural_maximum_rotation_rad": rsp.DEFAULT_FLEXURAL_MAXIMUM_ROTATION_RAD,
                "flexural_ultimate_rotation_rad": rsp.DEFAULT_FLEXURAL_ULTIMATE_ROTATION_RAD,
                "shear_stiffness_N_per_mm": rsp.spandrel_shear_stiffness_N_per_mm(SPANDREL_SHEAR_MODULUS_MPA, length_mm, depth_mm, thickness_mm),
                "shear_capacity_N": shear_capacity_N,
                "shear_ultimate_deformation_mm": rsp.spandrel_shear_ultimate_deformation_mm(length_mm),
            },
            "flexural_alpha_1": rsp.DEFAULT_FLEXURAL_ALPHA_1,
            "flexural_gamma_2": rsp.DEFAULT_FLEXURAL_GAMMA_2,
        }
    )
    return specimens


def _parameter(specimen: dict[str, object], name: str) -> object:
    """读取构件参数字典中的单个参数。"""
    return specimen["parameters"][name]


def build_cyclic_targets_mm(
    length_mm: float,
    drift_amplitudes: Iterable[float],
    cycles_per_amplitude: int = 2,
) -> np.ndarray:
    """把漂移幅值转换为正负位移目标。"""
    targets = [0.0]
    for drift in drift_amplitudes:
        for _ in range(cycles_per_amplitude):
            targets.extend((drift * length_mm, -drift * length_mm))
    targets.append(0.0)
    return np.asarray(targets)


def build_displacement_protocol_targets_mm(
    protocol: Iterable[tuple[float, int]],
) -> np.ndarray:
    """把试验位移制度转换为正负位移目标。"""
    targets = [0.0]
    for amplitude_mm, cycles in protocol:
        for _ in range(cycles):
            targets.extend((amplitude_mm, -amplitude_mm))
    targets.append(0.0)
    return np.asarray(targets)


def _governing_spring_role(specimen: dict[str, object]) -> str:
    """判断理论承载力由剪切还是弯曲控制。"""
    flexural_force_N = 2.0 * _parameter(specimen, "flexural_capacity_Nmm") / _parameter(specimen, "deformable_length_mm")
    return "central_shear" if _parameter(specimen, "shear_capacity_N") <= flexural_force_N else "end_flexural"


def _configure_analysis(integrator: tuple[object, ...]) -> None:
    """配置静力分析器。

    参数：
        integrator：传给 OpenSees integrator 的参数。
    """
    ops.wipeAnalysis()
    ops.constraints("Transformation")
    ops.numberer("RCM")
    ops.system("BandGeneral")
    ops.test("NormDispIncr", 1.0e-8, 100)
    ops.algorithm("Newton")
    ops.integrator(*integrator)
    ops.analysis("Static")


def _build_spandrel_h_specimen(specimen: dict[str, object]) -> tuple[int, int]:
    """按论文试验布置建立由两个墙肢和中间过梁组成的 H 形试件。

    参数：
        specimen：包含过梁材料与截面参数的试件字典。
    """
    parameters = specimen["parameters"]
    left_x_mm = SPANDREL_PIER_WIDTH_MM / 2.0
    right_x_mm = SPANDREL_PIER_WIDTH_MM + SPANDREL_CLEAR_LENGTH_MM + SPANDREL_PIER_WIDTH_MM / 2.0
    left_pier_nodes = (11, 12, 13)
    right_pier_nodes = (21, 22, 23)
    for node_tag, x_mm, y_mm in (
        (left_pier_nodes[0], left_x_mm, 0.0),
        (left_pier_nodes[1], left_x_mm, SPANDREL_LEVEL_MM),
        (left_pier_nodes[2], left_x_mm, SPANDREL_SPECIMEN_HEIGHT_MM),
        (right_pier_nodes[0], right_x_mm, 0.0),
        (right_pier_nodes[1], right_x_mm, SPANDREL_LEVEL_MM),
        (right_pier_nodes[2], right_x_mm, SPANDREL_SPECIMEN_HEIGHT_MM),
    ):
        ops.node(node_tag, x_mm, y_mm)

    # 左墙肢固定在试验地坪；右墙肢底部由作动器竖向移动，并限制水平位移和转动。
    ops.fix(left_pier_nodes[0], 1, 1, 1)
    ops.fix(right_pier_nodes[0], 1, 0, 1)

    area_mm2 = SPANDREL_PIER_WIDTH_MM * SPANDREL_THICKNESS_MM
    inertia_mm4 = SPANDREL_THICKNESS_MM * SPANDREL_PIER_WIDTH_MM**3 / 12.0
    shear_area_mm2 = area_mm2 / 1.2
    for transformation_tag in (401, 402):
        ops.geomTransf("Linear", transformation_tag)
    # 试验通过较大轴压避免墙肢先破坏，因此墙肢仅承担弹性夹持和传力作用。
    ops.element("ElasticTimoshenkoBeam", 301, left_pier_nodes[0], left_pier_nodes[1], parameters["elastic_modulus_MPa"], parameters["shear_modulus_MPa"], area_mm2, inertia_mm4, shear_area_mm2, 401)
    ops.element("ElasticTimoshenkoBeam", 302, left_pier_nodes[1], left_pier_nodes[2], parameters["elastic_modulus_MPa"], parameters["shear_modulus_MPa"], area_mm2, inertia_mm4, shear_area_mm2, 401)
    ops.element("ElasticTimoshenkoBeam", 303, right_pier_nodes[0], right_pier_nodes[1], parameters["elastic_modulus_MPa"], parameters["shear_modulus_MPa"], area_mm2, inertia_mm4, shear_area_mm2, 402)
    ops.element("ElasticTimoshenkoBeam", 304, right_pier_nodes[1], right_pier_nodes[2], parameters["elastic_modulus_MPa"], parameters["shear_modulus_MPa"], area_mm2, inertia_mm4, shear_area_mm2, 402)

    ops.node(SPANDREL_LEFT_END_NODE, SPANDREL_PIER_WIDTH_MM, SPANDREL_LEVEL_MM)
    ops.node(SPANDREL_RIGHT_END_NODE, SPANDREL_PIER_WIDTH_MM + SPANDREL_CLEAR_LENGTH_MM, SPANDREL_LEVEL_MM)
    ops.rigidLink("beam", left_pier_nodes[1], SPANDREL_LEFT_END_NODE)
    ops.rigidLink("beam", right_pier_nodes[1], SPANDREL_RIGHT_END_NODE)
    create_spandrel_coupled_element(
        SPANDREL_LEFT_END_NODE,
        SPANDREL_RIGHT_END_NODE,
        parameters["elastic_modulus_MPa"],
        parameters["shear_modulus_MPa"],
        parameters["cohesion_MPa"],
        parameters["deformable_length_mm"],
        parameters["width_mm"],
        parameters["thickness_mm"],
        parameters["brick_course_height_mm"],
        parameters["effective_interlocking_length_mm"],
        parameters["adjacent_pier_vertical_stress_MPa"],
        element_tag=SPANDREL_ELEMENT_TAG,
        material_tag_start=301,
        diagonal_tensile_strength_MPa=parameters["diagonal_tensile_strength_MPa"],
    )

    # Dwyidag 杆在每个墙肢上施加自平衡预压力，不向 H 形试件引入额外竖向合力。
    pier_precompression_N = SPANDREL_PIER_PRECOMPRESSION_MPA * area_mm2
    ops.timeSeries("Linear", 1)
    ops.pattern("Plain", 1, 1)
    for bottom_node, top_node in ((left_pier_nodes[0], left_pier_nodes[2]), (right_pier_nodes[0], right_pier_nodes[2])):
        ops.load(bottom_node, 0.0, pier_precompression_N, 0.0)
        ops.load(top_node, 0.0, -pier_precompression_N, 0.0)
    _configure_analysis(("LoadControl", 1.0))
    if ops.analyze(1) != 0:
        raise RuntimeError("spandrel H 形试件预压分析失败")
    ops.loadConst("-time", 0.0)
    return right_pier_nodes[2], 2


def _build_component(specimen: dict[str, object]) -> tuple[int, int]:
    """建立第 3.1 节构件并返回加载控制节点和自由度。

    参数：
        specimen：pier 或 spandrel 试件参数字典。
    """
    ops.wipe()
    ops.model("basic", "-ndm", 2, "-ndf", 3)
    if specimen["type"] == "spandrel":
        return _build_spandrel_h_specimen(specimen)

    ops.node(1, 0.0, 0.0)
    parameters = specimen["parameters"]
    ops.node(2, 0.0, parameters["deformable_length_mm"])
    create_pier_coupled_element(
        1,
        2,
        parameters["elastic_modulus_MPa"],
        parameters["shear_modulus_MPa"],
        parameters["compressive_strength_MPa"],
        parameters["cohesion_MPa"],
        parameters["diagonal_tensile_strength_MPa"],
        parameters["width_mm"],
        parameters["thickness_mm"],
        parameters["deformable_length_mm"],
        parameters["axial_force_N"],
        element_tag=201,
        material_tag_start=301,
        flexural_alpha_1=specimen["flexural_alpha_1"],
        flexural_gamma_2=specimen["flexural_gamma_2"],
        friction_coefficient=parameters["friction_coefficient"],
    )
    ops.fix(2, 0, 0, 1)
    control_dof = 1
    ops.fix(1, 1, 1, 1)
    return 2, control_dof


def run_component_cyclic_analysis(
    specimen: dict[str, object],
    drift_amplitudes: Iterable[float] | None = None,
    cycles_per_amplitude: int = 2,
    max_increment_mm: float = DEFAULT_MAX_INCREMENT_MM,
    min_increment_mm: float = DEFAULT_MIN_INCREMENT_MM,
) -> dict[str, object]:
    """运行一个构件的轴压和循环位移分析。"""
    control_node, control_dof = _build_component(specimen)
    control_origin = float(ops.nodeDisp(control_node, control_dof))
    axial_force_N = _parameter(specimen, "axial_force_N")
    if axial_force_N and specimen["type"] == "pier":
        ops.timeSeries("Linear", 1)
        ops.pattern("Plain", 1, 1)
        ops.load(control_node, 0.0, -axial_force_N, 0.0)
        _configure_analysis(("LoadControl", 1.0))
        if ops.analyze(1) != 0:
            raise RuntimeError(f"{specimen['id']} 轴压分析失败")
        ops.loadConst("-time", 0.0)

    ops.timeSeries("Linear", 2)
    ops.pattern("Plain", 2, 2)
    reference_load = [0.0, 0.0, 0.0]
    reference_load[control_dof - 1] = 1.0
    ops.load(control_node, *reference_load)

    if drift_amplitudes is None and specimen["type"] == "pier":
        targets = build_displacement_protocol_targets_mm(SECTION31_PIER_LOADING_PROTOCOLS_MM[specimen["id"]])
    else:
        drifts = SECTION31_DRIFT_AMPLITUDES[specimen["id"]] if drift_amplitudes is None else drift_amplitudes
        targets = build_cyclic_targets_mm(_parameter(specimen, "deformable_length_mm"), drifts, cycles_per_amplitude)

    displacements = [0.0]
    forces = [0.0]
    current = 0.0
    completed = True
    for target in targets[1:]:
        increment = min(max_increment_mm, abs(float(target) - current))
        while abs(float(target) - current) > 1.0e-9:
            step = np.sign(float(target) - current) * min(increment, abs(float(target) - current))
            _configure_analysis(("DisplacementControl", control_node, control_dof, step))
            if ops.analyze(1) != 0:
                increment /= 2.0
                if increment < min_increment_mm:
                    completed = False
                    break
                continue
            current = float(ops.nodeDisp(control_node, control_dof)) - control_origin
            ops.reactions()
            if specimen["type"] == "spandrel":
                # 论文横轴采用作动器带动右墙肢产生的竖向位移，纵轴采用过梁剪力。
                displacements.append(current)
                forces.append(-float(ops.eleForce(SPANDREL_ELEMENT_TAG)[1]))
            else:
                displacements.append(current)
                forces.append(-float(ops.nodeReaction(1, control_dof)))
            increment = min(max_increment_mm, increment * 2.0)
        if not completed:
            break

    displacement_array = np.asarray(displacements)
    force_array = np.asarray(forces)
    expected_stiffness = 1.0 / (1.0 / _parameter(specimen, "shear_stiffness_N_per_mm") + _parameter(specimen, "deformable_length_mm")**2 / (2.0 * _parameter(specimen, "flexural_stiffness_Nmm_per_rad")))
    numerical_stiffness = force_array[1] / displacement_array[1] if len(force_array) > 1 else 0.0
    predicted_capacity = min(_parameter(specimen, "shear_capacity_N"), 2.0 * _parameter(specimen, "flexural_capacity_Nmm") / _parameter(specimen, "deformable_length_mm"))
    return {
        "specimen": specimen,
        "displacement_mm": displacement_array,
        "force_N": force_array,
        "expected_stiffness_N_per_mm": expected_stiffness,
        "numerical_stiffness_N_per_mm": numerical_stiffness,
        "predicted_capacity_N": predicted_capacity,
        "peak_positive_force_N": float(np.max(force_array)),
        "peak_negative_force_N": float(np.min(force_array)),
        "dissipated_energy_Nmm": abs(float(np.sum(0.5 * (force_array[:-1] + force_array[1:]) * np.diff(displacement_array)))),
        "completed": completed,
    }


def _write_results(project_root: Path, results: tuple[dict[str, object], ...]) -> None:
    """写出 CSV 和 JSON 结果。"""
    result_directory = project_root / "results" / "single_building" / "validation" / "rinaldin_section31"
    result_directory.mkdir(parents=True, exist_ok=True)
    with (result_directory / "rinaldin_section31_hysteresis.csv").open("w", newline="", encoding="utf-8") as stream:
        writer = csv.writer(stream)
        writer.writerow(("specimen_id", "step", "displacement_mm", "force_N"))
        for result in results:
            for step, (displacement, force) in enumerate(zip(result["displacement_mm"], result["force_N"], strict=True)):
                writer.writerow((result["specimen"]["id"], step, displacement, force))

    summaries = []
    for result in results:
        specimen = result["specimen"]
        parameters = specimen["parameters"]
        summaries.append(
            {
                "specimen_id": specimen["id"],
                "parameters": parameters,
                "governing_spring": _governing_spring_role(specimen),
                "peak_positive_force_N": result["peak_positive_force_N"],
                "peak_negative_force_N": result["peak_negative_force_N"],
                "dissipated_energy_Nmm": result["dissipated_energy_Nmm"],
                "completed": result["completed"],
            }
        )
    (result_directory / "rinaldin_section31_summary.json").write_text(json.dumps({"units": "N-mm-MPa", "specimens": summaries}, indent=2, ensure_ascii=False), encoding="utf-8")


def _plot_results(project_root: Path, results: tuple[dict[str, object], ...]) -> None:
    """绘制三个构件的力—位移滞回曲线。"""
    figure, axes = plt.subplots(1, 3, figsize=(9.0, 3.0), constrained_layout=True)
    for axis, result in zip(axes, results, strict=True):
        axis.plot(result["displacement_mm"], result["force_N"] / 1000.0, linewidth=1.0)
        axis.axhline(0.0, color="#777777", linewidth=0.6)
        axis.axvline(0.0, color="#777777", linewidth=0.6)
        axis.set_title(result["specimen"]["name"])
        axis.set_xlabel("Displacement (mm)")
        axis.grid(True, linewidth=0.4)
    axes[0].set_ylabel("Force (kN)")
    figure_directory = project_root / "figures" / "validation"
    figure_directory.mkdir(parents=True, exist_ok=True)
    figure.savefig(figure_directory / "rinaldin_section31_hysteresis.pdf", bbox_inches="tight")
    plt.close(figure)


def run_section31_validation(
    project_root: Path | None = None,
    cycles_per_amplitude: int = 2,
    max_increment_mm: float = DEFAULT_MAX_INCREMENT_MM,
    min_increment_mm: float = DEFAULT_MIN_INCREMENT_MM,
) -> tuple[dict[str, object], ...]:
    """运行全部第 3.1 节构件并保存结果。"""
    root = Path(__file__).resolve().parents[2] if project_root is None else project_root
    results = tuple(
        run_component_cyclic_analysis(
            specimen,
            cycles_per_amplitude=cycles_per_amplitude,
            max_increment_mm=max_increment_mm,
            min_increment_mm=min_increment_mm,
        )
        for specimen in create_section31_specimens()
    )
    _write_results(root, results)
    _plot_results(root, results)
    return results


def main() -> None:
    """运行完整算例并打印峰值。"""
    for result in run_section31_validation():
        print(f"{result['specimen']['name']}: peak=({result['peak_negative_force_N'] / 1000.0:.3f}, {result['peak_positive_force_N'] / 1000.0:.3f}) kN, completed={result['completed']}")


if __name__ == "__main__":
    main()
