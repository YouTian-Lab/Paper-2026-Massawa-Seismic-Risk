"""用 component_builder 复现 Rinaldin 等（2016）第 3.2 节 Wall D。

流程：建立六个 pier、四个 spandrel 和刚性节点区，施加竖向荷载，再以屋面
中节点控制循环位移，输出屋面位移—基底剪力结果。
单位：N-mm-MPa。
"""

from __future__ import annotations

import csv
import json
import sys
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import openseespy.opensees as ops
from matplotlib.backends.backend_pdf import PdfPages
from matplotlib.ticker import MaxNLocator

# 直接运行本文件时，将项目 src 目录加入模块搜索路径。
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from single_building.component_builder import create_pier_coupled_element, create_spandrel_coupled_element
from single_building import rinaldin_spring_parameters as rsp


WALL_THICKNESS_MM = 250.0
PIER_WIDTHS_MM = (1150.0, 1820.0, 1150.0)
PIER_CENTER_X_MM = (575.0, 3000.0, 5425.0)
FIRST_FLOOR_Y_MM = 2995.0
ROOF_Y_MM = 5750.0
LOWER_OPENING_HEIGHT_MM = 2150.0
UPPER_OPENING_HEIGHT_MM = 1240.0
LOWER_SPANDREL_DEPTH_MM = 1690.0
UPPER_SPANDREL_DEPTH_MM = 1370.0
FIRST_FLOOR_VERTICAL_LOADS_N = (57_140.0, 95_980.0, 57_140.0)
ROOF_VERTICAL_LOADS_N = (55_340.0, 93_470.0, 55_340.0)
CYCLIC_DRIFT_PERCENTAGES = (0.025, 0.05, 0.075, 0.1, 0.2, 0.3)
CYCLIC_AMPLITUDES_MM = tuple(drift_percentage / 100.0 * ROOF_Y_MM for drift_percentage in CYCLIC_DRIFT_PERCENTAGES)
DEFAULT_CYCLES_PER_AMPLITUDE = 2
DEFAULT_STEPS_PER_HALF_CYCLE = 1000
DEFAULT_MIN_INCREMENT_MM = 1.0e-8
ELASTIC_MODULUS_MPA = 1900.0
SHEAR_MODULUS_MPA = 570.0
COMPRESSIVE_STRENGTH_MPA = 6.3   # 6.3 / 7.9
COHESION_MPA = 0.23  # 0.23 / 0.14
DIAGONAL_TENSILE_STRENGTH_MPA = 0.19   # 0.345 / 0.315
FRICTION_COEFFICIENT = 0.4  # 0.4 / 0.55

# Wall D 中的宏单元 tag 由建模顺序确定，用于诊断图和结果表中的构件识别。
ELEMENT_LABELS = {
    1000: ("1F left pier", "pier"),
    1001: ("2F left pier", "pier"),
    1002: ("1F centre pier", "pier"),
    1003: ("2F centre pier", "pier"),
    1004: ("1F right pier", "pier"),
    1005: ("2F right pier", "pier"),
    1006: ("1F left spandrel", "spandrel"),
    1007: ("2F left spandrel", "spandrel"),
    1008: ("1F right spandrel", "spandrel"),
    1009: ("2F right spandrel", "spandrel"),
}


def _next_tag(tags: dict[str, int], kind: str, step: int = 1) -> int:
    """返回当前 tag 并推进游标。

    参数：
        tags：tag 游标字典。
        kind：node、element 或 material。
        step：本次占用的连续 tag 数量。
    """
    tag = tags[kind]
    tags[kind] += step
    return tag


def _component_tags(tags: dict[str, int]) -> dict[str, int | float]:
    """分配一个单元 tag 和三个材料 tag。"""
    return {
        "element_tag": _next_tag(tags, "element"),
        "material_tag_start": _next_tag(tags, "material", 3),
    }


def _create_pier(
    tags: dict[str, int],
    bottom_joint: int,
    top_joint: int,
    x_mm: float,
    bottom_y_mm: float,
    top_y_mm: float,
    width_mm: float,
    axial_force_N: float,
    lower_storey: bool,
    axial_force_interaction: bool,
) -> None:
    """建立一个 pier 及其刚性偏置。

    参数：
        tags：node、element 和 material 的 tag 游标。
        bottom_joint：pier 下端刚性节点 tag。
        top_joint：pier 上端刚性节点 tag。
        x_mm：pier 中心横坐标。
        bottom_y_mm：所在楼层底部标高。
        top_y_mm：所在楼层顶部标高。
        width_mm：pier 墙面内宽度。
        axial_force_N：用于确定初始材料骨架的轴压力。
        lower_storey：是否为首层 pier。
        axial_force_interaction：是否根据分析中的实时轴力更新弯曲和剪切承载力。
    """
    storey_height_mm = top_y_mm - bottom_y_mm
    opening_height_mm = LOWER_OPENING_HEIGHT_MM if lower_storey else UPPER_OPENING_HEIGHT_MM
    n_factor = 1.0 if lower_storey else 2.0
    h_prime = opening_height_mm + n_factor * width_mm / 2 * np.tan(np.radians(30.0))
    height_mm = rsp.effective_pier_height_mm(h_prime, storey_height_mm, width_mm)
    # 首层门洞从墙底开始；二层有效柱段以窗洞中心为中心，窗洞底距一层标高为下层 spandrel 高度的一半。
    window_center_from_bottom_mm = LOWER_SPANDREL_DEPTH_MM / 2.0 + opening_height_mm / 2.0
    offset_mm = 0.0 if lower_storey else window_center_from_bottom_mm - height_mm / 2.0

    if lower_storey:
        bottom_node = bottom_joint
    else:
        bottom_node = _next_tag(tags, "node")
        ops.node(bottom_node, x_mm, bottom_y_mm + offset_mm)
        ops.rigidLink("beam", bottom_joint, bottom_node)

    top_node = _next_tag(tags, "node")
    ops.node(top_node, x_mm, bottom_y_mm + offset_mm + height_mm)
    ops.rigidLink("beam", top_joint, top_node)
    create_pier_coupled_element(bottom_node, top_node, ELASTIC_MODULUS_MPA, SHEAR_MODULUS_MPA, COMPRESSIVE_STRENGTH_MPA, COHESION_MPA, DIAGONAL_TENSILE_STRENGTH_MPA, width_mm, WALL_THICKNESS_MM, height_mm, axial_force_N, flexural_gamma_2=rsp.SECTION31_HW_FLEXURAL_GAMMA_2, flexural_alpha_1=rsp.SECTION31_HW_FLEXURAL_ALPHA_1, friction_coefficient=FRICTION_COEFFICIENT, axial_force_interaction=axial_force_interaction, for_print_model_json=True, **_component_tags(tags))


def _create_spandrel(
    tags: dict[str, int],
    left_joint: int,
    right_joint: int,
    left_x_mm: float,
    right_x_mm: float,
    y_mm: float,
    depth_mm: float,
    vertical_stress_MPa: float,
) -> None:
    """建立洞口范围内的 spandrel 及其刚性端部。"""
    left_node = _next_tag(tags, "node")
    right_node = _next_tag(tags, "node")
    ops.node(left_node, left_x_mm, y_mm)
    ops.node(right_node, right_x_mm, y_mm)
    ops.rigidLink("beam", left_joint, left_node)
    ops.rigidLink("beam", right_joint, right_node)
    length_mm = right_x_mm - left_x_mm
    create_spandrel_coupled_element(left_node, right_node, ELASTIC_MODULUS_MPA, SHEAR_MODULUS_MPA, COHESION_MPA, length_mm, depth_mm, WALL_THICKNESS_MM, 65.0, WALL_THICKNESS_MM, vertical_stress_MPa, diagonal_tensile_strength_MPa=DIAGONAL_TENSILE_STRENGTH_MPA, for_print_model_json=True, **_component_tags(tags))


def build_wall_d_model(axial_force_interaction: bool = False) -> tuple[tuple[int, ...], tuple[int, ...], tuple[int, ...]]:
    """通过 component_builder 建立 Wall D 等效框架。

    参数：
        axial_force_interaction：是否根据 pier 的实时轴力更新弯曲和剪切承载力；默认关闭。
    """
    ops.wipe()
    ops.model("basic", "-ndm", 2, "-ndf", 3)
    base_tags = (1, 2, 3)
    first_floor_tags = (11, 12, 13)
    roof_tags = (21, 22, 23)
    for level_tags, y_mm in ((base_tags, 0.0), (first_floor_tags, FIRST_FLOOR_Y_MM), (roof_tags, ROOF_Y_MM)):
        for tag, x_mm in zip(level_tags, PIER_CENTER_X_MM, strict=True):
            ops.node(tag, x_mm, y_mm)
    for tag in base_tags:
        ops.fix(tag, 1, 1, 1)

    tags = {"node": 100, "element": 1000, "material": 2000}
    lower_axial_forces_N = tuple(first + roof for first, roof in zip(FIRST_FLOOR_VERTICAL_LOADS_N, ROOF_VERTICAL_LOADS_N, strict=True))
    for index, (x_mm, width_mm) in enumerate(zip(PIER_CENTER_X_MM, PIER_WIDTHS_MM, strict=True)):
        _create_pier(tags, base_tags[index], first_floor_tags[index], x_mm, 0.0, FIRST_FLOOR_Y_MM, width_mm, lower_axial_forces_N[index], True, axial_force_interaction)
        _create_pier(tags, first_floor_tags[index], roof_tags[index], x_mm, FIRST_FLOOR_Y_MM, ROOF_Y_MM, width_mm, ROOF_VERTICAL_LOADS_N[index], False, axial_force_interaction)

    for left_index, (left_x_mm, right_x_mm) in enumerate(((1150.0, 2090.0), (3910.0, 4850.0))):
        right_index = left_index + 1
        lower_stress_MPa = 0.5 * (
            lower_axial_forces_N[left_index] / (PIER_WIDTHS_MM[left_index] * WALL_THICKNESS_MM)
            + lower_axial_forces_N[right_index] / (PIER_WIDTHS_MM[right_index] * WALL_THICKNESS_MM)
        )
        roof_stress_MPa = 0.5 * (
            ROOF_VERTICAL_LOADS_N[left_index] / (PIER_WIDTHS_MM[left_index] * WALL_THICKNESS_MM)
            + ROOF_VERTICAL_LOADS_N[right_index] / (PIER_WIDTHS_MM[right_index] * WALL_THICKNESS_MM)
        )
        _create_spandrel(tags, first_floor_tags[left_index], first_floor_tags[right_index], left_x_mm, right_x_mm, FIRST_FLOOR_Y_MM, LOWER_SPANDREL_DEPTH_MM, lower_stress_MPa)
        _create_spandrel(tags, roof_tags[left_index], roof_tags[right_index], left_x_mm, right_x_mm, ROOF_Y_MM, UPPER_SPANDREL_DEPTH_MM, roof_stress_MPa)
    return base_tags, first_floor_tags, roof_tags


def _configure_analysis(integrator: tuple[object, ...], algorithm: str = "Newton") -> None:
    """配置静力分析器。

    参数：
        integrator：传给 OpenSees integrator 的参数。
        algorithm：整体平衡迭代算法名称。
    """
    ops.wipeAnalysis()
    # 模型仅保留构件端部 rigidLink，不再使用楼层 equalDOF，避免多重主从约束链。
    ops.constraints("Transformation")
    ops.numberer("RCM")
    ops.system("UmfPack")
    ops.test("NormDispIncr", 1.0e-5, 500)
    if algorithm == "Newton":
        ops.algorithm("Newton")
    elif algorithm == "NewtonLineSearch":
        ops.algorithm("NewtonLineSearch")
    elif algorithm == "KrylovNewton":
        ops.algorithm("KrylovNewton")
    elif algorithm == "Broyden":
        ops.algorithm("Broyden")
    elif algorithm == "ModifiedNewtonInitial":
        ops.algorithm("ModifiedNewton", "-initial")
    else:
        raise ValueError(f"不支持的静力求解算法：{algorithm}")
    ops.integrator(*integrator)
    ops.analysis("Static")


def _apply_vertical_loads(first_floor_tags: tuple[int, ...], roof_tags: tuple[int, ...]) -> None:
    """施加并锁定表 III 竖向荷载。"""
    ops.timeSeries("Linear", 1)
    ops.pattern("Plain", 1, 1)
    for tag, load_N in zip(first_floor_tags, FIRST_FLOOR_VERTICAL_LOADS_N, strict=True):
        ops.load(tag, 0.0, -load_N, 0.0)
    for tag, load_N in zip(roof_tags, ROOF_VERTICAL_LOADS_N, strict=True):
        ops.load(tag, 0.0, -load_N, 0.0)
    _configure_analysis(("LoadControl", 1.0))
    if ops.analyze(1) != 0:
        raise RuntimeError("Wall D 竖向荷载分析失败")
    ops.loadConst("-time", 0.0)


def build_cyclic_targets_mm(
    amplitudes_mm: tuple[float, ...] = CYCLIC_AMPLITUDES_MM,
    cycles_per_amplitude: int = DEFAULT_CYCLES_PER_AMPLITUDE,
) -> np.ndarray:
    """生成对称循环屋面位移目标。"""
    targets = [0.0]
    for amplitude_mm in amplitudes_mm:
        for _ in range(cycles_per_amplitude):
            targets.extend((amplitude_mm, -amplitude_mm))
    targets.append(0.0)
    return np.asarray(targets)


def _base_shear_N(base_tags: tuple[int, ...]) -> float:
    """计算三个基础节点的水平反力合力。"""
    ops.reactions()
    return -sum(float(ops.nodeReaction(tag, 1)) for tag in base_tags)


def _second_storey_shear_N() -> float:
    """计算第二层层剪力；屋面参考水平荷载合计为 1 N，因此其值等于荷载模式 2 的荷载因子。"""
    return float(ops.getLoadFactor(2))


def _material_response_scalar(element_tag: int, material_name: str, response_name: str) -> float:
    """读取宏单元内部材料的单个响应值。

    参数：
        element_tag：宏单元 tag。
        material_name：内部材料名称，可取 bendingI、bendingJ 或 shear。
        response_name：材料响应名称，可取 strain、stress 或 tangent。
    """
    response = ops.eleResponse(element_tag, "material", material_name, response_name)
    return float(response[0])


def _capture_internal_spring_responses(rows: list[dict[str, object]], step_index: int, target_index: int, target_mm: float, roof_displacement_mm: float) -> None:
    """记录所有宏单元两端弯曲弹簧和中部剪切弹簧的已提交响应。

    参数：
        rows：用于累计各弹簧响应的结果列表。
        step_index：已收敛整体分析步序号。
        target_index：当前循环位移目标序号。
        target_mm：当前循环位移目标，单位 mm。
        roof_displacement_mm：当前屋面控制点位移，单位 mm。
    """
    for element_tag, (element_label, element_type) in ELEMENT_LABELS.items():
        end_nodes = ops.eleNodes(element_tag)
        coordinates_i = ops.nodeCoord(end_nodes[0])
        coordinates_j = ops.nodeCoord(end_nodes[1])
        element_length_mm = float(np.hypot(coordinates_j[0] - coordinates_i[0], coordinates_j[1] - coordinates_i[1]))
        spring_values: dict[str, tuple[float, float, float]] = {}
        for spring_name in ("bendingI", "bendingJ", "shear"):
            spring_values[spring_name] = (
                _material_response_scalar(element_tag, spring_name, "strain"),
                _material_response_scalar(element_tag, spring_name, "stress"),
                _material_response_scalar(element_tag, spring_name, "tangent"),
            )
        equilibrium_residual_Nmm = spring_values["bendingI"][1] + spring_values["bendingJ"][1] + spring_values["shear"][1] * element_length_mm
        for spring_name, (deformation, force, tangent) in spring_values.items():
            rows.append({
                "step": step_index,
                "target_index": target_index,
                "target_mm": target_mm,
                "roof_displacement_mm": roof_displacement_mm,
                "element_tag": element_tag,
                "element_label": element_label,
                "element_type": element_type,
                "spring": spring_name,
                "deformation": deformation,
                "force": force,
                "tangent": tangent,
                "equilibrium_residual_Nmm": equilibrium_residual_Nmm,
            })


def _print_progress(completed_travel_mm: float, total_travel_mm: float, target_index: int, target_count: int, target_mm: float, current_mm: float, increment_mm: float, algorithm: str, status: str) -> None:
    """在同一行输出 Wall D 循环分析进度。

    参数：
        completed_travel_mm：当前已经完成的累计加载路径长度。
        total_travel_mm：全部目标对应的累计加载路径长度。
        target_index：当前目标序号，从 1 开始。
        target_count：目标总数。
        target_mm：当前目标屋面位移。
        current_mm：当前屋面位移。
        increment_mm：下一次试算采用的位移步长绝对值。
        algorithm：当前尝试或最后成功的整体求解算法。
        status：当前试步状态。
    """
    progress = min(max(completed_travel_mm / total_travel_mm, 0.0), 1.0) if total_travel_mm > 0.0 else 1.0
    bar_width = 28
    filled_width = round(bar_width * progress)
    bar = "#" * filled_width + "-" * (bar_width - filled_width)
    print(f"\rWall D cyclic [{bar}] {100.0 * progress:6.2f}% target={target_index:02d}/{target_count:02d} target_u={target_mm:8.4f} mm current_u={current_mm:8.4f} mm step={increment_mm:.3e} mm alg={algorithm:<18} {status:<16}", end="", flush=True)


def run_wall_d_cyclic_analysis(
    steps_per_half_cycle: int = DEFAULT_STEPS_PER_HALF_CYCLE,
    minimum_increment_mm: float = DEFAULT_MIN_INCREMENT_MM,
    axial_force_interaction: bool = False,
    show_progress: bool = True,
    algorithms: tuple[str, ...] = ("Newton", "NewtonLineSearch", "KrylovNewton", "Broyden"),
) -> dict[str, object]:
    """运行 Wall D 循环位移分析。

    参数：
        steps_per_half_cycle：每个半循环初始划分的位移步数。
        minimum_increment_mm：全部候选算法均失败后允许减小到的最小位移增量。
        axial_force_interaction：是否根据 pier 的实时轴力更新弯曲和剪切承载力；默认关闭。
        show_progress：是否在终端中显示单行刷新进度条。
        algorithms：同一位移试步中依次尝试的整体非线性求解算法。
    """
    if not algorithms:
        raise ValueError("algorithms 至少需要包含一个求解算法")
    base_tags, first_floor_tags, roof_tags = build_wall_d_model(axial_force_interaction=axial_force_interaction)
    _apply_vertical_loads(first_floor_tags, roof_tags)
    ops.timeSeries("Linear", 2)
    ops.pattern("Plain", 2, 2)
    for tag in (*first_floor_tags, *roof_tags):
        ops.load(tag, 1.0 / 3.0, 0.0, 0.0)

    control_node = roof_tags[1]
    roof_displacements = [0.0]
    first_floor_displacements = [0.0]
    base_shears = [_base_shear_N(base_tags)]
    second_storey_shears = [_second_storey_shear_N()]
    spring_response_rows: list[dict[str, object]] = []
    _capture_internal_spring_responses(spring_response_rows, 0, 0, 0.0, 0.0)
    current = 0.0
    completed = True
    targets = build_cyclic_targets_mm()
    target_count = len(targets) - 1
    total_travel_mm = float(np.sum(np.abs(np.diff(targets))))
    completed_travel_mm = 0.0
    if show_progress:
        _print_progress(0.0, total_travel_mm, 1, target_count, float(targets[1]), current, 0.0, algorithms[0], "ready")
    for target_index, target in enumerate(targets[1:], start=1):
        segment_start_mm = current
        segment_length_mm = abs(float(target) - segment_start_mm)
        initial_increment = abs(float(target) - current) / steps_per_half_cycle
        increment = initial_increment
        while abs(float(target) - current) > 1.0e-6:
            step = np.sign(float(target) - current) * min(increment, abs(float(target) - current))
            analysis_result = -1
            used_algorithm = algorithms[0]
            for used_algorithm in algorithms:
                _configure_analysis(("DisplacementControl", control_node, 1, step), used_algorithm)
                analysis_result = ops.analyze(1)
                if analysis_result == 0:
                    break
                if show_progress:
                    current_segment_travel_mm = min(abs(current - segment_start_mm), segment_length_mm)
                    _print_progress(completed_travel_mm + current_segment_travel_mm, total_travel_mm, target_index, target_count, float(target), current, abs(step), used_algorithm, "switch algorithm")
            if analysis_result != 0:
                increment /= 2.0
                if increment < minimum_increment_mm:
                    completed = False
                    break
                if show_progress:
                    current_segment_travel_mm = min(abs(current - segment_start_mm), segment_length_mm)
                    _print_progress(completed_travel_mm + current_segment_travel_mm, total_travel_mm, target_index, target_count, float(target), current, increment, algorithms[0], "retry half step")
                continue
            current = float(ops.nodeDisp(control_node, 1))
            roof_displacements.append(current)
            first_floor_displacements.append(float(ops.nodeDisp(first_floor_tags[1], 1)))
            base_shears.append(_base_shear_N(base_tags))
            second_storey_shears.append(_second_storey_shear_N())
            _capture_internal_spring_responses(spring_response_rows, len(roof_displacements) - 1, target_index, float(target), current)
            increment = min(initial_increment, increment * 2.0)
            if show_progress:
                current_segment_travel_mm = min(abs(current - segment_start_mm), segment_length_mm)
                _print_progress(completed_travel_mm + current_segment_travel_mm, total_travel_mm, target_index, target_count, float(target), current, increment, used_algorithm, "converged")
        if not completed:
            break
        completed_travel_mm += segment_length_mm

    if show_progress:
        if completed:
            _print_progress(total_travel_mm, total_travel_mm, target_count, target_count, float(targets[-1]), current, 0.0, used_algorithm, "completed")
            print()
        else:
            print(f"\nWall D cyclic stopped before target {target_index:02d}/{target_count:02d}: current_u={current:.6f} mm, target_u={float(target):.6f} mm, minimum step={minimum_increment_mm:.3e} mm")

    roof_array = np.asarray(roof_displacements)
    first_floor_array = np.asarray(first_floor_displacements)
    second_storey_shear_array = np.asarray(second_storey_shears)
    # 两层参考水平荷载相同，因此由外荷载平衡关系得到基底剪力，避免失败试算反力污染结果。
    shear_array = 2.0 * second_storey_shear_array
    return {
        "roof_displacement_mm": roof_array,
        "first_floor_displacement_mm": first_floor_array,
        "base_shear_N": shear_array,
        "second_storey_shear_N": second_storey_shear_array,
        "peak_positive_force_N": float(np.max(shear_array)),
        "peak_negative_force_N": float(np.min(shear_array)),
        "dissipated_energy_Nmm": abs(float(np.sum(0.5 * (shear_array[:-1] + shear_array[1:]) * np.diff(roof_array)))),
        "completed": completed,
        "spring_response_rows": spring_response_rows,
    }


def _write_results(project_root: Path, result: dict[str, object]) -> None:
    """写出 Wall D CSV 和 JSON 结果。"""
    result_directory = project_root / "results" / "single_building" / "validation" / "rinaldin_section32"
    result_directory.mkdir(parents=True, exist_ok=True)
    with (result_directory / "rinaldin_section32_wall_d_hysteresis.csv").open("w", newline="", encoding="utf-8") as stream:
        writer = csv.writer(stream)
        writer.writerow(("step", "roof_displacement_mm", "first_floor_displacement_mm", "base_shear_N", "second_storey_shear_N"))
        for step, values in enumerate(zip(result["roof_displacement_mm"], result["first_floor_displacement_mm"], result["base_shear_N"], result["second_storey_shear_N"], strict=True)):
            writer.writerow((step, *values))
    spring_rows = result["spring_response_rows"]
    spring_fieldnames = ("step", "target_index", "target_mm", "roof_displacement_mm", "element_tag", "element_label", "element_type", "spring", "deformation", "force", "tangent", "equilibrium_residual_Nmm")
    with (result_directory / "rinaldin_section32_internal_springs.csv").open("w", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, fieldnames=spring_fieldnames)
        writer.writeheader()
        writer.writerows(spring_rows)
    summary = {
        "units": "N-mm-MPa",
        "peak_positive_base_shear_N": result["peak_positive_force_N"],
        "peak_negative_base_shear_N": result["peak_negative_force_N"],
        "dissipated_energy_Nmm": result["dissipated_energy_Nmm"],
        "completed": result["completed"],
    }
    (result_directory / "rinaldin_section32_wall_d_summary.json").write_text(json.dumps(summary, indent=2, ensure_ascii=False), encoding="utf-8")


def _plot_result(project_root: Path, result: dict[str, object]) -> None:
    """并排绘制 Wall D 两层的层间位移—层剪力曲线，以及顶层位移—基底剪力曲线。"""
    first_storey_displacement_mm = result["first_floor_displacement_mm"]
    second_storey_displacement_mm = result["roof_displacement_mm"] - first_storey_displacement_mm
    base_shear_kN = result["base_shear_N"] / 1000.0
    second_storey_shear_kN = result["second_storey_shear_N"] / 1000.0
    figure, axes = plt.subplots(1, 3, figsize=(12.6, 3.4), constrained_layout=True)
    for axis, displacement_mm, force_kN, xlabel, ylabel, title in zip(axes, (first_storey_displacement_mm, second_storey_displacement_mm, result["roof_displacement_mm"]), (base_shear_kN, second_storey_shear_kN, base_shear_kN), ("Interstorey displacement (mm)", "Interstorey displacement (mm)", "Roof displacement (mm)"), ("Storey shear (kN)", "Storey shear (kN)", "Base shear (kN)"), ("Wall D - First storey", "Wall D - Second storey", "Wall D - Global response"), strict=True):
        axis.plot(displacement_mm, force_kN, linewidth=1.0)
        axis.axhline(0.0, color="#777777", linewidth=0.6)
        axis.axvline(0.0, color="#777777", linewidth=0.6)
        axis.set_xlabel(xlabel)
        axis.set_ylabel(ylabel)
        axis.set_title(title)
        axis.grid(True, linewidth=0.4)
    figure_directory = project_root / "figures" / "validation"
    figure_directory.mkdir(parents=True, exist_ok=True)
    figure.savefig(figure_directory / "rinaldin_section32_wall_d_hysteresis.pdf", bbox_inches="tight")
    plt.close(figure)


def _plot_internal_spring_responses(project_root: Path, result: dict[str, object]) -> None:
    """将每个宏单元的两个弯曲弹簧和剪切弹簧分别绘制为多页 PDF。

    参数：
        project_root：项目根目录。
        result：循环分析结果，须包含 spring_response_rows。
    """
    figure_directory = project_root / "figures" / "validation"
    figure_directory.mkdir(parents=True, exist_ok=True)
    output_path = figure_directory / "rinaldin_section32_internal_springs.pdf"
    spring_rows = result["spring_response_rows"]
    plt.rcParams.update({"font.family": "Calibri", "font.size": 10.0, "axes.linewidth": 0.8})
    with PdfPages(output_path) as pdf:
        for element_tag, (element_label, _) in ELEMENT_LABELS.items():
            figure, axes = plt.subplots(1, 3, figsize=(12.2, 3.8))
            figure.subplots_adjust(left=0.065, right=0.985, bottom=0.17, top=0.78, wspace=0.30)
            for panel_label, axis, spring_name, color in zip(("(a)", "(b)", "(c)"), axes, ("bendingI", "bendingJ", "shear"), ("#7656a5", "#f1766d", "#4d938b"), strict=True):
                selected_rows = [row for row in spring_rows if row["element_tag"] == element_tag and row["spring"] == spring_name]
                deformation = np.asarray([row["deformation"] for row in selected_rows], dtype=float)
                force = np.asarray([row["force"] for row in selected_rows], dtype=float)
                force_scale = 1.0e-6 if spring_name.startswith("bending") else 1.0e-3
                axis.plot(deformation, force * force_scale, color=color, linewidth=1.0)
                if deformation.size:
                    axis.plot(deformation[-1], force[-1] * force_scale, marker="o", markersize=4.0, color="#222222", zorder=3)
                axis.axhline(0.0, color="#888888", linewidth=0.6)
                axis.axvline(0.0, color="#888888", linewidth=0.6)
                axis.set_xlabel("Rotation (rad)" if spring_name.startswith("bending") else "Shear deformation (mm)")
                axis.set_ylabel("Moment (kN m)" if spring_name.startswith("bending") else "Shear force (kN)")
                axis.text(0.0, 1.03, f"{panel_label} {spring_name}", transform=axis.transAxes, ha="left", va="bottom")
                axis.xaxis.set_major_locator(MaxNLocator(5))
                axis.yaxis.set_major_locator(MaxNLocator(6))
                axis.tick_params(which="both", direction="in", top=True, right=True)
                axis.grid(True, color="#dddddd", linewidth=0.4)
                for spine in axis.spines.values():
                    spine.set_visible(True)
            element_rows = [row for row in spring_rows if row["element_tag"] == element_tag]
            maximum_residual_Nmm = max((abs(float(row["equilibrium_residual_Nmm"])) for row in element_rows), default=0.0)
            figure.suptitle(f"Element {element_tag}: {element_label} | max internal residual = {maximum_residual_Nmm:.3e} N mm", y=0.95, fontsize=10.0)
            pdf.savefig(figure, bbox_inches="tight")
            plt.close(figure)


def main() -> None:
    """运行 Wall D 算例并打印峰值。"""
    project_root = Path(__file__).resolve().parents[2]
    # False：采用重力轴力确定初始骨架，水平循环中不再随实时轴力改变承载力；True：启用实时轴力相互作用。
    axial_force_interaction = True
    show_progress = True
    algorithms = ("Newton", "NewtonLineSearch", "KrylovNewton")  # , "Broyden"
    result = run_wall_d_cyclic_analysis(axial_force_interaction=axial_force_interaction, show_progress=show_progress, algorithms=algorithms)
    _write_results(project_root, result)
    _plot_result(project_root, result)
    _plot_internal_spring_responses(project_root, result)
    print(f"Wall D: peak=({result['peak_negative_force_N'] / 1000.0:.3f}, {result['peak_positive_force_N'] / 1000.0:.3f}) kN, completed={result['completed']}")


if __name__ == "__main__":
    main()
