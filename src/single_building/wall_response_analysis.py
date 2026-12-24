"""生成论文图4所需的单片墙自动建模与静力响应结果。

功能：从 Massawa IFC 提取西、南立面，绘制洞口与宏单元划分，并对两个二维墙模型执行单调和往复静力分析。
使用流程：直接运行本文件；程序依次提取墙体、执行分析并保存 CSV。自动墙体模型图只写入项目 figures，静力响应 PDF 复制到论文 figures。
输入：项目 IFC、``ifc_pushover_analysis.default_analysis_config`` 中的砌体材料参数。
输出：``results/single_building/bim/wall_response_analysis`` 中的响应 CSV，以及 ``figures/single_building`` 中的 PDF 图。
"""

from __future__ import annotations

import csv
from single_building.paper_figures import sync_paper_pdf
from dataclasses import dataclass
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import Rectangle
import numpy as np
import openseespy.opensees as ops

from single_building.ifc_auto_builder import build_ifc_building_layouts
from single_building.ifc_pushover_analysis import default_analysis_config
from single_building.wall_auto_builder import WallMacroLayout, WallOpenSeesModel, build_wall_opensees_model, pier_thickness_mm, storey_wall_segments


PROJECT_ROOT = Path(__file__).resolve().parents[2]
RESULT_DIR = PROJECT_ROOT / "results" / "single_building" / "bim" / "wall_response_analysis"
FIGURE_DIR = PROJECT_ROOT / "figures" / "single_building"
PAPER_FIGURE_DIR = PROJECT_ROOT / "论文" / "latex source files" / "figures"
# 二维单墙刚性楼板假定：同层水平位移一致，竖向位移和墙面内转动不额外约束。
RIGID_FLOOR_IN_PLANE = True


@dataclass(frozen=True)
class WallResponsePoint:
    """保存单片墙静力分析的一个收敛点。

    参数：
        step：累计收敛步编号。
        target_index：往复路径目标编号；单调分析恒为 1。
        roof_displacement_mm：控制节点墙面内水平位移。
        roof_drift_ratio：控制节点位移除以墙体总高。
        base_shear_N：墙底总水平反力的相反数。
        step_size_mm：当前收敛步采用的位移增量。
        algorithm：使当前步收敛的算法。
    """

    step: int
    target_index: int
    roof_displacement_mm: float
    roof_drift_ratio: float
    base_shear_N: float
    step_size_mm: float
    algorithm: str


def _save_figure(figure: plt.Figure, path_stem: Path, *, copy_to_paper: bool = True) -> Path:
    """仅保存 PDF，并按需复制到论文目录。

    参数：
        figure：待保存的 Matplotlib 图。
        path_stem：不带扩展名的项目图片路径。
        copy_to_paper：是否将 PDF 同步到论文图片目录；模型图默认由调用方关闭。
    """
    path_stem.parent.mkdir(parents=True, exist_ok=True)
    pdf_path = path_stem.with_suffix(".pdf")
    figure.savefig(pdf_path, bbox_inches="tight")
    if copy_to_paper:
        sync_paper_pdf(pdf_path, PAPER_FIGURE_DIR)
    plt.close(figure)
    return pdf_path


def _style_axis(axis: plt.Axes) -> None:
    """统一设置四边图框和向内刻度。

    参数：
        axis：待设置的 Matplotlib 坐标轴。
    """
    for spine in axis.spines.values():
        spine.set_visible(True)
    axis.tick_params(direction="in", top=True, right=True)


def plot_wall_layout(layout: WallMacroLayout, facade_name: str, path_stem: Path) -> Path:
    """绘制一面墙的洞口、pier、spandrel 与刚性区。

    参数：
        layout：自动划分后的墙体宏观几何。
        facade_name：用于图题的立面英文名称。
        path_stem：不带扩展名的图片输出路径。
    """
    plt.rcParams.update({"font.family": "Calibri", "font.size": 10.0, "axes.linewidth": 0.8})
    figure, axis = plt.subplots(figsize=(7.5 / 2.54, 6.0 / 2.54))
    minimum_z_mm = min(storey.z_bottom_mm for storey in layout.wall.storeys)
    for storey in layout.wall.storeys:
        for segment in storey_wall_segments(layout.wall, storey):
            axis.add_patch(Rectangle((segment.x_left_mm / 1000.0, (storey.z_bottom_mm - minimum_z_mm) / 1000.0), (segment.x_right_mm - segment.x_left_mm) / 1000.0, (storey.z_top_mm - storey.z_bottom_mm) / 1000.0, facecolor="#EEEEEE", edgecolor="#666666", linewidth=0.8, zorder=0))
    for opening in layout.wall.openings:
        axis.add_patch(Rectangle((opening.x_left_mm / 1000.0, (opening.z_bottom_mm - minimum_z_mm) / 1000.0), (opening.x_right_mm - opening.x_left_mm) / 1000.0, (opening.z_top_mm - opening.z_bottom_mm) / 1000.0, facecolor="white", edgecolor="#222222", linewidth=0.7, zorder=3))
    for pier in layout.piers:
        axis.plot([pier.x_center_mm / 1000.0] * 2, [(pier.effective_z_bottom_mm - minimum_z_mm) / 1000.0, (pier.effective_z_top_mm - minimum_z_mm) / 1000.0], color="#4C78A8", linewidth=3.0, solid_capstyle="round", zorder=4)
    for spandrel in layout.spandrels:
        axis.plot([spandrel.x_left_mm / 1000.0, spandrel.x_right_mm / 1000.0], [(spandrel.z_center_mm - minimum_z_mm) / 1000.0] * 2, color="#E45756", linewidth=3.0, solid_capstyle="round", zorder=4)
    for region in layout.rigid_regions:
        axis.plot([region.x_left_mm / 1000.0, region.x_right_mm / 1000.0], [(0.5 * (region.z_bottom_mm + region.z_top_mm) - minimum_z_mm) / 1000.0] * 2, color="#72B7B2", linewidth=1.0, zorder=2)
    axis.plot([], [], color="#4C78A8", linewidth=3.0, label="Pier")
    axis.plot([], [], color="#E45756", linewidth=3.0, label="Spandrel")
    axis.plot([], [], color="#72B7B2", linewidth=1.5, label="Rigid region")
    axis.set_xlabel("Wall length (m)")
    axis.set_ylabel("Elevation (m)")
    axis.set_aspect("equal", adjustable="box")
    _style_axis(axis)
    figure.tight_layout()
    # 论文中的立面模型图由 Illustrator 手工维护，自动图仅作为模型检查图保存在项目 figures。
    return _save_figure(figure, path_stem, copy_to_paper=False)


def _roof_control_node(model: WallOpenSeesModel) -> int:
    """选择靠近墙体中点且未作为刚性连接从节点的屋顶控制节点。

    参数：
        model：已经建立的二维单片墙 OpenSees 模型。
    """
    roof_z_mm = max(storey.z_top_mm for storey in model.layout.wall.storeys)
    constrained_nodes = {constrained for _, constrained in model.rigid_links}
    candidates = [(abs(x_mm - 0.5 * model.layout.wall.width_mm), node_tag) for (x_mm, z_mm), node_tag in model.node_tags.items() if abs(z_mm - roof_z_mm) < 1.0e-6 and node_tag not in constrained_nodes]
    if not candidates:
        candidates = [(abs(x_mm - 0.5 * model.layout.wall.width_mm), node_tag) for (x_mm, z_mm), node_tag in model.node_tags.items() if abs(z_mm - roof_z_mm) < 1.0e-6]
    return min(candidates)[1]


def _apply_lateral_pattern(model: WallOpenSeesModel, pattern_tag: int = 1) -> None:
    """按楼层高度和该层 pier 宽度向各层顶节点施加归一化倒三角荷载。

    参数：
        model：二维单片墙 OpenSees 模型。
        pattern_tag：OpenSees 荷载模式标签。
    """
    storeys = sorted(model.layout.wall.storeys, key=lambda item: item.z_top_mm)
    piers_by_storey = {storey.id: [pier for pier in model.layout.piers if pier.storey_id == storey.id] for storey in storeys}
    weighted_nodes: list[tuple[int, float]] = []
    for storey in storeys:
        for pier in piers_by_storey[storey.id]:
            node_tag = model.node_tags[(round(pier.x_center_mm, 6), round(pier.z_top_mm, 6))]
            weighted_nodes.append((node_tag, storey.z_top_mm * pier.width_mm))
    total_weight = sum(weight for _, weight in weighted_nodes)
    ops.timeSeries("Linear", pattern_tag)
    ops.pattern("Plain", pattern_tag, pattern_tag)
    for node_tag, weight in weighted_nodes:
        ops.load(node_tag, weight / total_weight, 0.0, 0.0)


def _apply_initial_compression(model: WallOpenSeesModel, vertical_stress_MPa: float) -> None:
    """在屋顶 pier 节点施加恒定竖向压力并完成静力平衡。

    参数：
        model：二维单片墙 OpenSees 模型。
        vertical_stress_MPa：用于确定屋顶总压力的参考竖向压应力。
    """
    roof_storey = max(model.layout.wall.storeys, key=lambda item: item.z_top_mm)
    roof_piers = [pier for pier in model.layout.piers if pier.storey_id == roof_storey.id]
    ops.timeSeries("Linear", 10)
    ops.pattern("Plain", 10, 10)
    for pier in roof_piers:
        node_tag = model.node_tags[(round(pier.x_center_mm, 6), round(pier.z_top_mm, 6))]
        ops.load(node_tag, 0.0, -vertical_stress_MPa * pier.width_mm * pier_thickness_mm(model.layout.wall, pier), 0.0)
    ops.wipeAnalysis()
    ops.constraints("Penalty", 1.0e13, 1.0e13)
    # ops.constraints("Transformation")
    ops.numberer("RCM")
    ops.system("UmfPack")
    ops.test("NormDispIncr", 1.0e-6, 500, 0)
    ops.algorithm("Newton")
    ops.integrator("LoadControl", 0.1)
    ops.analysis("Static")
    if ops.analyze(10) != 0:
        raise RuntimeError("单片墙初始竖向压力分析未收敛")
    ops.loadConst("-time", 0.0)


def _configure_analysis(control_node: int, step_size_mm: float, algorithm_name: str) -> None:
    """用给定步长和算法重建静力分析器。

    参数：
        control_node：屋顶位移控制节点标签。
        step_size_mm：本次试步的有符号位移增量。
        algorithm_name：OpenSees 非线性算法名称。
    """
    ops.wipeAnalysis()
    # 楼层 equalDOF 与构件 rigidLink 可能串联；启用刚性楼板时使用 Penalty。
    if RIGID_FLOOR_IN_PLANE:
        ops.constraints("Penalty", 1.0e13, 1.0e13)
    else:
        ops.constraints("Transformation")
    ops.numberer("RCM")
    ops.system("UmfPack")
    # ops.system("SparseGEN")
    ops.test("NormDispIncr", 1.0e-6, 500, 0)
    ops.algorithm(algorithm_name)
    ops.integrator("DisplacementControl", control_node, 1, step_size_mm)
    ops.analysis("Static")


def _base_shear_N(model: WallOpenSeesModel) -> float:
    """计算墙底总水平反力的相反数。

    参数：
        model：当前二维单片墙 OpenSees 模型。
    """
    ops.reactions()
    return -sum(float(ops.nodeReaction(node_tag, 1)) for node_tag in model.base_node_tags)


def _print_wall_response_progress(completed_path_mm: float, total_path_mm: float, target_index: int, target_count: int, target_displacement_mm: float, current_displacement_mm: float, step_size_mm: float, base_shear_N: float, iterations: int, retry_count: int, algorithm_name: str, status: str) -> None:
    """在同一终端行显示单片墙静力响应分析进度。

    参数：
        completed_path_mm：已完成的累计位移路径长度。
        total_path_mm：全部目标组成的累计位移路径长度。
        target_index：当前目标点编号。
        target_count：目标点总数。
        target_displacement_mm：当前屋顶目标位移。
        current_displacement_mm：当前屋顶水平位移。
        step_size_mm：当前或下一试步的有符号位移增量。
        base_shear_N：当前基底剪力。
        iterations：当前试步的全局迭代次数。
        retry_count：当前目标内已减半重试的次数。
        algorithm_name：当前尝试或最后收敛的算法。
        status：当前分析状态。
    """
    progress = min(1.0, max(0.0, completed_path_mm / total_path_mm)) if total_path_mm > 0.0 else 1.0
    bar_width = 28
    completed_width = int(progress * bar_width)
    bar = "#" * completed_width + "-" * (bar_width - completed_width)
    message = f"Wall response [{bar}] {100.0 * progress:6.2f}%  target={target_index:02d}/{target_count:02d}  u={current_displacement_mm:9.4f}/{target_displacement_mm:9.4f} mm  dU={step_size_mm:9.6f} mm  V={base_shear_N / 1000.0:10.3f} kN  iter={iterations:3d} retry={retry_count:2d} alg={algorithm_name} {status}"
    print(f"\r{message:<220}", end="", flush=True)


def run_wall_response(layout: WallMacroLayout, target_drifts: tuple[float, ...], *, minimum_step_mm: float = 1.0e-8, maximum_step_mm: float = 0.1, initial_step_mm: float = 0.01) -> tuple[WallResponsePoint, ...]:
    """沿给定屋顶漂移率目标路径执行自适应位移控制分析。

    参数：
        layout：待分析墙体的宏观几何。
        target_drifts：按执行顺序给出的有符号屋顶漂移率目标；一个正目标表示单调分析。
        minimum_step_mm：所有算法失败后允许减半到的最小位移步长。
        maximum_step_mm：收敛后允许放大到的最大位移步长。
        initial_step_mm：分析开始时的位移步长，也是内部 current_step_mm 的初值。
    """
    if not 0.0 < minimum_step_mm <= initial_step_mm <= maximum_step_mm:
        raise ValueError("步长必须满足 0 < minimum_step_mm <= initial_step_mm <= maximum_step_mm")
    parameters = default_analysis_config().masonry_parameters
    # 单面墙往复分析使用宏单元默认的局部迭代上限，局部容差保持足够严格以兼顾全局平衡。
    model = build_wall_opensees_model(layout, parameters, for_print_model_json=False, local_maximum_iterations=50, local_relative_tolerance=1.0e-6, rigid_floor_in_plane=RIGID_FLOOR_IN_PLANE)
    control_node = _roof_control_node(model)
    # 往复加载前保留参考竖向压力，避免纯水平空载墙在反向过零时出现无压轴向机制。
    # _apply_initial_compression(model, parameters.initial_vertical_stress_MPa)
    _apply_lateral_pattern(model)
    roof_height_mm = max(storey.z_top_mm for storey in layout.wall.storeys) - min(storey.z_bottom_mm for storey in layout.wall.storeys)
    algorithms = ("Newton", "NewtonLineSearch", "KrylovNewton") # 
    current_step_mm = initial_step_mm
    points = [WallResponsePoint(0, 0, 0.0, 0.0, 0.0, 0.0, "")]
    target_displacements_mm = tuple(target_drift * roof_height_mm for target_drift in target_drifts)
    path_positions_mm = (0.0, *target_displacements_mm)
    total_path_mm = sum(abs(end_mm - start_mm) for start_mm, end_mm in zip(path_positions_mm, path_positions_mm[1:]))
    completed_path_mm = 0.0
    step = 0
    for target_index, target_displacement_mm in enumerate(target_displacements_mm, start=1):
        retry_count = 0
        current_displacement_mm = float(ops.nodeDisp(control_node, 1))
        _print_wall_response_progress(completed_path_mm, total_path_mm, target_index, len(target_displacements_mm), target_displacement_mm, current_displacement_mm, np.copysign(current_step_mm, target_displacement_mm - current_displacement_mm), points[-1].base_shear_N, 0, retry_count, algorithms[0], "ready")
        while abs(target_displacement_mm - float(ops.nodeDisp(control_node, 1))) > 1.0e-6:
            previous_displacement_mm = float(ops.nodeDisp(control_node, 1))
            remaining_mm = target_displacement_mm - previous_displacement_mm
            trial_step_mm = np.copysign(min(abs(current_step_mm), abs(remaining_mm)), remaining_mm)
            converged_algorithm = ""
            iteration_count = 0
            while abs(trial_step_mm) >= minimum_step_mm and not converged_algorithm:
                for algorithm_index, algorithm_name in enumerate(algorithms):
                    if algorithm_index > 0:
                        _print_wall_response_progress(completed_path_mm, total_path_mm, target_index, len(target_displacements_mm), target_displacement_mm, previous_displacement_mm, float(trial_step_mm), points[-1].base_shear_N, iteration_count, retry_count, algorithm_name, "switch algorithm")
                    _configure_analysis(control_node, float(trial_step_mm), algorithm_name)
                    if ops.analyze(1) == 0:
                        converged_algorithm = algorithm_name
                        iteration_count = max(1, int(ops.testIter()))
                        break
                    iteration_count = max(1, int(ops.testIter()))
                if not converged_algorithm:
                    trial_step_mm *= 0.5
                    retry_count += 1
                    if abs(trial_step_mm) >= minimum_step_mm:
                        _print_wall_response_progress(completed_path_mm, total_path_mm, target_index, len(target_displacements_mm), target_displacement_mm, previous_displacement_mm, float(trial_step_mm), points[-1].base_shear_N, iteration_count, retry_count, algorithms[0], "retry with half step")
            if not converged_algorithm:
                _print_wall_response_progress(completed_path_mm, total_path_mm, target_index, len(target_displacements_mm), target_displacement_mm, previous_displacement_mm, float(trial_step_mm), points[-1].base_shear_N, iteration_count, retry_count, algorithms[-1], "minimum step failed")
                print()
                return tuple(points)
            step += 1
            displacement_mm = float(ops.nodeDisp(control_node, 1))
            completed_path_mm += abs(displacement_mm - previous_displacement_mm)
            base_shear_N = _base_shear_N(model)
            points.append(WallResponsePoint(step, target_index, displacement_mm, displacement_mm / roof_height_mm, base_shear_N, float(trial_step_mm), converged_algorithm))
            target_reached = abs(target_displacement_mm - displacement_mm) <= 1.0e-6
            _print_wall_response_progress(completed_path_mm, total_path_mm, target_index, len(target_displacements_mm), target_displacement_mm, displacement_mm, float(trial_step_mm), base_shear_N, iteration_count, retry_count, converged_algorithm, "target reached" if target_reached else "converged")
            # 下一步严格从本次成功步长的两倍继续，避免困难区刚收敛就跳回较大的初始步长。
            current_step_mm = min(maximum_step_mm, abs(float(trial_step_mm)) * 2.0)
            retry_count = 0
    print()
    return tuple(points)


def _write_response_csv(path: Path, points: tuple[WallResponsePoint, ...]) -> None:
    """把单片墙响应点写入 CSV。

    参数：
        path：CSV 输出路径。
        points：静力分析响应点。
    """
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="", encoding="utf-8-sig") as file:
        writer = csv.writer(file)
        writer.writerow(("step", "target_index", "roof_displacement_mm", "roof_drift_ratio", "base_shear_N", "step_size_mm", "algorithm"))
        writer.writerows((point.step, point.target_index, point.roof_displacement_mm, point.roof_drift_ratio, point.base_shear_N, point.step_size_mm, point.algorithm) for point in points)


def _read_response_csv(path: Path) -> tuple[WallResponsePoint, ...]:
    """从既有 CSV 读取单片墙响应点，避免仅为重绘图片而重复分析。

    参数：
        path：墙体响应 CSV 路径。
    """
    with path.open("r", newline="", encoding="utf-8-sig") as file:
        return tuple(WallResponsePoint(int(row["step"]), int(row["target_index"]), float(row["roof_displacement_mm"]), float(row["roof_drift_ratio"]), float(row["base_shear_N"]), float(row["step_size_mm"]), row["algorithm"]) for row in csv.DictReader(file))


def _plot_wall_responses(responses: dict[str, tuple[WallResponsePoint, ...]], title: str, path_stem: Path, *, x_limits_percent: tuple[float, float] | None = None, y_from_zero: bool = False) -> Path:
    """在同一坐标系比较南、西立面墙响应。

    参数：
        responses：以立面名称为键的墙体响应点。
        title：英文图题。
        path_stem：不带扩展名的图片输出路径。
        x_limits_percent：屋顶漂移率横轴范围，单位为百分比；None 表示自动确定。
        y_from_zero：是否将基底剪力纵轴下限固定为零。
    """
    colors = {"west": "#4C78A8", "south": "#E45756"}
    plt.rcParams.update({"font.family": "Calibri", "font.size": 10.0, "axes.linewidth": 0.8})
    figure, axis = plt.subplots(figsize=(7.5 / 2.54, 6.0 / 2.54))
    for facade_name, points in responses.items():
        axis.plot([point.roof_drift_ratio * 100.0 for point in points], [point.base_shear_N / 1000.0 for point in points], color=colors[facade_name], linewidth=1.2, label=facade_name.capitalize())
    axis.axhline(0.0, color="#666666", linewidth=0.6)
    axis.axvline(0.0, color="#666666", linewidth=0.6)
    axis.set_xlabel("Roof drift ratio (%)")
    axis.set_ylabel("Base shear (kN)")
    if x_limits_percent is not None:
        axis.set_xlim(*x_limits_percent)
    if y_from_zero:
        axis.set_ylim(bottom=0.0)
    axis.grid(color="#D9D9D9", linewidth=0.5, alpha=0.7)
    _style_axis(axis)
    axis.legend(frameon=False)
    figure.tight_layout()
    return _save_figure(figure, path_stem)


def main() -> None:
    """生成墙体检查图、论文静力响应图及相应分析数据。"""
    # 南、西立面的单调和往复分析均可分别决定是否忽略已有 CSV 重新计算。
    force_recompute_monotonic_south = False
    force_recompute_monotonic_west = False
    force_recompute_cyclic_south = False
    force_recompute_cyclic_west = True
    force_recompute_monotonic_by_facade = {"south": force_recompute_monotonic_south, "west": force_recompute_monotonic_west}
    force_recompute_cyclic_by_facade = {"south": force_recompute_cyclic_south, "west": force_recompute_cyclic_west}
    # 单调和往复分析共用同一组自适应位移步长参数。
    minimum_step_mm = 1.0e-8
    maximum_step_mm = 0.2
    initial_step_mm = 0.01

    config = default_analysis_config()
    macro_model = build_ifc_building_layouts(config.ifc_path, facades=("west", "south"))
    for facade_name in ("west", "south"):
        plot_wall_layout(macro_model.layouts[facade_name], facade_name, FIGURE_DIR / "model_checks" / f"{facade_name}_facade_wall_macro_model_auto")

    monotonic_responses: dict[str, tuple[WallResponsePoint, ...]] = {}
    cyclic_responses: dict[str, tuple[WallResponsePoint, ...]] = {}
    # 南立面的墙面内方向为全局 X，西立面为全局 Y；分别加载至 0.3% 和 0.4% 屋顶漂移率。
    cyclic_amplitudes_by_facade = {"south": (0.0010, 0.0020, 0.0025), "west": (0.0010, 0.0020, 0.0030, 0.0040)}
    for facade_name in ("west", "south"):
        layout = macro_model.layouts[facade_name]
        # 每个幅值完成一圈：从零点到正峰值，卸载至零点，再到负峰值并回到零点。
        cyclic_targets = tuple(value for amplitude in cyclic_amplitudes_by_facade[facade_name] for value in (amplitude, 0.0, -amplitude, 0.0))
        monotonic_csv = RESULT_DIR / f"{facade_name}_monotonic.csv"
        cyclic_csv = RESULT_DIR / f"{facade_name}_cyclic.csv"
        if monotonic_csv.exists() and not force_recompute_monotonic_by_facade[facade_name]:
            print(f"读取已有单调分析：{monotonic_csv}")
            monotonic_responses[facade_name] = _read_response_csv(monotonic_csv)
        else:
            print(f"重新计算 {facade_name} 单调分析")
            monotonic_responses[facade_name] = run_wall_response(layout, (0.015,), minimum_step_mm=minimum_step_mm, maximum_step_mm=maximum_step_mm, initial_step_mm=initial_step_mm)
            _write_response_csv(monotonic_csv, monotonic_responses[facade_name])

        if cyclic_csv.exists() and not force_recompute_cyclic_by_facade[facade_name]:
            print(f"读取已有往复分析：{cyclic_csv}")
            cyclic_responses[facade_name] = _read_response_csv(cyclic_csv)
        else:
            print(f"重新计算 {facade_name} 往复分析")
            cyclic_responses[facade_name] = run_wall_response(layout, cyclic_targets, minimum_step_mm=minimum_step_mm, maximum_step_mm=maximum_step_mm, initial_step_mm=initial_step_mm)
            _write_response_csv(cyclic_csv, cyclic_responses[facade_name])
    _plot_wall_responses(monotonic_responses, "Monotonic pushover of facade walls", FIGURE_DIR / "facade_wall_monotonic_pushover", x_limits_percent=(0.0, 0.5), y_from_zero=True)
    _plot_wall_responses(cyclic_responses, "Cyclic pushover of facade walls", FIGURE_DIR / "facade_wall_cyclic_pushover")
    print(f"墙体模型检查图已写入：{FIGURE_DIR}（不覆盖论文手绘模型图）")
    print(f"静力响应图及数据已写入：{FIGURE_DIR}、{PAPER_FIGURE_DIR}、{RESULT_DIR}")


if __name__ == "__main__":
    main()


__all__ = ["WallResponsePoint", "plot_wall_layout", "run_wall_response"]
