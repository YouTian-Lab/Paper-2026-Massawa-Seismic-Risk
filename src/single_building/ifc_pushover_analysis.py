"""对 IFC 自动生成的三维砌体模型执行重力、单调和双向静力往复推覆分析。

功能：调用 ``ifc_auto_builder`` 建立全部墙体模型；依次执行模态分析、可分别启用的 X/Y 向单调推覆和 X/Y 向静力往复推覆。
使用流程：在导入语句后的“用户设置区”调整材料、质量、分析开关、步长和收敛参数，然后直接运行本文件；每种推覆均使用独立模型并重新施加重力。
输入：项目 data 目录中的 Massawa IFC、砌体参数、楼面质量估计及推覆控制参数。
输出：``results/single_building/bim/ifc_pushover_analysis`` 中的模态、重力、单调及往复推覆 CSV 和可选 PVD/VTU 文件，以及 ``figures/single_building`` 中的推覆曲线 PDF。
单位：OpenSees 采用 N-mm-MPa-tonne-s；转角采用 rad。
"""

from __future__ import annotations

import csv
from dataclasses import dataclass
from math import isfinite, pi, sqrt
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import openseespy.opensees as ops
from shapely.geometry import box
from shapely.ops import unary_union

from single_building.ifc_auto_builder import DEFAULT_IFC_PATH, DEFAULT_STRUCTURAL_STOREYS, IfcAllWallsMacroModel, IfcAllWallsOpenSeesModel, build_ifc_all_walls_opensees_model, extract_ifc_floor_areas
from single_building.wall_auto_builder import MasonryModelParameters, StoreyInput, WallInput, pier_thickness_mm, storey_wall_segments


# ============================== 用户设置区 ==============================
# 路径与输出设置。
PROJECT_ROOT = Path(__file__).resolve().parents[2]
IFC_PATH = DEFAULT_IFC_PATH
OUTPUT_DIR = PROJECT_ROOT / "results" / "single_building" / "bim" / "ifc_pushover_analysis"
FIGURE_OUTPUT_DIR = PROJECT_ROOT / "figures" / "single_building"
OUTPUT_PVD = True
WRITE_OPENSEES_LOG = True

# 分析流程开关。
INITIALIZE_PIER_CAPACITY_FROM_GRAVITY = True
RUN_MONOTONIC_PUSHOVER_X = False
RUN_MONOTONIC_PUSHOVER_Y = False
RUN_CYCLIC_PUSHOVER_X = False
RUN_CYCLIC_PUSHOVER_Y = False
NUMBER_OF_MODES = 3
RESTRAIN_PUSHOVER_DIAPHRAGM_ROTATION = True

# 质量、重力与材料参数。
# 楼面质量施加到对应层墙顶：Ground 墙顶对应 First floor 楼板，依此类推。
FLOOR_LEVEL_BY_STOREY = {"Ground": "First floor", "First floor": "Second floor", "Second floor": "Third floor"}
# 各层采用对应 IFC 楼板的实际净面积；如需人工修正，按墙体楼层填写覆盖值。
FLOOR_AREA_BY_STOREY_M2: dict[str, float] = {}  # 可逐层覆盖，例如 {"Second floor": 320.0}。
FLOOR_SURFACE_MASS_KG_PER_M2 = 600.0
MASONRY_DENSITY_KG_PER_M3 = 1800.0
INCLUDE_WALL_SELF_WEIGHT = True
GRAVITY_MM_S2 = 9810.0
GRAVITY_STEP_COUNT = 10
MASONRY_ELASTIC_MODULUS_MPA = 1400.0
MASONRY_SHEAR_MODULUS_MPA = 470.0
MASONRY_COMPRESSIVE_STRENGTH_MPA = 3.2
MASONRY_COHESION_MPA = 0.07
MASONRY_DIAGONAL_TENSILE_STRENGTH_MPA = 0.10
MASONRY_BRICK_COURSE_HEIGHT_MM = 65.0
MASONRY_EFFECTIVE_INTERLOCKING_LENGTH_MM = 250.0
MASONRY_INITIAL_VERTICAL_STRESS_MPA = 0.20
MASONRY_AXIAL_FORCE_INTERACTION = False

# 单调推覆参数。
PUSHOVER_TARGET_DISPLACEMENT_MM = 300.0
PUSHOVER_INITIAL_STEP_MM = 0.1
PUSHOVER_MINIMUM_STEP_MM = 1.0e-10
PUSHOVER_MAXIMUM_STEP_MM = 0.5
PUSHOVER_STEP_GROWTH_FACTOR = 1.5

# 往复推覆参数；每个加载制度条目为“屋顶漂移率、完整循环数”。
CYCLIC_DRIFT_PROTOCOL_X = ((0.002, 1), (0.004, 1), (0.0050, 1))
CYCLIC_DRIFT_PROTOCOL_Y = ((0.003, 1), (0.0062, 1), (0.0100, 1))
CYCLIC_INITIAL_STEP_MM = 0.1
CYCLIC_MINIMUM_STEP_MM = 1.0e-10
CYCLIC_MAXIMUM_STEP_MM = 0.5
CYCLIC_STEP_GROWTH_FACTOR = 1.5

# 约束和收敛参数；单调与往复推覆共用算法、收敛准则和最大迭代次数。
PUSHOVER_ALGORITHMS = ("Newton", "NewtonLineSearch", "KrylovNewton")
CONSTRAINT_HANDLER = "Penalty"
PENALTY_FACTOR = 1.0e14
DISPLACEMENT_CONVERGENCE_TOLERANCE_MM = 1.0e-4
CONVERGENCE_MAX_ITERATIONS = 300
MAXIMUM_REASONABLE_BASE_SHEAR_N = 1.0e9


@dataclass(frozen=True)
class IfcAnalysisConfig:
    """保存 IFC 建模和分析所需的统一参数。

    参数：
        ifc_path：参与分析的 IFC 文件路径。
        output_dir：分析结果输出目录。
        figure_output_dir：分析图片输出目录。
        masonry_parameters：砌体宏单元材料参数。
        floor_mass_by_storey_tonne：各楼层不含墙体自重、待按 pier 宽度分配的楼面质量，单位 tonne。
        masonry_density_kg_per_m3：砌体质量密度，用于根据 IFC 净墙体体积计算自重。
        include_wall_self_weight：是否在质量和重力荷载中计入墙体自重。
        gravity_mm_s2：重力加速度，单位 mm/s²。
        gravity_step_count：重力荷载的加载步数；当前宏单元在 Transformation 下采用单步加载。
        number_of_modes：输出振型数量。
        output_pvd：是否输出模态、重力和推覆阶段的 PVD/VTU 文件。
        initialize_pier_capacity_from_gravity：是否先做重力预分析，并以各 pier 的实际初始轴压力重建承载力骨架。
        run_monotonic_pushover_x：是否在模态分析后执行 X 向单调推覆。
        run_monotonic_pushover_y：是否在模态分析后执行 Y 向单调推覆。
        run_cyclic_pushover_x：是否执行 X 向静力往复推覆。
        run_cyclic_pushover_y：是否执行 Y 向静力往复推覆。
        pushover_target_displacement_mm：屋顶目标推覆位移。
        pushover_initial_step_mm：位移控制初始步长。
        pushover_minimum_step_mm：收敛失败时允许的最小步长。
        pushover_maximum_step_mm：收敛成功后放大步长时允许的最大值。
        pushover_step_growth_factor：每个收敛步完成后下一步的放大倍数。
        pushover_algorithms：同一步长内按顺序尝试的非线性求解算法。
        constraint_handler：静力分析约束处理程序，取 ``Penalty`` 或 ``Transformation``。
            当前建模采用墙内 ``rigidLink`` 与楼板 ``rigidDiaphragm`` 直接嵌套的常规约束，
            ``Penalty`` 可处理这种嵌套；``Transformation`` 要求约束链扁平化，仅适用于调试。
        penalty_factor：``Penalty`` 处理器的单点与多点约束罚因子。
        displacement_convergence_tolerance_mm：静力分析位移增量范数的收敛容差，单位 mm。
        convergence_max_iterations：每个静力试步允许的最大平衡迭代次数。
        maximum_reasonable_base_shear_N：用于识别求解器误收敛的基底剪力绝对值上限，单位 N。
        restrain_pushover_diaphragm_rotation：是否在各方向单调和往复推覆中固定各层楼板绕 Z 轴转动；不影响模态和动力分析。
        cyclic_drift_protocol_x：X 向往复加载制度；每项为“屋顶漂移率、完整循环数”。
        cyclic_drift_protocol_y：Y 向往复加载制度；每项为“屋顶漂移率、完整循环数”。
        cyclic_initial_step_mm：每个加载分支开始时采用的位移步长绝对值。
        cyclic_minimum_step_mm：收敛失败时允许的最小位移步长绝对值。
        cyclic_maximum_step_mm：收敛成功后允许放大的最大位移步长绝对值。
        cyclic_step_growth_factor：任一算法收敛后下一步的放大倍数。
        write_opensees_log：是否把 OpenSees 的警告/错误流写入 output_dir 下的日志文件；默认开启。
    """

    ifc_path: Path
    output_dir: Path
    figure_output_dir: Path
    masonry_parameters: MasonryModelParameters
    floor_mass_by_storey_tonne: dict[str, float]
    masonry_density_kg_per_m3: float = MASONRY_DENSITY_KG_PER_M3
    include_wall_self_weight: bool = INCLUDE_WALL_SELF_WEIGHT
    gravity_mm_s2: float = GRAVITY_MM_S2
    gravity_step_count: int = GRAVITY_STEP_COUNT
    number_of_modes: int = NUMBER_OF_MODES
    output_pvd: bool = OUTPUT_PVD
    initialize_pier_capacity_from_gravity: bool = INITIALIZE_PIER_CAPACITY_FROM_GRAVITY
    run_monotonic_pushover_x: bool = RUN_MONOTONIC_PUSHOVER_X
    run_monotonic_pushover_y: bool = RUN_MONOTONIC_PUSHOVER_Y
    run_cyclic_pushover_x: bool = RUN_CYCLIC_PUSHOVER_X
    run_cyclic_pushover_y: bool = RUN_CYCLIC_PUSHOVER_Y
    pushover_target_displacement_mm: float = PUSHOVER_TARGET_DISPLACEMENT_MM
    pushover_initial_step_mm: float = PUSHOVER_INITIAL_STEP_MM
    pushover_minimum_step_mm: float = PUSHOVER_MINIMUM_STEP_MM
    pushover_maximum_step_mm: float = PUSHOVER_MAXIMUM_STEP_MM
    pushover_step_growth_factor: float = PUSHOVER_STEP_GROWTH_FACTOR
    pushover_algorithms: tuple[str, ...] = PUSHOVER_ALGORITHMS
    constraint_handler: str = CONSTRAINT_HANDLER
    penalty_factor: float = PENALTY_FACTOR
    displacement_convergence_tolerance_mm: float = DISPLACEMENT_CONVERGENCE_TOLERANCE_MM
    convergence_max_iterations: int = CONVERGENCE_MAX_ITERATIONS
    maximum_reasonable_base_shear_N: float = MAXIMUM_REASONABLE_BASE_SHEAR_N
    restrain_pushover_diaphragm_rotation: bool = RESTRAIN_PUSHOVER_DIAPHRAGM_ROTATION
    cyclic_drift_protocol_x: tuple[tuple[float, int], ...] = CYCLIC_DRIFT_PROTOCOL_X
    cyclic_drift_protocol_y: tuple[tuple[float, int], ...] = CYCLIC_DRIFT_PROTOCOL_Y
    cyclic_initial_step_mm: float = CYCLIC_INITIAL_STEP_MM
    cyclic_minimum_step_mm: float = CYCLIC_MINIMUM_STEP_MM
    cyclic_maximum_step_mm: float = CYCLIC_MAXIMUM_STEP_MM
    cyclic_step_growth_factor: float = CYCLIC_STEP_GROWTH_FACTOR
    write_opensees_log: bool = WRITE_OPENSEES_LOG


@dataclass(frozen=True)
class ModalResult:
    """保存一个凝聚振型的特征值、周期和楼层广义振型。"""

    mode: int
    eigenvalue: float
    period_s: float
    shape: tuple[float, ...]


@dataclass(frozen=True)
class GravityResult:
    """保存重力分析返回码、楼面与墙体重力以及基础竖向反力。"""

    return_code: int
    applied_weight_N: float
    base_reaction_N: float
    floor_weight_N: float
    wall_weight_N: float


@dataclass(frozen=True)
class PushoverPoint:
    """保存推覆曲线中的一个收敛点。

    参数：
        step：收敛步编号。
        roof_displacement_mm：相对于重力平衡位置的屋顶水平位移，单位 mm。
        base_shear_N：相对于重力平衡状态的水平基底剪力，单位 N。
        load_factor：当前水平荷载系数。
        step_size_mm：当前收敛步的实际屋顶位移增量，单位 mm。
        iterations：当前收敛步的迭代次数。
        retry_count：当前收敛步之前累计的减半重试次数。
        algorithm：当前收敛步最终使用的求解算法。
        floor_displacements_mm：由低到高各层楼板主节点相对于重力平衡位置的水平位移，单位 mm。
        interstory_drift_ratios：由低到高各层的有符号层间位移角。
        maximum_interstory_drift_ratio：各层层间位移角绝对值的最大值。
        critical_storey：最大层间位移角所在楼层的名称。
    """

    step: int
    roof_displacement_mm: float
    base_shear_N: float
    load_factor: float
    step_size_mm: float
    iterations: int
    retry_count: int
    algorithm: str
    floor_displacements_mm: tuple[float, ...]
    interstory_drift_ratios: tuple[float, ...]
    maximum_interstory_drift_ratio: float
    critical_storey: str


@dataclass(frozen=True)
class PushoverResult:
    """保存一个方向的推覆结果和最终收敛状态。

    参数：
        direction：推覆方向，取 ``X`` 或 ``Y``。
        converged_to_target：是否达到目标屋顶位移。
        storey_names：由低到高排列的结构楼层名称。
        points：全部收敛计算点。
    """

    direction: str
    converged_to_target: bool
    storey_names: tuple[str, ...]
    points: tuple[PushoverPoint, ...]


@dataclass(frozen=True)
class CyclicTarget:
    """保存往复加载路径中的一个目标点。

    参数：
        target_index：加载路径中从 1 开始的目标点编号。
        drift_ratio：当前幅值对应的屋顶漂移率。
        cycle：当前幅值内的完整循环编号。
        branch：当前目标点所处的加载分支。
        displacement_mm：相对于重力平衡位置的屋顶目标位移。
    """

    target_index: int
    drift_ratio: float
    cycle: int
    branch: str
    displacement_mm: float


@dataclass(frozen=True)
class CyclicPushoverPoint:
    """保存一个方向往复推覆的收敛计算点。

    参数：
        step：全分析累计收敛步编号。
        target_index：当前正在逼近的目标点编号。
        drift_level_percent：当前循环幅值对应的漂移率百分数。
        cycle：当前幅值内的循环编号。
        branch：当前加载分支。
        target_displacement_mm：当前分支的目标屋顶位移。
        target_reached：本计算点是否到达当前目标。
        roof_displacement_mm：相对于重力平衡位置的屋顶水平位移。
        roof_drift_percent：屋顶水平漂移率百分数。
        base_shear_N：扣除重力初始反力后的水平基底剪力。
        load_factor：水平参考荷载模式的荷载系数。
        step_size_mm：本收敛步实际采用的有符号位移增量。
        iterations：本收敛步的迭代次数。
        retry_count：本收敛步发生的减半重试次数。
        algorithm：本收敛步最终采用的算法。
    """

    step: int
    target_index: int
    drift_level_percent: float
    cycle: int
    branch: str
    target_displacement_mm: float
    target_reached: bool
    roof_displacement_mm: float
    roof_drift_percent: float
    base_shear_N: float
    load_factor: float
    step_size_mm: float
    iterations: int
    retry_count: int
    algorithm: str


@dataclass(frozen=True)
class CyclicPushoverResult:
    """保存一个方向往复推覆的目标路径、收敛点和完成状态。

    参数：
        roof_height_mm：基础至屋顶控制节点的高度。
        targets：按执行顺序排列的全部往复目标点。
        completed_target_count：成功到达的目标点数量。
        points：全部收敛计算点。
    """

    roof_height_mm: float
    targets: tuple[CyclicTarget, ...]
    completed_target_count: int
    points: tuple[CyclicPushoverPoint, ...]

    @property
    def converged_to_target(self) -> bool:
        """返回是否成功完成全部往复目标点。"""
        return self.completed_target_count == len(self.targets)


def default_analysis_config() -> IfcAnalysisConfig:
    """根据文件顶部的用户设置区建立当前 Massawa IFC 分析配置。"""
    # 从楼板净面积换算楼面质量，600 kg/m² 暂沿用原等效面质量，不另外叠加板自重。
    areas = extract_ifc_floor_areas(IFC_PATH)
    floor_areas = {name: FLOOR_AREA_BY_STOREY_M2[name] if name in FLOOR_AREA_BY_STOREY_M2 else areas[level] for name, level in FLOOR_LEVEL_BY_STOREY.items()}
    return IfcAnalysisConfig(
        ifc_path=IFC_PATH,
        output_dir=OUTPUT_DIR,
        figure_output_dir=FIGURE_OUTPUT_DIR,
        masonry_parameters=MasonryModelParameters(
            elastic_modulus_MPa=MASONRY_ELASTIC_MODULUS_MPA,
            shear_modulus_MPa=MASONRY_SHEAR_MODULUS_MPA,
            compressive_strength_MPa=MASONRY_COMPRESSIVE_STRENGTH_MPA,
            cohesion_MPa=MASONRY_COHESION_MPA,
            diagonal_tensile_strength_MPa=MASONRY_DIAGONAL_TENSILE_STRENGTH_MPA,
            brick_course_height_mm=MASONRY_BRICK_COURSE_HEIGHT_MM,
            effective_interlocking_length_mm=MASONRY_EFFECTIVE_INTERLOCKING_LENGTH_MM,
            initial_vertical_stress_MPa=MASONRY_INITIAL_VERTICAL_STRESS_MPA,
            axial_force_interaction=MASONRY_AXIAL_FORCE_INTERACTION,
        ),
        floor_mass_by_storey_tonne={name: area * FLOOR_SURFACE_MASS_KG_PER_M2 / 1000.0 for name, area in floor_areas.items()},
    )


def build_analysis_model(config: IfcAnalysisConfig, axial_force_by_pier_N: dict[tuple[str, str], float] | None = None, *, macro_model: IfcAllWallsMacroModel | None = None, for_print_model_json: bool = True, fix_diaphragm_vertical_rotation: bool = False) -> IfcAllWallsOpenSeesModel:
    """调用 IFC 自动建模模块，建立带楼层平动质量的完整三维模型。

    参数：
        config：分析配置。
        axial_force_by_pier_N：以“墙轴 id、pier id”为键的材料骨架初始轴压力；None 表示采用统一初始竖向应力。
        macro_model：可选的已提取墙轴宏观模型；重复动力分析时用于跳过 IFC 几何解析。
        for_print_model_json：是否输出 MasonryMacro3D 的模型 JSON 尺寸信息。
        fix_diaphragm_vertical_rotation：是否固定各层刚性楼板主节点绕全局 Z 轴的转动。
    """
    model = build_ifc_all_walls_opensees_model(config.ifc_path, config.masonry_parameters, fix_diaphragm_vertical_rotation=fix_diaphragm_vertical_rotation, axial_force_by_pier_N=axial_force_by_pier_N, for_print_model_json=for_print_model_json, macro_model=macro_model)
    _assign_pier_top_masses(model, config)
    return model


def _ordered_storeys(model: IfcAllWallsOpenSeesModel) -> tuple[str, ...]:
    """返回模型中按默认顺序排列的楼层名称。

    参数：
        model：IFC 全墙体 OpenSees 模型。
    """
    return tuple(storey_name for storey_name in DEFAULT_STRUCTURAL_STOREYS if storey_name in model.diaphragm_master_node_tags)


def _pier_top_mass_distribution(model: IfcAllWallsOpenSeesModel, config: IfcAnalysisConfig) -> dict[str, dict[int, float]]:
    """按每层 pier 墙面内宽度比例计算其顶节点应分配的质量。

    参数：
        model：包含墙体宏观划分和节点索引的 IFC 三维模型。
        config：包含各层总质量的分析配置。
    """
    piers_by_storey: dict[str, list[tuple[int, float]]] = {storey_name: [] for storey_name in _ordered_storeys(model)}
    for wall_axis_id, layout in model.macro_model.layouts.items():
        wall_model = model.wall_models[wall_axis_id]
        for pier in layout.piers:
            node_key = (round(pier.x_center_mm, 6), round(pier.z_top_mm, 6))
            top_node = wall_model.node_tags[node_key]
            piers_by_storey[pier.storey_id].append((top_node, pier.width_mm))

    distribution: dict[str, dict[int, float]] = {}
    for storey_name, pier_nodes in piers_by_storey.items():
        total_pier_width_mm = sum(width_mm for _, width_mm in pier_nodes)
        node_masses: dict[int, float] = {}
        for node_tag, width_mm in pier_nodes:
            node_masses[node_tag] = node_masses.get(node_tag, 0.0) + config.floor_mass_by_storey_tonne[storey_name] * width_mm / total_pier_width_mm
        distribution[storey_name] = node_masses
    return distribution


def _storey_net_wall_area_mm2(wall: WallInput, storey: StoreyInput) -> float:
    """计算一面墙在指定楼层扣除重叠洞口后的净面积。

    参数：
        wall：包含墙宽、墙厚和洞口的单面墙输入。
        storey：需要计算净面积的楼层范围。
    """
    storey_shape = unary_union([box(segment.x_left_mm, storey.z_bottom_mm, segment.x_right_mm, storey.z_top_mm) for segment in storey_wall_segments(wall, storey)])
    opening_shapes = [box(opening.x_left_mm, opening.z_bottom_mm, opening.x_right_mm, opening.z_top_mm).intersection(storey_shape) for opening in wall.openings if opening.storey_id == storey.id]
    opening_area_mm2 = unary_union(opening_shapes).area if opening_shapes else 0.0
    return float(storey_shape.area - opening_area_mm2)


def _storey_net_wall_volume_mm3(wall: WallInput, storey: StoreyInput) -> float:
    """按实际墙段厚度积分净墙体体积，扣除洞口并排除实体间隙。

    参数：
        wall：包含楼层、洞口和分段厚度的墙体。
        storey：待计算净体积的楼层。
    """
    openings = unary_union([box(opening.x_left_mm, opening.z_bottom_mm, opening.x_right_mm, opening.z_top_mm) for opening in wall.openings if opening.storey_id == storey.id])
    return sum(box(segment.x_left_mm, storey.z_bottom_mm, segment.x_right_mm, storey.z_top_mm).difference(openings).area * segment.thickness_mm for segment in storey_wall_segments(wall, storey))


def _wall_self_mass_distribution(model: IfcAllWallsOpenSeesModel, config: IfcAnalysisConfig) -> dict[str, dict[int, float]]:
    """把每层净墙体质量按宽度分配到该层 pier 顶节点。

    单个宏单元采用常轴力弹簧，无法直接施加连续分布自重，因此把该层墙体质量集中在 pier 顶端。
    这样全部墙重都会沿本层和下部 pier 传递，不会由底部固定节点直接承担。

    参数：
        model：包含全部墙体布局和节点索引的 IFC 三维模型。
        config：包含砌体密度和墙体自重开关的分析配置。
    """
    distribution: dict[str, dict[int, float]] = {storey_name: {} for storey_name in _ordered_storeys(model)}
    if not config.include_wall_self_weight:
        return distribution
    for wall_axis_id, layout in model.macro_model.layouts.items():
        wall_model = model.wall_models[wall_axis_id]
        for storey in layout.wall.storeys:
            if storey.id not in distribution:
                continue
            storey_piers = [pier for pier in layout.piers if pier.storey_id == storey.id]
            total_pier_width_mm = sum(pier.width_mm for pier in storey_piers)
            wall_mass_tonne = _storey_net_wall_volume_mm3(layout.wall, storey) * config.masonry_density_kg_per_m3 * 1.0e-12
            for pier in storey_piers:
                pier_mass_tonne = wall_mass_tonne * pier.width_mm / total_pier_width_mm
                node_key = (round(pier.x_center_mm, 6), round(pier.z_top_mm, 6))
                node_tag = wall_model.node_tags[node_key]
                distribution[storey.id][node_tag] = distribution[storey.id].get(node_tag, 0.0) + pier_mass_tonne
    return distribution


def _combined_gravity_mass_distribution(model: IfcAllWallsOpenSeesModel, config: IfcAnalysisConfig) -> dict[int, float]:
    """合并楼面质量和墙体自重的等效节点质量。

    参数：
        model：包含全部墙体和楼层节点的 IFC 三维模型。
        config：包含楼面质量与墙体密度的分析配置。
    """
    combined: dict[int, float] = {}
    for distribution in (_pier_top_mass_distribution(model, config), _wall_self_mass_distribution(model, config)):
        for node_masses in distribution.values():
            for node_tag, mass_tonne in node_masses.items():
                combined[node_tag] = combined.get(node_tag, 0.0) + mass_tonne
    return combined


def _seismic_mass_by_storey_tonne(model: IfcAllWallsOpenSeesModel, config: IfcAnalysisConfig) -> dict[str, float]:
    """汇总各刚性楼板标高上的楼面质量和墙体等效质量。

    参数：
        model：包含楼板主节点和全部墙体节点的 IFC 三维模型。
        config：包含楼面质量与墙体密度的分析配置。
    """
    storey_elevations_mm = {storey_name: float(ops.nodeCoord(master_node)[2]) for storey_name, master_node in model.diaphragm_master_node_tags.items()}
    masses = {storey_name: 0.0 for storey_name in _ordered_storeys(model)}
    for node_tag, mass_tonne in _combined_gravity_mass_distribution(model, config).items():
        node_elevation_mm = float(ops.nodeCoord(node_tag)[2])
        for storey_name, storey_elevation_mm in storey_elevations_mm.items():
            if abs(node_elevation_mm - storey_elevation_mm) <= 1.0e-6:
                masses[storey_name] += mass_tonne
                break
    return masses


def _assign_pier_top_masses(model: IfcAllWallsOpenSeesModel, config: IfcAnalysisConfig) -> dict[str, dict[int, float]]:
    """把楼面质量和墙体等效质量写入相应节点的 UX、UY 自由度。

    参数：
        model：IFC 全墙体 OpenSees 模型。
        config：包含各层总质量的分析配置。
    """
    distribution = _pier_top_mass_distribution(model, config)
    for master_node in model.diaphragm_master_node_tags.values():
        ops.mass(master_node, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0)
    for node_tag, mass_tonne in _combined_gravity_mass_distribution(model, config).items():
        ops.mass(node_tag, mass_tonne, mass_tonne, 0.0, 0.0, 0.0, 0.0)
    return distribution


def _configure_static_analysis(*, linear: bool = False, algorithm_name: str = "Newton", handler: str = "Penalty", penalty_factor: float = 1.0e12, displacement_tolerance_mm: float = 1.0e-4, maximum_iterations: int = 300) -> None:
    """配置三维建筑模型的静力求解器。

    参数：
        linear：是否使用一次线性算法求解。
        algorithm_name：非线性分析使用的求解算法名称。
        handler：约束处理程序，取 ``Penalty`` 或 ``Transformation``。
        penalty_factor：``Penalty`` 处理器的罚因子。
        displacement_tolerance_mm：位移增量范数的收敛容差，单位 mm。
        maximum_iterations：一个静力试步允许的最大平衡迭代次数。
    """
    ops.wipeAnalysis()
    # ops.system("BandGeneral")
    ops.system("UmfPack")
    ops.numberer("RCM")
    if handler == "Penalty":
        ops.constraints("Penalty", penalty_factor, penalty_factor)
    elif handler == "Transformation":
        ops.constraints("Transformation")
    else:
        raise ValueError(f"不支持的约束处理程序：{handler}")
    # Penalty 约束会形成较大的残余力，因此采用位移增量范数判定全局收敛。
    ops.test("NormDispIncr", displacement_tolerance_mm, maximum_iterations, 0)
    if linear:
        ops.algorithm("Linear")
    elif algorithm_name == "Newton":
        ops.algorithm("Newton")
    elif algorithm_name == "NewtonLineSearch":
        ops.algorithm("NewtonLineSearch")
    elif algorithm_name == "KrylovNewton":
        ops.algorithm("KrylovNewton")
    elif algorithm_name == "Broyden":
        # 刚度突变时频繁重组切线，避免秩一更新长期沿用突变前的近似切线。
        ops.algorithm("Broyden")
    elif algorithm_name == "ModifiedNewtonInitial":
        ops.algorithm("ModifiedNewton", "-initial")
    else:
        raise ValueError(f"不支持的静力求解算法：{algorithm_name}")


def _generalized_floor_dofs(model: IfcAllWallsOpenSeesModel) -> tuple[tuple[str, int, int], ...]:
    """返回每层 UX、UY、RZ 三个凝聚自由度。

    参数：
        model：IFC 全墙体 OpenSees 模型。
    """
    dofs: list[tuple[str, int, int]] = []
    for storey_name in _ordered_storeys(model):
        master_node = model.diaphragm_master_node_tags[storey_name]
        dofs.extend(((storey_name, master_node, 1), (storey_name, master_node, 2), (storey_name, master_node, 6)))
    return tuple(dofs)


def _write_pvd_collection_index(pvd_stem: Path) -> Path:
    """根据 OpenSees 已生成的 VTU 分区写入 ParaView PVD 集合索引。

    参数：
        pvd_stem：PVD recorder 使用的输出目录和文件名前缀。
    """
    def vtu_time_and_part(vtu_path: Path) -> tuple[float, int]:
        """从 OpenSees PVD 分区文件名读取时间和分区编号。

        参数：
            vtu_path：名称包含 ``_T<time>_P<part>`` 的 VTU 文件路径。
        """
        time_and_part = vtu_path.stem.split("_T", 1)[1]
        time_text, part_text = time_and_part.rsplit("_P", 1)
        return float(time_text), int(part_text)

    vtu_files = sorted(pvd_stem.glob(f"{pvd_stem.name}_T*_P*.vtu"), key=vtu_time_and_part)
    pvd_path = pvd_stem.with_suffix(".pvd")
    datasets = "\n".join(f'    <DataSet timestep="{vtu_time_and_part(vtu_path)[0]:.10e}" group="" part="{vtu_time_and_part(vtu_path)[1]}" file="{pvd_stem.name}/{vtu_path.name}"/>' for vtu_path in vtu_files)
    pvd_text = f'<?xml version="1.0"?>\n<VTKFile type="Collection" compressor="vtkZLibDataCompressor">\n  <Collection>\n{datasets}\n  </Collection>\n</VTKFile>\n'
    pvd_path.write_text(pvd_text, encoding="utf-8")
    return pvd_path


def _start_static_pvd_recorder(pvd_stem: Path) -> None:
    """清理同名旧结果并建立静力阶段 PVD recorder。

    参数：
        pvd_stem：PVD 集合文件及其 VTU 子目录使用的不带扩展名路径。
    """
    pvd_stem.parent.mkdir(parents=True, exist_ok=True)
    pvd_stem.mkdir(parents=True, exist_ok=True)
    for old_vtu_path in pvd_stem.glob(f"{pvd_stem.name}_T*_P*.vtu"):
        old_vtu_path.unlink()
    pvd_stem.with_suffix(".pvd").unlink(missing_ok=True)
    ops.recorder("PVD", pvd_stem.as_posix(), "-precision", 10, "disp", "reaction", "eleResponse", "localForce", "eleResponse", "basicForce")
    ops.reactions()
    ops.record()


def _finish_static_pvd_recorder(pvd_stem: Path) -> Path:
    """关闭当前 recorder 并生成按真实静力步排列的 PVD 索引。

    参数：
        pvd_stem：已经完成记录的不带扩展名 PVD 路径。
    """
    ops.remove("recorders")
    return _write_pvd_collection_index(pvd_stem)


def run_modal_analysis(model: IfcAllWallsOpenSeesModel, config: IfcAnalysisConfig) -> tuple[ModalResult, ...]:
    """计算完整 OpenSees 模型特征值，并按配置选择是否输出节点振型 PVD 文件。

    参数：
        model：带刚性楼板和楼层质量的 IFC 三维模型。
        config：模态阶数及楼层质量配置。
    """
    print("开始模态分析：完整模型节点振型")
    generalized_dofs = _generalized_floor_dofs(model)
    ops.wipeAnalysis()
    ops.system("UmfPack")
    ops.numberer("RCM")
    if config.constraint_handler == "Penalty":
        ops.constraints("Penalty", config.penalty_factor, config.penalty_factor)
    elif config.constraint_handler == "Transformation":
        ops.constraints("Transformation")
    else:
        raise ValueError(f"不支持的约束处理程序：{config.constraint_handler}")
    eigenvalues = [float(value) for value in ops.eigen("-genBandArpack", config.number_of_modes)]
    mode_count = len(eigenvalues)
    results: list[ModalResult] = []
    for mode_number, eigenvalue in enumerate(eigenvalues, start=1):
        if eigenvalue <= 0.0:
            raise RuntimeError(f"第 {mode_number} 阶特征值不是正值：{eigenvalue:g}")
        shape = [float(ops.nodeEigenvector(node_tag, mode_number, dof)) for _, node_tag, dof in generalized_dofs]
        translation_values = [abs(shape[index]) for index, (_, _, dof) in enumerate(generalized_dofs) if dof in {1, 2}]
        normalization = max(translation_values)
        normalized_shape = tuple(value / normalization for value in shape)
        results.append(ModalResult(mode_number, eigenvalue, 2.0 * pi / sqrt(eigenvalue), normalized_shape))
        print(f"  mode {mode_number}: T = {results[-1].period_s:.4f} s")

    if config.output_pvd:
        pvd_stem = config.output_dir / "modes"
        pvd_stem.parent.mkdir(parents=True, exist_ok=True)
        pvd_stem.mkdir(parents=True, exist_ok=True)
        ops.recorder("PVD", pvd_stem.as_posix(), "-precision", 10, "eigen", mode_count)
        ops.record()
        ops.remove("recorders")
        pvd_path = _write_pvd_collection_index(pvd_stem)
        print(f"  PVD 节点振型已写入：{pvd_path}")
    return tuple(results)


def run_gravity_analysis(model: IfcAllWallsOpenSeesModel, config: IfcAnalysisConfig, *, pattern_tag: int = 100, pvd_stem: Path | None = None, verbose: bool = True) -> GravityResult:
    """施加按 pier 宽度分配的楼面重量和按净墙体体积计算的墙体自重。

    参数：
        model：IFC 全墙体 OpenSees 模型。
        config：楼层质量和重力加速度配置。
        pattern_tag：重力荷载模式 tag。
        pvd_stem：重力阶段 PVD 输出路径；None 表示不输出。
        verbose：是否输出各层质量和重力平衡信息；IDA 重复分析时可关闭。
    """
    if verbose:
        print("开始重力分析")
    ops.timeSeries("Linear", pattern_tag)
    ops.pattern("Plain", pattern_tag, pattern_tag)
    floor_weight_N = 0.0
    floor_distribution = _pier_top_mass_distribution(model, config)
    wall_distribution = _wall_self_mass_distribution(model, config)
    for storey_name, node_masses in floor_distribution.items():
        for node_tag, mass_tonne in node_masses.items():
            ops.load(node_tag, 0.0, 0.0, -mass_tonne * config.gravity_mm_s2, 0.0, 0.0, 0.0)
            floor_weight_N += mass_tonne * config.gravity_mm_s2
    wall_weight_N = 0.0
    for node_masses in wall_distribution.values():
        for node_tag, mass_tonne in node_masses.items():
            ops.load(node_tag, 0.0, 0.0, -mass_tonne * config.gravity_mm_s2, 0.0, 0.0, 0.0)
            wall_weight_N += mass_tonne * config.gravity_mm_s2
    if verbose:
        for storey_name in _ordered_storeys(model):
            floor_mass_tonne = sum(floor_distribution[storey_name].values())
            wall_mass_tonne = sum(wall_distribution[storey_name].values())
            print(f"  {storey_name}: floor mass = {floor_mass_tonne:.3f} tonne, net wall mass = {wall_mass_tonne:.3f} tonne")
    applied_weight_N = floor_weight_N + wall_weight_N
    _configure_static_analysis(handler=config.constraint_handler, penalty_factor=config.penalty_factor, displacement_tolerance_mm=config.displacement_convergence_tolerance_mm, maximum_iterations=config.convergence_max_iterations)
    ops.integrator("LoadControl", 1.0 / config.gravity_step_count)
    ops.analysis("Static")
    if pvd_stem is not None:
        _start_static_pvd_recorder(pvd_stem)
    return_code = 0
    for _ in range(config.gravity_step_count):
        return_code = int(ops.analyze(1))
        if return_code != 0:
            break
        if pvd_stem is not None:
            # 自动记录发生在提交时；重新计算反力后覆盖同一时间步，确保 reaction 字段有效。
            ops.reactions()
            ops.record()
    ops.reactions()
    base_reaction_N = sum(ops.nodeReaction(node_tag, 3) for node_tag in model.base_node_tags)
    if return_code == 0:
        ops.loadConst("-time", 0.0)
    if pvd_stem is not None:
        pvd_path = _finish_static_pvd_recorder(pvd_stem)
        if verbose:
            print(f"  重力 PVD 已写入：{pvd_path}")
    if verbose:
        print(f"  return code = {return_code}, floor weight = {floor_weight_N:.3f} N, wall weight = {wall_weight_N:.3f} N, total weight = {applied_weight_N:.3f} N, base reaction = {base_reaction_N:.3f} N")
    return GravityResult(return_code, applied_weight_N, float(base_reaction_N), floor_weight_N, wall_weight_N)


def extract_gravity_pier_axial_forces_N(model: IfcAllWallsOpenSeesModel) -> dict[tuple[str, str], float]:
    """提取重力平衡状态下每个 pier 的实际轴压力。

    ``ops.eleForce`` 返回两个端部的全局抵抗力。函数把两端平动力投影到由底端指向顶端的单元轴线，
    并取两个端部压缩力的平均值，以减小数值残差造成的微小不平衡。

    参数：
        model：已经成功完成重力分析的 IFC 全墙体模型。
    """
    axial_forces_N: dict[tuple[str, str], float] = {}
    for wall_axis_id, wall_model in model.wall_models.items():
        for pier_id, element_tag in wall_model.pier_element_tags.items():
            i_node, j_node = (int(node_tag) for node_tag in ops.eleNodes(element_tag)[:2])
            i_coordinates = tuple(float(value) for value in ops.nodeCoord(i_node)[:3])
            j_coordinates = tuple(float(value) for value in ops.nodeCoord(j_node)[:3])
            axis_vector = tuple(j_value - i_value for i_value, j_value in zip(i_coordinates, j_coordinates))
            axis_length = sqrt(sum(value * value for value in axis_vector))
            unit_axis = tuple(value / axis_length for value in axis_vector)
            element_forces = tuple(float(value) for value in ops.eleForce(element_tag))
            i_axial_force_N = sum(element_forces[index] * unit_axis[index] for index in range(3))
            j_axial_force_N = sum(element_forces[6 + index] * unit_axis[index] for index in range(3))
            axial_forces_N[(wall_axis_id, pier_id)] = max(0.0, 0.5 * (i_axial_force_N - j_axial_force_N))
    return axial_forces_N


def distribute_pier_axial_forces_with_uniform_storey_stress(model: IfcAllWallsOpenSeesModel, gravity_axial_forces_N: dict[tuple[str, str], float]) -> dict[tuple[str, str], float]:
    """保持各层总轴压力不变，并按截面面积分配给该层所有 pier。

    参数：
        model：包含墙体、pier 几何和楼层归属的 IFC 全墙体模型。
        gravity_axial_forces_N：重力分析直接提取的各 pier 轴压力。

    返回：
        各 pier 的初始轴压力；同层 pier 的平均压应力相同，且该层轴压力总和不变。
    """
    piers_by_storey: dict[str, list[tuple[tuple[str, str], float]]] = {}
    for wall_axis_id, wall_model in model.wall_models.items():
        for pier in wall_model.layout.piers:
            key = (wall_axis_id, pier.id)
            piers_by_storey.setdefault(pier.storey_id, []).append((key, pier.width_mm * pier_thickness_mm(wall_model.layout.wall, pier)))

    distributed_forces_N: dict[tuple[str, str], float] = {}
    for storey_piers in piers_by_storey.values():
        total_force_N = sum(gravity_axial_forces_N.get(key, 0.0) for key, _ in storey_piers)
        total_area_mm2 = sum(area_mm2 for _, area_mm2 in storey_piers)
        uniform_stress_MPa = total_force_N / total_area_mm2
        for key, area_mm2 in storey_piers:
            distributed_forces_N[key] = uniform_stress_MPa * area_mm2
    return distributed_forces_N


def _print_pushover_progress(direction: str, current_displacement_mm: float, target_displacement_mm: float, step_size_mm: float, base_shear_N: float, iterations: int, retry_count: int, algorithm_name: str, status: str) -> None:
    """在同一终端行显示推覆位移进度和当前求解状态。

    参数：
        direction：全局推覆方向。
        current_displacement_mm：当前最后收敛屋顶位移。
        target_displacement_mm：目标屋顶位移。
        step_size_mm：当前或下一次尝试的位移增量。
        base_shear_N：当前最后收敛点的基底剪力。
        iterations：当前最后收敛步的非线性算法迭代次数。
        retry_count：当前步已经进行的减半重试次数。
        algorithm_name：当前尝试或最后收敛使用的求解算法。
        status：当前分析状态说明。
    """
    progress = min(1.0, max(0.0, current_displacement_mm / target_displacement_mm))
    bar_width = 32
    completed_width = int(progress * bar_width)
    bar = "#" * completed_width + "-" * (bar_width - completed_width)
    message = f"{direction} pushover [{bar}] {100.0 * progress:6.2f}%  u={current_displacement_mm:9.4f}/{target_displacement_mm:g} mm  dU={step_size_mm:.6g} mm  V={base_shear_N / 1000.0:10.3f} kN  iter={iterations:3d}  retry={retry_count:2d}  alg={algorithm_name}  {status}"
    print(f"\r{message:<180}", end="", flush=True)


def run_pushover_analysis(model: IfcAllWallsOpenSeesModel, config: IfcAnalysisConfig, direction: str, *, pattern_tag: int = 200, pvd_stem: Path | None = None) -> PushoverResult:
    """在保留重力状态后，沿一个全局方向执行自适应位移控制推覆。

    参数：
        model：已经完成重力分析的 IFC 三维模型。
        config：推覆目标位移和步长配置。
        direction：全局推覆方向，取 ``X`` 或 ``Y``。
        pattern_tag：侧向荷载模式 tag。
        pvd_stem：当前方向推覆阶段 PVD 输出路径；None 表示不输出。
    """
    direction = direction.upper()
    if direction not in {"X", "Y"}:
        raise ValueError("direction 必须为 X 或 Y")
    control_dof = 1 if direction == "X" else 2
    storeys = _ordered_storeys(model)
    roof_node = model.diaphragm_master_node_tags[storeys[-1]]
    base_z_mm = min(float(ops.nodeCoord(node_tag)[2]) for node_tag in model.base_node_tags)
    floor_heights_mm = {storey_name: float(ops.nodeCoord(model.diaphragm_master_node_tags[storey_name])[2]) for storey_name in storeys}
    storey_heights_mm = tuple(floor_heights_mm[storey_name] - (floor_heights_mm[storeys[index - 1]] if index > 0 else base_z_mm) for index, storey_name in enumerate(storeys))
    if any(height_mm <= 0.0 for height_mm in storey_heights_mm):
        raise ValueError("楼层主节点标高必须由低到高严格递增")
    seismic_masses_tonne = _seismic_mass_by_storey_tonne(model, config)
    force_weights = {storey_name: seismic_masses_tonne[storey_name] * floor_heights_mm[storey_name] for storey_name in storeys}
    weight_sum = sum(force_weights.values())
    ops.timeSeries("Linear", pattern_tag)
    ops.pattern("Plain", pattern_tag, pattern_tag)
    for storey_name in storeys:
        load_values = [0.0] * 6
        load_values[control_dof - 1] = force_weights[storey_name] / weight_sum
        ops.load(model.diaphragm_master_node_tags[storey_name], *load_values)

    print(f"开始 {direction} 向推覆分析")
    if pvd_stem is not None:
        _start_static_pvd_recorder(pvd_stem)
    if not config.pushover_algorithms:
        raise ValueError("pushover_algorithms 至少需要包含一个算法")
    step_size_mm = config.pushover_initial_step_mm
    step_number = 0
    retry_count = 0
    algorithm_index = 0
    initial_roof_displacement_mm = float(ops.nodeDisp(roof_node, control_dof))
    initial_floor_displacements_mm = tuple(float(ops.nodeDisp(model.diaphragm_master_node_tags[storey_name], control_dof)) for storey_name in storeys)
    zero_floor_values = tuple(0.0 for _ in storeys)
    points = [PushoverPoint(0, 0.0, 0.0, 0.0, 0.0, 0, 0, "", zero_floor_values, zero_floor_values, 0.0, "")]
    ops.reactions()
    initial_base_shear_N = float(-sum(ops.nodeReaction(node_tag, control_dof) for node_tag in model.base_node_tags))
    _print_pushover_progress(direction, 0.0, config.pushover_target_displacement_mm, step_size_mm, 0.0, 0, 0, config.pushover_algorithms[algorithm_index], "ready")

    def configure_displacement_control(initial_step_mm: float, algorithm_name: str) -> None:
        """建立采用指定固定增量的位移控制分析器。

        参数：
            initial_step_mm：当前分析器第一次尝试采用的位移增量。
            algorithm_name：当前试步使用的非线性求解算法。
        """
        _configure_static_analysis(algorithm_name=algorithm_name, handler=config.constraint_handler, penalty_factor=config.penalty_factor, displacement_tolerance_mm=config.displacement_convergence_tolerance_mm, maximum_iterations=config.convergence_max_iterations)
        ops.integrator("DisplacementControl", roof_node, control_dof, initial_step_mm)
        ops.analysis("Static")

    configure_displacement_control(step_size_mm, config.pushover_algorithms[algorithm_index])
    while float(ops.nodeDisp(roof_node, control_dof)) - initial_roof_displacement_mm < config.pushover_target_displacement_mm - 1.0e-9:
        current_lateral_displacement_mm = float(ops.nodeDisp(roof_node, control_dof)) - initial_roof_displacement_mm
        current_step_mm = min(step_size_mm, config.pushover_target_displacement_mm - current_lateral_displacement_mm)
        if current_step_mm < step_size_mm:
            configure_displacement_control(current_step_mm, config.pushover_algorithms[algorithm_index])
        return_code = int(ops.analyze(1))
        if return_code != 0:
            if algorithm_index + 1 < len(config.pushover_algorithms):
                algorithm_index += 1
                algorithm_name = config.pushover_algorithms[algorithm_index]
                _print_pushover_progress(direction, points[-1].roof_displacement_mm, config.pushover_target_displacement_mm, current_step_mm, points[-1].base_shear_N, points[-1].iterations, retry_count, algorithm_name, "switch algorithm")
                configure_displacement_control(current_step_mm, algorithm_name)
                continue
            retry_count += 1
            step_size_mm = current_step_mm * 0.5
            if step_size_mm < config.pushover_minimum_step_mm:
                _print_pushover_progress(direction, points[-1].roof_displacement_mm, config.pushover_target_displacement_mm, step_size_mm, points[-1].base_shear_N, points[-1].iterations, retry_count, config.pushover_algorithms[algorithm_index], "minimum step failed")
                break
            # 失败试步不会提交；仅重建分析器并用减半增量从 Domain 的最后提交状态重试，不重建结构模型。
            algorithm_index = 0
            _print_pushover_progress(direction, points[-1].roof_displacement_mm, config.pushover_target_displacement_mm, step_size_mm, points[-1].base_shear_N, points[-1].iterations, retry_count, config.pushover_algorithms[algorithm_index], "retry with half step")
            configure_displacement_control(step_size_mm, config.pushover_algorithms[algorithm_index])
            continue
        iteration_count = max(1, int(ops.testIter()))
        ops.reactions()
        roof_displacement_mm = float(ops.nodeDisp(roof_node, control_dof)) - initial_roof_displacement_mm
        actual_step_mm = roof_displacement_mm - points[-1].roof_displacement_mm
        base_shear_N = float(-sum(ops.nodeReaction(node_tag, control_dof) for node_tag in model.base_node_tags)) - initial_base_shear_N
        load_factor = float(ops.getLoadFactor(pattern_tag))
        floor_displacements_mm = tuple(float(ops.nodeDisp(model.diaphragm_master_node_tags[storey_name], control_dof)) - initial_floor_displacements_mm[index] for index, storey_name in enumerate(storeys))
        interstory_drift_ratios = tuple((floor_displacements_mm[index] - (floor_displacements_mm[index - 1] if index > 0 else 0.0)) / storey_heights_mm[index] for index in range(len(storeys)))
        critical_storey_index = max(range(len(storeys)), key=lambda index: abs(interstory_drift_ratios[index]))
        maximum_interstory_drift_ratio = abs(interstory_drift_ratios[critical_storey_index])
        state_values = (roof_displacement_mm, actual_step_mm, base_shear_N, load_factor, *floor_displacements_mm, *interstory_drift_ratios, maximum_interstory_drift_ratio)
        if not all(isfinite(value) for value in state_values) or abs(base_shear_N) > config.maximum_reasonable_base_shear_N:
            _print_pushover_progress(direction, points[-1].roof_displacement_mm, config.pushover_target_displacement_mm, current_step_mm, points[-1].base_shear_N, iteration_count, retry_count, config.pushover_algorithms[algorithm_index], "invalid converged state")
            break
        step_number += 1
        if pvd_stem is not None:
            ops.record()
        used_algorithm_index = algorithm_index
        used_algorithm_name = config.pushover_algorithms[used_algorithm_index]
        points.append(PushoverPoint(step_number, roof_displacement_mm, base_shear_N, load_factor, actual_step_mm, iteration_count, retry_count, used_algorithm_name, floor_displacements_mm, interstory_drift_ratios, maximum_interstory_drift_ratio, storeys[critical_storey_index]))
        _print_pushover_progress(direction, roof_displacement_mm, config.pushover_target_displacement_mm, actual_step_mm, base_shear_N, iteration_count, retry_count, used_algorithm_name, "converged")
        # 只要当前试步由任一算法收敛，下一步便按设定倍率放大，并受最大步长限制。
        step_size_mm = min(config.pushover_maximum_step_mm, config.pushover_step_growth_factor * actual_step_mm)
        retry_count = 0
        algorithm_index = 0
        if abs(step_size_mm - current_step_mm) > 1.0e-12 or used_algorithm_index != 0:
            configure_displacement_control(step_size_mm, config.pushover_algorithms[algorithm_index])
    print()
    converged = abs(points[-1].roof_displacement_mm) >= config.pushover_target_displacement_mm - 1.0e-6
    print(f"  converged points = {len(points) - 1}, final displacement = {points[-1].roof_displacement_mm:.3f} mm")
    if not converged:
        print(f"  未达到 {config.pushover_target_displacement_mm:g} mm 目标位移：切线矩阵失稳或低于最小步长，最后收敛点作为当前模型极限。")
    if pvd_stem is not None:
        pvd_path = _finish_static_pvd_recorder(pvd_stem)
        print(f"  {direction} 向推覆 PVD 已写入：{pvd_path}")
    return PushoverResult(direction, converged, storeys, tuple(points))


def build_cyclic_targets(roof_height_mm: float, drift_protocol: tuple[tuple[float, int], ...]) -> tuple[CyclicTarget, ...]:
    """把屋顶漂移率加载制度转换为往复目标位移序列。

    每个完整循环依次经过正向峰值、零点、负向峰值和零点，便于识别卸载、捏拢和残余恢复力。

    参数：
        roof_height_mm：基础至屋顶控制节点的高度。
        drift_protocol：每项为“屋顶漂移率、该幅值的完整循环数”。
    """
    if roof_height_mm <= 0.0:
        raise ValueError("roof_height_mm 必须大于 0")
    targets: list[CyclicTarget] = []
    branches = (("positive_peak", 1.0), ("positive_zero", 0.0), ("negative_peak", -1.0), ("negative_zero", 0.0))
    target_index = 0
    for drift_ratio, cycle_count in drift_protocol:
        if drift_ratio <= 0.0 or cycle_count <= 0:
            raise ValueError("循环漂移率和循环数必须大于 0")
        amplitude_mm = roof_height_mm * drift_ratio
        for cycle in range(1, cycle_count + 1):
            for branch, multiplier in branches:
                target_index += 1
                targets.append(CyclicTarget(target_index, drift_ratio, cycle, branch, multiplier * amplitude_mm))
    return tuple(targets)


def build_y_cyclic_targets(roof_height_mm: float, drift_protocol: tuple[tuple[float, int], ...]) -> tuple[CyclicTarget, ...]:
    """兼容旧接口：建立与方向无关的往复目标位移序列。

    参数：
        roof_height_mm：基础至屋顶控制节点的高度。
        drift_protocol：每项为“屋顶漂移率、该幅值的完整循环数”。
    """
    return build_cyclic_targets(roof_height_mm, drift_protocol)


def _print_cyclic_progress(direction: str, completed_path_mm: float, total_path_mm: float, target: CyclicTarget, current_displacement_mm: float, step_size_mm: float, base_shear_N: float, iterations: int, retry_count: int, algorithm_name: str, status: str) -> None:
    """在同一终端行显示指定方向往复推覆的路径进度。

    参数：
        direction：分析方向，取 ``X`` 或 ``Y``。
        completed_path_mm：已经完成的累计位移路径长度。
        total_path_mm：全部目标组成的累计位移路径长度。
        target：当前正在逼近的目标点。
        current_displacement_mm：当前屋顶相对位移。
        step_size_mm：当前或下一试步的有符号位移增量。
        base_shear_N：当前方向基底剪力。
        iterations：当前最后收敛步的迭代次数。
        retry_count：当前试步的减半重试次数。
        algorithm_name：当前尝试或最后收敛使用的算法。
        status：当前分析状态说明。
    """
    progress = min(1.0, max(0.0, completed_path_mm / total_path_mm))
    bar_width = 28
    completed_width = int(progress * bar_width)
    bar = "#" * completed_width + "-" * (bar_width - completed_width)
    message = f"{direction} cyclic [{bar}] {100.0 * progress:6.2f}%  target={target.target_index:02d} {target.branch:<13} u={current_displacement_mm:9.3f}/{target.displacement_mm:9.3f} mm  dU={step_size_mm:8.4f} mm  V={base_shear_N / 1000.0:10.3f} kN  iter={iterations:3d} retry={retry_count:2d} alg={algorithm_name} {status}"
    print(f"\r{message:<210}", end="", flush=True)


def run_cyclic_pushover_analysis(model: IfcAllWallsOpenSeesModel, config: IfcAnalysisConfig, direction: str, *, pattern_tag: int = 200, pvd_stem: Path | None = None) -> CyclicPushoverResult:
    """在重力平衡状态上执行指定方向的静力往复推覆。

    楼层参考荷载保持为质量乘楼层高度的固定分布，屋顶刚性楼板主节点的目标方向位移作为控制量。
    每次失败先切换算法，全部算法失败后将位移步长减半；任一算法成功后都允许重新放大步长。

    参数：
        model：已经完成重力分析并固定重力荷载的 IFC 三维模型。
        config：往复加载制度、步长、算法和约束处理配置。
        direction：分析方向，取 ``X`` 或 ``Y``。
        pattern_tag：水平参考荷载模式 tag。
        pvd_stem：往复阶段 PVD 输出路径；None 表示不输出。
    """
    direction = direction.upper()
    if direction not in ("X", "Y"):
        raise ValueError("direction 必须为 X 或 Y")
    control_dof = 1 if direction == "X" else 2
    storeys = _ordered_storeys(model)
    roof_node = model.diaphragm_master_node_tags[storeys[-1]]
    base_z_mm = min(float(ops.nodeCoord(node_tag)[2]) for node_tag in model.base_node_tags)
    roof_height_mm = float(ops.nodeCoord(roof_node)[2]) - base_z_mm
    drift_protocol = config.cyclic_drift_protocol_x if direction == "X" else config.cyclic_drift_protocol_y
    targets = build_cyclic_targets(roof_height_mm, drift_protocol)
    if not targets:
        raise ValueError(f"cyclic_drift_protocol_{direction.lower()} 至少需要包含一个幅值")
    if not config.pushover_algorithms:
        raise ValueError("pushover_algorithms 至少需要包含一个算法")

    floor_heights_mm = {storey_name: float(ops.nodeCoord(model.diaphragm_master_node_tags[storey_name])[2]) - base_z_mm for storey_name in storeys}
    seismic_masses_tonne = _seismic_mass_by_storey_tonne(model, config)
    force_weights = {storey_name: seismic_masses_tonne[storey_name] * floor_heights_mm[storey_name] for storey_name in storeys}
    weight_sum = sum(force_weights.values())
    ops.timeSeries("Linear", pattern_tag)
    ops.pattern("Plain", pattern_tag, pattern_tag)
    for storey_name in storeys:
        load_values = [0.0] * 6
        load_values[control_dof - 1] = force_weights[storey_name] / weight_sum
        ops.load(model.diaphragm_master_node_tags[storey_name], *load_values)

    if pvd_stem is not None:
        _start_static_pvd_recorder(pvd_stem)
    initial_roof_displacement_mm = float(ops.nodeDisp(roof_node, control_dof))
    ops.reactions()
    initial_base_shear_N = float(-sum(ops.nodeReaction(node_tag, control_dof) for node_tag in model.base_node_tags))
    points = [CyclicPushoverPoint(0, 0, 0.0, 0, "initial", 0.0, True, 0.0, 0.0, 0.0, 0.0, 0.0, 0, 0, "")]
    path_positions_mm = [0.0, *(target.displacement_mm for target in targets)]
    total_path_mm = sum(abs(end_mm - start_mm) for start_mm, end_mm in zip(path_positions_mm, path_positions_mm[1:]))
    completed_path_mm = 0.0
    completed_target_count = 0
    step_number = 0
    analysis_failed = False

    def configure_displacement_control(step_mm: float, algorithm_name: str) -> None:
        """建立当前有符号增量和算法对应的静力分析器。

        参数：
            step_mm：屋顶目标方向的有符号位移增量。
            algorithm_name：当前试步采用的非线性算法。
        """
        _configure_static_analysis(algorithm_name=algorithm_name, handler=config.constraint_handler, penalty_factor=config.penalty_factor, displacement_tolerance_mm=config.displacement_convergence_tolerance_mm, maximum_iterations=config.convergence_max_iterations)
        ops.integrator("DisplacementControl", roof_node, control_dof, step_mm)
        ops.analysis("Static")

    print(f"开始 {direction} 向静力往复推覆：屋顶高度 {roof_height_mm:.3f} mm，共 {len(targets)} 个目标点、{sum(cycles for _, cycles in drift_protocol)} 个完整循环")
    for target in targets:
        current_displacement_mm = float(ops.nodeDisp(roof_node, control_dof)) - initial_roof_displacement_mm
        direction_sign = 1.0 if target.displacement_mm > current_displacement_mm else -1.0
        step_magnitude_mm = min(config.cyclic_initial_step_mm, config.cyclic_maximum_step_mm, abs(target.displacement_mm - current_displacement_mm))
        algorithm_index = 0
        retry_count = 0
        _print_cyclic_progress(direction, completed_path_mm, total_path_mm, target, current_displacement_mm, direction_sign * step_magnitude_mm, points[-1].base_shear_N, points[-1].iterations, retry_count, config.pushover_algorithms[algorithm_index], "ready")

        while abs(target.displacement_mm - current_displacement_mm) > 1.0e-9:
            remaining_mm = abs(target.displacement_mm - current_displacement_mm)
            current_step_mm = direction_sign * min(step_magnitude_mm, remaining_mm)
            algorithm_name = config.pushover_algorithms[algorithm_index]
            configure_displacement_control(current_step_mm, algorithm_name)
            return_code = int(ops.analyze(1))
            if return_code != 0:
                if algorithm_index + 1 < len(config.pushover_algorithms):
                    algorithm_index += 1
                    _print_cyclic_progress(direction, completed_path_mm, total_path_mm, target, current_displacement_mm, current_step_mm, points[-1].base_shear_N, points[-1].iterations, retry_count, config.pushover_algorithms[algorithm_index], "switch algorithm")
                    continue
                retry_count += 1
                step_magnitude_mm = abs(current_step_mm) * 0.5
                algorithm_index = 0
                if step_magnitude_mm < config.cyclic_minimum_step_mm:
                    _print_cyclic_progress(direction, completed_path_mm, total_path_mm, target, current_displacement_mm, direction_sign * step_magnitude_mm, points[-1].base_shear_N, points[-1].iterations, retry_count, config.pushover_algorithms[algorithm_index], "minimum step failed")
                    analysis_failed = True
                    break
                _print_cyclic_progress(direction, completed_path_mm, total_path_mm, target, current_displacement_mm, direction_sign * step_magnitude_mm, points[-1].base_shear_N, points[-1].iterations, retry_count, config.pushover_algorithms[algorithm_index], "retry with half step")
                continue

            iteration_count = max(1, int(ops.testIter()))
            ops.reactions()
            roof_displacement_mm = float(ops.nodeDisp(roof_node, control_dof)) - initial_roof_displacement_mm
            actual_step_mm = roof_displacement_mm - current_displacement_mm
            base_shear_N = float(-sum(ops.nodeReaction(node_tag, control_dof) for node_tag in model.base_node_tags)) - initial_base_shear_N
            load_factor = float(ops.getLoadFactor(pattern_tag))
            if not all(isfinite(value) for value in (roof_displacement_mm, actual_step_mm, base_shear_N, load_factor)) or abs(base_shear_N) > config.maximum_reasonable_base_shear_N:
                _print_cyclic_progress(direction, completed_path_mm, total_path_mm, target, current_displacement_mm, current_step_mm, points[-1].base_shear_N, iteration_count, retry_count, config.pushover_algorithms[algorithm_index], "invalid converged state")
                analysis_failed = True
                break
            step_number += 1
            if pvd_stem is not None:
                ops.record()
            completed_path_mm += abs(actual_step_mm)
            current_displacement_mm = roof_displacement_mm
            target_reached = abs(target.displacement_mm - roof_displacement_mm) <= 1.0e-7
            used_algorithm_name = config.pushover_algorithms[algorithm_index]
            points.append(CyclicPushoverPoint(step_number, target.target_index, 100.0 * target.drift_ratio, target.cycle, target.branch, target.displacement_mm, target_reached, roof_displacement_mm, 100.0 * roof_displacement_mm / roof_height_mm, base_shear_N, load_factor, actual_step_mm, iteration_count, retry_count, used_algorithm_name))
            _print_cyclic_progress(direction, completed_path_mm, total_path_mm, target, roof_displacement_mm, actual_step_mm, base_shear_N, iteration_count, retry_count, used_algorithm_name, "target reached" if target_reached else "converged")
            step_magnitude_mm = min(config.cyclic_maximum_step_mm, config.cyclic_step_growth_factor * abs(actual_step_mm))
            algorithm_index = 0
            retry_count = 0

        if analysis_failed:
            break
        completed_target_count += 1

    print()
    result = CyclicPushoverResult(roof_height_mm, targets, completed_target_count, tuple(points))
    print(f"  converged points = {len(points) - 1}, completed targets = {completed_target_count}/{len(targets)}, final displacement = {points[-1].roof_displacement_mm:.3f} mm")
    if not result.converged_to_target:
        print("  往复分析未完成全部目标：最后一次试步已低于最小步长。")
    if pvd_stem is not None:
        pvd_path = _finish_static_pvd_recorder(pvd_stem)
        print(f"  {direction} 向往复推覆 PVD 已写入：{pvd_path}")
    return result


def run_x_cyclic_pushover_analysis(model: IfcAllWallsOpenSeesModel, config: IfcAnalysisConfig, *, pattern_tag: int = 200, pvd_stem: Path | None = None) -> CyclicPushoverResult:
    """执行 X 向静力往复推覆，参数与通用往复分析函数一致。"""
    return run_cyclic_pushover_analysis(model, config, "X", pattern_tag=pattern_tag, pvd_stem=pvd_stem)


def run_y_cyclic_pushover_analysis(model: IfcAllWallsOpenSeesModel, config: IfcAnalysisConfig, *, pattern_tag: int = 200, pvd_stem: Path | None = None) -> CyclicPushoverResult:
    """执行 Y 向静力往复推覆，保留原公开接口。"""
    return run_cyclic_pushover_analysis(model, config, "Y", pattern_tag=pattern_tag, pvd_stem=pvd_stem)


def write_modal_results(path: Path, model: IfcAllWallsOpenSeesModel, results: tuple[ModalResult, ...]) -> None:
    """把模态周期和楼层广义振型写入 CSV。

    参数：
        path：输出 CSV 路径。
        model：用于确定楼层和自由度列名的 IFC 模型。
        results：模态分析结果。
    """
    dof_labels = [f"{storey_name}_{dof_name}" for storey_name in _ordered_storeys(model) for dof_name in ("UX", "UY", "RZ")]
    with path.open("w", newline="", encoding="utf-8-sig") as file:
        writer = csv.writer(file)
        writer.writerow(("mode", "eigenvalue_s-2", "period_s", *dof_labels))
        for result in results:
            writer.writerow((result.mode, result.eigenvalue, result.period_s, *result.shape))


def write_gravity_result(path: Path, result: GravityResult) -> None:
    """把重力分析平衡结果写入 CSV。

    参数：
        path：输出 CSV 路径。
        result：重力分析结果。
    """
    with path.open("w", newline="", encoding="utf-8-sig") as file:
        writer = csv.writer(file)
        writer.writerow(("return_code", "floor_weight_N", "wall_weight_N", "applied_weight_N", "base_reaction_N", "relative_balance_error"))
        balance_error = abs(result.base_reaction_N - result.applied_weight_N) / result.applied_weight_N
        writer.writerow((result.return_code, result.floor_weight_N, result.wall_weight_N, result.applied_weight_N, result.base_reaction_N, balance_error))


def write_gravity_pier_axial_forces(path: Path, model: IfcAllWallsOpenSeesModel, axial_force_by_pier_N: dict[tuple[str, str], float]) -> None:
    """输出用于重建 pier 材料骨架的重力初始轴力和平均压应力。

    参数：
        path：输出 CSV 路径。
        model：重力预分析采用的 IFC 全墙体模型。
        axial_force_by_pier_N：以“墙轴 id、pier id”为键的重力初始轴压力。
    """
    with path.open("w", newline="", encoding="utf-8-sig") as file:
        writer = csv.writer(file)
        writer.writerow(("wall_axis_id", "pier_id", "storey_id", "element_tag", "width_mm", "thickness_mm", "axial_force_N", "average_compressive_stress_MPa"))
        for wall_axis_id, wall_model in model.wall_models.items():
            pier_by_id = {pier.id: pier for pier in wall_model.layout.piers}
            for pier_id, element_tag in wall_model.pier_element_tags.items():
                pier = pier_by_id[pier_id]
                axial_force_N = axial_force_by_pier_N[(wall_axis_id, pier_id)]
                thickness_mm = pier_thickness_mm(wall_model.layout.wall, pier)
                average_stress_MPa = axial_force_N / (pier.width_mm * thickness_mm)
                writer.writerow((wall_axis_id, pier_id, pier.storey_id, element_tag, pier.width_mm, thickness_mm, axial_force_N, average_stress_MPa))


def write_pushover_results(path: Path, result: PushoverResult) -> None:
    """把一个方向的推覆曲线写入 CSV。

    参数：
        path：输出 CSV 路径。
        result：推覆分析结果。
    """
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="", encoding="utf-8-sig") as file:
        writer = csv.writer(file)
        floor_displacement_columns = tuple(f"floor_{index}_displacement_mm" for index in range(1, len(result.storey_names) + 1))
        interstory_drift_columns = tuple(f"storey_{index}_drift_ratio" for index in range(1, len(result.storey_names) + 1))
        writer.writerow(("step", "roof_displacement_mm", "base_shear_N", "load_factor", "step_size_mm", "iterations", "retry_count", "algorithm", *floor_displacement_columns, *interstory_drift_columns, "maximum_interstory_drift_ratio", "critical_storey", "converged_to_target"))
        for point in result.points:
            writer.writerow((point.step, point.roof_displacement_mm, point.base_shear_N, point.load_factor, point.step_size_mm, point.iterations, point.retry_count, point.algorithm, *point.floor_displacements_mm, *point.interstory_drift_ratios, point.maximum_interstory_drift_ratio, point.critical_storey, result.converged_to_target))


def write_cyclic_pushover_results(path: Path, result: CyclicPushoverResult) -> None:
    """把一个方向往复推覆的完整收敛路径写入 CSV。

    参数：
        path：输出 CSV 路径。
        result：往复推覆结果。
    """
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="", encoding="utf-8-sig") as file:
        writer = csv.writer(file)
        writer.writerow(("step", "target_index", "drift_level_percent", "cycle", "branch", "target_displacement_mm", "target_reached", "roof_displacement_mm", "roof_drift_percent", "base_shear_N", "load_factor", "step_size_mm", "iterations", "retry_count", "algorithm", "analysis_converged"))
        for point in result.points:
            writer.writerow((point.step, point.target_index, point.drift_level_percent, point.cycle, point.branch, point.target_displacement_mm, point.target_reached, point.roof_displacement_mm, point.roof_drift_percent, point.base_shear_N, point.load_factor, point.step_size_mm, point.iterations, point.retry_count, point.algorithm, result.converged_to_target))


def write_y_cyclic_pushover_results(path: Path, result: CyclicPushoverResult) -> None:
    """兼容旧接口：写出 Y 向往复推覆结果。"""
    write_cyclic_pushover_results(path, result)


def plot_cyclic_pushover_result(path_stem: Path, result: CyclicPushoverResult, direction: str) -> Path:
    """绘制指定方向的屋顶位移—基底剪力滞回曲线，并输出 PDF。

    参数：
        path_stem：不带扩展名的图片输出路径。
        result：往复推覆结果。
        direction：分析方向，取 ``X`` 或 ``Y``。
    """
    path_stem.parent.mkdir(parents=True, exist_ok=True)
    displacements_mm = [point.roof_displacement_mm for point in result.points]
    base_shears_kN = [point.base_shear_N / 1000.0 for point in result.points]
    with plt.rc_context({"font.family": "Calibri", "font.size": 10}):
        figure, axis = plt.subplots(figsize=(7.5 / 2.54, 6.0 / 2.54))
        curve_color = "#81B3A9" if direction.upper() == "X" else "#7A70B5"
        axis.plot(displacements_mm, base_shears_kN, color=curve_color, linewidth=1.2)
        axis.set_xlabel("Roof displacement (mm)")
        axis.set_ylabel("Base shear (kN)")
        axis.axhline(0.0, color="#666666", linewidth=0.6)
        axis.axvline(0.0, color="#666666", linewidth=0.6)
        axis.grid(True, which="major", color="#D9D9D9", linewidth=0.5, alpha=0.7)
        for spine in axis.spines.values():
            spine.set_visible(True)
        axis.tick_params(direction="in", top=True, right=True, labelsize=10)
        figure.tight_layout()
        pdf_path = path_stem.with_suffix(".pdf")
        figure.savefig(pdf_path, bbox_inches="tight")
        plt.close(figure)
    return pdf_path


def plot_y_cyclic_pushover_result(path_stem: Path, result: CyclicPushoverResult) -> Path:
    """兼容旧接口：绘制 Y 向屋顶位移—基底剪力滞回曲线。"""
    return plot_cyclic_pushover_result(path_stem, result, "Y")


def plot_pushover_results(path_stem: Path, results: tuple[PushoverResult, ...]) -> Path:
    """绘制双向屋顶位移—基底剪力曲线，并输出 PDF。

    参数：
        path_stem：不带扩展名的图片输出路径。
        results：需要绘制的 X、Y 向推覆结果。
    """
    if not results:
        raise ValueError("至少需要一个方向的推覆结果")
    path_stem.parent.mkdir(parents=True, exist_ok=True)
    plt.rcParams.update({"font.family": "Calibri", "font.size": 10.0, "axes.linewidth": 0.8})
    styles = {"X": ("#0072B2", "-", "o"), "Y": ("#D55E00", "--", "s")}
    figure, axis = plt.subplots(figsize=(7.5 / 2.54, 6.0 / 2.54))
    for result in results:
        color, line_style, marker = styles[result.direction]
        displacements_mm = [point.roof_displacement_mm for point in result.points]
        base_shears_kN = [point.base_shear_N / 1000.0 for point in result.points]
        status = "target reached" if result.converged_to_target else f"stopped at {displacements_mm[-1]:.2f} mm"
        axis.plot(displacements_mm, base_shears_kN, color=color, linestyle=line_style, marker=marker, linewidth=1.8, markersize=4.5, label=f"{result.direction} direction ({status})")
        if not result.converged_to_target and len(result.points) > 1:
            # 空心菱形标出切线失稳或最小步长以下的最后收敛点，不对未收敛区间进行外推。
            axis.scatter(displacements_mm[-1], base_shears_kN[-1], s=58, facecolors="white", edgecolors=color, marker="D", linewidths=1.4, zorder=4)
    axis.set_xlabel("Roof displacement (mm)")
    axis.set_ylabel("Base shear (kN)")
    axis.axhline(0.0, color="#666666", linewidth=0.7)
    axis.axvline(0.0, color="#666666", linewidth=0.7)
    axis.grid(True, which="major", color="#D9D9D9", linewidth=0.6, alpha=0.7)
    for spine in axis.spines.values():
        spine.set_visible(True)
    axis.legend(frameon=False, fontsize=10)
    axis.tick_params(direction="in", top=True, right=True, labelsize=10)
    figure.tight_layout()
    pdf_path = path_stem.with_suffix(".pdf")
    figure.savefig(pdf_path, bbox_inches="tight")
    plt.close(figure)
    return pdf_path


def main() -> None:
    """建立独立模型并依次执行模态、可选单调和可选往复推覆分析。"""
    config = default_analysis_config()
    config.output_dir.mkdir(parents=True, exist_ok=True)

    if config.write_opensees_log:
        # 把 OpenSees 的警告/错误流写入文件，便于事后排查单元内部求解失败（含 MasonryMacro 诊断输出）。
        ops.logFile((config.output_dir / "opensees_warnings.log").as_posix(), "-noEcho")

    # 先用统一参考压应力建立预分析模型；重力平衡后的实际 pier 轴力用于重建正式材料骨架。
    axial_force_by_pier_N: dict[tuple[str, str], float] | None = None
    if config.initialize_pier_capacity_from_gravity:
        initialization_model = build_analysis_model(config)
        initialization_gravity_result = run_gravity_analysis(initialization_model, config, pattern_tag=90)
        write_gravity_result(config.output_dir / "gravity_initialization_results.csv", initialization_gravity_result)
        if initialization_gravity_result.return_code != 0:
            raise RuntimeError("pier 初始轴力预分析的重力计算失败，停止后续分析")
        gravity_axial_forces_N = extract_gravity_pier_axial_forces_N(initialization_model)
        axial_force_by_pier_N = distribute_pier_axial_forces_with_uniform_storey_stress(initialization_model, gravity_axial_forces_N)
        write_gravity_pier_axial_forces(config.output_dir / "gravity_initial_pier_axial_forces.csv", initialization_model, axial_force_by_pier_N)
        print(f"已按各层总重力和 pier 截面面积分配 {len(axial_force_by_pier_N)} 个初始轴力；同层 pier 压应力相同")

    # 模态分析始终执行，并使用未经历静力加载和损伤的独立模型。
    modal_model = build_analysis_model(config, axial_force_by_pier_N)
    modal_results = run_modal_analysis(modal_model, config)
    write_modal_results(config.output_dir / "modal_results.csv", modal_model, modal_results)

    # 仅对启用的方向分别重建模型，避免两个方向相互继承非线性状态。
    monotonic_directions = tuple(direction for direction, enabled in (("X", config.run_monotonic_pushover_x), ("Y", config.run_monotonic_pushover_y)) if enabled)
    monotonic_results: list[PushoverResult] = []
    for direction_index, direction in enumerate(monotonic_directions):
        analysis_model = build_analysis_model(config, axial_force_by_pier_N, fix_diaphragm_vertical_rotation=config.restrain_pushover_diaphragm_rotation)
        gravity_pvd_stem = config.output_dir / f"gravity_{direction.lower()}" if config.output_pvd else None
        gravity_result = run_gravity_analysis(analysis_model, config, pattern_tag=100 + 10 * direction_index, pvd_stem=gravity_pvd_stem)
        write_gravity_result(config.output_dir / f"gravity_results_{direction.lower()}.csv", gravity_result)
        if gravity_result.return_code != 0:
            raise RuntimeError(f"{direction} 向模型的重力分析失败，停止单调推覆")
        pushover_pvd_stem = config.output_dir / f"pushover_{direction.lower()}" if config.output_pvd else None
        pushover_result = run_pushover_analysis(analysis_model, config, direction, pattern_tag=200 + direction_index, pvd_stem=pushover_pvd_stem)
        write_pushover_results(config.output_dir / f"pushover_{direction.lower()}.csv", pushover_result)
        monotonic_results.append(pushover_result)
    if monotonic_results:
        pdf_path = plot_pushover_results(config.figure_output_dir / "building_monotonic_pushover", tuple(monotonic_results))
        print(f"单调推覆力—位移曲线已写入：{pdf_path}")

    # X、Y 向往复推覆分别使用新的重力平衡模型，不继承其他方向或单调推覆造成的损伤和残余位移。
    cyclic_directions = tuple(direction for direction, enabled in (("X", config.run_cyclic_pushover_x), ("Y", config.run_cyclic_pushover_y)) if enabled)
    for direction_index, direction in enumerate(cyclic_directions):
        direction_lower = direction.lower()
        cyclic_model = build_analysis_model(config, axial_force_by_pier_N, fix_diaphragm_vertical_rotation=config.restrain_pushover_diaphragm_rotation)
        gravity_pvd_stem = config.output_dir / f"gravity_{direction_lower}_cyclic" if config.output_pvd else None
        gravity_result = run_gravity_analysis(cyclic_model, config, pattern_tag=300 + 10 * direction_index, pvd_stem=gravity_pvd_stem)
        gravity_csv_path = config.output_dir / f"gravity_results_{direction_lower}_cyclic.csv"
        write_gravity_result(gravity_csv_path, gravity_result)
        if gravity_result.return_code != 0:
            raise RuntimeError(f"{direction} 向往复模型的重力分析失败，停止该方向往复推覆")
        cyclic_pvd_stem = config.output_dir / f"cyclic_pushover_{direction_lower}" if config.output_pvd else None
        cyclic_result = run_cyclic_pushover_analysis(cyclic_model, config, direction, pattern_tag=400 + direction_index, pvd_stem=cyclic_pvd_stem)
        cyclic_csv_path = config.output_dir / f"cyclic_pushover_{direction_lower}.csv"
        write_cyclic_pushover_results(cyclic_csv_path, cyclic_result)
        pdf_path = plot_cyclic_pushover_result(config.figure_output_dir / f"building_cyclic_pushover_{direction_lower}", cyclic_result, direction)
        print(f"{direction} 向往复推覆 CSV 已写入：{cyclic_csv_path}")
        print(f"{direction} 向滞回曲线已写入：{pdf_path}")

    print(f"分析结果已写入：{config.output_dir}")
    if config.write_opensees_log:
        print(f"OpenSees 警告日志：{config.output_dir / 'opensees_warnings.log'}")


if __name__ == "__main__":
    main()
