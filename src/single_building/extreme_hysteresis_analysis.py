"""统一测试砌体单轴材料与二维、三维宏单元的极端滞回响应并绘图。

使用流程：直接运行本文件；程序依次完成材料极端往复测试、单宏单元单调与往复测试，最后根据本次结果绘制 PDF。
输入：本文件 ``main`` 中的运行开关、材料离散精度和 ``SolverSettings`` 自适应求解参数。
输出：``results/single_building/validation/extreme_hysteresis_analysis`` 中的 CSV 与日志，以及 ``figures/validation`` 中的验证图。
"""

from __future__ import annotations

import csv
import math
import random
from dataclasses import dataclass
from math import isfinite
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import openseespy.opensees as ops

from single_building import rinaldin_spring_parameters as rsp
from single_building.component_builder import DEFAULT_FLEXURAL_POST_ULTIMATE_STIFFNESS_NMM_PER_RAD, create_pier_coupled_element, create_spandrel_coupled_element


PROJECT_ROOT = Path(__file__).resolve().parents[2]
RESULT_DIRECTORY = PROJECT_ROOT / "results" / "single_building" / "validation" / "extreme_hysteresis_analysis"
FIGURE_DIRECTORY = PROJECT_ROOT / "figures" / "validation"
MATERIAL_COLOR = "#F1766D"
ELEMENT_2D_COLOR = "#7A70B5"
ELEMENT_3D_COLOR = "#81B3A9"

# Rinaldin 等（2016）第 3.1 节 HW pier 试件参数。
PIER_ELASTIC_MODULUS_MPA = 1900.0
PIER_SHEAR_MODULUS_MPA = 570.0
PIER_COMPRESSIVE_STRENGTH_MPA = 6.3
PIER_COHESION_MPA = 0.17
PIER_DIAGONAL_TENSILE_STRENGTH_MPA = 0.345
PIER_FRICTION_COEFFICIENT = 0.4
PIER_WIDTH_MM = 1000.0
PIER_HEIGHT_MM = 2000.0
PIER_THICKNESS_MM = 250.0
PIER_AXIAL_FORCE_N = 150_000.0

# Rinaldin 等（2016）第 3.1 节 spandrel 试件参数。
SPANDREL_ELASTIC_MODULUS_MPA = 4820.0
SPANDREL_SHEAR_MODULUS_MPA = 1870.0
SPANDREL_COHESION_MPA = 0.19
SPANDREL_DIAGONAL_TENSILE_STRENGTH_MPA = 0.18
SPANDREL_LENGTH_MM = 1000.0
SPANDREL_DEPTH_MM = 1000.0
SPANDREL_THICKNESS_MM = 380.0
SPANDREL_BRICK_COURSE_HEIGHT_MM = 75.0
SPANDREL_EFFECTIVE_INTERLOCKING_LENGTH_MM = 250.0
SPANDREL_ADJACENT_PIER_VERTICAL_STRESS_MPA = 0.20

# 随机方向滞回测试：固定种子保证可复现；幅值按对数均匀分布以覆盖小循环与大循环的随机交错。
RANDOM_SEEDS = (20260923, 20260924)
RANDOM_HALF_CYCLE_COUNT = 60
RANDOM_MINIMUM_RATIO = 0.05
RANDOM_MAXIMUM_RATIO = 10.0
RANDOM_ZERO_PROBABILITY = 0.25
RANDOM_STEPS_PER_ULTIMATE = 200

# 随机方向滞回测试：单宏单元的幅值以构件长度的弦位移角表示。
RANDOM_ELEMENT_SEEDS = (20260923,)
RANDOM_ELEMENT_HALF_CYCLE_COUNT = 24
RANDOM_ELEMENT_MINIMUM_RATIO = 0.002
RANDOM_ELEMENT_MAXIMUM_RATIO = 0.20

# 小范围抖动测试：在每个基准水平附近叠加随机方向的小幅往复，检验状态机在频繁微小反转下的稳定性。
JITTER_SEEDS = (20260923,)
JITTER_LEVEL_RATIOS = (0.5, 1.0, 2.0, 5.0)
JITTER_OFFSET_RATIO = 0.05
JITTER_CYCLE_COUNT = 20
JITTER_STEPS_PER_ULTIMATE = 200

# 小范围抖动测试：单宏单元的基准幅值以构件长度的弦位移角表示。
JITTER_ELEMENT_SEEDS = (20260923,)
JITTER_ELEMENT_LEVEL_RATIOS = (0.002, 0.005, 0.010)
JITTER_ELEMENT_OFFSET_RATIO = 0.05
JITTER_ELEMENT_CYCLE_COUNT = 20

# 变轴力滞回测试：每个阶段先让侧向位移回零，再按倍率改变轴力，然后完成一圈侧向循环；
# 同一轴力序列分别在打开与关闭 axial_force_interaction 时各跑一遍，用于对比实时骨架更新的影响。
AXIAL_INTERACTION_DRIFT_RATIOS = (0.005, 0.010, 0.020, 0.050, 0.100)
AXIAL_INTERACTION_MULTIPLIERS = (1.0, 0.75, 0.5, 0.75, 1.0)
AXIAL_INTERACTION_COLORS = ("#4C72B0", "#DD8452", "#55A868", "#C44E52", "#8172B3")

# 材料极端滞回图四个面板的定义：名称、子图标签、横纵坐标名称与缩放系数。
MATERIAL_PANELS = (
    ("pier_bending", "(a) Pier flexural material", "Rotation (rad)", "Moment (kN m)", 1.0, 1.0e-6),
    ("pier_shear", "(b) Pier shear material", "Shear deformation (mm)", "Shear force (kN)", 1.0, 1.0e-3),
    ("spandrel_bending", "(c) Spandrel flexural material", "Rotation (rad)", "Moment (kN m)", 1.0, 1.0e-6),
    ("spandrel_shear", "(d) Spandrel shear material", "Shear deformation (mm)", "Shear force (kN)", 1.0, 1.0e-3),
)


@dataclass(frozen=True)
class MaterialCase:
    """保存一个单轴材料测试工况。

    参数：
        name：工况名称。
        material_type：OpenSees 单轴材料类型。
        arguments：材料 tag 后的构造参数。
        initial_stiffness：材料初始刚度。
        nominal_capacity：用于归一化的名义承载力。
        ultimate_deformation：定义循环幅值的参考极限变形。
    """

    name: str
    material_type: str
    arguments: tuple[float, ...]
    initial_stiffness: float
    nominal_capacity: float
    ultimate_deformation: float


@dataclass(frozen=True)
class MaterialPoint:
    """保存单轴材料历史中的一个试算点。

    参数：
        step：累计步号。
        target_index：目标点序号。
        target_deformation：当前分段目标变形。
        deformation：材料变形。
        stress：恢复力或弯矩。
        tangent：切线刚度。
    """

    step: int
    target_index: int
    target_deformation: float
    deformation: float
    stress: float
    tangent: float


@dataclass(frozen=True)
class SolverSettings:
    """保存单宏单元位移控制分析参数。

    参数：
        initial_step_mm：每段开始采用的位移步长绝对值。
        maximum_step_mm：收敛后允许增长到的最大步长绝对值。
        minimum_step_mm：全部算法失败后允许减半到的最小步长绝对值。
        step_growth_factor：任一算法收敛后下一步的放大系数。
        displacement_tolerance_mm：位移增量范数收敛容差。
        maximum_iterations：每次试步的最大全局迭代次数。
        algorithms：同一试步依次尝试的算法。
    """

    initial_step_mm: float = 0.005
    maximum_step_mm: float = 0.05
    minimum_step_mm: float = 1.0e-6
    step_growth_factor: float = 2.0
    displacement_tolerance_mm: float = 1.0e-6
    maximum_iterations: int = 100
    algorithms: tuple[str, ...] = ("Newton", "NewtonLineSearch", "KrylovNewton")


@dataclass(frozen=True)
class ElementResult:
    """保存一个单宏单元工况的收敛性汇总。

    参数：
        name：工况名称。
        completed：是否完成全部目标。
        completed_targets：已完成目标数。
        total_targets：总目标数。
        converged_steps：成功提交步数。
        failed_attempts：失败试步次数。
        last_drift_ratio：结束时弦位移角。
        minimum_converged_step_mm：成功提交的最小步长。
        maximum_iterations_used：成功试步的最大迭代次数。
        maximum_absolute_force_N：最大绝对横向力。
    """

    name: str
    completed: bool
    completed_targets: int
    total_targets: int
    converged_steps: int
    failed_attempts: int
    last_drift_ratio: float
    minimum_converged_step_mm: float
    maximum_iterations_used: int
    maximum_absolute_force_N: float


def _material_cases() -> tuple[MaterialCase, ...]:
    """按照 Rinaldin 等（2016）第 3.1 节试件参数生成四种材料工况。"""
    pier_flexural_stiffness = rsp.pier_flexural_stiffness_Nmm_per_rad(PIER_ELASTIC_MODULUS_MPA, PIER_WIDTH_MM, PIER_THICKNESS_MM, PIER_HEIGHT_MM)
    pier_moment_capacity = rsp.pier_moment_capacity_Nmm(PIER_AXIAL_FORCE_N, PIER_WIDTH_MM, PIER_THICKNESS_MM, PIER_COMPRESSIVE_STRENGTH_MPA)
    pier_shear_stiffness = rsp.pier_shear_stiffness_N_per_mm(PIER_SHEAR_MODULUS_MPA, PIER_WIDTH_MM, PIER_THICKNESS_MM, PIER_HEIGHT_MM)
    pier_shear_capacity = min(rsp.pier_sliding_capacity_N(PIER_AXIAL_FORCE_N, PIER_WIDTH_MM, PIER_THICKNESS_MM, PIER_COHESION_MPA, PIER_HEIGHT_MM / 2.0, PIER_FRICTION_COEFFICIENT), rsp.pier_diagonal_capacity_N(PIER_AXIAL_FORCE_N, PIER_WIDTH_MM, PIER_THICKNESS_MM, PIER_HEIGHT_MM, PIER_DIAGONAL_TENSILE_STRENGTH_MPA))
    pier_shear_ultimate = rsp.pier_shear_ultimate_deformation_mm(PIER_HEIGHT_MM)
    spandrel_flexural_stiffness = rsp.spandrel_flexural_stiffness_Nmm_per_rad(SPANDREL_ELASTIC_MODULUS_MPA, SPANDREL_LENGTH_MM, SPANDREL_DEPTH_MM, SPANDREL_THICKNESS_MM)
    spandrel_moment_capacity = rsp.spandrel_moment_capacity_Nmm(SPANDREL_COHESION_MPA, SPANDREL_DEPTH_MM, SPANDREL_THICKNESS_MM, SPANDREL_BRICK_COURSE_HEIGHT_MM, SPANDREL_EFFECTIVE_INTERLOCKING_LENGTH_MM, SPANDREL_ADJACENT_PIER_VERTICAL_STRESS_MPA)
    spandrel_shear_stiffness = rsp.spandrel_shear_stiffness_N_per_mm(SPANDREL_SHEAR_MODULUS_MPA, SPANDREL_LENGTH_MM, SPANDREL_DEPTH_MM, SPANDREL_THICKNESS_MM)
    spandrel_shear_capacity = rsp.spandrel_shear_capacity_N(SPANDREL_COHESION_MPA, SPANDREL_LENGTH_MM, SPANDREL_DEPTH_MM, SPANDREL_THICKNESS_MM, diagonal_tensile_strength_MPa=SPANDREL_DIAGONAL_TENSILE_STRENGTH_MPA)
    spandrel_shear_ultimate = rsp.spandrel_shear_ultimate_deformation_mm(SPANDREL_LENGTH_MM)

    bending_arguments = lambda stiffness, capacity, alpha_1, gamma_2: (stiffness, capacity, rsp.DEFAULT_FLEXURAL_MAXIMUM_ROTATION_RAD, rsp.DEFAULT_FLEXURAL_ULTIMATE_ROTATION_RAD, rsp.FLEXURAL_CRACKING_MOMENT_RATIO, alpha_1, rsp.DEFAULT_FLEXURAL_CD, rsp.DEFAULT_FLEXURAL_GAMMA_1, gamma_2, DEFAULT_FLEXURAL_POST_ULTIMATE_STIFFNESS_NMM_PER_RAD)
    shear_arguments = lambda stiffness, capacity, ultimate: (stiffness, capacity, ultimate, rsp.TRILINEAR_YIELD_STRENGTH_RATIO, rsp.TRILINEAR_RESIDUAL_STRENGTH_RATIO, rsp.TRILINEAR_PEAK_DEFORMATION_RATIO, rsp.TRILINEAR_STIFFNESS_DEGRADATION_ALPHA, rsp.TRILINEAR_UNLOADING_FORCE_RATIO_GAMMA, rsp.TRILINEAR_STRENGTH_DEGRADATION_BETA)
    return (
        MaterialCase("pier_bending", "MasonryBendingMat", bending_arguments(pier_flexural_stiffness, pier_moment_capacity, rsp.SECTION31_HW_FLEXURAL_ALPHA_1, rsp.SECTION31_HW_FLEXURAL_GAMMA_2), pier_flexural_stiffness, pier_moment_capacity, rsp.DEFAULT_FLEXURAL_ULTIMATE_ROTATION_RAD),
        MaterialCase("pier_shear", "MasonryShearMat", shear_arguments(pier_shear_stiffness, pier_shear_capacity, pier_shear_ultimate), pier_shear_stiffness, pier_shear_capacity, pier_shear_ultimate),
        MaterialCase("spandrel_bending", "MasonryShearMat", shear_arguments(spandrel_flexural_stiffness, spandrel_moment_capacity, rsp.DEFAULT_FLEXURAL_MAXIMUM_ROTATION_RAD), spandrel_flexural_stiffness, spandrel_moment_capacity, rsp.DEFAULT_FLEXURAL_MAXIMUM_ROTATION_RAD),
        MaterialCase("spandrel_shear", "MasonryShearMat", shear_arguments(spandrel_shear_stiffness, spandrel_shear_capacity, spandrel_shear_ultimate), spandrel_shear_stiffness, spandrel_shear_capacity, spandrel_shear_ultimate),
    )


def _material_targets(ultimate_deformation: float) -> tuple[float, ...]:
    """生成最大达到十倍参考极限变形的对称循环目标。

    参数：
        ultimate_deformation：材料参考极限变形。
    """
    targets: list[float] = []
    for ratio in (0.5, 1.0, 2.0, 5.0, 10.0):
        amplitude = ratio * ultimate_deformation
        targets.extend((amplitude, 0.0, -amplitude, 0.0))
    return tuple(targets)


def _random_cyclic_targets(reference_deformation: float, *, seed: int, half_cycle_count: int, minimum_ratio: float, maximum_ratio: float, zero_probability: float) -> tuple[float, ...]:
    """生成随机方向、随机幅值与随机落脚点的往复目标序列。

    每个半步以对数均匀分布抽取幅值（使大、小循环随机交错），并以等概率取正负方向；
    再以 ``zero_probability`` 的概率插入回零目标以触发完整卸载。
    得到的历史既不单调、不对称，也不按幅值递增，用于检验状态机与退化规则的鲁棒性。

    参数：
        reference_deformation：幅值参考变形，材料取极限变形、单元取构件长度。
        seed：随机种子；固定后同一种子的历史可复现。
        half_cycle_count：半步（半个循环）数量。
        minimum_ratio：幅值下限相对参考变形。
        maximum_ratio：幅值上限相对参考变形。
        zero_probability：插入回零目标的概率。
    """
    generator = random.Random(seed)
    log_lower = math.log(minimum_ratio)
    log_upper = math.log(maximum_ratio)
    targets: list[float] = []
    for _ in range(half_cycle_count):
        if generator.random() < zero_probability:
            targets.append(0.0)
            continue
        amplitude = reference_deformation * math.exp(generator.uniform(log_lower, log_upper))
        targets.append(amplitude if generator.random() < 0.5 else -amplitude)
    return tuple(targets)


def _jitter_targets(reference_deformation: float, *, seed: int, level_ratios: tuple[float, ...], offset_ratio: float, cycle_count: int, zero_probability: float = 0.0) -> tuple[float, ...]:
    """生成"逐级加载 + 小范围随机方向抖动"的往复目标序列。

    在每个基准幅值（正、负两个方向）处，先加载到该幅值，再叠加 ``cycle_count`` 次小幅往复：
    每次偏移取随机方向、幅值为当前基准幅值的 ``offset_ratio`` 以内；抖动结束后回到基准幅值，
    卸载到零后进入下一个水平。用于检验材料与单元在频繁微小反转下的状态机稳定性
    （是否出现虚假硬化、刚度跳变或残余漂移）。

    参数：
        reference_deformation：幅值参考变形，材料取极限变形、单元取构件长度。
        seed：随机种子；固定后同一种子的历史可复现。
        level_ratios：各基准幅值相对参考变形。
        offset_ratio：抖动幅值相对当前基准幅值的上限比例。
        cycle_count：每个基准水平、每个方向的抖动往复次数。
        zero_probability：每次抖动偏移额外回零的概率，用于叠加更深的卸载。
    """
    generator = random.Random(seed)
    targets: list[float] = []
    for ratio in level_ratios:
        for sign in (1.0, -1.0):
            base = sign * ratio * reference_deformation
            targets.append(base)
            for _ in range(cycle_count):
                if zero_probability > 0.0 and generator.random() < zero_probability:
                    targets.append(0.0)
                    continue
                offset = abs(base) * offset_ratio * generator.uniform(0.2, 1.0)
                targets.append(base + (offset if generator.random() < 0.5 else -offset))
            targets.append(base)
        targets.append(0.0)
    return tuple(targets)


def _run_material_targets(case: MaterialCase, targets: tuple[float, ...], steps_per_ultimate: int) -> tuple[list[MaterialPoint], list[MaterialPoint]]:
    """按给定目标序列逐点提交一个材料的加载历史。

    参数：
        case：材料工况。
        targets：目标变形序列。
        steps_per_ultimate：每个参考极限变形的等分步数。
    """
    ops.wipe()
    ops.uniaxialMaterial(case.material_type, 1, *case.arguments)
    ops.testUniaxialMaterial(1)
    maximum_increment = case.ultimate_deformation / steps_per_ultimate
    history = [MaterialPoint(0, 0, 0.0, 0.0, float(ops.getStress()), float(ops.getTangent()))]
    target_points: list[MaterialPoint] = []
    for target_index, target in enumerate(targets, start=1):
        start = history[-1].deformation
        increment_count = max(1, round(abs(target - start) / maximum_increment))
        for local_step in range(1, increment_count + 1):
            deformation = start + (target - start) * local_step / increment_count
            ops.setStrain(deformation)
            history.append(MaterialPoint(len(history), target_index, target, deformation, float(ops.getStress()), float(ops.getTangent())))
        target_points.append(history[-1])
    return history, target_points


def _run_material_history(case: MaterialCase, steps_per_ultimate: int) -> tuple[list[MaterialPoint], list[MaterialPoint]]:
    """逐点提交一个材料的对称递增幅值极端往复历史。

    参数：
        case：材料工况。
        steps_per_ultimate：每个参考极限变形的等分步数。
    """
    return _run_material_targets(case, _material_targets(case.ultimate_deformation), steps_per_ultimate)


def _write_material_history(path: Path, history: list[MaterialPoint]) -> None:
    """输出单轴材料完整历史。

    参数：
        path：CSV 输出路径。
        history：材料状态序列。
    """
    with path.open("w", newline="", encoding="utf-8-sig") as file:
        writer = csv.writer(file)
        writer.writerow(("step", "target_index", "target_deformation", "deformation", "stress", "tangent"))
        writer.writerows((point.step, point.target_index, point.target_deformation, point.deformation, point.stress, point.tangent) for point in history)


def run_material_tests(steps_per_ultimate: int = 1000, fine_steps_per_ultimate: int = 1000) -> None:
    """执行四种单轴材料测试并输出步长敏感性汇总。

    参数：
        steps_per_ultimate：保存完整曲线时每个参考极限变形的步数。
        fine_steps_per_ultimate：步长敏感性对照曲线的步数。
    """
    summary_rows: list[tuple[object, ...]] = []
    target_rows: list[tuple[object, ...]] = []
    for case in _material_cases():
        coarse_history, coarse_targets = _run_material_history(case, steps_per_ultimate)
        _, fine_targets = _run_material_history(case, fine_steps_per_ultimate)
        _write_material_history(RESULT_DIRECTORY / f"material_{case.name}.csv", coarse_history)
        finite = all(isfinite(point.stress) and isfinite(point.tangent) for point in coarse_history)
        maximum_stress_ratio = max(abs(point.stress) for point in coarse_history) / case.nominal_capacity
        maximum_tangent_ratio = max(abs(point.tangent) for point in coarse_history) / case.initial_stiffness
        maximum_target_difference_ratio = max(abs(coarse.stress - fine.stress) for coarse, fine in zip(coarse_targets, fine_targets)) / case.nominal_capacity
        summary_rows.append((case.name, finite, maximum_stress_ratio, maximum_tangent_ratio, maximum_target_difference_ratio))
        target_rows.extend((case.name, case.material_type, coarse.target_index, coarse.target_deformation, coarse.stress, fine.stress, abs(coarse.stress - fine.stress) / case.nominal_capacity) for coarse, fine in zip(coarse_targets, fine_targets))
        print(f"  {case.name}: finite={finite}, max |F|/capacity={maximum_stress_ratio:.4g}, coarse-fine difference={maximum_target_difference_ratio:.4g}")
    _write_table(RESULT_DIRECTORY / "material_summary.csv", ("case", "all_finite", "maximum_absolute_stress_ratio", "maximum_absolute_tangent_ratio", "maximum_coarse_fine_target_difference_ratio"), summary_rows)
    _write_table(RESULT_DIRECTORY / "material_target_responses.csv", ("case", "material_type", "target_index", "target_deformation", "coarse_stress", "fine_stress", "normalized_difference"), target_rows)


def run_material_random_tests(seeds: tuple[int, ...] = RANDOM_SEEDS, steps_per_ultimate: int = RANDOM_STEPS_PER_ULTIMATE) -> None:
    """执行四种单轴材料的随机方向滞回测试并输出多随机种子鲁棒性汇总。

    每个种子用随机幅值、随机方向与随机回零目标驱动材料，检查响应是否始终有限、
    是否被承载力与初始刚度合理界定，并记录归一化耗能以核对随机历史下耗能的稳定性。

    参数：
        seeds：随机种子序列；每个种子生成一条随机历史。
        steps_per_ultimate：每个参考极限变形的等分步数。
    """
    summary_rows: list[tuple[object, ...]] = []
    for case in _material_cases():
        for seed in seeds:
            targets = _random_cyclic_targets(case.ultimate_deformation, seed=seed, half_cycle_count=RANDOM_HALF_CYCLE_COUNT, minimum_ratio=RANDOM_MINIMUM_RATIO, maximum_ratio=RANDOM_MAXIMUM_RATIO, zero_probability=RANDOM_ZERO_PROBABILITY)
            history, _ = _run_material_targets(case, targets, steps_per_ultimate)
            _write_material_history(RESULT_DIRECTORY / f"material_{case.name}_random_seed{seed}.csv", history)
            finite = all(isfinite(point.stress) and isfinite(point.tangent) for point in history)
            maximum_stress_ratio = max(abs(point.stress) for point in history) / case.nominal_capacity
            maximum_tangent_ratio = max(abs(point.tangent) for point in history) / case.initial_stiffness
            dissipated_energy = abs(sum(0.5 * (history[index - 1].stress + history[index].stress) * (history[index].deformation - history[index - 1].deformation) for index in range(1, len(history))))
            normalized_energy = dissipated_energy / (case.nominal_capacity * case.ultimate_deformation)
            summary_rows.append((case.name, seed, finite, maximum_stress_ratio, maximum_tangent_ratio, normalized_energy))
            print(f"  {case.name} seed={seed}: finite={finite}, max |F|/capacity={maximum_stress_ratio:.4g}, normalized energy={normalized_energy:.4g}")
    _write_table(RESULT_DIRECTORY / "material_random_summary.csv", ("case", "seed", "all_finite", "maximum_absolute_stress_ratio", "maximum_absolute_tangent_ratio", "normalized_dissipated_energy"), summary_rows)


def run_material_jitter_tests(seeds: tuple[int, ...] = JITTER_SEEDS, steps_per_ultimate: int = JITTER_STEPS_PER_ULTIMATE) -> None:
    """执行四种单轴材料的小范围抖动测试并输出稳定性汇总。

    在每个基准水平附近叠加随机方向的小幅往复，检查响应是否始终有限、切线是否被初始刚度界定，
    并记录回零目标处的残余应力比（漂移指标）与归一化耗能。

    参数：
        seeds：随机种子序列。
        steps_per_ultimate：每个参考极限变形的等分步数。
    """
    summary_rows: list[tuple[object, ...]] = []
    for case in _material_cases():
        for seed in seeds:
            targets = _jitter_targets(case.ultimate_deformation, seed=seed, level_ratios=JITTER_LEVEL_RATIOS, offset_ratio=JITTER_OFFSET_RATIO, cycle_count=JITTER_CYCLE_COUNT)
            history, _ = _run_material_targets(case, targets, steps_per_ultimate)
            _write_material_history(RESULT_DIRECTORY / f"material_{case.name}_jitter_seed{seed}.csv", history)
            finite = all(isfinite(point.stress) and isfinite(point.tangent) for point in history)
            maximum_stress_ratio = max(abs(point.stress) for point in history) / case.nominal_capacity
            maximum_tangent_ratio = max(abs(point.tangent) for point in history) / case.initial_stiffness
            # 漂移指标：回零目标处（变形为零）的残余应力不应显著偏离零。
            residual_stress_ratio = max((abs(point.stress) for point in history if abs(point.deformation) <= 1.0e-12 and point.target_deformation == 0.0), default=0.0) / case.nominal_capacity
            dissipated_energy = abs(sum(0.5 * (history[index - 1].stress + history[index].stress) * (history[index].deformation - history[index - 1].deformation) for index in range(1, len(history))))
            normalized_energy = dissipated_energy / (case.nominal_capacity * case.ultimate_deformation)
            summary_rows.append((case.name, seed, finite, maximum_stress_ratio, maximum_tangent_ratio, residual_stress_ratio, normalized_energy))
            print(f"  {case.name} seed={seed}: finite={finite}, max |F|/capacity={maximum_stress_ratio:.4g}, residual at zero={residual_stress_ratio:.3g}, normalized energy={normalized_energy:.4g}")
    _write_table(RESULT_DIRECTORY / "material_jitter_summary.csv", ("case", "seed", "all_finite", "maximum_absolute_stress_ratio", "maximum_absolute_tangent_ratio", "residual_stress_ratio_at_zero_deformation", "normalized_dissipated_energy"), summary_rows)


def _set_algorithm(name: str) -> None:
    """设置 OpenSees 非线性算法。

    参数：
        name：算法名称。
    """
    if name == "Newton":
        ops.algorithm("Newton")
    elif name == "NewtonLineSearch":
        ops.algorithm("NewtonLineSearch")
    elif name == "KrylovNewton":
        ops.algorithm("KrylovNewton")
    else:
        raise ValueError(f"不支持的算法：{name}")


def _configure_displacement_control(control_node: int, control_dof: int, step_mm: float, algorithm_name: str, settings: SolverSettings) -> None:
    """为一个位移控制试步重建静力分析对象。

    参数：
        control_node：控制节点 tag。
        control_dof：控制自由度。
        step_mm：有符号位移增量。
        algorithm_name：非线性算法名称。
        settings：求解设置。
    """
    ops.wipeAnalysis()
    ops.system("BandGeneral")
    ops.numberer("RCM")
    ops.constraints("Transformation")
    ops.test("NormDispIncr", settings.displacement_tolerance_mm, settings.maximum_iterations, 0)
    _set_algorithm(algorithm_name)
    ops.integrator("DisplacementControl", control_node, control_dof, step_mm)
    ops.analysis("Static")


def _apply_pier_axial_load(top_node: int, axial_dof: int, ndf: int, axial_force_N: float) -> None:
    """在 pier 顶端分十步施加恒定轴压。

    参数：
        top_node：pier 顶端节点 tag。
        axial_dof：轴向自由度编号。
        ndf：节点自由度总数。
        axial_force_N：压力绝对值。
    """
    ops.timeSeries("Linear", 1)
    ops.pattern("Plain", 1, 1)
    load = [0.0] * ndf
    load[axial_dof - 1] = -axial_force_N
    ops.load(top_node, *load)
    ops.system("BandGeneral")
    ops.numberer("RCM")
    ops.constraints("Transformation")
    ops.test("NormDispIncr", 1.0e-10, 50, 0)
    ops.algorithm("Newton")
    ops.integrator("LoadControl", 0.1)
    ops.analysis("Static")
    if ops.analyze(10) != 0:
        raise RuntimeError("单 pier 轴压加载未收敛")
    ops.loadConst("-time", 0.0)


def _lateral_load_vector(member: str, dimension: int) -> tuple[float, ...]:
    """返回构件顶端单位侧向力的节点荷载向量。

    参数：
        member：构件类型，可取 ``pier`` 或 ``spandrel``。
        dimension：空间维数，可取 2 或 3。
    """
    if dimension == 2:
        return (1.0, 0.0, 0.0) if member == "pier" else (0.0, 1.0, 0.0)
    return (1.0, 0.0, 0.0, 0.0, 0.0, 0.0) if member == "pier" else (0.0, 0.0, 1.0, 0.0, 0.0, 0.0)


def _build_macro_model(member: str, dimension: int, *, axial_force_N: float = PIER_AXIAL_FORCE_N, axial_force_interaction: bool = False) -> tuple[int, int, int, float]:
    """建立单个 pier 或 spandrel 的二维或三维模型。

    参数：
        member：构件类型，可取 ``pier`` 或 ``spandrel``。
        dimension：空间维数，可取 2 或 3。
        axial_force_N：pier 顶端初始轴压力；spandrel 忽略该参数。
        axial_force_interaction：是否在分析中按实时轴力更新 pier 弯曲与剪切承载力；spandrel 忽略该参数。

    返回：
        控制节点、控制自由度、固定节点和构件长度。
    """
    if dimension not in (2, 3):
        raise ValueError("dimension 必须为 2 或 3")
    ndf = 3 if dimension == 2 else 6
    length_mm = PIER_HEIGHT_MM if member == "pier" else SPANDREL_LENGTH_MM
    ops.wipe()
    ops.model("basic", "-ndm", dimension, "-ndf", ndf)
    if dimension == 2:
        end_coordinates = (0.0, length_mm) if member == "pier" else (length_mm, 0.0)
        control_dof = 1 if member == "pier" else 2
        axial_dof = 2 if member == "pier" else 1
        wall_normal_vector = None
        lateral_load = _lateral_load_vector(member, dimension)
        top_fixity = (0, 0, 1)
    else:
        end_coordinates = (0.0, 0.0, length_mm) if member == "pier" else (length_mm, 0.0, 0.0)
        control_dof = 1 if member == "pier" else 3
        axial_dof = 3 if member == "pier" else 1
        wall_normal_vector = (0.0, 1.0, 0.0)
        lateral_load = _lateral_load_vector(member, dimension)
        top_fixity = (0, 1, 0, 1, 1, 1)
    ops.node(1, *([0.0] * dimension))
    ops.node(2, *end_coordinates)
    ops.fix(1, *([1] * ndf))
    ops.fix(2, *top_fixity)

    if member == "pier":
        create_pier_coupled_element(1, 2, PIER_ELASTIC_MODULUS_MPA, PIER_SHEAR_MODULUS_MPA, PIER_COMPRESSIVE_STRENGTH_MPA, PIER_COHESION_MPA, PIER_DIAGONAL_TENSILE_STRENGTH_MPA, PIER_WIDTH_MM, PIER_THICKNESS_MM, length_mm, axial_force_N, element_tag=1, material_tag_start=1, flexural_alpha_1=rsp.SECTION31_HW_FLEXURAL_ALPHA_1, flexural_gamma_2=rsp.SECTION31_HW_FLEXURAL_GAMMA_2, friction_coefficient=PIER_FRICTION_COEFFICIENT, axial_force_interaction=axial_force_interaction, wall_normal_vector=wall_normal_vector)
        _apply_pier_axial_load(2, axial_dof, ndf, axial_force_N)
        pattern_tag = 2
    elif member == "spandrel":
        create_spandrel_coupled_element(1, 2, SPANDREL_ELASTIC_MODULUS_MPA, SPANDREL_SHEAR_MODULUS_MPA, SPANDREL_COHESION_MPA, length_mm, SPANDREL_DEPTH_MM, SPANDREL_THICKNESS_MM, SPANDREL_BRICK_COURSE_HEIGHT_MM, SPANDREL_EFFECTIVE_INTERLOCKING_LENGTH_MM, SPANDREL_ADJACENT_PIER_VERTICAL_STRESS_MPA, element_tag=1, material_tag_start=1, diagonal_tensile_strength_MPa=SPANDREL_DIAGONAL_TENSILE_STRENGTH_MPA, wall_normal_vector=wall_normal_vector)
        pattern_tag = 1
    else:
        raise ValueError(f"不支持的构件类型：{member}")
    ops.timeSeries("Linear", pattern_tag)
    ops.pattern("Plain", pattern_tag, pattern_tag)
    ops.load(2, *lateral_load)
    return 2, control_dof, 1, length_mm


def _element_targets(length_mm: float, cyclic: bool) -> tuple[float, ...]:
    """生成最大达到 20% 弦位移角的单调或对称循环目标。

    参数：
        length_mm：构件长度。
        cyclic：是否生成每级一圈的往复目标。
    """
    targets: list[float] = []
    for ratio in (0.005, 0.01, 0.02, 0.03, 0.05, 0.10, 0.15, 0.20):
        amplitude = length_mm * ratio
        targets.extend((amplitude, 0.0, -amplitude, 0.0) if cyclic else (amplitude,))
    return tuple(targets)


def _run_element_targets(name: str, targets_mm: tuple[float, ...], control_node: int, control_dof: int, fixed_node: int, length_mm: float, settings: SolverSettings) -> ElementResult:
    """采用算法切换和步长减半完成一组绝对位移目标。

    参数：
        name：工况名称。
        targets_mm：绝对位移目标序列。
        control_node：控制节点 tag。
        control_dof：控制自由度。
        fixed_node：读取反力的固定节点 tag。
        length_mm：构件长度。
        settings：自适应求解设置。
    """
    initial_displacement_mm = float(ops.nodeDisp(control_node, control_dof))
    rows: list[dict[str, object]] = [{"step": 0, "target_index": 0, "target_displacement_mm": 0.0, "displacement_mm": 0.0, "drift_ratio": 0.0, "force_N": 0.0, "step_size_mm": 0.0, "iterations": 0, "algorithm": "", "failed_attempts_total": 0}]
    converged_steps = failed_attempts = completed_targets = maximum_iterations_used = 0
    minimum_converged_step_mm = float("inf")
    maximum_absolute_force_N = 0.0
    analysis_failed = False
    for target_index, target_mm in enumerate(targets_mm, start=1):
        current_mm = float(ops.nodeDisp(control_node, control_dof)) - initial_displacement_mm
        step_magnitude_mm = min(settings.initial_step_mm, settings.maximum_step_mm, abs(target_mm - current_mm))
        while abs(target_mm - current_mm) > 1.0e-8:
            direction = 1.0 if target_mm > current_mm else -1.0
            trial_step_mm = direction * min(step_magnitude_mm, abs(target_mm - current_mm))
            converged = False
            used_algorithm = settings.algorithms[0]
            for algorithm_name in settings.algorithms:
                used_algorithm = algorithm_name
                _configure_displacement_control(control_node, control_dof, trial_step_mm, algorithm_name, settings)
                if ops.analyze(1) == 0:
                    converged = True
                    break
                failed_attempts += 1
            if not converged:
                step_magnitude_mm = abs(trial_step_mm) * 0.5
                if step_magnitude_mm < settings.minimum_step_mm:
                    analysis_failed = True
                    break
                continue
            converged_steps += 1
            iterations = max(1, int(ops.testIter()))
            current_mm = float(ops.nodeDisp(control_node, control_dof)) - initial_displacement_mm
            ops.reactions()
            force_N = -float(ops.nodeReaction(fixed_node, control_dof))
            minimum_converged_step_mm = min(minimum_converged_step_mm, abs(trial_step_mm))
            maximum_iterations_used = max(maximum_iterations_used, iterations)
            maximum_absolute_force_N = max(maximum_absolute_force_N, abs(force_N))
            rows.append({"step": converged_steps, "target_index": target_index, "target_displacement_mm": target_mm, "displacement_mm": current_mm, "drift_ratio": current_mm / length_mm, "force_N": force_N, "step_size_mm": trial_step_mm, "iterations": iterations, "algorithm": used_algorithm, "failed_attempts_total": failed_attempts})
            step_magnitude_mm = min(settings.maximum_step_mm, settings.step_growth_factor * abs(trial_step_mm))
        if analysis_failed:
            break
        completed_targets += 1
        print(f"  {name}: target {target_index:02d}/{len(targets_mm):02d}, drift={100.0 * target_mm / length_mm:7.3f}%, failed attempts={failed_attempts}")
    _write_dict_rows(RESULT_DIRECTORY / f"element_{name}.csv", rows)
    last_displacement_mm = float(ops.nodeDisp(control_node, control_dof)) - initial_displacement_mm
    return ElementResult(name, completed_targets == len(targets_mm), completed_targets, len(targets_mm), converged_steps, failed_attempts, last_displacement_mm / length_mm, 0.0 if minimum_converged_step_mm == float("inf") else minimum_converged_step_mm, maximum_iterations_used, maximum_absolute_force_N)


def run_element_tests(settings: SolverSettings) -> list[ElementResult]:
    """执行二维、三维单宏单元的单调和往复测试。

    参数：
        settings：自适应求解设置。
    """
    results: list[ElementResult] = []
    for dimension in (2, 3):
        for member in ("pier", "spandrel"):
            for history_name, cyclic in (("monotonic", False), ("cyclic", True)):
                name = f"{member}_{dimension}d_{history_name}"
                print(f"开始 {name} 测试")
                control_node, control_dof, fixed_node, length_mm = _build_macro_model(member, dimension)
                results.append(_run_element_targets(name, _element_targets(length_mm, cyclic), control_node, control_dof, fixed_node, length_mm, settings))
    _write_table(RESULT_DIRECTORY / "element_summary.csv", tuple(ElementResult.__dataclass_fields__), [tuple(result.__dict__.values()) for result in results])
    return results


def run_element_random_tests(settings: SolverSettings, seeds: tuple[int, ...] = RANDOM_ELEMENT_SEEDS, half_cycle_count: int = RANDOM_ELEMENT_HALF_CYCLE_COUNT) -> list[ElementResult]:
    """执行二维、三维单宏单元的随机方向滞回测试。

    位移目标为随机幅值、随机正负方向并随机插入回零，用于检验宏单元在非对称、非递增历史下的收敛性。

    参数：
        settings：自适应求解设置。
        seeds：随机种子序列。
        half_cycle_count：半步（半个循环）数量。
    """
    results: list[ElementResult] = []
    for dimension in (2, 3):
        for member in ("pier", "spandrel"):
            for seed in seeds:
                name = f"{member}_{dimension}d_random_seed{seed}"
                print(f"开始 {name} 测试")
                control_node, control_dof, fixed_node, length_mm = _build_macro_model(member, dimension)
                targets = _random_cyclic_targets(length_mm, seed=seed, half_cycle_count=half_cycle_count, minimum_ratio=RANDOM_ELEMENT_MINIMUM_RATIO, maximum_ratio=RANDOM_ELEMENT_MAXIMUM_RATIO, zero_probability=RANDOM_ZERO_PROBABILITY)
                results.append(_run_element_targets(name, targets, control_node, control_dof, fixed_node, length_mm, settings))
    _write_table(RESULT_DIRECTORY / "element_random_summary.csv", tuple(ElementResult.__dataclass_fields__), [tuple(result.__dict__.values()) for result in results])
    return results


def run_element_jitter_tests(settings: SolverSettings, seeds: tuple[int, ...] = JITTER_ELEMENT_SEEDS) -> list[ElementResult]:
    """执行二维、三维单宏单元的小范围抖动测试。

    位移目标为"逐级加载 + 小幅随机方向抖动"，用于检验宏单元在频繁微小反转下的收敛性。

    参数：
        settings：自适应求解设置。
        seeds：随机种子序列。
    """
    results: list[ElementResult] = []
    for dimension in (2, 3):
        for member in ("pier", "spandrel"):
            for seed in seeds:
                name = f"{member}_{dimension}d_jitter_seed{seed}"
                print(f"开始 {name} 测试")
                control_node, control_dof, fixed_node, length_mm = _build_macro_model(member, dimension)
                targets = _jitter_targets(length_mm, seed=seed, level_ratios=JITTER_ELEMENT_LEVEL_RATIOS, offset_ratio=JITTER_ELEMENT_OFFSET_RATIO, cycle_count=JITTER_ELEMENT_CYCLE_COUNT)
                results.append(_run_element_targets(name, targets, control_node, control_dof, fixed_node, length_mm, settings))
    _write_table(RESULT_DIRECTORY / "element_jitter_summary.csv", tuple(ElementResult.__dataclass_fields__), [tuple(result.__dict__.values()) for result in results])
    return results


def _apply_axial_increment(top_node: int, axial_dof: int, ndf: int, increment_force_N: float, series_tag: int) -> bool:
    """在侧向位移回零后改变 pier 顶端轴力一个增量。

    先用 ``loadConst`` 冻结已施加荷载并把时间归零，使新的线性轴力模式从零起算；
    再用 ``LoadControl`` 分十步加载，最后再次冻结，避免它与后续位移控制的侧向模式耦合。

    参数：
        top_node：施加轴力的顶端节点 tag。
        axial_dof：轴向自由度编号。
        ndf：节点自由度总数。
        increment_force_N：轴力增量，正值为增加压力。
        series_tag：本次增量使用的时间序列与荷载模式 tag。

    返回：
        增量加载是否收敛。
    """
    ops.loadConst("-time", 0.0)
    ops.timeSeries("Linear", series_tag)
    ops.pattern("Plain", series_tag, series_tag)
    load = [0.0] * ndf
    load[axial_dof - 1] = -increment_force_N
    ops.load(top_node, *load)
    ops.wipeAnalysis()
    ops.system("BandGeneral")
    ops.numberer("RCM")
    ops.constraints("Transformation")
    ops.test("NormDispIncr", 1.0e-10, 50, 0)
    ops.algorithm("Newton")
    ops.integrator("LoadControl", 0.1)
    ops.analysis("Static")
    converged = ops.analyze(10) == 0
    ops.loadConst("-time", 0.0)
    return converged


def _create_lateral_pattern(pattern_tag: int, top_node: int, lateral_load: tuple[float, ...]) -> None:
    """新建一个线性侧向荷载模式，供变轴力测试的每个阶段独立驱动位移控制。

    参数：
        pattern_tag：时间序列与荷载模式 tag。
        top_node：施加侧向力的顶端节点 tag。
        lateral_load：单位侧向力的节点荷载向量。
    """
    ops.timeSeries("Linear", pattern_tag)
    ops.pattern("Plain", pattern_tag, pattern_tag)
    ops.load(top_node, *lateral_load)


def _drive_phase_targets(phase_index: int, axial_multiplier: float, targets_mm: tuple[float, ...], rows: list[dict[str, object]], control_node: int, control_dof: int, fixed_node: int, length_mm: float, settings: SolverSettings) -> dict[str, object]:
    """完成变轴力测试一个阶段内的侧向位移目标，并把结果追加到 ``rows``。

    参数：
        phase_index：阶段序号。
        axial_multiplier：本阶段轴力相对初始轴力的倍率。
        targets_mm：本阶段绝对侧向位移目标序列。
        rows：全程结果行列表，本函数在其尾部追加。
        control_node：控制节点 tag。
        control_dof：控制自由度。
        fixed_node：读取反力的固定节点 tag。
        length_mm：构件长度。
        settings：自适应求解设置。

    返回：
        本阶段汇总指标字典。
    """
    converged_steps = 0
    failed_attempts = 0
    completed_targets = 0
    minimum_converged_step_mm = float("inf")
    maximum_iterations_used = 0
    maximum_absolute_force_N = 0.0
    analysis_failed = False
    for target_mm in targets_mm:
        current_mm = float(ops.nodeDisp(control_node, control_dof))
        step_magnitude_mm = min(settings.initial_step_mm, settings.maximum_step_mm, abs(target_mm - current_mm))
        while abs(target_mm - current_mm) > 1.0e-8:
            direction = 1.0 if target_mm > current_mm else -1.0
            trial_step_mm = direction * min(step_magnitude_mm, abs(target_mm - current_mm))
            converged = False
            used_algorithm = settings.algorithms[0]
            for algorithm_name in settings.algorithms:
                used_algorithm = algorithm_name
                _configure_displacement_control(control_node, control_dof, trial_step_mm, algorithm_name, settings)
                if ops.analyze(1) == 0:
                    converged = True
                    break
                failed_attempts += 1
            if not converged:
                step_magnitude_mm = abs(trial_step_mm) * 0.5
                if step_magnitude_mm < settings.minimum_step_mm:
                    analysis_failed = True
                    break
                continue
            converged_steps += 1
            iterations = max(1, int(ops.testIter()))
            current_mm = float(ops.nodeDisp(control_node, control_dof))
            ops.reactions()
            force_N = -float(ops.nodeReaction(fixed_node, control_dof))
            minimum_converged_step_mm = min(minimum_converged_step_mm, abs(trial_step_mm))
            maximum_iterations_used = max(maximum_iterations_used, iterations)
            maximum_absolute_force_N = max(maximum_absolute_force_N, abs(force_N))
            rows.append({"step": len(rows), "phase": phase_index, "axial_multiplier": axial_multiplier, "target_displacement_mm": target_mm, "displacement_mm": current_mm, "drift_ratio": current_mm / length_mm, "force_N": force_N, "step_size_mm": trial_step_mm, "iterations": iterations, "algorithm": used_algorithm, "failed_attempts_total": failed_attempts})
            step_magnitude_mm = min(settings.maximum_step_mm, settings.step_growth_factor * abs(trial_step_mm))
        if analysis_failed:
            break
        completed_targets += 1
    return {"completed": completed_targets == len(targets_mm) and not analysis_failed, "converged_steps": converged_steps, "failed_attempts": failed_attempts, "minimum_step_mm": 0.0 if minimum_converged_step_mm == float("inf") else minimum_converged_step_mm, "maximum_iterations_used": maximum_iterations_used, "maximum_absolute_force_N": maximum_absolute_force_N}


def run_element_axial_tests(settings: SolverSettings, drift_ratios: tuple[float, ...] = AXIAL_INTERACTION_DRIFT_RATIOS, multipliers: tuple[float, ...] = AXIAL_INTERACTION_MULTIPLIERS) -> list[ElementResult]:
    """执行二维、三维单 pier 宏单元的变轴力滞回测试。

    每个阶段先让侧向位移回到零，再按 ``multipliers`` 把轴力改到指定倍率，然后完成一圈侧向循环；
    同一轴力序列分别在打开与关闭 ``axial_force_interaction`` 时各跑一遍，
    用于对比"按实时轴力更新骨架"对滞回响应的影响。

    注意：打开相互作用时，轴力变化经 ``setTrialBackbone`` 直接改写骨架峰值 ``Mmax``。
    一旦侧向加载使弯曲弹簧越过屈服，其应力便依赖 ``Mmax``，此时改变轴力会让应力跳变，
    因此"卸载后重新加载导致轴力上升"的阶段可能内部求解不收敛（结果中会记录为未完成阶段）。

    参数：
        settings：自适应求解设置。
        drift_ratios：各阶段侧向循环的弦位移角幅值。
        multipliers：各阶段相对初始轴力的轴力倍率。
    """
    if len(drift_ratios) != len(multipliers):
        raise ValueError("drift_ratios 与 multipliers 长度必须一致")
    results: list[ElementResult] = []
    summary_rows: list[tuple[object, ...]] = []
    for dimension in (2, 3):
        ndf = 3 if dimension == 2 else 6
        axial_dof = 2 if dimension == 2 else 3
        lateral_load = _lateral_load_vector("pier", dimension)
        for interaction in (True, False):
            name = f"pier_{dimension}d_axial_{'on' if interaction else 'off'}"
            print(f"开始 {name} 测试")
            control_node, control_dof, fixed_node, length_mm = _build_macro_model("pier", dimension, axial_force_interaction=interaction)
            rows: list[dict[str, object]] = []
            applied_force_N = PIER_AXIAL_FORCE_N
            converged_steps = failed_attempts = maximum_iterations_used = completed_phases = 0
            minimum_converged_step_mm = float("inf")
            maximum_absolute_force_N = 0.0
            analysis_failed = False
            for phase_index, (ratio, multiplier) in enumerate(zip(drift_ratios, multipliers), start=1):
                target_force_N = multiplier * PIER_AXIAL_FORCE_N
                if not _apply_axial_increment(control_node, axial_dof, ndf, target_force_N - applied_force_N, 100 + phase_index):
                    print(f"  {name}: 阶段 {phase_index} 轴力增量未收敛")
                    analysis_failed = True
                    break
                applied_force_N = target_force_N
                _create_lateral_pattern(200 + phase_index, control_node, lateral_load)
                amplitude_mm = length_mm * ratio
                phase = _drive_phase_targets(phase_index, multiplier, (amplitude_mm, 0.0, -amplitude_mm, 0.0), rows, control_node, control_dof, fixed_node, length_mm, settings)
                converged_steps += phase["converged_steps"]
                failed_attempts += phase["failed_attempts"]
                maximum_iterations_used = max(maximum_iterations_used, phase["maximum_iterations_used"])
                maximum_absolute_force_N = max(maximum_absolute_force_N, phase["maximum_absolute_force_N"])
                if phase["minimum_step_mm"] > 0.0:
                    minimum_converged_step_mm = min(minimum_converged_step_mm, phase["minimum_step_mm"])
                phase_rows = [row for row in rows if row["phase"] == phase_index]
                dissipated_energy_Nmm = abs(sum(0.5 * (phase_rows[index - 1]["force_N"] + phase_rows[index]["force_N"]) * (phase_rows[index]["displacement_mm"] - phase_rows[index - 1]["displacement_mm"]) for index in range(1, len(phase_rows))))
                peak_force_N = max((abs(row["force_N"]) for row in phase_rows), default=0.0)
                peak_drift_ratio = max((abs(row["drift_ratio"]) for row in phase_rows), default=0.0)
                summary_rows.append((name, phase_index, ratio, multiplier, target_force_N, phase["completed"], peak_force_N, peak_drift_ratio, phase["minimum_step_mm"], phase["failed_attempts"], dissipated_energy_Nmm))
                print(f"  {name}: 阶段 {phase_index:02d}/{len(drift_ratios):02d}, 轴力={multiplier:.2f}P0, 幅值={100.0 * ratio:.3f}%, peak={peak_force_N / 1000.0:.2f} kN, failed={phase['failed_attempts']}")
                if not phase["completed"]:
                    analysis_failed = True
                    break
                completed_phases += 1
            if rows:
                _write_dict_rows(RESULT_DIRECTORY / f"element_{name}.csv", rows)
            last_drift_ratio = float(ops.nodeDisp(control_node, control_dof)) / length_mm
            results.append(ElementResult(name, completed_phases == len(drift_ratios) and not analysis_failed, completed_phases, len(drift_ratios), converged_steps, failed_attempts, last_drift_ratio, 0.0 if minimum_converged_step_mm == float("inf") else minimum_converged_step_mm, maximum_iterations_used, maximum_absolute_force_N))
    _write_table(RESULT_DIRECTORY / "element_axial_summary.csv", ("case", "phase", "target_drift_ratio", "axial_multiplier", "axial_force_N", "completed", "peak_force_N", "peak_drift_ratio", "minimum_converged_step_mm", "failed_attempts", "dissipated_energy_Nmm"), summary_rows)
    return results


def _write_table(path: Path, header: tuple[str, ...], rows: list[tuple[object, ...]]) -> None:
    """写入普通 CSV 表格。

    参数：
        path：输出路径。
        header：表头。
        rows：数据行。
    """
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="", encoding="utf-8-sig") as file:
        writer = csv.writer(file)
        writer.writerow(header)
        writer.writerows(rows)


def _write_dict_rows(path: Path, rows: list[dict[str, object]]) -> None:
    """写入字典形式的逐步结果。

    参数：
        path：输出路径。
        rows：数据行。
    """
    with path.open("w", newline="", encoding="utf-8-sig") as file:
        writer = csv.DictWriter(file, fieldnames=tuple(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def _read_columns(path: Path, x_column: str, y_column: str) -> tuple[list[float], list[float]]:
    """读取 CSV 中两个数值列。

    参数：
        path：输入路径。
        x_column：横坐标列名。
        y_column：纵坐标列名。
    """
    with path.open("r", newline="", encoding="utf-8-sig") as file:
        rows = tuple(csv.DictReader(file))
    return [float(row[x_column]) for row in rows], [float(row[y_column]) for row in rows]


def _read_dict_rows(path: Path) -> list[dict[str, str]]:
    """读取 CSV 为字典行列表。

    参数：
        path：输入路径。
    """
    with path.open("r", newline="", encoding="utf-8-sig") as file:
        return list(csv.DictReader(file))


def _group_by(rows: list[dict[str, str]], key: str) -> list[tuple[str, list[dict[str, str]]]]:
    """按某一列的值把连续相同的行分组，并保持出现顺序。

    参数：
        rows：字典行列表。
        key：分组列名。
    """
    groups: list[tuple[str, list[dict[str, str]]]] = []
    for row in rows:
        if not groups or groups[-1][0] != row[key]:
            groups.append((row[key], []))
        groups[-1][1].append(row)
    return groups


def _style_axis(axis: plt.Axes, panel_label: str, x_label: str, y_label: str) -> None:
    """统一设置完整图框、向内刻度和图框外子图标签。

    参数：
        axis：坐标轴。
        panel_label：子图标签。
        x_label：横坐标名称。
        y_label：纵坐标名称。
    """
    axis.set_xlabel(x_label)
    axis.set_ylabel(y_label)
    axis.axhline(0.0, color="#777777", linewidth=0.5, zorder=0)
    axis.axvline(0.0, color="#777777", linewidth=0.5, zorder=0)
    axis.tick_params(direction="in", top=True, right=True)
    for spine in axis.spines.values():
        spine.set_visible(True)
        spine.set_linewidth(0.8)
    axis.text(0.0, 1.045, panel_label, transform=axis.transAxes, ha="left", va="bottom")


def plot_results() -> tuple[Path, Path]:
    """根据统一结果目录绘制材料和宏单元极端滞回 PDF。"""
    plt.rcParams.update({"font.family": "Calibri", "font.size": 10.0, "axes.labelsize": 10.0, "xtick.labelsize": 10.0, "ytick.labelsize": 10.0, "legend.fontsize": 9.0, "pdf.fonttype": 42})
    material_path = FIGURE_DIRECTORY / "material_extreme_hysteresis.pdf"
    figure, axes = plt.subplots(2, 2, figsize=(17.8 / 2.54, 12.0 / 2.54))
    for axis, (name, panel_label, x_label, y_label, x_scale, y_scale) in zip(axes.flat, MATERIAL_PANELS):
        deformation, force = _read_columns(RESULT_DIRECTORY / f"material_{name}.csv", "deformation", "stress")
        axis.plot([value * x_scale for value in deformation], [value * y_scale for value in force], color=MATERIAL_COLOR, linewidth=1.0)
        _style_axis(axis, panel_label, x_label, y_label)
    figure.subplots_adjust(left=0.10, right=0.985, bottom=0.11, top=0.92, wspace=0.30, hspace=0.42)
    FIGURE_DIRECTORY.mkdir(parents=True, exist_ok=True)
    figure.savefig(material_path, bbox_inches="tight")
    plt.close(figure)

    element_path = FIGURE_DIRECTORY / "macro_element_extreme_hysteresis.pdf"
    figure, axes = plt.subplots(1, 2, figsize=(17.8 / 2.54, 6.1 / 2.54), sharex=True)
    for axis, member, panel_label in zip(axes, ("pier", "spandrel"), ("(a) Pier macro-element", "(b) Spandrel macro-element")):
        for dimension, color, linestyle in ((2, ELEMENT_2D_COLOR, "-"), (3, ELEMENT_3D_COLOR, "--")):
            drift, force = _read_columns(RESULT_DIRECTORY / f"element_{member}_{dimension}d_cyclic.csv", "drift_ratio", "force_N")
            axis.plot([100.0 * value for value in drift], [value / 1000.0 for value in force], color=color, linewidth=1.0, linestyle=linestyle, label=f"MasonryMacro{dimension}D")
        _style_axis(axis, panel_label, "Chord drift ratio (%)", "Lateral force (kN)")
        axis.legend(frameon=False, loc="upper right")
    figure.subplots_adjust(left=0.085, right=0.985, bottom=0.20, top=0.84, wspace=0.28)
    figure.savefig(element_path, bbox_inches="tight")
    plt.close(figure)
    return material_path, element_path


def plot_random_results(seed: int = RANDOM_SEEDS[0], element_seed: int = RANDOM_ELEMENT_SEEDS[0]) -> tuple[Path, Path]:
    """绘制指定随机种子下材料与宏单元的随机方向滞回 PDF。

    参数：
        seed：材料图采用的随机种子。
        element_seed：宏单元图采用的随机种子。
    """
    plt.rcParams.update({"font.family": "Calibri", "font.size": 10.0, "axes.labelsize": 10.0, "xtick.labelsize": 10.0, "ytick.labelsize": 10.0, "legend.fontsize": 9.0, "pdf.fonttype": 42})
    material_path = FIGURE_DIRECTORY / "material_random_hysteresis.pdf"
    figure, axes = plt.subplots(2, 2, figsize=(17.8 / 2.54, 12.0 / 2.54))
    for axis, (name, panel_label, x_label, y_label, x_scale, y_scale) in zip(axes.flat, MATERIAL_PANELS):
        deformation, force = _read_columns(RESULT_DIRECTORY / f"material_{name}_random_seed{seed}.csv", "deformation", "stress")
        axis.plot([value * x_scale for value in deformation], [value * y_scale for value in force], color=MATERIAL_COLOR, linewidth=0.6)
        _style_axis(axis, panel_label, x_label, y_label)
    figure.subplots_adjust(left=0.10, right=0.985, bottom=0.11, top=0.92, wspace=0.30, hspace=0.42)
    FIGURE_DIRECTORY.mkdir(parents=True, exist_ok=True)
    figure.savefig(material_path, bbox_inches="tight")
    plt.close(figure)

    element_path = FIGURE_DIRECTORY / "macro_element_random_hysteresis.pdf"
    figure, axes = plt.subplots(1, 2, figsize=(17.8 / 2.54, 6.1 / 2.54), sharex=True)
    for axis, member, panel_label in zip(axes, ("pier", "spandrel"), ("(a) Pier macro-element", "(b) Spandrel macro-element")):
        for dimension, color, linestyle in ((2, ELEMENT_2D_COLOR, "-"), (3, ELEMENT_3D_COLOR, "--")):
            drift, force = _read_columns(RESULT_DIRECTORY / f"element_{member}_{dimension}d_random_seed{element_seed}.csv", "drift_ratio", "force_N")
            axis.plot([100.0 * value for value in drift], [value / 1000.0 for value in force], color=color, linewidth=0.6, linestyle=linestyle, label=f"MasonryMacro{dimension}D")
        _style_axis(axis, panel_label, "Chord drift ratio (%)", "Lateral force (kN)")
        axis.legend(frameon=False, loc="upper right")
    figure.subplots_adjust(left=0.085, right=0.985, bottom=0.20, top=0.84, wspace=0.28)
    figure.savefig(element_path, bbox_inches="tight")
    plt.close(figure)
    return material_path, element_path


def plot_jitter_results(seed: int = JITTER_SEEDS[0], element_seed: int = JITTER_ELEMENT_SEEDS[0]) -> tuple[Path, Path]:
    """绘制指定随机种子下材料与宏单元的小范围抖动滞回 PDF。

    参数：
        seed：材料图采用的随机种子。
        element_seed：宏单元图采用的随机种子。
    """
    plt.rcParams.update({"font.family": "Calibri", "font.size": 10.0, "axes.labelsize": 10.0, "xtick.labelsize": 10.0, "ytick.labelsize": 10.0, "legend.fontsize": 9.0, "pdf.fonttype": 42})
    material_path = FIGURE_DIRECTORY / "material_jitter_hysteresis.pdf"
    figure, axes = plt.subplots(2, 2, figsize=(17.8 / 2.54, 12.0 / 2.54))
    for axis, (name, panel_label, x_label, y_label, x_scale, y_scale) in zip(axes.flat, MATERIAL_PANELS):
        deformation, force = _read_columns(RESULT_DIRECTORY / f"material_{name}_jitter_seed{seed}.csv", "deformation", "stress")
        axis.plot([value * x_scale for value in deformation], [value * y_scale for value in force], color=MATERIAL_COLOR, linewidth=0.6)
        _style_axis(axis, panel_label, x_label, y_label)
    figure.subplots_adjust(left=0.10, right=0.985, bottom=0.11, top=0.92, wspace=0.30, hspace=0.42)
    FIGURE_DIRECTORY.mkdir(parents=True, exist_ok=True)
    figure.savefig(material_path, bbox_inches="tight")
    plt.close(figure)

    element_path = FIGURE_DIRECTORY / "macro_element_jitter_hysteresis.pdf"
    figure, axes = plt.subplots(1, 2, figsize=(17.8 / 2.54, 6.1 / 2.54), sharex=True)
    for axis, member, panel_label in zip(axes, ("pier", "spandrel"), ("(a) Pier macro-element", "(b) Spandrel macro-element")):
        for dimension, color, linestyle in ((2, ELEMENT_2D_COLOR, "-"), (3, ELEMENT_3D_COLOR, "--")):
            drift, force = _read_columns(RESULT_DIRECTORY / f"element_{member}_{dimension}d_jitter_seed{element_seed}.csv", "drift_ratio", "force_N")
            axis.plot([100.0 * value for value in drift], [value / 1000.0 for value in force], color=color, linewidth=0.6, linestyle=linestyle, label=f"MasonryMacro{dimension}D")
        _style_axis(axis, panel_label, "Chord drift ratio (%)", "Lateral force (kN)")
        axis.legend(frameon=False, loc="upper right")
    figure.subplots_adjust(left=0.085, right=0.985, bottom=0.20, top=0.84, wspace=0.28)
    figure.savefig(element_path, bbox_inches="tight")
    plt.close(figure)
    return material_path, element_path


def plot_axial_results() -> Path:
    """绘制二维、三维 pier 在变轴力历史下打开与关闭轴力相互作用的滞回 PDF。"""
    plt.rcParams.update({"font.family": "Calibri", "font.size": 10.0, "axes.labelsize": 10.0, "xtick.labelsize": 10.0, "ytick.labelsize": 10.0, "legend.fontsize": 9.0, "pdf.fonttype": 42})
    colors = dict(zip(dict.fromkeys(AXIAL_INTERACTION_MULTIPLIERS), AXIAL_INTERACTION_COLORS))
    figure, axes = plt.subplots(2, 2, figsize=(17.8 / 2.54, 12.0 / 2.54), sharex="col")
    for row, dimension in enumerate((2, 3)):
        for column, interaction in enumerate((True, False)):
            axis = axes[row][column]
            rows = _read_dict_rows(RESULT_DIRECTORY / f"element_pier_{dimension}d_axial_{'on' if interaction else 'off'}.csv")
            for _, phase_rows in _group_by(rows, "phase"):
                multiplier = float(phase_rows[0]["axial_multiplier"])
                axis.plot([100.0 * float(item["drift_ratio"]) for item in phase_rows], [float(item["force_N"]) / 1000.0 for item in phase_rows], color=colors[multiplier], linewidth=0.6, label=f"P/P0 = {multiplier:.1f}")
            panel_label = f"({'(abcd)'[row * 2 + column]}) {dimension}D pier, interaction {'on' if interaction else 'off'}"
            _style_axis(axis, panel_label, "Chord drift ratio (%)", "Lateral force (kN)")
            handles, labels = axis.get_legend_handles_labels()
            unique = dict(zip(labels, handles))
            axis.legend(unique.values(), unique.keys(), frameon=False, loc="upper left")
    figure.subplots_adjust(left=0.075, right=0.985, bottom=0.075, top=0.93, wspace=0.22, hspace=0.28)
    FIGURE_DIRECTORY.mkdir(parents=True, exist_ok=True)
    path = FIGURE_DIRECTORY / "macro_element_axial_interaction.pdf"
    figure.savefig(path, bbox_inches="tight")
    plt.close(figure)
    return path


def main() -> None:
    """统一运行材料测试、宏单元测试和绘图。"""
    run_material_tests_enabled = True
    run_element_tests_enabled = True
    run_material_random_tests_enabled = True
    run_element_random_tests_enabled = True
    run_material_jitter_tests_enabled = True
    run_element_jitter_tests_enabled = True
    run_element_axial_tests_enabled = True
    plot_results_enabled = True
    plot_random_results_enabled = True
    plot_jitter_results_enabled = True
    plot_axial_results_enabled = True
    RESULT_DIRECTORY.mkdir(parents=True, exist_ok=True)
    ops.logFile((RESULT_DIRECTORY / "opensees_warnings.log").as_posix(), "-noEcho")
    if run_material_tests_enabled:
        print("开始单轴材料极端滞回测试")
        run_material_tests()
    if run_element_tests_enabled:
        results = run_element_tests(SolverSettings())
        print("\n宏单元测试汇总：")
        for result in results:
            print(f"  {result.name}: completed={result.completed}, targets={result.completed_targets}/{result.total_targets}, last drift={100.0 * result.last_drift_ratio:.3f}%, failed attempts={result.failed_attempts}")
    if run_material_random_tests_enabled:
        print("\n开始单轴材料随机方向滞回测试")
        run_material_random_tests()
    if run_element_random_tests_enabled:
        random_results = run_element_random_tests(SolverSettings())
        print("\n宏单元随机方向测试汇总：")
        for result in random_results:
            print(f"  {result.name}: completed={result.completed}, targets={result.completed_targets}/{result.total_targets}, last drift={100.0 * result.last_drift_ratio:.3f}%, failed attempts={result.failed_attempts}")
    if run_material_jitter_tests_enabled:
        print("\n开始单轴材料小范围抖动测试")
        run_material_jitter_tests()
    if run_element_jitter_tests_enabled:
        jitter_results = run_element_jitter_tests(SolverSettings())
        print("\n宏单元小范围抖动测试汇总：")
        for result in jitter_results:
            print(f"  {result.name}: completed={result.completed}, targets={result.completed_targets}/{result.total_targets}, last drift={100.0 * result.last_drift_ratio:.3f}%, failed attempts={result.failed_attempts}")
    if run_element_axial_tests_enabled:
        axial_results = run_element_axial_tests(SolverSettings())
        print("\n宏单元变轴力测试汇总：")
        for result in axial_results:
            print(f"  {result.name}: completed={result.completed}, phases={result.completed_targets}/{result.total_targets}, last drift={100.0 * result.last_drift_ratio:.3f}%, failed attempts={result.failed_attempts}")
    if plot_results_enabled:
        material_path, element_path = plot_results()
        print(f"材料极端滞回图：{material_path}")
        print(f"宏单元极端滞回图：{element_path}")
    if plot_random_results_enabled:
        random_material_path, random_element_path = plot_random_results()
        print(f"材料随机方向滞回图：{random_material_path}")
        print(f"宏单元随机方向滞回图：{random_element_path}")
    if plot_jitter_results_enabled:
        jitter_material_path, jitter_element_path = plot_jitter_results()
        print(f"材料小范围抖动图：{jitter_material_path}")
        print(f"宏单元小范围抖动图：{jitter_element_path}")
    if plot_axial_results_enabled:
        axial_path = plot_axial_results()
        print(f"宏单元变轴力图：{axial_path}")
    print(f"结果目录：{RESULT_DIRECTORY}")


if __name__ == "__main__":
    main()
