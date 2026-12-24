"""单体三维砌体模型推覆结果 → 砌体单轴材料代理模型参数标定。

使用流程：
1. 读取 X、Y 向单调推覆、X/Y 向往复推覆和重力分析 CSV。
2. X、Y 向均采用 MasonryBendingMat 骨架，固定实测初始刚度 K 和最大力 Vmax，仅最小二乘标定 Vy 和 umax。
3. 两个方向的往复阶段分别固定相应方向的单调骨架，最小二乘标定 alpha1、CD、gamma1 和 gamma2。
4. 从带楼层位移记录的单调推覆曲线提取 DS1--DS4 对应的最大层间位移角。
5. 运行 `python -m single_building.hysteretic_calibration`，输出 JSON、拟合 CSV、损伤状态阈值，以及单调和往复对比图。

输入: `results/single_building/bim/ifc_pushover_analysis` 中的推覆 CSV，单位 mm 和 N。
输出: X、Y 向各自的 `MasonryBendingCalibration`、JSON、拟合 CSV、损伤状态阈值 CSV/JSON 和对比图。

文件中保留了旧 Hysteretic 和 MasonryShearMat 标定函数，用于复现和对照早期计算；main 默认执行双向 MasonryBendingMat 标定。
"""

from __future__ import annotations

import json
import math
from single_building.paper_figures import sync_paper_pdf
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np
import pandas as pd
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from openseespy import opensees as ops
from scipy.optimize import differential_evolution, least_squares


GRAVITY_MM_S2 = 9810.0

# 统一设置 X、Y 向滞回标定每个单调加载段最多保留的抽样点数。
DEFAULT_POINTS_PER_SEGMENT = 1000

# 一个完整循环包含的四个加载分支，用于判断某个漂移幅值的循环是否跑完
CYCLIC_BRANCHES = ("positive_peak", "positive_zero", "negative_peak", "negative_zero")

# 往复参数标定中 CD 的下界：不允许取 0，避免第二卸载折点退化到屈服点，在越过卸载目标时产生刚度跳变。
MINIMUM_CYCLIC_CD = 0.001

# 往复参数标定中 gamma1 的下界：过小的 gamma1 会让第一卸载刚度极软，第一折点落到卸载目标之外产生刚度跳变。
MINIMUM_CYCLIC_GAMMA1 = 0.001

# 损伤状态判据：DS2 位于屈服点和峰值点之间，DS4 取峰值位移的两倍。
DS2_YIELD_TO_MAXIMUM_FRACTION = 0.5
DS4_MAXIMUM_DISPLACEMENT_FACTOR = 2.0


@dataclass
class BilinearBackbone:
    """单调推覆曲线的等效双线性骨架，屋顶尺度（基底剪力 N、屋顶位移 mm）。"""

    k0_n_per_mm: float          # 初始弹性刚度 K0
    vy_n: float                 # 屈服剪力 Vy
    delta_y_mm: float           # 屈服位移 δy = Vy/K0
    vu_n: float                 # 极限（峰值）剪力 Vu
    delta_u_mm: float           # 极限位移 δu
    delta_c_mm: float           # 完全损伤位移 ΔC
    peak_force_n: float         # 曲线上的最大剪力
    end_displacement_mm: float  # 推覆分析终点位移
    notes: tuple[str, ...] = ()  # 判据触发情况说明


@dataclass
class KappaCalibration:
    """κ 最小二乘标定结果。"""

    kappa: float                                  # 最优 κ
    rmse_n: float                                 # 最优点的力残差均方根，单位 N
    normalized_sse: float                         # 残差平方和 / (Vu^2 · 点数)，无量纲
    num_points: int                               # 参与校准的抽样点数
    sse_by_kappa: dict[float, float] = field(default_factory=dict)  # κ → 残差平方和，用于检查是否单谷


@dataclass
class HystereticCalibration:
    """标定得到的 Hysteretic 模型参数与中间量。"""

    say_design_accel_g: float              # SAy，屈服设计地震力（g）
    lambda_yield_over_ultimate: float      # λ = Vy/Vu
    complete_damage_drift_ratio: float     # θC = ΔC/H
    kappa_hysteretic: float                # κ，Hysteretic 捏拢系数
    backbone: BilinearBackbone             # 等效双线性骨架
    weight_n: float                        # 建筑总重量 W，单位 N
    mass_t: float                          # 建筑总质量，单位 t
    yield_shear_ratio: float               # 屈服剪重比 Cy = Vy/W
    suggested_mu_ductility_ratio: float    # 建议延性比 μ = δu/δy，使骨架位移与实测一致
    roof_yield_drift_ratio: float          # 屈服屋顶位移角 δy/H
    roof_ultimate_drift_ratio: float       # 极限屋顶位移角 δu/H
    building_height_mm: float              # 建筑总高 H
    kappa_calibration: KappaCalibration    # κ 标定细节
    sampled_displacement_mm: np.ndarray    # 参与 κ 校准的抽样屋顶位移，单位 mm
    sampled_force_n: np.ndarray            # 抽样点对应的实测基底剪力，单位 N

    def to_structure_dict(self) -> dict[str, float]:
        """返回单体等效模型的四个结构参数。"""
        return {
            "say_design_accel_g": round(self.say_design_accel_g, 4),
            "lambda_yield_over_ultimate": round(self.lambda_yield_over_ultimate, 4),
            "complete_damage_drift_ratio": round(self.complete_damage_drift_ratio, 5),
            "kappa_hysteretic": round(self.kappa_hysteretic, 3),
        }

    def to_json_dict(self) -> dict[str, object]:
        """返回带中间量的完整字典，用于写出 JSON 存档。"""
        return {
            "structure_parameters": self.to_structure_dict(),
            "suggested_mu_ductility_ratio": round(self.suggested_mu_ductility_ratio, 3),
            "weight_n": self.weight_n,
            "mass_t": round(self.mass_t, 3),
            "yield_shear_ratio": round(self.yield_shear_ratio, 5),
            "building_height_mm": self.building_height_mm,
            "roof_yield_drift_ratio": round(self.roof_yield_drift_ratio, 5),
            "roof_ultimate_drift_ratio": round(self.roof_ultimate_drift_ratio, 5),
            "backbone": {
                "k0_n_per_mm": round(self.backbone.k0_n_per_mm, 3),
                "vy_n": round(self.backbone.vy_n, 1),
                "delta_y_mm": round(self.backbone.delta_y_mm, 4),
                "vu_n": round(self.backbone.vu_n, 1),
                "delta_u_mm": round(self.backbone.delta_u_mm, 4),
                "delta_c_mm": round(self.backbone.delta_c_mm, 4),
                "peak_force_n": round(self.backbone.peak_force_n, 1),
                "end_displacement_mm": round(self.backbone.end_displacement_mm, 4),
                "notes": list(self.backbone.notes),
            },
            "kappa_calibration": {
                "kappa": self.kappa_calibration.kappa,
                "rmse_n": round(self.kappa_calibration.rmse_n, 1),
                "normalized_sse": self.kappa_calibration.normalized_sse,
                "num_points": self.kappa_calibration.num_points,
                "sse_by_kappa": {str(k): v for k, v in sorted(self.kappa_calibration.sse_by_kappa.items())},
            },
        }


@dataclass
class MasonryBendingBackboneCalibration:
    """保存 MasonryBendingMat 单调骨架的最小二乘标定结果。

    参数:
        k0_n_per_mm: 初始弹性刚度。
        maximum_force_n: 对称骨架的最大力。
        ultimate_displacement_mm: 达到最大力的极限位移 Uult。
        yield_to_maximum_force_ratio: 屈服力与最大力之比 C1。
        ultimate_to_yield_displacement_ratio: 极限位移与屈服位移之比 μ。
        yield_force_n: 屈服力。
        yield_displacement_mm: 屈服位移。
        rmse_n: 单调曲线拟合均方根误差。
        delta_c_mm: 由单调曲线退化判据得到的完全损伤位移。
    """

    k0_n_per_mm: float
    maximum_force_n: float
    ultimate_displacement_mm: float
    yield_to_maximum_force_ratio: float
    ultimate_to_yield_displacement_ratio: float
    yield_force_n: float
    yield_displacement_mm: float
    rmse_n: float
    delta_c_mm: float


@dataclass
class MasonryShearBackboneCalibration:
    """保存 X 向 MasonryShearMat 单调骨架的六参数最小二乘标定结果。

    参数:
        k0_n_per_mm: 初始弹性刚度 K。
        yield_force_n: 屈服剪力 Vy。
        maximum_force_n: 最大剪力 Vmax。
        ultimate_force_n: 极限点剪力 Vu。
        yield_displacement_mm: 屈服位移 uy=Vy/K。
        maximum_displacement_mm: 达到 Vmax 的位移 umax。
        ultimate_displacement_mm: 极限位移 uu。
        rmse_n: 单调曲线拟合均方根误差。
        num_points: 参与最小二乘标定的数据点数。
    """

    k0_n_per_mm: float
    yield_force_n: float
    maximum_force_n: float
    ultimate_force_n: float
    yield_displacement_mm: float
    maximum_displacement_mm: float
    ultimate_displacement_mm: float
    rmse_n: float
    num_points: int

    def to_json_dict(self) -> dict[str, object]:
        """返回可直接换算为 MasonryShearMat 输入参数的完整结果。"""
        return {
            "material": "MasonryShearMat",
            "direction": "X",
            "backbone": {
                "k0_n_per_mm": round(self.k0_n_per_mm, 3),
                "yield_force_n": round(self.yield_force_n, 1),
                "maximum_force_n": round(self.maximum_force_n, 1),
                "ultimate_force_n": round(self.ultimate_force_n, 1),
                "yield_displacement_mm": round(self.yield_displacement_mm, 6),
                "maximum_displacement_mm": round(self.maximum_displacement_mm, 6),
                "ultimate_displacement_mm": round(self.ultimate_displacement_mm, 6),
                "yield_to_maximum_force_ratio": round(self.yield_force_n / self.maximum_force_n, 6),
                "ultimate_to_maximum_force_ratio": round(self.ultimate_force_n / self.maximum_force_n, 6),
                "maximum_to_ultimate_displacement_ratio": round(self.maximum_displacement_mm / self.ultimate_displacement_mm, 6),
                "rmse_n": round(self.rmse_n, 1),
                "num_points": self.num_points,
            },
        }


@dataclass
class MasonryShearCyclicCalibration:
    """保存 MasonryShearMat 三个循环参数的最小二乘标定结果。

    参数:
        alpha: 极限点卸载刚度比例。
        gamma: 卸载转折点剪力比例。
        beta: 峰后循环强度退化系数。
        rmse_n: 往复曲线拟合均方根误差。
        normalized_sse: 以最大力平方和点数归一化的残差平方和。
        num_points: 参与标定的抽样点数。
    """

    alpha: float
    gamma: float
    beta: float
    rmse_n: float
    normalized_sse: float
    num_points: int


@dataclass
class MasonryShearCalibration:
    """保存 X 向 MasonryShearMat 的单调骨架、循环参数和拟合数据。"""

    building_height_mm: float
    backbone: MasonryShearBackboneCalibration
    cyclic: MasonryShearCyclicCalibration
    sampled_displacement_mm: np.ndarray
    sampled_force_n: np.ndarray

    def to_json_dict(self) -> dict[str, object]:
        """返回包含单调骨架和循环参数的完整 JSON 字典。"""
        result = self.backbone.to_json_dict()
        result["building_height_mm"] = self.building_height_mm
        result["cyclic"] = {
            "alpha": round(self.cyclic.alpha, 6),
            "gamma": round(self.cyclic.gamma, 6),
            "beta": round(self.cyclic.beta, 6),
            "rmse_n": round(self.cyclic.rmse_n, 1),
            "normalized_sse": self.cyclic.normalized_sse,
            "num_points": self.cyclic.num_points,
        }
        return result


@dataclass
class MasonryBendingCyclicCalibration:
    """保存 MasonryBendingMat 四个循环参数的最小二乘标定结果。

    参数:
        alpha1: 离开骨架后的第一卸载转折力比例。
        cd: D 点相对屈服位移的移动比例。
        gamma1: 第一卸载分支相对弹性刚度的系数。
        gamma2: 第二卸载分支相对后屈服刚度的系数。
        rmse_n: 往复曲线拟合均方根误差。
        normalized_sse: 以最大力平方和点数归一化的残差平方和。
        num_points: 参与标定的抽样点数。
    """

    alpha1: float
    cd: float
    gamma1: float
    gamma2: float
    rmse_n: float
    normalized_sse: float
    num_points: int


@dataclass
class MasonryBendingCalibration:
    """保存整体 MasonryBendingMat 代理模型的骨架、循环和等效模型参数。"""

    say_design_accel_g: float
    complete_damage_drift_ratio: float
    weight_n: float
    mass_t: float
    building_height_mm: float
    backbone: MasonryBendingBackboneCalibration
    cyclic: MasonryBendingCyclicCalibration
    sampled_displacement_mm: np.ndarray
    sampled_force_n: np.ndarray

    def to_structure_dict(self) -> dict[str, float]:
        """返回单体等效模型的 MasonryBendingMat 参数。"""
        return {
            "say_design_accel_g": round(self.say_design_accel_g, 4),
            "lambda_yield_over_ultimate": round(self.backbone.yield_to_maximum_force_ratio, 4),
            "mu_ductility_ratio": round(self.backbone.ultimate_to_yield_displacement_ratio, 3),
            "complete_damage_drift_ratio": round(self.complete_damage_drift_ratio, 5),
            "masonry_bending_alpha1": round(self.cyclic.alpha1, 4),
            "masonry_bending_cd": round(self.cyclic.cd, 4),
            "masonry_bending_gamma1": round(self.cyclic.gamma1, 4),
            "masonry_bending_gamma2": round(self.cyclic.gamma2, 4),
        }

    def to_json_dict(self) -> dict[str, object]:
        """返回含拟合误差和中间量的完整 JSON 字典。"""
        return {
            "material": "MasonryBendingMat",
            "structure_parameters": self.to_structure_dict(),
            "weight_n": self.weight_n,
            "mass_t": round(self.mass_t, 3),
            "building_height_mm": self.building_height_mm,
            "backbone": {
                "k0_n_per_mm": round(self.backbone.k0_n_per_mm, 3),
                "maximum_force_n": round(self.backbone.maximum_force_n, 1),
                "ultimate_displacement_mm": round(self.backbone.ultimate_displacement_mm, 4),
                "yield_force_n": round(self.backbone.yield_force_n, 1),
                "yield_displacement_mm": round(self.backbone.yield_displacement_mm, 4),
                "yield_to_maximum_force_ratio": round(self.backbone.yield_to_maximum_force_ratio, 6),
                "ultimate_to_yield_displacement_ratio": round(self.backbone.ultimate_to_yield_displacement_ratio, 6),
                "rmse_n": round(self.backbone.rmse_n, 1),
                "delta_c_mm": round(self.backbone.delta_c_mm, 4),
            },
            "cyclic": {
                "alpha1": round(self.cyclic.alpha1, 6),
                "cd": round(self.cyclic.cd, 6),
                "gamma1": round(self.cyclic.gamma1, 6),
                "gamma2": round(self.cyclic.gamma2, 6),
                "rmse_n": round(self.cyclic.rmse_n, 1),
                "normalized_sse": self.cyclic.normalized_sse,
                "num_points": self.cyclic.num_points,
            },
        }


@dataclass(frozen=True)
class DamageStateThreshold:
    """保存一个方向某一损伤状态对应的整体响应与层间位移角。

    参数:
        direction: 推覆方向，取 ``X`` 或 ``Y``。
        symbol: 损伤状态符号 DS1--DS4。
        name: 损伤状态英文名称。
        definition: 用于定位损伤状态的整体推覆判据。
        reached: 当前推覆分析是否实际达到该判据。
        roof_displacement_mm: 判据对应的屋顶位移，单位 mm；未达到时为 None。
        base_shear_n: 判据对应的基底剪力，单位 N；未达到时为 None。
        force_ratio_to_peak: 当前基底剪力与原始推覆峰值剪力之比；未达到时为 None。
        secant_stiffness_ratio: 当前整体割线刚度与标定初始刚度之比；未达到时为 None。
        storey_drift_ratios: 由低到高的各层层间位移角；未达到时为空元组。
        maximum_interstory_drift_ratio: 各层层间位移角绝对值的最大值；未达到时为 None。
        critical_storey: 最大层间位移角所在楼层；未达到时为 None。
        lower_bound_drift_ratio: 判据未达到时，以推覆终点最大层间位移角表示的阈值下限。
        note: 判据识别或未达到原因的说明。
    """

    direction: str
    symbol: str
    name: str
    definition: str
    reached: bool
    roof_displacement_mm: float | None
    base_shear_n: float | None
    force_ratio_to_peak: float | None
    secant_stiffness_ratio: float | None
    storey_drift_ratios: tuple[float, ...]
    maximum_interstory_drift_ratio: float | None
    critical_storey: str | None
    lower_bound_drift_ratio: float | None = None
    note: str = ""

    def to_dict(self, storey_names: tuple[str, ...]) -> dict[str, object]:
        """返回适合写入 CSV 和 JSON 的平面字典。

        参数:
            storey_names: 与 ``storey_drift_ratios`` 顺序一致的楼层名称。
        """
        result: dict[str, object] = {
            "direction": self.direction,
            "damage_state": self.symbol,
            "description": self.name,
            "definition": self.definition,
            "reached": self.reached,
            "roof_displacement_mm": self.roof_displacement_mm,
            "base_shear_N": self.base_shear_n,
            "force_ratio_to_peak": self.force_ratio_to_peak,
            "secant_stiffness_ratio": self.secant_stiffness_ratio,
            "maximum_interstory_drift_ratio": self.maximum_interstory_drift_ratio,
            "critical_storey": self.critical_storey,
            "lower_bound_drift_ratio": self.lower_bound_drift_ratio,
            "note": self.note,
        }
        for index, storey_name in enumerate(storey_names):
            result[f"storey_{index + 1}_name"] = storey_name
            result[f"storey_{index + 1}_drift_ratio"] = self.storey_drift_ratios[index] if index < len(self.storey_drift_ratios) else None
        return result


def bilinearize_pushover(
    displacement_mm: np.ndarray,
    force_n: np.ndarray,
    *,
    initial_stiffness_fraction: float = 0.02,
    damage_stiffness_ratio: float = 0.2,
    delta_c_margin: float = 1.1,
    resample_points: int = 400,
) -> BilinearBackbone:
    """对单调推覆曲线做等面积双线性化，并确定完全损伤位移。

    参数:
        displacement_mm: 屋顶位移序列，单位 mm。
        force_n: 对应的基底剪力序列，单位 N。
        initial_stiffness_fraction: 用峰值位移的这一比例以内的点最小二乘拟合初始刚度 K0；
        damage_stiffness_ratio: 完全损伤判据，割线刚度退化到该比例乘 K0 时取为 ΔC。
        delta_c_margin: ΔC 相对 δu 的最小放大倍数，保证骨架第三点在第二点右侧。
        resample_points: 等距重采样点数，原始推覆步长不均匀，重采样后再做数值积分。

    输出:
        BilinearBackbone: 屋顶尺度的等效双线性骨架。
    """
    u_raw = np.asarray(displacement_mm, dtype=float)
    v_raw = np.asarray(force_n, dtype=float)

    # 只保留位移为正的加载点，并按位移升序排列
    positive = u_raw > 0.0
    u_sorted, v_sorted = u_raw[positive], v_raw[positive]
    order = np.argsort(u_sorted)
    u_sorted, v_sorted = u_sorted[order], v_sorted[order]

    grid = np.linspace(float(u_sorted[0]), float(u_sorted[-1]), resample_points)
    curve = np.interp(grid, u_sorted, v_sorted)

    peak_index = int(np.argmax(curve))
    peak_force = float(curve[peak_index])
    delta_u = float(grid[peak_index])
    vu = peak_force

    # 初始刚度：对弹性段做过原点最小二乘，K0 = Σ(u·V)/Σ(u²)
    elastic_limit = delta_u * initial_stiffness_fraction
    elastic = grid <= elastic_limit
    k0 = float(np.sum(grid[elastic] * curve[elastic]) / np.sum(grid[elastic] ** 2))

    # 等面积双线性化：令骨架 O→(δy,Vy)→(δu,Vu) 与原曲线在 [0, δu] 上面积相等，
    # 面积条件对 Vy 是线性的，解析解为 Vy = (2A − Vu·δu)/(δu − Vu/K0)
    area = float(np.trapezoid(curve[grid <= delta_u], grid[grid <= delta_u]))
    elastic_delta = vu / k0
    if delta_u <= elastic_delta:
        raise ValueError(f"极限位移 {delta_u:.4g} mm 不大于弹性位移 {elastic_delta:.4g} mm，无法双线性化")
    vy = (2.0 * area - vu * delta_u) / (delta_u - elastic_delta)
    delta_y = vy / k0

    # 完全损伤位移：在 δu 之后找割线刚度退化到 damage_stiffness_ratio·K0 的位置
    notes: list[str] = []
    secant = curve / grid
    damaged = np.nonzero((grid > delta_u) & (secant <= damage_stiffness_ratio * k0))[0]
    if damaged.size:
        delta_c = float(grid[damaged[0]])
    else:
        delta_c = float(grid[-1])
        notes.append(
            f"推覆范围内割线刚度未退化到 {damage_stiffness_ratio:g}·K0，ΔC 取分析终点位移；"
            "如需真实的完全损伤位移，应把推覆目标位移加大到出现承载力下降"
        )
    # 骨架第三点必须落在第二点右侧，否则 Hysteretic 材料第三段斜率无定义
    if delta_c < delta_u * delta_c_margin:
        delta_c = delta_u * delta_c_margin
        notes.append(f"按 ΔC ≥ {delta_c_margin:g}·δu 外推完全损伤位移")

    return BilinearBackbone(
        k0_n_per_mm=k0,
        vy_n=float(vy),
        delta_y_mm=float(delta_y),
        vu_n=float(vu),
        delta_u_mm=float(delta_u),
        delta_c_mm=float(delta_c),
        peak_force_n=peak_force,
        end_displacement_mm=float(grid[-1]),
        notes=tuple(notes),
    )


def yield_acceleration_g(vy_n: float, weight_n: float, alpha1: float) -> float:
    """由屈服基底剪力反推设计地震力 SAy。

    参数:
        vy_n: 屈服基底剪力 Vy，单位 N。
        weight_n: 建筑总重量 W，单位 N。
        alpha1: 有效模态质量参与系数 α1。

    输出:
        float: SAy，单位 g，满足 Vy = SAy·α1·W。
    """
    return vy_n / (alpha1 * weight_n)


def complete_damage_drift(delta_c_mm: float, building_height_mm: float, roof_to_story_factor: float = 1.0) -> float:
    """把完全损伤屋顶位移换算为层间位移角 θC。

    参数:
        delta_c_mm: 完全损伤屋顶位移 ΔC，单位 mm。
        building_height_mm: 建筑总高 H，单位 mm。
        roof_to_story_factor: 屋顶位移角到代表性层间位移角的放大系数，
            均匀假设取 1.0；若按第一模态的最大层间位移角，可用模态形状算得（本项目约 1.05）。

    输出:
        float: θC = ΔC/H × 放大系数，无量纲。
    """
    return delta_c_mm / building_height_mm * roof_to_story_factor


def load_pushover_curve(path: Path) -> tuple[np.ndarray, np.ndarray]:
    """读取单调推覆结果 CSV。

    参数:
        path: 推覆结果文件，需要 `roof_displacement_mm` 与 `base_shear_N` 两列。

    输出:
        tuple: (屋顶位移 mm, 基底剪力 N)。
    """
    table = pd.read_csv(path)
    return table["roof_displacement_mm"].to_numpy(dtype=float), table["base_shear_N"].to_numpy(dtype=float)


def _load_pushover_storey_shear_factors(axial_force_csv: Path, storey_names: tuple[str, ...], floor_elevations_mm: tuple[float, ...]) -> tuple[float, ...]:
    """由重力轴力恢复推覆荷载模式对应的各层剪力系数。

    各层 pier 轴力总和是该层及以上总重力；相邻层差值给出本层地震重量。推覆采用
    ``m_i h_i`` 分配楼层侧向力，因此第 i 层剪力为第 i 层及以上侧向力之和。

    参数:
        axial_force_csv: 重力分析后各 pier 初始轴力结果。
        storey_names: 由低到高的楼层名称。
        floor_elevations_mm: 由低到高的楼板相对基础标高，单位 mm。

    输出:
        tuple[float, ...]: 各层剪力与基底剪力之比，由低到高排列。
    """
    table = pd.read_csv(axial_force_csv)
    cumulative_weights_n = np.array([abs(float(table.loc[table["storey_id"] == storey_name, "axial_force_N"].sum())) for storey_name in storey_names], dtype=float)
    storey_weights_n = np.append(cumulative_weights_n[:-1] - cumulative_weights_n[1:], cumulative_weights_n[-1])
    floor_force_weights = storey_weights_n * np.asarray(floor_elevations_mm, dtype=float)
    normalized_floor_forces = floor_force_weights / np.sum(floor_force_weights)
    return tuple(float(np.sum(normalized_floor_forces[index:])) for index in range(len(storey_names)))


def load_cyclic_hysteresis(path: Path, *, keep_complete_loops_only: bool = False) -> tuple[np.ndarray, np.ndarray]:
    """读取往复推覆结果 CSV，默认丢掉没跑完的最后一个循环。

    参数:
        path: 往复推覆结果文件，需要 `roof_displacement_mm`、`base_shear_N`，
            可选 `branch`、`drift_level_percent` 两列用于判断循环是否完整。
        keep_complete_loops_only: 为 True 时只保留四个分支齐全的漂移幅值。

    输出:
        tuple: (屋顶位移 mm, 基底剪力 N)，按加载历史顺序排列。
    """
    table = pd.read_csv(path)
    if keep_complete_loops_only and {"branch", "drift_level_percent"} <= set(table.columns):
        complete_levels = [
            float(level)
            for level, group in table.groupby("drift_level_percent")
            if set(CYCLIC_BRANCHES) <= set(group["branch"])
        ]
        if complete_levels:
            table = table[table["drift_level_percent"] <= max(complete_levels)]
    return table["roof_displacement_mm"].to_numpy(dtype=float), table["base_shear_N"].to_numpy(dtype=float)


def sample_hysteresis_points(
    displacement_mm: np.ndarray,
    force_n: np.ndarray,
    *,
    points_per_segment: int = DEFAULT_POINTS_PER_SEGMENT,
) -> tuple[np.ndarray, np.ndarray]:
    """按位移单调性把滞回历史切段并抽样，减少校准用的数据点。

    每段内等距抽样，段首段尾（即滞回环的转折点）一定保留，因此代理模型
    的加载路径不会跨过转折点，抽样后的力残差仍然可比。

    参数:
        displacement_mm: 屋顶位移历史，单位 mm，按加载顺序。
        force_n: 对应基底剪力历史，单位 N。
        points_per_segment: 每个单调加载段最多保留的点数。

    输出:
        tuple: (抽样后的位移 mm, 抽样后的力 N)，仍按加载顺序排列。
    """
    u = np.asarray(displacement_mm, dtype=float)
    v = np.asarray(force_n, dtype=float)

    direction = np.sign(np.diff(u))
    direction[direction == 0] = 1.0
    breaks = np.nonzero(direction[1:] != direction[:-1])[0] + 1
    starts = np.concatenate(([0], breaks))
    ends = np.concatenate((breaks, [len(u) - 1]))

    picked: list[int] = []
    for start, end in zip(starts, ends):
        span = end - start + 1
        if span <= points_per_segment:
            picked.extend(range(start, end + 1))
        else:
            picked.extend(np.linspace(start, end, points_per_segment).round().astype(int).tolist())

    indices = sorted(set(picked))
    return u[indices], v[indices]


def _prepare_monotonic_curve(displacement_mm: np.ndarray, force_n: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """清理单调推覆数据，只保留有限的正向位移点并按位移排序。

    参数:
        displacement_mm: 屋顶位移序列，单位 mm。
        force_n: 基底剪力序列，单位 N。

    输出:
        tuple: 清理并排序后的位移和剪力数组。
    """
    displacement = np.asarray(displacement_mm, dtype=float)
    force = np.asarray(force_n, dtype=float)
    selected = (displacement > 0.0) & np.isfinite(displacement) & np.isfinite(force)
    displacement = displacement[selected]
    force = force[selected]
    order = np.argsort(displacement)
    return displacement[order], force[order]


def _estimate_initial_stiffness(displacement_mm: np.ndarray, force_n: np.ndarray, initial_stiffness_fraction: float) -> float:
    """用曲线初段过原点最小二乘估计优化初值 K。

    参数:
        displacement_mm: 已按升序排列的正向位移，单位 mm。
        force_n: 对应基底剪力，单位 N。
        initial_stiffness_fraction: 初段位移上限占最大位移的比例。

    输出:
        float: 初始刚度估计值，单位 N/mm。
    """
    elastic = displacement_mm <= float(displacement_mm[-1]) * initial_stiffness_fraction
    if np.count_nonzero(elastic) < 3:
        elastic = np.arange(len(displacement_mm)) < min(5, len(displacement_mm))
    return float(np.sum(displacement_mm[elastic] * force_n[elastic]) / np.sum(displacement_mm[elastic] ** 2))


def masonry_shear_monotonic_forces(
    displacement_mm: np.ndarray,
    k0_n_per_mm: float,
    yield_force_n: float,
    maximum_force_n: float,
    ultimate_force_n: float,
    maximum_displacement_mm: float,
    ultimate_displacement_mm: float,
) -> np.ndarray:
    """按 MasonryShearMat 的三折线骨架计算单调力。

    参数:
        displacement_mm: 待计算的位移序列，单位 mm。
        k0_n_per_mm: 弹性刚度 K。
        yield_force_n: 屈服剪力 Vy。
        maximum_force_n: 最大剪力 Vmax。
        ultimate_force_n: 极限点剪力 Vu。
        maximum_displacement_mm: 最大剪力对应位移 umax。
        ultimate_displacement_mm: 极限位移 uu。

    输出:
        ndarray: 与位移序列对应的剪力；峰后直线降至零后保持为零。
    """
    displacement = np.asarray(displacement_mm, dtype=float)
    absolute_displacement = np.abs(displacement)
    yield_displacement_mm = yield_force_n / k0_n_per_mm
    hardening_stiffness = (maximum_force_n - yield_force_n) / (maximum_displacement_mm - yield_displacement_mm)
    post_peak_stiffness = (ultimate_force_n - maximum_force_n) / (ultimate_displacement_mm - maximum_displacement_mm)
    absolute_force = np.where(
        absolute_displacement <= yield_displacement_mm,
        k0_n_per_mm * absolute_displacement,
        np.where(
            absolute_displacement <= maximum_displacement_mm,
            yield_force_n + hardening_stiffness * (absolute_displacement - yield_displacement_mm),
            np.maximum(0.0, maximum_force_n + post_peak_stiffness * (absolute_displacement - maximum_displacement_mm)),
        ),
    )
    return np.sign(displacement) * absolute_force


def calibrate_masonry_shear_backbone(
    displacement_mm: np.ndarray,
    force_n: np.ndarray,
    *,
    initial_stiffness_fraction: float = 0.05,
    ultimate_displacement_reference_mm: float | None = None,
) -> MasonryShearBackboneCalibration:
    """联合最小二乘标定 X 向 MasonryShearMat 的六个物理骨架参数。

    优化变量经过物理参数化，始终满足 ``Vy<Vmax``、``Vu<Vmax`` 和
    ``uy<umax<uu``。MasonryShearMat 在 umax 后只有一条直线，因此单调
    曲线只能独立识别峰后斜率，不能仅凭力残差唯一分离 Vu 与 uu；这里将
    uu 对最后一个推覆位移作最小二乘锚定，使六参数解唯一且保留终点含义。

    参数:
        displacement_mm: X 向单调推覆屋顶位移，单位 mm。
        force_n: X 向单调推覆基底剪力，单位 N。
        initial_stiffness_fraction: 用于产生 K 优化初值的曲线初段比例。
        ultimate_displacement_reference_mm: uu 的参考值；None 时采用推覆终点位移。

    输出:
        MasonryShearBackboneCalibration: 六个骨架参数及拟合误差。
    """
    displacement, force = _prepare_monotonic_curve(displacement_mm, force_n)
    force_scale = float(np.max(force))
    displacement_scale = float(displacement[-1])
    stiffness_estimate = _estimate_initial_stiffness(displacement, force, initial_stiffness_fraction)
    peak_index = int(np.argmax(force))
    peak_displacement = float(displacement[peak_index])
    ultimate_reference = displacement_scale if ultimate_displacement_reference_mm is None else float(ultimate_displacement_reference_mm)
    minimum_span = max(displacement_scale * 1.0e-6, 1.0e-8)

    # 参数依次为 K、Vmax、Vy/Vmax、Vu/Vmax、umax-uy、uu-umax。
    yield_ratio_initial = 0.7
    ultimate_ratio_initial = float(np.clip(force[-1] / force_scale, 0.05, 0.95))
    yield_displacement_initial = yield_ratio_initial * force_scale / stiffness_estimate
    maximum_span_initial = max(peak_displacement - yield_displacement_initial, 0.05 * displacement_scale)
    ultimate_span_initial = max(ultimate_reference - yield_displacement_initial - maximum_span_initial, 0.05 * displacement_scale)
    initial = np.array([stiffness_estimate, force_scale, yield_ratio_initial, ultimate_ratio_initial, maximum_span_initial, ultimate_span_initial])
    lower = np.array([0.05 * stiffness_estimate, 0.5 * force_scale, 0.05, 0.0, minimum_span, minimum_span])
    upper = np.array([20.0 * stiffness_estimate, 2.0 * force_scale, 0.99, 0.999, 2.0 * displacement_scale, 3.0 * displacement_scale])
    initial = np.minimum(np.maximum(initial, lower * 1.001), upper * 0.999)

    def physical_parameters(parameters: np.ndarray) -> tuple[float, float, float, float, float, float]:
        """把有界优化变量换算成 K、Vy、Vmax、Vu、umax 和 uu。"""
        stiffness, maximum_force, yield_ratio, ultimate_ratio, maximum_span, ultimate_span = (float(value) for value in parameters)
        yield_force = yield_ratio * maximum_force
        maximum_displacement = yield_force / stiffness + maximum_span
        ultimate_displacement = maximum_displacement + ultimate_span
        return stiffness, yield_force, maximum_force, ultimate_ratio * maximum_force, maximum_displacement, ultimate_displacement

    def normalized_residual(parameters: np.ndarray) -> np.ndarray:
        """返回力残差和用于消除 Vu、uu 共线不唯一性的终点位移残差。"""
        stiffness, yield_force, maximum_force, ultimate_force, maximum_displacement, ultimate_displacement = physical_parameters(parameters)
        simulated = masonry_shear_monotonic_forces(displacement, stiffness, yield_force, maximum_force, ultimate_force, maximum_displacement, ultimate_displacement)
        displacement_anchor = (ultimate_displacement - ultimate_reference) / displacement_scale
        return np.concatenate(((simulated - force) / force_scale, np.array([displacement_anchor])))

    fit = least_squares(normalized_residual, x0=initial, bounds=(lower, upper), x_scale="jac", max_nfev=2000)
    stiffness, yield_force, maximum_force, ultimate_force, maximum_displacement, ultimate_displacement = physical_parameters(fit.x)
    simulated = masonry_shear_monotonic_forces(displacement, stiffness, yield_force, maximum_force, ultimate_force, maximum_displacement, ultimate_displacement)
    return MasonryShearBackboneCalibration(
        k0_n_per_mm=stiffness,
        yield_force_n=yield_force,
        maximum_force_n=maximum_force,
        ultimate_force_n=ultimate_force,
        yield_displacement_mm=yield_force / stiffness,
        maximum_displacement_mm=maximum_displacement,
        ultimate_displacement_mm=ultimate_displacement,
        rmse_n=float(np.sqrt(np.mean((simulated - force) ** 2))),
        num_points=len(force),
    )


def simulate_masonry_shear_forces(backbone: MasonryShearBackboneCalibration, cyclic_parameters: tuple[float, float, float], displacement_mm: np.ndarray) -> np.ndarray:
    """用项目已有 MasonryShearMat 复现给定位移历史的力响应。

    参数:
        backbone: 已由 X 向单调推覆标定的材料骨架。
        cyclic_parameters: 按顺序排列的 alpha、gamma 和 beta。
        displacement_mm: 控制位移历史，单位 mm。

    输出:
        ndarray: 与位移历史对应的材料力，单位 N。
    """
    alpha, gamma, beta = cyclic_parameters
    ops.wipe()
    ops.uniaxialMaterial("MasonryShearMat", 1, backbone.k0_n_per_mm, backbone.maximum_force_n, backbone.ultimate_displacement_mm, backbone.yield_force_n / backbone.maximum_force_n, backbone.ultimate_force_n / backbone.maximum_force_n, backbone.maximum_displacement_mm / backbone.ultimate_displacement_mm, alpha, gamma, beta)
    ops.testUniaxialMaterial(1)
    forces = np.empty(len(displacement_mm), dtype=float)
    for index, displacement in enumerate(displacement_mm):
        ops.setStrain(float(displacement))
        forces[index] = float(ops.getStress())
    ops.wipe()
    return forces


def calibrate_masonry_shear_cyclic(displacement_mm: np.ndarray, force_n: np.ndarray, backbone: MasonryShearBackboneCalibration) -> MasonryShearCyclicCalibration:
    """固定 X 向单调骨架后，最小二乘标定 MasonryShearMat 的三个循环参数。

    参数:
        displacement_mm: 抽样后的 X 向往复位移历史，单位 mm。
        force_n: 抽样后的三维宏模型 X 向基底剪力，单位 N。
        backbone: X 向单调推覆标定得到的固定骨架。

    输出:
        MasonryShearCyclicCalibration: alpha、gamma、beta 及拟合误差。
    """
    displacement = np.asarray(displacement_mm, dtype=float)
    force = np.asarray(force_n, dtype=float)

    def normalized_residual(parameters: np.ndarray) -> np.ndarray:
        """返回一组剪切循环参数对应的归一化力残差。"""
        simulated = simulate_masonry_shear_forces(backbone, tuple(float(value) for value in parameters), displacement)
        return (simulated - force) / backbone.maximum_force_n

    def normalized_sse(parameters: np.ndarray) -> float:
        """返回用于全局搜索的归一化残差平方和。"""
        residual = normalized_residual(parameters)
        return float(np.mean(residual**2))

    # gamma 控制分段状态转换，目标函数对它并非处处光滑；采用固定随机种子的全局最小二乘搜索，避免局部梯度停在初值。
    fit = differential_evolution(normalized_sse, bounds=((0.05, 2.0), (0.01, 0.99), (0.0, 1.0)), seed=42, popsize=8, maxiter=50, tol=1.0e-7, polish=True, workers=1)
    alpha, gamma, beta = (float(value) for value in fit.x)
    simulated_force_n = simulate_masonry_shear_forces(backbone, (alpha, gamma, beta), displacement)
    residual_n = simulated_force_n - force
    sse_n2 = float(np.sum(residual_n**2))
    return MasonryShearCyclicCalibration(alpha, gamma, beta, float(np.sqrt(np.mean(residual_n**2))), sse_n2 / (backbone.maximum_force_n**2 * len(force)), len(force))


def calibrate_masonry_shear_from_results(pushover_csv: Path, cyclic_csv: Path, *, building_height_mm: float, points_per_segment: int = DEFAULT_POINTS_PER_SEGMENT, keep_complete_loops_only: bool = True) -> MasonryShearCalibration:
    """从 X 向单调和往复分析结果分两阶段标定整体 MasonryShearMat 代理模型。

    参数:
        pushover_csv: X 向单调推覆结果 CSV 路径。
        cyclic_csv: X 向往复推覆结果 CSV 路径。
        building_height_mm: 建筑总高，单位 mm。
        points_per_segment: 每个往复单调分支保留的最大抽样点数。
        keep_complete_loops_only: 是否只采用完整往复循环。

    输出:
        MasonryShearCalibration: 单调骨架、循环参数和抽样数据。
    """
    pushover_displacement_mm, pushover_force_n = load_pushover_curve(pushover_csv)
    backbone = calibrate_masonry_shear_backbone(pushover_displacement_mm, pushover_force_n)
    cyclic_displacement_mm, cyclic_force_n = load_cyclic_hysteresis(cyclic_csv, keep_complete_loops_only=keep_complete_loops_only)
    sampled_displacement_mm, sampled_force_n = sample_hysteresis_points(cyclic_displacement_mm, cyclic_force_n, points_per_segment=points_per_segment)
    cyclic = calibrate_masonry_shear_cyclic(sampled_displacement_mm, sampled_force_n, backbone)
    return MasonryShearCalibration(building_height_mm, backbone, cyclic, sampled_displacement_mm, sampled_force_n)


def masonry_bending_monotonic_forces(
    displacement_mm: np.ndarray,
    k0_n_per_mm: float,
    maximum_force_n: float,
    yield_to_maximum_force_ratio: float,
    ultimate_to_yield_displacement_ratio: float,
) -> np.ndarray:
    """计算 MasonryBendingMat 对称单调骨架的解析力。

    参数:
        displacement_mm: 待计算的位移序列。
        k0_n_per_mm: 初始弹性刚度 K0。
        maximum_force_n: 最大力 Fmax。
        yield_to_maximum_force_ratio: 屈服力与最大力之比 C1。
        ultimate_to_yield_displacement_ratio: 极限位移与屈服位移之比 μ。

    输出:
        ndarray: 与位移序列对应的骨架力。
    """
    displacement = np.asarray(displacement_mm, dtype=float)
    yield_force_n = yield_to_maximum_force_ratio * maximum_force_n
    yield_displacement_mm = yield_force_n / k0_n_per_mm
    ultimate_displacement_mm = ultimate_to_yield_displacement_ratio * yield_displacement_mm
    post_yield_stiffness = (maximum_force_n - yield_force_n) / (ultimate_displacement_mm - yield_displacement_mm)
    absolute_displacement = np.abs(displacement)
    absolute_force = np.where(
        absolute_displacement <= yield_displacement_mm,
        k0_n_per_mm * absolute_displacement,
        np.where(absolute_displacement <= ultimate_displacement_mm, yield_force_n + post_yield_stiffness * (absolute_displacement - yield_displacement_mm), maximum_force_n),
    )
    return np.sign(displacement) * absolute_force


def calibrate_masonry_bending_backbone(
    displacement_mm: np.ndarray,
    force_n: np.ndarray,
    *,
    initial_stiffness_fraction: float = 0.02,
) -> MasonryBendingBackboneCalibration:
    """固定初始刚度和实测最大力，仅最小二乘标定双向弯曲骨架的 Vy 和 umax。

    参数:
        displacement_mm: 单调推覆屋顶位移，单位 mm。
        force_n: 单调推覆基底剪力，单位 N。
        initial_stiffness_fraction: 用于直接估计并固定 K 的曲线初段比例。

    输出:
        MasonryBendingBackboneCalibration: 单调骨架及拟合误差。
    """
    displacement, force = _prepare_monotonic_curve(displacement_mm, force_n)
    stiffness_estimate = _estimate_initial_stiffness(displacement, force, initial_stiffness_fraction)
    force_scale = float(np.max(force))
    displacement_scale = float(displacement[-1])
    peak_displacement = float(displacement[int(np.argmax(force))])
    minimum_span = max(displacement_scale * 1.0e-6, 1.0e-8)

    # 固定 K 和 Vmax，优化 Vy/Vmax、umax-uy，自动保证 uy<umax 和 Vy<Vmax。
    yield_ratio_initial = 0.7
    yield_displacement_initial = yield_ratio_initial * force_scale / stiffness_estimate
    hardening_span_initial = max(peak_displacement - yield_displacement_initial, 0.05 * displacement_scale)
    initial = np.array([yield_ratio_initial, hardening_span_initial])
    lower = np.array([0.05, minimum_span])
    upper = np.array([0.99, 2.0 * displacement_scale])
    initial = np.minimum(np.maximum(initial, lower * 1.001), upper * 0.999)

    def physical_parameters(parameters: np.ndarray) -> tuple[float, float, float, float]:
        """把优化变量换算成物理参数；parameters 为 Vy/Vmax 和 umax-uy。"""
        yield_ratio, hardening_span = (float(value) for value in parameters)
        stiffness, maximum_force = stiffness_estimate, force_scale
        yield_force = yield_ratio * maximum_force
        maximum_displacement = yield_force / stiffness + hardening_span
        return stiffness, yield_force, maximum_force, maximum_displacement

    def normalized_residual(parameters: np.ndarray) -> np.ndarray:
        """返回归一化力残差；parameters 为两个待标定变量。"""
        stiffness, yield_force, maximum_force, maximum_displacement = physical_parameters(parameters)
        simulated = masonry_bending_monotonic_forces(displacement, stiffness, maximum_force, yield_force / maximum_force, maximum_displacement / (yield_force / stiffness))
        return (simulated - force) / force_scale

    fit = least_squares(normalized_residual, x0=initial, bounds=(lower, upper), x_scale="jac", max_nfev=2000)
    k0_n_per_mm, yield_force_n, maximum_force_n, ultimate_displacement_mm = physical_parameters(fit.x)
    yield_displacement_mm = yield_force_n / k0_n_per_mm
    yield_ratio = yield_force_n / maximum_force_n
    ductility_ratio = ultimate_displacement_mm / yield_displacement_mm
    simulated_force_n = masonry_bending_monotonic_forces(displacement, k0_n_per_mm, maximum_force_n, yield_ratio, ductility_ratio)
    damage_reference = bilinearize_pushover(displacement, force)
    return MasonryBendingBackboneCalibration(
        k0_n_per_mm=k0_n_per_mm,
        maximum_force_n=maximum_force_n,
        ultimate_displacement_mm=ultimate_displacement_mm,
        yield_to_maximum_force_ratio=yield_ratio,
        ultimate_to_yield_displacement_ratio=ductility_ratio,
        yield_force_n=yield_force_n,
        yield_displacement_mm=yield_displacement_mm,
        rmse_n=float(np.sqrt(np.mean((simulated_force_n - force) ** 2))),
        delta_c_mm=damage_reference.delta_c_mm,
    )


def simulate_masonry_bending_forces(
    backbone: MasonryBendingBackboneCalibration,
    cyclic_parameters: tuple[float, float, float, float],
    displacement_mm: np.ndarray,
) -> np.ndarray:
    """用项目已有 MasonryBendingMat 复现给定位移历史的力响应。

    参数:
        backbone: 已由单调推覆标定的材料骨架。
        cyclic_parameters: 按顺序排列的 alpha1、CD、gamma1 和 gamma2。
        displacement_mm: 控制位移历史，单位 mm。

    输出:
        ndarray: 与位移历史对应的材料力，单位 N。
    """
    alpha1, cd, gamma1, gamma2 = cyclic_parameters
    ops.wipe()
    ops.uniaxialMaterial("MasonryBendingMat", 1, backbone.k0_n_per_mm, backbone.maximum_force_n, backbone.ultimate_displacement_mm, backbone.ultimate_displacement_mm, backbone.yield_to_maximum_force_ratio, alpha1, cd, gamma1, gamma2, 0.0)
    ops.testUniaxialMaterial(1)
    forces = np.empty(len(displacement_mm), dtype=float)
    for index, displacement in enumerate(displacement_mm):
        ops.setStrain(float(displacement))
        forces[index] = float(ops.getStress())
    ops.wipe()
    return forces


def calibrate_masonry_bending_cyclic(
    displacement_mm: np.ndarray,
    force_n: np.ndarray,
    backbone: MasonryBendingBackboneCalibration,
    *,
    initial_parameters: tuple[tuple[float, float, float, float], ...] = ((0.1, 0.1, 0.8, 1.2),),
) -> MasonryBendingCyclicCalibration:
    """在固定单调骨架后，最小二乘标定四个 MasonryBendingMat 循环参数。

    参数:
        displacement_mm: 抽样后的往复位移历史，单位 mm。
        force_n: 抽样后的三维宏模型基底剪力，单位 N。
        backbone: 单调推覆标定得到的固定骨架。
        initial_parameters: 初始值组合，每组依次为 alpha1、CD、gamma1、gamma2；选择拟合残差最小的一组结果。

    输出:
        MasonryBendingCyclicCalibration: 四个循环参数及拟合误差。
    """
    displacement = np.asarray(displacement_mm, dtype=float)
    force = np.asarray(force_n, dtype=float)

    def normalized_residual(parameters: np.ndarray) -> np.ndarray:
        """返回一组循环参数对应的归一化力残差。"""
        simulated = simulate_masonry_bending_forces(backbone, tuple(float(value) for value in parameters), displacement)
        return (simulated - force) / backbone.maximum_force_n

    # CD 下界取 MINIMUM_CYCLIC_CD：CD=0 会让第二卸载折点退化，越过卸载目标时产生刚度跳变。
    if not initial_parameters:
        raise ValueError("至少需要一组循环参数初始值")
    fits = []
    for initial in initial_parameters:
        candidate = least_squares(normalized_residual, x0=np.asarray(initial, dtype=float), bounds=(np.array([0.001, MINIMUM_CYCLIC_CD, MINIMUM_CYCLIC_GAMMA1, 0.05]), np.array([0.99, 3.0, 2.0, 3.0])), max_nfev=200)
        fits.append(candidate)
        if len(initial_parameters) > 1:
            rmse_kn = float(np.sqrt(np.mean(candidate.fun**2))) * backbone.maximum_force_n / 1000.0
            print(f"  循环初始值 {initial}: RMSE = {rmse_kn:.2f} kN")
    fit = min(fits, key=lambda candidate: candidate.cost)
    alpha1, cd, gamma1, gamma2 = (float(value) for value in fit.x)
    simulated_force_n = simulate_masonry_bending_forces(backbone, (alpha1, cd, gamma1, gamma2), displacement)
    residual_n = simulated_force_n - force
    sse_n2 = float(np.sum(residual_n**2))
    return MasonryBendingCyclicCalibration(alpha1, cd, gamma1, gamma2, float(np.sqrt(np.mean(residual_n**2))), sse_n2 / (backbone.maximum_force_n**2 * len(force)), len(force))


def calibrate_masonry_bending_from_results(
    pushover_csv: Path,
    cyclic_csv: Path,
    *,
    building_height_mm: float,
    alpha1_modal_participation: float = 0.75,
    weight_n: float | None = None,
    gravity_csv: Path | None = None,
    roof_to_story_factor: float = 1.0,
    points_per_segment: int = DEFAULT_POINTS_PER_SEGMENT,
    keep_complete_loops_only: bool = True,
    cyclic_initial_parameters: tuple[tuple[float, float, float, float], ...] = ((0.1, 0.1, 0.8, 1.2),),
) -> MasonryBendingCalibration:
    """从单调和往复分析结果分两阶段标定整体 MasonryBendingMat 代理模型。

    参数:
        pushover_csv: 单调推覆结果 CSV 路径。
        cyclic_csv: 往复推覆结果 CSV 路径。
        building_height_mm: 建筑总高，单位 mm。
        alpha1_modal_participation: 有效模态质量参与系数。
        weight_n: 建筑总重量，单位 N；None 时从 gravity_csv 读取。
        gravity_csv: 重力分析结果 CSV 路径。
        roof_to_story_factor: 屋顶位移角到代表性层间位移角的放大系数。
        points_per_segment: 每个往复单调分支保留的最大抽样点数。
        keep_complete_loops_only: 是否只采用完整往复循环。
        cyclic_initial_parameters: 循环拟合初始值组合，每组依次为 alpha1、CD、gamma1、gamma2。

    输出:
        MasonryBendingCalibration: 骨架、循环参数和等效模型参数。
    """
    if weight_n is None:
        if gravity_csv is None:
            raise ValueError("weight_n 与 gravity_csv 至少提供一个")
        weight_n = load_weight_n(gravity_csv)
    pushover_displacement_mm, pushover_force_n = load_pushover_curve(pushover_csv)
    backbone = calibrate_masonry_bending_backbone(pushover_displacement_mm, pushover_force_n)
    cyclic_displacement_mm, cyclic_force_n = load_cyclic_hysteresis(cyclic_csv, keep_complete_loops_only=keep_complete_loops_only)
    sampled_displacement_mm, sampled_force_n = sample_hysteresis_points(cyclic_displacement_mm, cyclic_force_n, points_per_segment=points_per_segment)
    cyclic = calibrate_masonry_bending_cyclic(sampled_displacement_mm, sampled_force_n, backbone, initial_parameters=cyclic_initial_parameters)
    return MasonryBendingCalibration(
        say_design_accel_g=backbone.yield_force_n / (alpha1_modal_participation * weight_n),
        complete_damage_drift_ratio=complete_damage_drift(backbone.delta_c_mm, building_height_mm, roof_to_story_factor),
        weight_n=weight_n,
        mass_t=weight_n / GRAVITY_MM_S2,
        building_height_mm=building_height_mm,
        backbone=backbone,
        cyclic=cyclic,
        sampled_displacement_mm=sampled_displacement_mm,
        sampled_force_n=sampled_force_n,
    )


def simulate_hysteretic_forces(
    backbone: BilinearBackbone,
    mass_t: float,
    kappa: float,
    displacement_mm: np.ndarray,
) -> np.ndarray:
    """用等效单自由度 Hysteretic 代理模型复现给定屋顶位移序列下的基底剪力。

    代理模型只有一层：骨架点直接用屋顶尺度的 (Vy, δy)、(Vu, δu)、(1.001Vu, ΔC)，
    因此单元内力就是可与实测直接比较的基底剪力。静力位移控制下质量与阻尼不参与，
    故 `damping_ratio` 传 0，同时跳过特征值分析。

    参数:
        backbone: 等效双线性骨架。
        mass_t: 建筑总质量，单位 t，静力分析中不影响结果。
        kappa: Hysteretic 捏拢系数，pinchX = 1 − κ、pinchY = κ。
        displacement_mm: 控制节点的屋顶位移序列，单位 mm，按加载顺序。

    输出:
        ndarray: 与位移序列对应的基底剪力，单位 N。
    """
    # κ 取 0 或 1 会让 Hysteretic 的捏拢点退化（切线刚度为零、求解器报奇异），
    # 将捏拢系数限制在开区间内
    kappa = min(max(float(kappa), 1.0e-3), 1.0 - 1.0e-3)

    # 用固定基础和仅允许水平平动的屋顶节点建立单自由度标定模型。
    ops.wipe()
    ops.model("basic", "-ndm", 2, "-ndf", 3)
    ops.node(0, 0.0, 0.0)
    ops.fix(0, 1, 1, 1)
    ops.node(1, 0.0, 0.0)
    ops.mass(1, mass_t, 0.0, 0.0)
    ops.fix(1, 0, 1, 1)

    # 正负向使用对称的力位移骨架，保留历史标定的第三控制点和捏拢系数。
    positive = (backbone.vy_n, backbone.delta_y_mm, backbone.vu_n, backbone.delta_u_mm, 1.001 * backbone.vu_n, backbone.delta_c_mm)
    negative = tuple(-value for value in positive)
    ops.uniaxialMaterial("Hysteretic", 1, *positive, *negative, 1.0 - kappa, kappa, 0.0, 0.0, 0.0)
    ops.element("zeroLength", 1, 0, 1, "-mat", 1, "-dir", 1, "-doRayleigh", 1)

    # 位移控制要求被控自由度上有非零参考荷载，因此先加一个单位水平荷载模式
    ops.timeSeries("Linear", 1)
    ops.pattern("Plain", 1, 1)
    ops.load(1, 1.0, 0.0, 0.0)
    ops.constraints("Transformation")
    ops.numberer("RCM")
    ops.system("FullGeneral")
    ops.test("NormDispIncr", 1.0e-8, 100)
    ops.algorithm("Newton")
    # 先给一个零增量的位移控制积分器，避免 analysis("Static") 提示没有指定 Integrator
    ops.integrator("DisplacementControl", 1, 1, 0.0)
    ops.analysis("Static")

    forces = np.empty(len(displacement_mm), dtype=float)
    failed = 0
    for index, target in enumerate(displacement_mm):
        if not _advance_to_displacement(1, float(target)):
            failed += 1
        forces[index] = _element_force(1)
    ops.wipe()

    if failed:
        print(f"  WARNING: kappa={kappa:.3f} 的代理分析有 {failed} 个位移点未收敛")
    return forces


def calibrate_kappa(
    displacement_mm: np.ndarray,
    force_n: np.ndarray,
    backbone: BilinearBackbone,
    mass_t: float,
    *,
    coarse_step: float = 0.05,
    fine_step: float = 0.01,
) -> KappaCalibration:
    """用最小二乘网格搜索标定 Hysteretic 捏拢系数 κ。

    参数:
        displacement_mm: 抽样后的屋顶位移历史，单位 mm。
        force_n: 抽样后的实测基底剪力，单位 N。
        backbone: 由单调推覆曲线得到的等效双线性骨架。
        mass_t: 建筑总质量，单位 t。
        coarse_step: 第一轮 κ 网格步长，搜索范围 [0, 1]。
        fine_step: 第二轮在最优点附近细化的步长。

    输出:
        KappaCalibration: 最优 κ 与误差诊断。
    """
    def residual_sum_of_squares(kappa: float) -> float:
        simulated = simulate_hysteretic_forces(backbone, mass_t, kappa, displacement_mm)
        return float(np.sum((simulated - force_n) ** 2))

    sse_by_kappa: dict[float, float] = {}
    for kappa in np.arange(0.0, 1.0 + 0.5 * coarse_step, coarse_step):
        sse_by_kappa[round(float(kappa), 6)] = residual_sum_of_squares(float(kappa))

    # 在粗网格最优点两侧各一个粗步长内细化
    coarse_best = min(sse_by_kappa, key=sse_by_kappa.get)
    lower = max(0.0, coarse_best - coarse_step)
    upper = min(1.0, coarse_best + coarse_step)
    for kappa in np.arange(lower, upper + 0.5 * fine_step, fine_step):
        key = round(float(kappa), 6)
        if key not in sse_by_kappa:
            sse_by_kappa[key] = residual_sum_of_squares(float(kappa))

    best_kappa = min(sse_by_kappa, key=sse_by_kappa.get)
    best_sse = sse_by_kappa[best_kappa]
    num_points = len(force_n)
    return KappaCalibration(
        kappa=best_kappa,
        rmse_n=math.sqrt(best_sse / num_points),
        normalized_sse=best_sse / (backbone.vu_n**2 * num_points),
        num_points=num_points,
        sse_by_kappa=sse_by_kappa,
    )


def load_weight_n(path: Path) -> float:
    """从重力分析结果读取建筑总重量。

    参数:
        path: 重力分析 CSV，需要 `applied_weight_N` 列。

    输出:
        float: 总重量 W，单位 N。
    """
    table = pd.read_csv(path)
    return float(table["applied_weight_N"].iloc[0])


def calibrate_from_results(
    pushover_csv: Path,
    cyclic_csv: Path,
    *,
    building_height_mm: float,
    alpha1: float = 0.75,
    weight_n: float | None = None,
    gravity_csv: Path | None = None,
    roof_to_story_factor: float = 1.0,
    points_per_segment: int = DEFAULT_POINTS_PER_SEGMENT,
    coarse_step: float = 0.01,
    fine_step: float = 0.01,
    keep_complete_loops_only: bool = False,
) -> HystereticCalibration:
    """从单体模型的推覆与滞回结果一次性标定四个 Hysteretic 参数。

    参数:
        pushover_csv: 单调推覆结果 CSV 路径。
        cyclic_csv: 往复推覆结果 CSV 路径。
        building_height_mm: 建筑总高 H，单位 mm，用于把屋顶位移换算为层间位移角。
        alpha1: 有效模态质量参与系数，与 Step 2 配置一致。
        weight_n: 建筑总重量 W，单位 N；为 None 时从 `gravity_csv` 读取。
        gravity_csv: 重力分析结果 CSV 路径，仅在 `weight_n` 为 None 时使用。
        roof_to_story_factor: 屋顶位移角到代表性层间位移角的放大系数。
        points_per_segment: 滞回历史每个单调段最多保留的抽样点数。
        coarse_step: κ 粗搜索步长。
        fine_step: κ 细化步长。
        keep_complete_loops_only: 为 True 时丢掉没跑完的最后一个循环。

    输出:
        HystereticCalibration: 标定结果与中间量。
    """
    if weight_n is None:
        if gravity_csv is None:
            raise ValueError("weight_n 与 gravity_csv 至少提供一个，用于反推 SAy")
        weight_n = load_weight_n(gravity_csv)
    mass_t = weight_n / GRAVITY_MM_S2

    # 单调推覆 → SAy、λ、θC
    pushover_displacement, pushover_force = load_pushover_curve(pushover_csv)
    backbone = bilinearize_pushover(pushover_displacement, pushover_force)
    say_g = yield_acceleration_g(backbone.vy_n, weight_n, alpha1)
    lambda_ratio = backbone.vy_n / backbone.vu_n
    theta_c = complete_damage_drift(backbone.delta_c_mm, building_height_mm, roof_to_story_factor)

    # 往复推覆 → κ（抽样后最小二乘）
    cyclic_displacement, cyclic_force = load_cyclic_hysteresis(cyclic_csv, keep_complete_loops_only=keep_complete_loops_only)
    sampled_displacement, sampled_force = sample_hysteresis_points(
        cyclic_displacement, cyclic_force, points_per_segment=points_per_segment
    )
    kappa_result = calibrate_kappa(sampled_displacement, sampled_force, backbone, mass_t, coarse_step=coarse_step, fine_step=fine_step)

    return HystereticCalibration(
        say_design_accel_g=say_g,
        lambda_yield_over_ultimate=lambda_ratio,
        complete_damage_drift_ratio=theta_c,
        kappa_hysteretic=kappa_result.kappa,
        backbone=backbone,
        weight_n=weight_n,
        mass_t=mass_t,
        yield_shear_ratio=backbone.vy_n / weight_n,
        suggested_mu_ductility_ratio=backbone.delta_u_mm / backbone.delta_y_mm,
        roof_yield_drift_ratio=backbone.delta_y_mm / building_height_mm,
        roof_ultimate_drift_ratio=backbone.delta_u_mm / building_height_mm,
        building_height_mm=building_height_mm,
        kappa_calibration=kappa_result,
        sampled_displacement_mm=sampled_displacement,
        sampled_force_n=sampled_force,
    )


def write_fit_table(calibration: HystereticCalibration, path: Path) -> pd.DataFrame:
    """写出抽样点上实测力与代理模型力的对照表，用于检查 κ 标定质量。

    参数:
        calibration: `calibrate_from_results` 的结果，提供抽样点、骨架与最优 κ。
        path: 输出 CSV 路径，父目录会自动创建。

    输出:
        DataFrame: 含位移、实测力、模拟力与残差四列，同时写入 CSV。
    """
    simulated = simulate_hysteretic_forces(
        calibration.backbone,
        calibration.mass_t,
        calibration.kappa_hysteretic,
        calibration.sampled_displacement_mm,
    )
    table = pd.DataFrame(
        {
            "displacement_mm": calibration.sampled_displacement_mm,
            "measured_force_n": calibration.sampled_force_n,
            "simulated_force_n": simulated,
            "residual_n": simulated - calibration.sampled_force_n,
        }
    )
    path.parent.mkdir(parents=True, exist_ok=True)
    table.to_csv(path, index=False)
    return table


def plot_calibration_comparison(
    calibration: HystereticCalibration,
    pushover_csv: Path,
    cyclic_csv: Path,
    path_stem: Path,
    *,
    keep_complete_loops_only: bool = False,
) -> Path:
    """绘制宏模型与标定 Hysteretic 代理模型的单调和往复响应对比图。

    左图使用完整单调推覆位移历史比较骨架响应，右图使用完整且已经完成的往复加载历史比较滞回环。
    模拟曲线采用最终标定的同一组骨架参数和 κ，不再使用校准阶段的稀疏抽样位移。

    参数:
        calibration: `calibrate_from_results` 返回的最终标定结果。
        pushover_csv: 单调推覆结果 CSV 路径。
        cyclic_csv: 往复推覆结果 CSV 路径。
        path_stem: 不带扩展名的图片输出路径。
        keep_complete_loops_only: 是否只绘制四个加载分支均完成的漂移幅值。

    输出:
        Path: 实际写出的 PDF 路径。
    """
    pushover_displacement_mm, pushover_force_n = load_pushover_curve(pushover_csv)
    cyclic_displacement_mm, cyclic_force_n = load_cyclic_hysteresis(cyclic_csv, keep_complete_loops_only=keep_complete_loops_only)
    simulated_pushover_force_n = simulate_hysteretic_forces(calibration.backbone, calibration.mass_t, calibration.kappa_hysteretic, pushover_displacement_mm)
    simulated_cyclic_force_n = simulate_hysteretic_forces(calibration.backbone, calibration.mass_t, calibration.kappa_hysteretic, cyclic_displacement_mm)

    path_stem.parent.mkdir(parents=True, exist_ok=True)
    with plt.rc_context({"font.family": "Calibri", "font.size": 10}):
        figure, axes = plt.subplots(1, 2, figsize=(18.0 / 2.54, 8.0 / 2.54))
        comparisons = (
            (axes[0], pushover_displacement_mm, pushover_force_n, simulated_pushover_force_n, "Monotonic pushover"),
            (axes[1], cyclic_displacement_mm, cyclic_force_n, simulated_cyclic_force_n, "Cyclic response"),
        )
        for panel_index, (axis, displacement_mm, macro_force_n, simulated_force_n, title) in enumerate(comparisons):
            axis.plot(displacement_mm, macro_force_n / 1000.0, color="#839DD1", linewidth=1.5, label="3D macro-model")
            axis.plot(displacement_mm, simulated_force_n / 1000.0, color="#7A70B5", linestyle="--", linewidth=1.4, label="Calibrated Hysteretic")
            axis.axhline(0.0, color="#666666", linewidth=0.6)
            axis.axvline(0.0, color="#666666", linewidth=0.6)
            axis.set_xlabel("Roof displacement (mm)")
            axis.set_ylabel("Base shear (kN)")
            axis.grid(True, color="#D9D9D9", linewidth=0.5, alpha=0.7)
            for spine in axis.spines.values():
                spine.set_visible(True)
            axis.tick_params(direction="in", top=True, right=True)
            axis.legend(frameon=False, fontsize=10)
            axis.text(-0.12, 1.035, f"({chr(ord('a') + panel_index)})", transform=axis.transAxes, ha="left", va="bottom", clip_on=False)
        figure.tight_layout()
        pdf_path = path_stem.with_suffix(".pdf")
        figure.savefig(pdf_path, bbox_inches="tight")
        plt.close(figure)
    return pdf_path


def write_masonry_shear_calibration_json(calibration: MasonryShearCalibration, path: Path) -> Path:
    """把 X 向 MasonryShearMat 骨架和循环参数标定结果写成 JSON。

    参数:
        calibration: X 向剪切材料完整标定结果。
        path: 输出 JSON 路径。

    输出:
        Path: 实际写出的文件路径。
    """
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as file:
        json.dump(calibration.to_json_dict(), file, ensure_ascii=False, indent=2)
    return path


def write_masonry_shear_fit_table(calibration: MasonryShearBackboneCalibration, pushover_csv: Path, path: Path) -> pd.DataFrame:
    """写出 X 向单调推覆与标定剪切骨架的逐点对照表。

    参数:
        calibration: X 向剪切材料骨架标定结果。
        pushover_csv: X 向单调推覆结果 CSV。
        path: 输出拟合 CSV 路径。

    输出:
        DataFrame: 位移、三维模型剪力、标定剪切材料剪力和残差。
    """
    displacement_mm, force_n = load_pushover_curve(pushover_csv)
    simulated_force_n = masonry_shear_monotonic_forces(displacement_mm, calibration.k0_n_per_mm, calibration.yield_force_n, calibration.maximum_force_n, calibration.ultimate_force_n, calibration.maximum_displacement_mm, calibration.ultimate_displacement_mm)
    table = pd.DataFrame({"displacement_mm": displacement_mm, "macro_model_force_n": force_n, "masonry_shear_force_n": simulated_force_n, "residual_n": simulated_force_n - force_n})
    path.parent.mkdir(parents=True, exist_ok=True)
    table.to_csv(path, index=False)
    return table


def write_masonry_shear_cyclic_fit_table(calibration: MasonryShearCalibration, path: Path) -> pd.DataFrame:
    """写出 X 向抽样滞回点上三维模型与 MasonryShearMat 的力残差。

    参数:
        calibration: X 向剪切材料完整标定结果。
        path: 输出拟合 CSV 路径。

    输出:
        DataFrame: 位移、三维模型力、剪切材料模拟力和残差。
    """
    cyclic_parameters = (calibration.cyclic.alpha, calibration.cyclic.gamma, calibration.cyclic.beta)
    simulated_force_n = simulate_masonry_shear_forces(calibration.backbone, cyclic_parameters, calibration.sampled_displacement_mm)
    table = pd.DataFrame({"displacement_mm": calibration.sampled_displacement_mm, "macro_model_force_n": calibration.sampled_force_n, "masonry_shear_force_n": simulated_force_n, "residual_n": simulated_force_n - calibration.sampled_force_n})
    path.parent.mkdir(parents=True, exist_ok=True)
    table.to_csv(path, index=False)
    return table


def write_masonry_bending_monotonic_fit_table(calibration: MasonryBendingCalibration, pushover_csv: Path, path: Path) -> pd.DataFrame:
    """写出指定方向单调推覆与四参数弯曲骨架的逐点对照表。

    参数:
        calibration: 当前方向的弯曲材料完整标定结果。
        pushover_csv: 当前方向的单调推覆结果 CSV。
        path: 输出拟合 CSV 路径。

    输出:
        DataFrame: 位移、三维模型剪力、标定弯曲材料剪力和残差。
    """
    displacement_mm, force_n = load_pushover_curve(pushover_csv)
    backbone = calibration.backbone
    simulated_force_n = masonry_bending_monotonic_forces(displacement_mm, backbone.k0_n_per_mm, backbone.maximum_force_n, backbone.yield_to_maximum_force_ratio, backbone.ultimate_to_yield_displacement_ratio)
    table = pd.DataFrame({"displacement_mm": displacement_mm, "macro_model_force_n": force_n, "masonry_bending_force_n": simulated_force_n, "residual_n": simulated_force_n - force_n})
    path.parent.mkdir(parents=True, exist_ok=True)
    table.to_csv(path, index=False)
    return table


def extract_damage_state_thresholds(pushover_csv: Path, calibration: MasonryBendingCalibration, direction: str, storey_names: tuple[str, ...]) -> tuple[DamageStateThreshold, ...]:
    """从一个方向的单调推覆曲线提取 DS1--DS4 最大层间位移角阈值。

    DS1 取标定骨架的等效屈服点；DS2 取屈服力与最大力中间点；DS3 取标定骨架最大力点；
    DS4 取两倍最大力点位移。MasonryBendingMat 的屈服至峰值段为直线，因此 DS2 的力中点也对应位移中点。
    事件落在两个收敛步之间时，对屋顶位移、基底剪力和各层层间位移角作线性插值。

    参数:
        pushover_csv: 含各层 ``storey_*_drift_ratio`` 列的单调推覆结果 CSV。
        calibration: 当前方向的 MasonryBendingMat 标定结果，用于提供 K0 和等效屈服位移。
        direction: 推覆方向，取 ``X`` 或 ``Y``。
        storey_names: 由低到高排列、与层间位移角列对应的楼层名称。

    输出:
        tuple[DamageStateThreshold, ...]: 按 DS1--DS4 排列的损伤状态阈值。
    """
    direction = direction.upper()
    if direction not in {"X", "Y"}:
        raise ValueError("direction 必须为 X 或 Y")
    table = pd.read_csv(pushover_csv)
    drift_columns = sorted((column for column in table.columns if column.startswith("storey_") and column.endswith("_drift_ratio")), key=lambda column: int(column.split("_")[1]))
    if len(drift_columns) != len(storey_names):
        raise ValueError(f"{pushover_csv} 含 {len(drift_columns)} 个层间位移角列，但给定了 {len(storey_names)} 个楼层名称")
    required_columns = ("roof_displacement_mm", "base_shear_N", *drift_columns)
    missing_columns = [column for column in required_columns if column not in table.columns]
    if missing_columns:
        raise ValueError(f"{pushover_csv} 缺少损伤状态提取所需列：{missing_columns}")
    table = table.loc[np.isfinite(table.loc[:, required_columns].to_numpy(dtype=float)).all(axis=1), required_columns].reset_index(drop=True)
    if len(table) < 2:
        raise ValueError(f"{pushover_csv} 的有效单调推覆点不足")

    displacement_mm = table["roof_displacement_mm"].to_numpy(dtype=float)
    force_n = table["base_shear_N"].to_numpy(dtype=float)
    drift_ratios = table.loc[:, drift_columns].to_numpy(dtype=float)
    if np.any(np.diff(displacement_mm) < -1.0e-9):
        raise ValueError(f"{pushover_csv} 的屋顶位移不是单调递增序列")
    k0_n_per_mm = float(calibration.backbone.k0_n_per_mm)
    peak_force_n = float(np.max(force_n))

    def state_at(symbol: str, name: str, definition: str, lower_index: int, upper_index: int, fraction: float, note: str = "") -> DamageStateThreshold:
        """在两个收敛步之间插值并组装一个已达到的损伤状态。"""
        fraction = float(np.clip(fraction, 0.0, 1.0))
        roof_displacement_mm = float(displacement_mm[lower_index] + fraction * (displacement_mm[upper_index] - displacement_mm[lower_index]))
        base_shear_n = float(force_n[lower_index] + fraction * (force_n[upper_index] - force_n[lower_index]))
        storey_drift_ratios = tuple(float(value) for value in drift_ratios[lower_index] + fraction * (drift_ratios[upper_index] - drift_ratios[lower_index]))
        critical_index = int(np.argmax(np.abs(storey_drift_ratios)))
        secant_stiffness_ratio = base_shear_n / roof_displacement_mm / k0_n_per_mm if roof_displacement_mm > 0.0 else None
        return DamageStateThreshold(direction, symbol, name, definition, True, roof_displacement_mm, base_shear_n, base_shear_n / peak_force_n, secant_stiffness_ratio, storey_drift_ratios, abs(storey_drift_ratios[critical_index]), storey_names[critical_index], note=note)

    def unreached_state(symbol: str, name: str, definition: str, note: str) -> DamageStateThreshold:
        """组装一个在当前推覆范围内尚未达到的损伤状态。"""
        final_maximum_drift = float(np.max(np.abs(drift_ratios[-1])))
        return DamageStateThreshold(direction, symbol, name, definition, False, None, None, None, None, (), None, None, lower_bound_drift_ratio=final_maximum_drift, note=note)

    def state_at_displacement(symbol: str, name: str, definition: str, target_displacement_mm: float) -> DamageStateThreshold:
        """在给定骨架位移处插值三维模型响应；超出推覆范围时返回未达到状态。"""
        upper_index = int(np.searchsorted(displacement_mm, target_displacement_mm, side="left"))
        if upper_index == 0:
            return state_at(symbol, name, definition, 0, 0, 0.0)
        if upper_index >= len(table):
            return unreached_state(symbol, name, definition, f"目标屋顶位移 {target_displacement_mm:.6g} mm 超出推覆终点 {displacement_mm[-1]:.6g} mm")
        lower_index = upper_index - 1
        displacement_span = displacement_mm[upper_index] - displacement_mm[lower_index]
        fraction = (target_displacement_mm - displacement_mm[lower_index]) / displacement_span
        return state_at(symbol, name, definition, lower_index, upper_index, fraction)

    yield_displacement_mm = float(calibration.backbone.yield_displacement_mm)
    maximum_displacement_mm = float(calibration.backbone.ultimate_displacement_mm)
    intermediate_displacement_mm = yield_displacement_mm + DS2_YIELD_TO_MAXIMUM_FRACTION * (maximum_displacement_mm - yield_displacement_mm)
    complete_displacement_mm = DS4_MAXIMUM_DISPLACEMENT_FACTOR * maximum_displacement_mm
    ds1 = state_at_displacement("DS1", "Slight", "Equivalent global yield point", yield_displacement_mm)
    ds2 = state_at_displacement("DS2", "Moderate", "V = (Vy + Vmax) / 2 on calibrated backbone", intermediate_displacement_mm)
    ds3 = state_at_displacement("DS3", "Extensive", "V = Vmax on calibrated backbone", maximum_displacement_mm)
    ds4 = state_at_displacement("DS4", "Near collapse", f"u = {DS4_MAXIMUM_DISPLACEMENT_FACTOR:.1f} umax", complete_displacement_mm)
    return ds1, ds2, ds3, ds4


def write_damage_state_thresholds(thresholds: tuple[DamageStateThreshold, ...], storey_names: tuple[str, ...], csv_path: Path, json_path: Path) -> tuple[Path, Path]:
    """把双向损伤状态阈值写入 CSV 和 JSON。

    参数:
        thresholds: X、Y 向损伤状态阈值。
        storey_names: 由低到高排列的楼层名称。
        csv_path: 汇总 CSV 输出路径。
        json_path: 汇总 JSON 输出路径。

    输出:
        tuple[Path, Path]: 实际写出的 CSV 和 JSON 路径。
    """
    rows = [threshold.to_dict(storey_names) for threshold in thresholds]
    csv_path.parent.mkdir(parents=True, exist_ok=True)
    json_path.parent.mkdir(parents=True, exist_ok=True)
    pd.DataFrame(rows).to_csv(csv_path, index=False, encoding="utf-8-sig")
    with json_path.open("w", encoding="utf-8") as file:
        json.dump(rows, file, ensure_ascii=False, indent=2, allow_nan=False)
    return csv_path, json_path


def plot_masonry_shear_monotonic_comparison(calibration: MasonryShearBackboneCalibration, pushover_csv: Path, path_stem: Path, *, building_height_mm: float) -> Path:
    """绘制 X 向三维模型与标定 MasonryShearMat 的单调推覆对比图。

    参数:
        calibration: X 向剪切材料骨架标定结果。
        pushover_csv: X 向单调推覆结果 CSV。
        path_stem: 不带扩展名的输出路径。
        building_height_mm: 建筑总高，用于把屋顶位移换算为屋顶漂移率。

    输出:
        Path: 实际写出的 PDF 路径。
    """
    displacement_mm, force_n = load_pushover_curve(pushover_csv)
    simulated_force_n = masonry_shear_monotonic_forces(displacement_mm, calibration.k0_n_per_mm, calibration.yield_force_n, calibration.maximum_force_n, calibration.ultimate_force_n, calibration.maximum_displacement_mm, calibration.ultimate_displacement_mm)
    path_stem.parent.mkdir(parents=True, exist_ok=True)
    with plt.rc_context({"font.family": "Calibri", "font.size": 10.0, "axes.linewidth": 0.8}):
        figure, axis = plt.subplots(figsize=(7.5 / 2.54, 6.0 / 2.54))
        drift_percent = np.asarray(displacement_mm, dtype=float) / building_height_mm * 100.0
        axis.plot(drift_percent, force_n / 1000.0, color="#839DD1", linewidth=1.5, label="3D macro-model")
        axis.plot(drift_percent, simulated_force_n / 1000.0, color="#81B3A9", linestyle="--", linewidth=1.4, label="MasonryShearMat")
        axis.axhline(0.0, color="#666666", linewidth=0.6)
        axis.axvline(0.0, color="#666666", linewidth=0.6)
        axis.set_xlabel("Roof drift ratio (%)")
        axis.set_ylabel("Base shear (kN)")
        axis.set_xlim(left=0.0)
        axis.set_ylim(bottom=0.0)
        axis.grid(color="#D9D9D9", linewidth=0.5, alpha=0.7)
        axis.tick_params(direction="in", top=True, right=True)
        axis.legend(frameon=False)
        figure.tight_layout()
        pdf_path = path_stem.with_suffix(".pdf")
        figure.savefig(pdf_path, bbox_inches="tight")
        plt.close(figure)
    return pdf_path


def plot_masonry_shear_cyclic_comparison(calibration: MasonryShearCalibration, cyclic_csv: Path, path_stem: Path, *, keep_complete_loops_only: bool = False) -> Path:
    """绘制 X 向三维宏模型与标定 MasonryShearMat 的往复滞回对比图。

    参数:
        calibration: X 向剪切材料完整标定结果。
        cyclic_csv: X 向往复推覆结果 CSV 路径。
        path_stem: 不带扩展名的输出路径。
        keep_complete_loops_only: 是否只绘制完整往复循环。

    输出:
        Path: 实际写出的 PDF 路径。
    """
    displacement_mm, force_n = load_cyclic_hysteresis(cyclic_csv, keep_complete_loops_only=keep_complete_loops_only)
    cyclic_parameters = (calibration.cyclic.alpha, calibration.cyclic.gamma, calibration.cyclic.beta)
    simulated_force_n = simulate_masonry_shear_forces(calibration.backbone, cyclic_parameters, displacement_mm)
    drift_percent = np.asarray(displacement_mm, dtype=float) / calibration.building_height_mm * 100.0
    path_stem.parent.mkdir(parents=True, exist_ok=True)
    with plt.rc_context({"font.family": "Calibri", "font.size": 10.0, "axes.linewidth": 0.8}):
        figure, axis = plt.subplots(figsize=(7.5 / 2.54, 6.0 / 2.54))
        axis.plot(drift_percent, force_n / 1000.0, color="#839DD1", linewidth=1.5, label="3D macro-model")
        axis.plot(drift_percent, simulated_force_n / 1000.0, color="#81B3A9", linestyle="--", linewidth=1.4, label="MasonryShearMat")
        axis.axhline(0.0, color="#666666", linewidth=0.6)
        axis.axvline(0.0, color="#666666", linewidth=0.6)
        axis.set_xlabel("Roof drift ratio (%)")
        axis.set_ylabel("Base shear (kN)")
        axis.grid(color="#D9D9D9", linewidth=0.5, alpha=0.7)
        axis.tick_params(direction="in", top=True, right=True)
        axis.legend(frameon=False, fontsize=8)
        figure.tight_layout()
        pdf_path = path_stem.with_suffix(".pdf")
        figure.savefig(pdf_path, bbox_inches="tight")
        plt.close(figure)
    return pdf_path


def plot_directional_monotonic_comparison(
    calibration_x: MasonryBendingCalibration,
    calibration_y: MasonryBendingCalibration,
    pushover_x_csv: Path,
    pushover_y_csv: Path,
    output_dir: Path,
    storey_shear_factors: tuple[float, ...],
) -> tuple[Path, Path]:
    """分别绘制双向屋顶标定结果和六条逐层位移角推覆曲线。

    参数:
        calibration_x: X 向屋顶尺度 MasonryBendingMat 标定结果。
        calibration_y: Y 向屋顶尺度 MasonryBendingMat 标定结果。
        pushover_x_csv: X 向单调推覆结果 CSV。
        pushover_y_csv: Y 向单调推覆结果 CSV。
        output_dir: 两张 PDF 的输出目录。
        storey_shear_factors: 三个楼层的层剪力与基底剪力之比，由低到高排列。

    输出:
        tuple[Path, Path]: 依次为屋顶双向标定图和逐层双向推覆图。
    """
    displacement_x_mm, force_x_n = load_pushover_curve(pushover_x_csv)
    displacement_y_mm, force_y_n = load_pushover_curve(pushover_y_csv)
    backbone_x = calibration_x.backbone
    backbone_y = calibration_y.backbone
    fitted_force_x_n = masonry_bending_monotonic_forces(displacement_x_mm, backbone_x.k0_n_per_mm, backbone_x.maximum_force_n, backbone_x.yield_to_maximum_force_ratio, backbone_x.ultimate_to_yield_displacement_ratio)
    fitted_force_y_n = masonry_bending_monotonic_forces(displacement_y_mm, backbone_y.k0_n_per_mm, backbone_y.maximum_force_n, backbone_y.yield_to_maximum_force_ratio, backbone_y.ultimate_to_yield_displacement_ratio)
    pushover_tables = {"X": pd.read_csv(pushover_x_csv), "Y": pd.read_csv(pushover_y_csv)}

    output_dir.mkdir(parents=True, exist_ok=True)
    roof_pdf = output_dir / "masonry_material_calibration_roof.pdf"
    storey_pdf = output_dir / "building_storey_drift_pushover.pdf"
    with plt.rc_context({"font.family": "Calibri", "font.size": 10.0, "axes.linewidth": 0.8}):
        # 图7a在屋顶位移角尺度上同时比较两个方向的宏模型响应和标定骨架。
        figure, axis = plt.subplots(figsize=(8.5 / 2.54, 7.0 / 2.54))
        roof_curves = (
            (displacement_x_mm, force_x_n, fitted_force_x_n, calibration_x.building_height_mm, "X", "#81B3A9"),
            (displacement_y_mm, force_y_n, fitted_force_y_n, calibration_y.building_height_mm, "Y", "#7A70B5"),
        )
        for displacement_mm, macro_force_n, fitted_force_n, building_height_mm, direction, color in roof_curves:
            roof_drift_percent = displacement_mm * 100.0 / building_height_mm
            axis.plot(roof_drift_percent, macro_force_n / 1000.0, color=color, linewidth=1.5, label=f"3D model, {direction}")
            axis.plot(roof_drift_percent, fitted_force_n / 1000.0, color=color, linestyle="--", linewidth=1.4, label=f"Calibrated, {direction}")
        axis.axhline(0.0, color="#666666", linewidth=0.6)
        axis.axvline(0.0, color="#666666", linewidth=0.6)
        axis.set_xlabel("Roof drift ratio (%)")
        axis.set_ylabel("Base shear (kN)")
        axis.set_xlim(0.0, 1.0)
        axis.set_ylim(bottom=0.0)
        axis.grid(color="#D9D9D9", linewidth=0.5, alpha=0.7)
        axis.tick_params(direction="in", top=True, right=True)
        axis.legend(frameon=False, loc="lower right")
        figure.tight_layout()
        figure.savefig(roof_pdf, bbox_inches="tight")
        plt.close(figure)

        # 图7b直接绘制三个楼层、两个方向的层间位移角与对应层剪力，不叠加代理材料曲线。
        figure, axis = plt.subplots(figsize=(8.5 / 2.54, 7.0 / 2.54))
        line_styles = ("-", "--", ":")
        for direction, color in (("X", "#81B3A9"), ("Y", "#7A70B5")):
            table = pushover_tables[direction]
            for storey_index, line_style in enumerate(line_styles, start=1):
                storey_shear_kn = table["base_shear_N"].to_numpy(dtype=float) * storey_shear_factors[storey_index - 1] / 1000.0
                axis.plot(table[f"storey_{storey_index}_drift_ratio"].to_numpy(dtype=float) * 100.0, storey_shear_kn, color=color, linestyle=line_style, linewidth=1.4, label=f"{direction}, story {storey_index}")
        axis.axhline(0.0, color="#666666", linewidth=0.6)
        axis.axvline(0.0, color="#666666", linewidth=0.6)
        axis.set_xlabel("Interstory drift ratio (%)")
        axis.set_ylabel("Story shear (kN)")
        axis.set_xlim(0.0, 1.0)
        axis.set_ylim(bottom=0.0)
        axis.grid(color="#D9D9D9", linewidth=0.5, alpha=0.7)
        axis.tick_params(direction="in", top=True, right=True)
        axis.legend(frameon=False, loc="lower right", ncol=2, fontsize=7.5, labelspacing=0.25, columnspacing=0.6, handlelength=1.5, handletextpad=0.35, borderaxespad=0.35)
        figure.tight_layout()
        figure.savefig(storey_pdf, bbox_inches="tight")
        plt.close(figure)
    return roof_pdf, storey_pdf


def plot_directional_cyclic_comparison(
    calibration_x: MasonryBendingCalibration,
    calibration_y: MasonryBendingCalibration,
    cyclic_x_csv: Path,
    cyclic_y_csv: Path,
    path_stem: Path,
    *,
    keep_complete_loops_only: bool = False,
) -> tuple[Path, Path]:
    """将 X、Y 两个方向的往复标定结果分别绘制为独立图片。

    参数:
        calibration_x: X 向 MasonryBendingMat 单调骨架与循环参数标定结果。
        calibration_y: Y 向 MasonryBendingMat 单调骨架与循环参数标定结果。
        cyclic_x_csv: X 向往复推覆结果 CSV。
        cyclic_y_csv: Y 向往复推覆结果 CSV。
        path_stem: 不带方向后缀和扩展名的输出路径。
        keep_complete_loops_only: 是否只绘制四个分支均完成的漂移级。

    输出:
        tuple[Path, Path]: 依次为带 ``_x``、``_y`` 后缀的独立 PDF 路径。
    """
    displacement_x_mm, force_x_n = load_cyclic_hysteresis(cyclic_x_csv, keep_complete_loops_only=keep_complete_loops_only)
    displacement_y_mm, force_y_n = load_cyclic_hysteresis(cyclic_y_csv, keep_complete_loops_only=keep_complete_loops_only)
    parameters_x = (calibration_x.cyclic.alpha1, calibration_x.cyclic.cd, calibration_x.cyclic.gamma1, calibration_x.cyclic.gamma2)
    parameters_y = (calibration_y.cyclic.alpha1, calibration_y.cyclic.cd, calibration_y.cyclic.gamma1, calibration_y.cyclic.gamma2)
    simulated_x_n = simulate_masonry_bending_forces(calibration_x.backbone, parameters_x, displacement_x_mm)
    simulated_y_n = simulate_masonry_bending_forces(calibration_y.backbone, parameters_y, displacement_y_mm)

    path_stem.parent.mkdir(parents=True, exist_ok=True)
    pdf_paths: list[Path] = []
    with plt.rc_context({"font.family": "Calibri", "font.size": 10.0, "axes.linewidth": 0.8}):
        panels = (
            ("x", displacement_x_mm * 100.0 / calibration_x.building_height_mm, force_x_n, simulated_x_n, "#81B3A9"),
            ("y", displacement_y_mm * 100.0 / calibration_y.building_height_mm, force_y_n, simulated_y_n, "#7A70B5"),
        )
        for direction, drift_percent, macro_force_n, simulated_force_n, material_color in panels:
            figure, axis = plt.subplots(figsize=(8.5 / 2.54, 7.0 / 2.54))
            axis.plot(drift_percent, macro_force_n / 1000.0, color="#839DD1", linewidth=1.5, label="3D macro-model")
            axis.plot(drift_percent, simulated_force_n / 1000.0, color=material_color, linestyle="--", linewidth=1.4, label="MasonryBendingMat")
            axis.axhline(0.0, color="#666666", linewidth=0.6)
            axis.axvline(0.0, color="#666666", linewidth=0.6)
            axis.set_xlabel("Roof drift ratio (%)")
            axis.set_ylabel("Base shear (kN)")
            # 图8双向子图统一横坐标，便于直接比较往复幅值。
            axis.set_xlim(-0.75, 0.75)
            axis.grid(color="#D9D9D9", linewidth=0.5, alpha=0.7)
            axis.tick_params(direction="in", top=True, right=True)
            axis.legend(frameon=False, fontsize=8, loc="lower right" if direction == "x" else "best")
            figure.tight_layout()
            pdf_path = path_stem.with_name(f"{path_stem.name}_{direction}").with_suffix(".pdf")
            figure.savefig(pdf_path, bbox_inches="tight")
            plt.close(figure)
            pdf_paths.append(pdf_path)
    return pdf_paths[0], pdf_paths[1]


def plot_static_calibration_comparison(
    shear_calibration: MasonryShearBackboneCalibration,
    bending_calibration: MasonryBendingCalibration,
    pushover_x_csv: Path,
    pushover_y_csv: Path,
    cyclic_y_csv: Path,
    path_stem: Path,
) -> Path:
    """将双向单调推覆和 Y 向往复拟合合并为论文用双子图。

    子图 (a) 在同一坐标轴叠加 X、Y 向单调响应及各自材料拟合；子图 (b)
    仅比较 Y 向往复响应和 MasonryBendingMat，避免展示未完整收敛的 X 向往复曲线。

    参数:
        shear_calibration: X 向 MasonryShearMat 单调骨架标定结果。
        bending_calibration: Y 向 MasonryBendingMat 完整标定结果。
        pushover_x_csv: X 向单调推覆结果 CSV。
        pushover_y_csv: Y 向单调推覆结果 CSV。
        cyclic_y_csv: Y 向往复推覆结果 CSV。
        path_stem: 不带扩展名的输出路径。

    输出:
        Path: 实际写出的双子图 PDF 路径。
    """
    displacement_x_mm, force_x_n = load_pushover_curve(pushover_x_csv)
    displacement_y_mm, force_y_n = load_pushover_curve(pushover_y_csv)
    cyclic_y_displacement_mm, cyclic_y_force_n = load_cyclic_hysteresis(cyclic_y_csv)
    simulated_x_n = masonry_shear_monotonic_forces(displacement_x_mm, shear_calibration.k0_n_per_mm, shear_calibration.yield_force_n, shear_calibration.maximum_force_n, shear_calibration.ultimate_force_n, shear_calibration.maximum_displacement_mm, shear_calibration.ultimate_displacement_mm)
    bending_backbone = bending_calibration.backbone
    simulated_y_n = masonry_bending_monotonic_forces(displacement_y_mm, bending_backbone.k0_n_per_mm, bending_backbone.maximum_force_n, bending_backbone.yield_to_maximum_force_ratio, bending_backbone.ultimate_to_yield_displacement_ratio)
    cyclic_parameters = (bending_calibration.cyclic.alpha1, bending_calibration.cyclic.cd, bending_calibration.cyclic.gamma1, bending_calibration.cyclic.gamma2)
    simulated_cyclic_y_n = simulate_masonry_bending_forces(bending_backbone, cyclic_parameters, cyclic_y_displacement_mm)
    drift_scale = 100.0 / bending_calibration.building_height_mm

    path_stem.parent.mkdir(parents=True, exist_ok=True)
    with plt.rc_context({"font.family": "Calibri", "font.size": 10.0, "axes.linewidth": 0.8}):
        figure, axes = plt.subplots(1, 2, figsize=(18.0 / 2.54, 8.0 / 2.54))

        # 子图 (a)：方向用颜色区分，三维宏模型与单轴材料用实线/虚线区分。
        axes[0].plot(displacement_x_mm * drift_scale, force_x_n / 1000.0, color="#81B3A9", linewidth=1.5, label="3D macro-model, X")
        axes[0].plot(displacement_x_mm * drift_scale, simulated_x_n / 1000.0, color="#81B3A9", linestyle="--", linewidth=1.4, label="MasonryShearMat, X")
        axes[0].plot(displacement_y_mm * drift_scale, force_y_n / 1000.0, color="#7A70B5", linewidth=1.5, label="3D macro-model, Y")
        axes[0].plot(displacement_y_mm * drift_scale, simulated_y_n / 1000.0, color="#7A70B5", linestyle="--", linewidth=1.4, label="MasonryBendingMat, Y")
        axes[0].set_xlim(left=0.0)
        axes[0].set_ylim(bottom=0.0)
        axes[0].legend(frameon=False, fontsize=7)

        # 子图 (b)：只展示收敛较完整的 Y 向往复响应。
        axes[1].plot(cyclic_y_displacement_mm * drift_scale, cyclic_y_force_n / 1000.0, color="#839DD1", linewidth=1.5, label="3D macro-model, Y")
        axes[1].plot(cyclic_y_displacement_mm * drift_scale, simulated_cyclic_y_n / 1000.0, color="#7A70B5", linestyle="--", linewidth=1.4, label="MasonryBendingMat, Y")
        axes[1].legend(frameon=False, fontsize=8)

        for panel_index, axis in enumerate(axes):
            axis.axhline(0.0, color="#666666", linewidth=0.6)
            axis.axvline(0.0, color="#666666", linewidth=0.6)
            axis.set_xlabel("Roof drift ratio (%)")
            axis.set_ylabel("Base shear (kN)")
            axis.grid(color="#D9D9D9", linewidth=0.5, alpha=0.7)
            axis.tick_params(direction="in", top=True, right=True)
            axis.text(-0.12, 1.035, f"({chr(ord('a') + panel_index)})", transform=axis.transAxes, ha="left", va="bottom", clip_on=False)
        figure.tight_layout()
        pdf_path = path_stem.with_suffix(".pdf")
        figure.savefig(pdf_path, bbox_inches="tight")
        plt.close(figure)
    return pdf_path


def write_masonry_bending_fit_table(calibration: MasonryBendingCalibration, path: Path) -> pd.DataFrame:
    """写出抽样滞回点上宏模型与 MasonryBendingMat 的力残差。

    参数:
        calibration: MasonryBendingMat 标定结果。
        path: 输出 CSV 路径。

    输出:
        DataFrame: 位移、宏模型力、模拟力和残差对照表。
    """
    cyclic_parameters = (calibration.cyclic.alpha1, calibration.cyclic.cd, calibration.cyclic.gamma1, calibration.cyclic.gamma2)
    simulated_force_n = simulate_masonry_bending_forces(calibration.backbone, cyclic_parameters, calibration.sampled_displacement_mm)
    table = pd.DataFrame({"displacement_mm": calibration.sampled_displacement_mm, "macro_model_force_n": calibration.sampled_force_n, "masonry_bending_force_n": simulated_force_n, "residual_n": simulated_force_n - calibration.sampled_force_n})
    path.parent.mkdir(parents=True, exist_ok=True)
    table.to_csv(path, index=False)
    return table


def write_masonry_bending_calibration_json(calibration: MasonryBendingCalibration, path: Path) -> Path:
    """把 MasonryBendingMat 标定结果写成 JSON。

    参数:
        calibration: MasonryBendingMat 标定结果。
        path: 输出 JSON 路径。

    输出:
        Path: 实际写出的文件路径。
    """
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as file:
        json.dump(calibration.to_json_dict(), file, ensure_ascii=False, indent=2)
    return path


def plot_masonry_bending_comparison(
    calibration: MasonryBendingCalibration,
    pushover_csv: Path,
    cyclic_csv: Path,
    path_stem: Path,
    *,
    keep_complete_loops_only: bool = False,
) -> tuple[Path, Path]:
    """分别绘制三维宏模型与 MasonryBendingMat 的单调推覆和往复滞回对比图（论文图7 的 (a)、(b) 两个子图）。

    按论文图4 的排版约定，两个子图各自输出一个独立 PDF（不带内嵌 (a)/(b) 字母，由 LaTeX 的 \\subcaption 生成），
    横坐标为屋顶漂移率（屋顶位移/建筑总高，%），与立面墙推覆图口径一致；单调子图横轴从 0 开始。

    参数:
        calibration: MasonryBendingMat 标定结果。
        pushover_csv: 单调推覆结果 CSV 路径。
        cyclic_csv: 往复推覆结果 CSV 路径。
        path_stem: 不带扩展名的输出基名；实际写出 ``<基名>_monotonic.pdf`` 与 ``<基名>_cyclic.pdf``。
        keep_complete_loops_only: 是否只绘制完整往复循环。

    输出:
        tuple[Path, Path]: 依次为单调推覆 PDF 与往复滞回 PDF 的路径。
    """
    pushover_displacement_mm, pushover_force_n = load_pushover_curve(pushover_csv)
    cyclic_displacement_mm, cyclic_force_n = load_cyclic_hysteresis(cyclic_csv, keep_complete_loops_only=keep_complete_loops_only)
    simulated_pushover_force_n = masonry_bending_monotonic_forces(pushover_displacement_mm, calibration.backbone.k0_n_per_mm, calibration.backbone.maximum_force_n, calibration.backbone.yield_to_maximum_force_ratio, calibration.backbone.ultimate_to_yield_displacement_ratio)
    cyclic_parameters = (calibration.cyclic.alpha1, calibration.cyclic.cd, calibration.cyclic.gamma1, calibration.cyclic.gamma2)
    simulated_cyclic_force_n = simulate_masonry_bending_forces(calibration.backbone, cyclic_parameters, cyclic_displacement_mm)

    path_stem.parent.mkdir(parents=True, exist_ok=True)
    # 横坐标换算系数：屋顶位移(mm) → 屋顶漂移率(%)。
    drift_scale = 100.0 / calibration.building_height_mm
    panels = (
        (path_stem.parent / f"{path_stem.name}_monotonic", pushover_displacement_mm, pushover_force_n, simulated_pushover_force_n, True),
        (path_stem.parent / f"{path_stem.name}_cyclic", cyclic_displacement_mm, cyclic_force_n, simulated_cyclic_force_n, False),
    )
    output_paths: list[Path] = []
    plt.rcParams.update({"font.family": "Calibri", "font.size": 10.0, "axes.linewidth": 0.8})
    for panel_stem, displacement_mm, macro_force_n, simulated_force_n, x_from_zero in panels:
        figure, axis = plt.subplots(figsize=(7.5 / 2.54, 6.0 / 2.54))
        drift_percent = np.asarray(displacement_mm, dtype=float) * drift_scale
        axis.plot(drift_percent, macro_force_n / 1000.0, color="#839DD1", linewidth=1.5, label="3D macro-model")
        axis.plot(drift_percent, simulated_force_n / 1000.0, color="#7A70B5", linestyle="--", linewidth=1.4, label="MasonryBendingMat")
        axis.axhline(0.0, color="#666666", linewidth=0.6)
        axis.axvline(0.0, color="#666666", linewidth=0.6)
        axis.set_xlabel("Roof drift ratio (%)")
        axis.set_ylabel("Base shear (kN)")
        if x_from_zero:
            # 单调推覆子图横、纵坐标都从 0 开始，避免显示重力沉降造成的微小负漂移和负剪力段。
            axis.set_xlim(left=0.0)
            axis.set_ylim(bottom=0.0)
        axis.grid(color="#D9D9D9", linewidth=0.5, alpha=0.7)
        for spine in axis.spines.values():
            spine.set_visible(True)
        axis.tick_params(direction="in", top=True, right=True)
        axis.legend(frameon=False, fontsize=8)
        figure.tight_layout()
        pdf_path = panel_stem.with_suffix(".pdf")
        figure.savefig(pdf_path, bbox_inches="tight")
        plt.close(figure)
        output_paths.append(pdf_path)
    return tuple(output_paths)


def write_calibration_json(calibration: HystereticCalibration, path: Path) -> Path:
    """把标定结果写成 JSON 存档。

    参数:
        calibration: `calibrate_from_results` 的结果。
        path: 输出 JSON 路径，父目录会自动创建。

    输出:
        Path: 实际写出的文件路径。
    """
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as file:
        json.dump(calibration.to_json_dict(), file, ensure_ascii=False, indent=2)
    return path


def _element_force(element_tag: int) -> float:
    """读取单元的基本内力，即 Hysteretic 材料的当前力。

    zeroLength 单元不支持 axialForce，用 basicForce 取材料力；
    符号与单体分析的 base_shear_N 一致：位移为正时剪力为正。

    参数:
        element_tag: 单元编号。

    输出:
        float: 单元内力，单位 N。
    """
    return float(ops.basicForce(element_tag)[0])


def _advance_to_displacement(node_tag: int, target_mm: float, substep_schedule: tuple[int, ...] = (1, 4, 16)) -> bool:
    """把控制节点推进到目标位移，一步不收敛时逐级细分重试。

    参数:
        node_tag: 控制节点编号。
        target_mm: 目标位移，单位 mm。
        substep_schedule: 依次尝试的子步数，例如先整步、再 4 步、最后 16 步。

    输出:
        bool: 是否收敛到目标位移。
    """
    for substeps in substep_schedule:
        remaining = target_mm - float(ops.nodeDisp(node_tag, 1))
        if abs(remaining) < 1.0e-12:
            return True
        # analyze 失败时不会 commit，因此可以从当前位移重新细分
        ops.integrator("DisplacementControl", node_tag, 1, remaining / substeps)
        if all(ops.analyze(1) == 0 for _ in range(substeps)):
            return True
    return abs(float(ops.nodeDisp(node_tag, 1)) - target_mm) < 1.0e-6


def _print_masonry_bending_calibration(direction: str, calibration: MasonryBendingCalibration) -> None:
    """打印指定方向的 MasonryBendingMat 骨架与循环标定结果。

    参数:
        direction: 结构分析方向，取 ``X`` 或 ``Y``。
        calibration: 该方向的 MasonryBendingMat 完整标定结果。
    """
    backbone = calibration.backbone
    cyclic = calibration.cyclic
    print(f"{direction} 向 MasonryBendingMat 单调骨架（屋顶尺度，四参数联合最小二乘）:")
    print(f"  K = {backbone.k0_n_per_mm:,.0f} N/mm")
    print(f"  Vy = {backbone.yield_force_n / 1000.0:,.1f} kN, uy = {backbone.yield_displacement_mm:.3f} mm")
    print(f"  Vmax = {backbone.maximum_force_n / 1000.0:,.1f} kN, umax = {backbone.ultimate_displacement_mm:.3f} mm")
    print(f"  Vy/Vmax = {backbone.yield_to_maximum_force_ratio:.4f}, umax/uy = {backbone.ultimate_to_yield_displacement_ratio:.3f}")
    print(f"  monotonic RMSE = {backbone.rmse_n / 1000.0:.1f} kN, dC = {backbone.delta_c_mm:.3f} mm")
    print(f"  循环参数: alpha1={cyclic.alpha1:.4f}, CD={cyclic.cd:.4f}, gamma1={cyclic.gamma1:.4f}, gamma2={cyclic.gamma2:.4f}")
    print(f"  cyclic RMSE = {cyclic.rmse_n / 1000.0:.1f} kN（{cyclic.num_points} 个抽样点）")


def main() -> None:
    """分别标定双向 MasonryBendingMat 参数并提取 DS1--DS4 层间位移角阈值。"""
    # 从当前 IFC 墙体几何读取层高，避免沿用旧手工模型的 12.6 m 总高。
    from single_building.ifc_auto_builder import DEFAULT_STRUCTURAL_STOREYS, extract_ifc_storey_geometry
    from single_building.ifc_pushover_analysis import IFC_PATH, OUTPUT_DIR

    project_root = Path(__file__).resolve().parents[2]
    result_dir = OUTPUT_DIR
    output_dir = result_dir.parent / "hysteretic_calibration"
    figure_dir = project_root / "figures" / "single_building"
    storey_geometry = extract_ifc_storey_geometry(IFC_PATH)
    building_height_mm = storey_geometry[DEFAULT_STRUCTURAL_STOREYS[-1]][1] - storey_geometry[DEFAULT_STRUCTURAL_STOREYS[0]][0]
    pushover_x_csv = result_dir / "pushover_x.csv"
    pushover_y_csv = result_dir / "pushover_y.csv"
    cyclic_x_csv = result_dir / "cyclic_pushover_x.csv"
    cyclic_y_csv = result_dir / "cyclic_pushover_y.csv"

    print(f"单体建筑: {len(storey_geometry)} 层, 总高 {building_height_mm:.0f} mm")

    # X 向采用多组初始值，保留原初始值作为对照，以相同抽样点上的最小残差选取结果。
    cyclic_initial_parameters_x = ((0.1, 0.1, 0.8, 1.2), (0.05, 0.3, 0.3, 0.3), (0.2, 0.5, 0.8, 1.5), (0.5, 1.0, 1.2, 0.5), (0.8, 2.0, 1.8, 2.5), (0.1, 1.5, 0.4, 2.0), (0.4, 0.2, 1.5, 2.5), (0.7, 0.8, 0.3, 1.0))

    # 两个方向分别标定弯曲材料，重力结果仅用于换算各方向的等效强度系数与质量。
    calibration_x = calibrate_masonry_bending_from_results(
        pushover_csv=pushover_x_csv,
        cyclic_csv=cyclic_x_csv,
        gravity_csv=result_dir / "gravity_results_x.csv",
        building_height_mm=building_height_mm,
        cyclic_initial_parameters=cyclic_initial_parameters_x,
    )
    calibration_y = calibrate_masonry_bending_from_results(
        pushover_csv=pushover_y_csv,
        cyclic_csv=cyclic_y_csv,
        gravity_csv=result_dir / "gravity_results_y.csv",
        building_height_mm=building_height_mm,
    )
    _print_masonry_bending_calibration("X", calibration_x)
    _print_masonry_bending_calibration("Y", calibration_y)
    print(f"总重量 W = {calibration_y.weight_n / 1000.0:,.1f} kN, 质量 = {calibration_y.mass_t:,.1f} t")

    # 损伤状态采用标定骨架的四个位移事件，并转换为与 IDA 一致的最大层间位移角。
    storey_names = tuple(DEFAULT_STRUCTURAL_STOREYS)
    damage_thresholds_x = extract_damage_state_thresholds(pushover_x_csv, calibration_x, "X", storey_names)
    damage_thresholds_y = extract_damage_state_thresholds(pushover_y_csv, calibration_y, "Y", storey_names)
    damage_thresholds = (*damage_thresholds_x, *damage_thresholds_y)
    damage_threshold_csv, damage_threshold_json = write_damage_state_thresholds(damage_thresholds, storey_names, output_dir / "damage_state_thresholds.csv", output_dir / "damage_state_thresholds.json")
    for direction, directional_thresholds in (("X", damage_thresholds_x), ("Y", damage_thresholds_y)):
        print(f"{direction} 向损伤状态最大层间位移角:")
        for threshold in directional_thresholds:
            if threshold.reached:
                print(f"  {threshold.symbol}: {100.0 * float(threshold.maximum_interstory_drift_ratio):.4f}%（{threshold.critical_storey}，屋顶位移 {float(threshold.roof_displacement_mm):.3f} mm）")
            else:
                print(f"  {threshold.symbol}: 未达到，阈值 > {100.0 * float(threshold.lower_bound_drift_ratio):.4f}%（{threshold.note}）")
        ds1, ds2 = directional_thresholds[:2]
        if ds1.reached and ds2.reached and float(ds1.maximum_interstory_drift_ratio) >= float(ds2.maximum_interstory_drift_ratio):
            print(f"  警告: 按当前定义 DS1={100.0 * float(ds1.maximum_interstory_drift_ratio):.4f}% 不小于 DS2={100.0 * float(ds2.maximum_interstory_drift_ratio):.4f}%，损伤状态次序需要复核")

    calibration_json_x = write_masonry_bending_calibration_json(calibration_x, output_dir / "masonry_bending_calibration_x.json")
    calibration_json_y = write_masonry_bending_calibration_json(calibration_y, output_dir / "masonry_bending_calibration_y.json")
    monotonic_fit_csv_x = output_dir / "masonry_bending_calibration_x_monotonic_fit.csv"
    monotonic_fit_csv_y = output_dir / "masonry_bending_calibration_y_monotonic_fit.csv"
    monotonic_fit_table_x = write_masonry_bending_monotonic_fit_table(calibration_x, pushover_x_csv, monotonic_fit_csv_x)
    monotonic_fit_table_y = write_masonry_bending_monotonic_fit_table(calibration_y, pushover_y_csv, monotonic_fit_csv_y)
    cyclic_fit_csv_x = output_dir / "masonry_bending_calibration_x_cyclic_fit.csv"
    cyclic_fit_csv_y = output_dir / "masonry_bending_calibration_y_cyclic_fit.csv"
    cyclic_fit_table_x = write_masonry_bending_fit_table(calibration_x, cyclic_fit_csv_x)
    cyclic_fit_table_y = write_masonry_bending_fit_table(calibration_y, cyclic_fit_csv_y)
    # 论文图7a比较双向屋顶响应与标定骨架，图7b比较三个楼层的双向层间位移角—层剪力响应；图8仍分别比较 X、Y 向往复响应。
    floor_elevations_mm = tuple(storey_geometry[name][1] for name in storey_names)
    storey_shear_factors = _load_pushover_storey_shear_factors(result_dir / "gravity_initial_pier_axial_forces.csv", storey_names, floor_elevations_mm)
    monotonic_comparison_pdfs = plot_directional_monotonic_comparison(calibration_x, calibration_y, pushover_x_csv, pushover_y_csv, figure_dir, storey_shear_factors)
    cyclic_comparison_pdfs = plot_directional_cyclic_comparison(calibration_x, calibration_y, cyclic_x_csv, cyclic_y_csv, figure_dir / "masonry_material_calibration_cyclic")
    # 论文用图生成后直接同步到论文图片目录，只保留 PDF 矢量图。
    paper_figure_dir = project_root / "论文" / "latex source files" / "figures"
    for comparison_pdf in (*monotonic_comparison_pdfs, *cyclic_comparison_pdfs):
        sync_paper_pdf(comparison_pdf, paper_figure_dir)
    print(f"X 向弯曲标定结果: {calibration_json_x}")
    print(f"X 向单调拟合表: {monotonic_fit_csv_x}（{len(monotonic_fit_table_x)} 个点）")
    print(f"X 向循环拟合表: {cyclic_fit_csv_x}（{len(cyclic_fit_table_x)} 个点）")
    print(f"Y 向弯曲标定结果: {calibration_json_y}")
    print(f"Y 向单调拟合表: {monotonic_fit_csv_y}（{len(monotonic_fit_table_y)} 个点）")
    print(f"Y 向循环拟合表: {cyclic_fit_csv_y}（{len(cyclic_fit_table_y)} 个点）")
    print(f"损伤状态阈值 CSV: {damage_threshold_csv}")
    print(f"损伤状态阈值 JSON: {damage_threshold_json}")
    print(f"图7b 层剪力系数: {storey_shear_factors}")
    print(f"图7（屋顶双向标定、逐层双向响应）: {monotonic_comparison_pdfs}")
    print(f"图8（双向滞回，独立子图）: {cyclic_comparison_pdfs}")


if __name__ == "__main__":
    main()
