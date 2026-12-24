"""根据单体建筑三维双向 IDA 结果计算倒塌概率。

功能：自动读取 X/Y 向 DS4 最大层间位移角阈值，将两个方向的需求分别归一化后调用 MDOFModel 的 ``CollapseAnalysis``；
动力分析未完成，或任一方向任一层达到该方向阈值时判定倒塌，并拟合对数正态倒塌易损性曲线。
使用流程：先运行 ``hysteretic_calibration.py`` 和 ``ifc_ida_analysis.py``，再直接运行本模块；程序不重新执行 IDA。
输入：``results/single_building/bim/hysteretic_calibration/damage_state_thresholds.json`` 和原结构 IDA 模块输出的 ``ida_bidir.csv``。
输出：逐强度倒塌概率 CSV、非倒塌 IDA CSV、拟合参数 JSON，以及 PDF 倒塌概率图。
"""

from __future__ import annotations

import json
from single_building.paper_figures import sync_paper_pdf
from dataclasses import dataclass
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy.stats import norm

from MDOFModel.analysis.Collapse import CollapseAnalysis
from single_building.ifc_ida_analysis import OUTPUT_CSV as ORIGINAL_IDA_CSV

PROJECT_ROOT = Path(__file__).resolve().parents[2]
# 倒塌分析路径统一在此设置；X/Y 阈值自动读取推覆标定得到的 DS4 最大层间位移角。
IDA_CSV = ORIGINAL_IDA_CSV
DAMAGE_STATE_THRESHOLDS_JSON = PROJECT_ROOT / "results" / "single_building" / "bim" / "hysteretic_calibration" / "damage_state_thresholds.json"
NORMALIZED_IDA_CSV = PROJECT_ROOT / "tmp" / "single_building" / "bim" / "ifc_collapse_analysis" / "ida_direction_normalized.csv"
OUTPUT_CSV = PROJECT_ROOT / "results" / "single_building" / "bim" / "ifc_collapse_analysis" / "collapse_probability.csv"
FILTERED_IDA_CSV = OUTPUT_CSV.parent / "noncollapse_ida.csv"  # 剔除倒塌工况后的结果
SUMMARY_JSON = OUTPUT_CSV.parent / "collapse_fragility.json"  # 拟合参数与判据
FIGURE_PATH_STEM = PROJECT_ROOT / "figures" / "single_building" / "building_collapse_fragility"


@dataclass(frozen=True)
class IfcCollapseConfig:
    """传递倒塌分析设置；各字段的作用见行内注释。"""

    ida_csv: Path  # IDA 输入结果
    collapse_drift_limit_x: float  # X 向 DS4 最大层间位移角阈值
    collapse_drift_limit_y: float  # Y 向 DS4 最大层间位移角阈值
    normalized_ida_csv: Path  # 提供给 MDOFModel 的方向归一化临时 IDA 表
    output_csv: Path  # 倒塌概率输出
    filtered_ida_csv: Path  # 非倒塌工况输出
    summary_json: Path  # 拟合参数输出
    figure_path_stem: Path  # 图片路径前缀


def default_collapse_config() -> IfcCollapseConfig:
    """读取损伤状态阈值和文件顶部路径，建立本次倒塌分析配置。"""
    threshold_rows = json.loads(DAMAGE_STATE_THRESHOLDS_JSON.read_text(encoding="utf-8"))
    ds4_limits = {str(row["direction"]).upper(): float(row["maximum_interstory_drift_ratio"]) for row in threshold_rows if row["damage_state"] == "DS4" and bool(row["reached"])}
    return IfcCollapseConfig(ida_csv=IDA_CSV, collapse_drift_limit_x=ds4_limits["X"], collapse_drift_limit_y=ds4_limits["Y"], normalized_ida_csv=NORMALIZED_IDA_CSV, output_csv=OUTPUT_CSV, filtered_ida_csv=FILTERED_IDA_CSV, summary_json=SUMMARY_JSON, figure_path_stem=FIGURE_PATH_STEM)

# 论文图件写回目录：倒塌易损性 PDF 生成后由本模块直接同步到论文 figures。
PAPER_FIGURE_DIR = Path(__file__).resolve().parents[2] / "论文" / "latex source files" / "figures"


@dataclass(frozen=True)
class IfcCollapseResult:
    """保存一次倒塌概率分析的主要结果。

    参数：
        median_im_g：对数正态倒塌易损性的中值谱加速度，单位 g。
        log_standard_deviation：对数正态倒塌易损性的对数标准差。
        total_analysis_count：参与判定的 IDA 工况总数。
        collapse_count：被判定为倒塌的工况数。
        probability_table：各强度点的样本数、倒塌数、经验概率和拟合概率。
    """

    median_im_g: float
    log_standard_deviation: float
    total_analysis_count: int
    collapse_count: int
    probability_table: pd.DataFrame


def _read_ida_results(ida_csv: Path) -> pd.DataFrame:
    """读取并检查 MDOFModel 倒塌分析需要的三维 IDA 结果。

    参数：
        ida_csv：三维双向 IDA 完整结果表路径。
    """
    if not ida_csv.exists():
        raise FileNotFoundError(f"未找到 IDA 结果：{ida_csv}，请先运行 ifc_ida_analysis.py")
    ida_results = pd.read_csv(ida_csv)
    ida_results = ida_results.loc[:, ~ida_results.columns.str.contains(r"^Unnamed")]
    required_columns = {"IM", "Iffinish", "MaxDrift_X", "MaxDrift_Y"}
    missing_columns = required_columns.difference(ida_results.columns)
    if missing_columns:
        raise ValueError(f"IDA 结果缺少三维倒塌分析列：{sorted(missing_columns)}")
    if ida_results.empty:
        raise ValueError("IDA 结果为空，无法拟合倒塌易损性")
    if (pd.to_numeric(ida_results["IM"], errors="raise") <= 0.0).any():
        raise ValueError("IDA 强度 IM 必须全部大于 0")
    return ida_results


def _parse_ida_array(raw_value: object) -> np.ndarray:
    """解析 IDA CSV 中的 NumPy 空格分隔数组。

    参数：
        raw_value：CSV 单元格字符串或现成数组。
    """
    if isinstance(raw_value, str):
        return np.fromstring(raw_value.strip().strip("[]").replace(",", " "), sep=" ", dtype=float)
    return np.asarray(raw_value, dtype=float).reshape(-1)


def _maximum_absolute_drift(raw_value: object) -> float:
    """返回一个方向全部楼层最大层间位移角的绝对值。

    参数：
        raw_value：一个方向的逐层最大层间位移角数组。
    """
    return float(np.max(np.abs(_parse_ida_array(raw_value))))


def _write_direction_normalized_ida(ida_results: pd.DataFrame, limit_x: float, limit_y: float, path: Path) -> Path:
    """把双向层间位移角除以各自 DS4 阈值，生成供 MDOFModel 使用的临时 IDA 表。

    归一化后，MDOFModel 仍按其原有三维逻辑取 X/Y 较大值，并以统一阈值 1.0 判定倒塌。

    参数：
        ida_results：原始双向 IDA 结果。
        limit_x：X 向 DS4 最大层间位移角阈值。
        limit_y：Y 向 DS4 最大层间位移角阈值。
        path：归一化临时 CSV 输出路径。
    """
    normalized = ida_results.copy()
    normalized["_source_index"] = np.arange(len(normalized), dtype=int)
    normalized["MaxDrift_X"] = normalized["MaxDrift_X"].map(lambda value: f"[{_maximum_absolute_drift(value) / limit_x:.16g}]")
    normalized["MaxDrift_Y"] = normalized["MaxDrift_Y"].map(lambda value: f"[{_maximum_absolute_drift(value) / limit_y:.16g}]")
    path.parent.mkdir(parents=True, exist_ok=True)
    normalized.to_csv(path, index=False)
    return path


def _build_probability_table(ida_results: pd.DataFrame, noncollapse_results: pd.DataFrame, median_im_g: float, log_standard_deviation: float) -> pd.DataFrame:
    """汇总每个强度点的经验倒塌概率与对数正态拟合概率。

    参数：
        ida_results：包含倒塌和非倒塌工况的完整 IDA 结果。
        noncollapse_results：由 MDOFModel ``filter_collapse`` 返回的非倒塌工况。
        median_im_g：拟合得到的倒塌易损性中值，单位 g。
        log_standard_deviation：拟合得到的对数标准差。
    """
    total_counts = ida_results.groupby("IM").size().sort_index()
    noncollapse_counts = noncollapse_results.groupby("IM").size().reindex(total_counts.index, fill_value=0)
    collapse_counts = total_counts - noncollapse_counts
    im_levels_g = total_counts.index.to_numpy(dtype=float)
    fitted_probability = norm.cdf(np.log(im_levels_g / median_im_g) / log_standard_deviation)
    return pd.DataFrame({
        "IM_g": im_levels_g,
        "analysis_count": total_counts.to_numpy(dtype=int),
        "collapse_count": collapse_counts.to_numpy(dtype=int),
        "empirical_collapse_probability": collapse_counts.to_numpy(dtype=float) / total_counts.to_numpy(dtype=float),
        "fitted_collapse_probability": fitted_probability,
    })


def _plot_collapse_probability(probability_table: pd.DataFrame, median_im_g: float, log_standard_deviation: float, figure_path_stem: Path) -> None:
    """绘制经验倒塌概率和拟合的对数正态易损性曲线。

    参数：
        probability_table：各强度点的经验及拟合倒塌概率表。
        median_im_g：拟合得到的倒塌易损性中值，单位 g。
        log_standard_deviation：拟合得到的对数标准差。
        figure_path_stem：PDF 不带扩展名的输出路径。
    """
    figure_path_stem.parent.mkdir(parents=True, exist_ok=True)
    im_min = float(probability_table["IM_g"].min())
    im_max = float(probability_table["IM_g"].max())
    im_curve_g = np.geomspace(max(im_min * 0.5, 1.0e-6), im_max * 1.5, 400)
    fitted_curve = norm.cdf(np.log(im_curve_g / median_im_g) / log_standard_deviation)

    plt.rcParams.update({"font.family": "Calibri", "font.size": 10.0, "axes.linewidth": 0.8})
    figure, axis = plt.subplots(figsize=(7.5 / 2.54, 6.0 / 2.54))
    axis.plot(im_curve_g, fitted_curve, color="#4C78A8", linewidth=1.6, label="Lognormal MLE")
    axis.scatter(probability_table["IM_g"], probability_table["empirical_collapse_probability"], color="#E45756", edgecolor="white", linewidth=0.5, s=25, zorder=3, label="IDA observations")
    axis.axvline(median_im_g, color="#72B7B2", linestyle="--", linewidth=1.0, label=rf"Median = {median_im_g:.3f} g")
    axis.set_xlabel(r"Spectral acceleration, $S_a$ (g)")
    axis.set_ylabel("Collapse probability")
    axis.set_xlim(left=0.0)
    axis.set_ylim(0.0, 1.02)
    axis.grid(color="#D9D9D9", linewidth=0.5, alpha=0.7)
    for spine in axis.spines.values():
        spine.set_visible(True)
    axis.tick_params(direction="in", top=True, right=True)
    axis.legend(frameon=False, loc="lower right")
    figure.tight_layout()
    figure.savefig(figure_path_stem.with_suffix(".pdf"), bbox_inches="tight")
    plt.close(figure)


def run_ifc_collapse_analysis(config: IfcCollapseConfig | None = None) -> IfcCollapseResult:
    """调用 MDOFModel 拟合单体建筑倒塌易损性并写出全部结果。

    参数：
        config：倒塌概率分析配置；None 时读取单体建筑默认配置。
    """
    analysis_config = config or default_collapse_config()
    if analysis_config.collapse_drift_limit_x <= 0.0 or analysis_config.collapse_drift_limit_y <= 0.0:
        raise ValueError("X/Y 向倒塌层间位移角限值必须大于 0")
    ida_results = _read_ida_results(analysis_config.ida_csv)

    # 先把 X/Y 需求分别除以对应 DS4 阈值，再由 MDOFModel 以统一阈值 1.0 执行原有倒塌筛选和 MLE 拟合。
    normalized_ida_csv = _write_direction_normalized_ida(ida_results, analysis_config.collapse_drift_limit_x, analysis_config.collapse_drift_limit_y, analysis_config.normalized_ida_csv)
    collapse_analysis = CollapseAnalysis(normalized_ida_csv, collapse_drift_limit=1.0)
    normalized_noncollapse_results = collapse_analysis.filter_collapse()
    source_indices = normalized_noncollapse_results["_source_index"].to_numpy(dtype=int)
    noncollapse_results = ida_results.iloc[source_indices].reset_index(drop=True)
    total_analysis_count = len(ida_results)
    collapse_count = total_analysis_count - len(noncollapse_results)
    if collapse_count == 0 or collapse_count == total_analysis_count:
        raise ValueError("当前 IDA 数据必须同时包含倒塌与非倒塌工况，才能拟合对数正态易损性")

    fit_result = collapse_analysis.fit_collapse_fragility()
    median_im_g = float(fit_result["median"])
    log_standard_deviation = float(fit_result["logstd"])
    probability_table = _build_probability_table(ida_results, noncollapse_results, median_im_g, log_standard_deviation)

    analysis_config.output_csv.parent.mkdir(parents=True, exist_ok=True)
    probability_table.to_csv(analysis_config.output_csv, index=False)
    analysis_config.filtered_ida_csv.parent.mkdir(parents=True, exist_ok=True)
    noncollapse_results.to_csv(analysis_config.filtered_ida_csv, index=False)
    analysis_config.summary_json.parent.mkdir(parents=True, exist_ok=True)
    summary = {
        "method": "MDOFModel.analysis.Collapse.CollapseAnalysis lognormal MLE",
        "collapse_criterion": {
            "analysis_not_finished": True,
            "maximum_interstory_drift_ratio_x": analysis_config.collapse_drift_limit_x,
            "maximum_interstory_drift_ratio_y": analysis_config.collapse_drift_limit_y,
            "direction_normalized_limit": 1.0,
        },
        "median_im_g": median_im_g,
        "log_standard_deviation": log_standard_deviation,
        "total_analysis_count": total_analysis_count,
        "collapse_count": collapse_count,
        "noncollapse_count": len(noncollapse_results),
        "ida_csv": str(analysis_config.ida_csv),
    }
    analysis_config.summary_json.write_text(json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8")
    _plot_collapse_probability(probability_table, median_im_g, log_standard_deviation, analysis_config.figure_path_stem)
    collapse_pdf_path = analysis_config.figure_path_stem.with_suffix(".pdf")
    sync_paper_pdf(collapse_pdf_path, PAPER_FIGURE_DIR)

    return IfcCollapseResult(median_im_g, log_standard_deviation, total_analysis_count, collapse_count, probability_table)


def main() -> None:
    """读取当前单体 IDA 结果并输出倒塌概率分析结果。"""
    config = default_collapse_config()
    result = run_ifc_collapse_analysis(config)
    print(f"倒塌易损性拟合完成：中值 Sa = {result.median_im_g:.4f} g，β = {result.log_standard_deviation:.4f}")
    print(f"倒塌工况：{result.collapse_count}/{result.total_analysis_count}")
    print(f"概率表：{config.output_csv}")
    print(f"拟合参数：{config.summary_json}")
    print(f"倒塌概率图：{config.figure_path_stem.with_suffix('.pdf')}")


if __name__ == "__main__":
    main()


__all__ = ["IfcCollapseResult", "run_ifc_collapse_analysis"]
