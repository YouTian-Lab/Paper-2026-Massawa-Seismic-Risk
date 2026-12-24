"""比较原结构和加固结构 DS1–DS4 的易损性与年均超越次数。

流程：检查已保存的加固 IDA 工况，用现有样本拟合易损性、积分 Combined 危险性，再更新论文。
输入：两种结构的 IDA 汇总、共同损伤阈值及原始 PSHA MAT。
输出：风险对比与经验概率 CSV、DS1–DS4 易损性对比图及论文风险对比表。
"""

from __future__ import annotations

import json
from single_building.paper_figures import sync_paper_pdf
from decimal import Decimal
from pathlib import Path

import numpy as np
import pandas as pd

from retrofit.ifc_retrofit_ida_analysis import IDA_IM_MULTIPLIERS_475, OUTPUT_DIR as RETROFIT_IDA_DIR
from single_building import damage_fragility_analysis as fragility
from single_building import seismic_risk_analysis as risk
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from scipy.stats import norm


OUTPUT_DIR = RETROFIT_IDA_DIR.parent / "ifc_retrofit_risk_analysis"
MANUSCRIPT = risk.PAPER_DIR / "manuscript.tex"
RECORD_COUNT = 30
TABLE_BEGIN = "% BEGIN RETROFIT_RISK_ROWS"
TABLE_END = "% END RETROFIT_RISK_ROWS"


def _read_available_ida(ida_dir: Path) -> tuple[Path, float]:
    """校验已有工况的唯一性并报告样本覆盖，缺失工况不参与拟合。

    ida_dir：加固 IDA 汇总目录，包含 CSV 和烈度元数据。
    返回：供易损性拟合使用的 CSV 路径和谱周期。
    """
    path = ida_dir / "ida_bidir.csv"
    metadata_path = ida_dir / "run_metadata.json"
    if not metadata_path.exists():
        metadata_path = ida_dir / "ida_metadata.json"
    metadata = json.loads(metadata_path.read_text(encoding="utf-8"))
    ida = pd.read_csv(path)
    levels = np.asarray(IDA_IM_MULTIPLIERS_475) * float(metadata["target_Sa_g"])
    matches = np.isclose(ida["IM"].to_numpy()[:, None], levels, rtol=1e-5, atol=0)
    names = [ida[f"EQRecord_{axis}"].str.replace("\\", "/", regex=False).str.rsplit("/", n=1).str[-1] for axis in ("X", "Y")]
    expected = {(f"MS_H1_{i}", f"MS_H2_{i}", level) for i in range(1, RECORD_COUNT + 1) for level in range(len(levels))}
    observed = set(zip(*names, matches.argmax(axis=1)))
    # 未收敛工况按终止前记录的峰值层间位移角判定各损伤状态。
    if ida.empty or not np.all(matches.sum(axis=1) == 1) or not observed <= expected or len(observed) != len(ida) or not ida["Iffinish"].isin((True, False)).all():
        raise ValueError("加固 IDA 汇总为空，或包含重复工况、未知记录对、异常烈度或无效的完成状态。")
    print(f"加固 IDA 样本：{len(observed)}/{len(expected)} 个工况。")
    for x, y, level in sorted(expected - observed):
        print(f"未计入拟合：{x} + {y}，Sa = {levels[level]:.5f} g")
    return path, float(metadata["conditioning_period_s"])


def _paper_rows(comparison: pd.DataFrame) -> str:
    """生成论文表格的四行结果。

    comparison：DS1–DS4 对比表，含中值、离散性、超越次数和相对变化。
    """
    def number(column: str, value: float) -> str:
        """column：结果列名；value：按两位有效数字展示的数值。"""
        if column in ("annual_rate_original", "annual_rate_retrofit"):
            return format(Decimal(f"{value:.1e}"), "f")
        mantissa, exponent = f"{value:.1e}".split("e")
        order = int(exponent)
        if not value or -2 <= order <= 1:
            return f"{value:.{max(0, 1 - order)}f}"
        return rf"\({mantissa}\times10^{{{order}}}\)"

    return "\n".join("    " + " & ".join([state, *(number(column, value) for column, value in zip(comparison.columns[1:], values))]) + r" \\" for state, *values in comparison.itertuples(index=False, name=None))


def plot_fragility_comparison(comparison: pd.DataFrame, original_points: pd.DataFrame, retrofit_points: pd.DataFrame) -> None:
    """分别绘制倒塌和其他损伤状态的加固前后易损性曲线及 IDA 经验概率。

    comparison：与论文表格共用的未舍入拟合参数。
    original_points：原结构各烈度的经验超越概率。
    retrofit_points：加固结构各烈度的经验超越概率。
    """
    figure_dir = fragility.FIGURE_STEM.parent
    figure_dir.mkdir(parents=True, exist_ok=True)
    # 两张图使用相同的线性坐标范围和损伤状态配色。
    maximum_im = max(original_points["IM_g"].max(), retrofit_points["IM_g"].max())
    state_colors = {"DS1": "#467E76", "DS2": "#BF7629", "DS3": "#7460A4", "DS4": "#C65750"}
    structure_styles = (("Original", original_points, "original", "-", "o"), ("Retrofitted", retrofit_points, "retrofit", "--", "s"))
    with plt.rc_context({"font.family": "Calibri", "font.size": 14, "axes.labelsize": 14, "xtick.labelsize": 14, "ytick.labelsize": 14, "pdf.fonttype": 42}):
        for suffix, states in (("ds4", ("DS4",)), ("ds1_ds3", ("DS1", "DS2", "DS3"))):
            fig, ax = plt.subplots(figsize=(4.6, 3.1), layout="constrained")
            for row in comparison[comparison["damage_state"].isin(states)].itertuples(index=False):
                for _, points, structure, style, marker in structure_styles:
                    median = getattr(row, f"median_{structure}_g")
                    beta = getattr(row, f"beta_{structure}")
                    color = state_colors[row.damage_state]
                    samples = points.loc[points["damage_state"] == row.damage_state]
                    sa = np.geomspace(samples["IM_g"].min(), samples["IM_g"].max(), 400)
                    ax.plot(sa, norm.cdf(np.log(sa / median) / beta), color=color, linestyle=style, linewidth=2)
                    ax.scatter(samples["IM_g"], samples["empirical_probability"], marker=marker, s=19, facecolors="none", edgecolors=color)
            ax.set(xlim=(0, maximum_im * 1.05), ylim=(0, 1), xlabel=r"$S_a(T_1)$ (g)", ylabel="Probability of exceedance")
            ax.tick_params(which="both", direction="in", top=True, right=True)
            path = figure_dir / f"building_retrofit_fragility_{suffix}.pdf"
            fig.savefig(path)
            plt.close(fig)
            sync_paper_pdf(path, fragility.PAPER_FIGURE_DIR)
        # 共享图例用颜色标识损伤状态，用线型和点型标识加固前后。
        handles = [Line2D([], [], color=color, linewidth=2, label=state) for state, color in state_colors.items()]
        handles.extend(Line2D([], [], color="0.25", linestyle=style, marker=marker, markerfacecolor="none", label=label) for label, _, _, style, marker in structure_styles)
        legend = plt.figure(figsize=(8, 0.4))
        legend.legend(handles=handles, loc="center", ncol=6, frameon=False, columnspacing=1.0, handlelength=1.6)
        path = figure_dir / "building_retrofit_fragility_legend.pdf"
        legend.savefig(path, bbox_inches="tight", pad_inches=0.03)
        plt.close(legend)
        sync_paper_pdf(path, fragility.PAPER_FIGURE_DIR)


def main() -> None:
    """拟合两组 IDA，积分后写出对比数据并更新论文表格。"""
    retrofit_csv, retrofit_period = _read_available_ida(RETROFIT_IDA_DIR)
    original_period = float(json.loads(risk.IDA_METADATA_JSON.read_text(encoding="utf-8"))["conditioning_period_s"])
    original, original_points = fragility.analyze_damage_fragility()
    retrofit, probabilities = fragility.analyze_damage_fragility(retrofit_csv, use_actual_sa=True)
    _, hazard = risk.load_discrete_hazard(periods_to_read=tuple(dict.fromkeys((original_period, retrofit_period))))
    model = "combined"
    rates = []
    for period, parameters in ((original_period, original), (retrofit_period, retrofit)):
        key = model, period
        sa, annual_rate, _ = risk._risk_integration_curve(*hazard[key], risk.RISK_MIN_SA_G)
        rates.append(risk.calculate_damage_state_rates({key: (sa, annual_rate)}, parameters, period_s=period, models=(model,)).set_index("damage_state"))
    before, after = rates
    comparison = pd.DataFrame({
        "median_original_g": before["median_im_g"],
        "median_retrofit_g": after["median_im_g"],
        "median_increase_pct": 100 * (after["median_im_g"] / before["median_im_g"] - 1),
        "beta_original": before["log_standard_deviation"],
        "beta_retrofit": after["log_standard_deviation"],
        "annual_rate_original": before["annual_exceedance_rate"],
        "annual_rate_retrofit": after["annual_exceedance_rate"],
        "annual_rate_reduction_pct": 100 * (1 - after["annual_exceedance_rate"] / before["annual_exceedance_rate"]),
    }).reset_index()
    manuscript = MANUSCRIPT.read_text(encoding="utf-8")
    if manuscript.count(TABLE_BEGIN) != 1 or manuscript.count(TABLE_END) != 1:
        raise ValueError("论文中缺少唯一的加固风险表格标记。")
    start, remaining = manuscript.split(TABLE_BEGIN)
    _, end = remaining.split(TABLE_END)
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    comparison.to_csv(OUTPUT_DIR / "risk_improvements.csv", index=False, encoding="utf-8-sig")
    probabilities.to_csv(OUTPUT_DIR / "retrofit_damage_state_probabilities.csv", index=False, encoding="utf-8-sig")
    plot_fragility_comparison(comparison, original_points, probabilities)
    MANUSCRIPT.write_text(start + TABLE_BEGIN + "\n" + _paper_rows(comparison) + "\n    " + TABLE_END + end, encoding="utf-8")
    print(f"加固风险对比已输出：{OUTPUT_DIR}")


if __name__ == "__main__":
    main()
