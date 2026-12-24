"""读取 Massawa 原始离散地震危险性曲线并计算 DS1--DS4 的年均超越次数。

流程：完成 IDA 和 damage_fragility_analysis 后运行本模块，插值得到 0.4 s 曲线并向低强度端外推后积分。
输入：PSHA MAT、IDA 元数据、DS 对数正态易损性。
输出：曲线 CSV、数据范围内的风险结果及诊断、论文图和表。谱加速度单位为 g。
"""

from __future__ import annotations

import json
from single_building.paper_figures import sync_paper_pdf
from decimal import Decimal
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
import numpy as np
import pandas as pd
from scipy.io import loadmat
from scipy.stats import norm
from single_building.ifc_ida_analysis import METADATA_JSON as ORIGINAL_IDA_METADATA_JSON


PROJECT_ROOT = Path(__file__).resolve().parents[2]
PSHA_MAT: Path | None = None  # 如取得完整离散曲线，可设置为其 MAT 文件路径。
ORIGINAL_PSHA_MAT = PROJECT_ROOT / "data" / "Record Selection for Massawa - Goda" / "Massawa_CY14_BSSA_Akkar_Normal_Vs300.mat"  # 原始离散危险性数据。
FRAGILITY_JSON = PROJECT_ROOT / "results" / "single_building" / "bim" / "damage_fragility_analysis" / "damage_state_fragility_parameters.json"
IDA_METADATA_JSON = ORIGINAL_IDA_METADATA_JSON
OUTPUT_DIR = PROJECT_ROOT / "results" / "single_building" / "bim" / "seismic_risk_analysis"
FIGURE_DIR = PROJECT_ROOT / "figures" / "single_building"
PAPER_DIR = PROJECT_ROOT / "论文" / "latex source files"
PLOT_PERIODS_S = (0.0, 0.3, 1.0, 3.0)  # 0 表示 PGA。
RISK_PERIOD_S = 0.4  # 必须与已完成 IDA 的强度指标周期一致。
RISK_INTERPOLATION_PERIODS_S = (0.3, 0.5)  # 原始 MAT 中包围风险周期的两个周期。
RISK_MIN_SA_G = 0.02  # 损伤超越率积分的起点。
LOW_INTENSITY_FIT_POINTS = 1000  # 用最低强度端的这些离散点确定外推斜率。
PLOT_SA_LIMITS_G = (0.005, 15.0)  # 三张图采用同一横轴，覆盖已保存的原始强度范围。
PLOT_RATE_LIMITS = (1.0e-7, 2.0e-2)  # 显示原始曲线保存的超越率范围。
FONT_SIZE_PT = 9.0  # 1:1 匹配论文 height=6.2cm 印面尺寸，与左侧 UHS 图视觉体量协调。
LEGEND_FONT_SIZE_PT = 8.5  # 图外右侧竖排图例字号。
FIGURE_SIZE_CM = (7.2, 6.2)  # 坐标轴与标签区画布尺寸（cm），配合右侧图例紧边界裁切。
COLORS = ("#f1766d", "#7a70b5", "#839dd1", "#81b3a9")
MODELS = {"smoothed_seismicity": ("Smoothed seismicity", "PSA_fractile_CDF_smooth", "AMAX_GM_smooth"), "seismic_zone": ("Seismic zone", "PSA_fractile_CDF_sz", "AMAX_GM_sz"), "combined": ("Combined", "PSA_fractile_CDF_combined", "AMAX_GM_combined_sort")}

UHS_RETURN_PERIODS_YEARS = (475, 975, 2475)


def _period_ordinates(values: np.ndarray, periods: np.ndarray, period: float) -> np.ndarray:
    """选取目标周期列；缺少 0.4 s 时按同行谱值进行双对数周期插值。

    values：各超越率或重现期对应的谱值矩阵，列与 periods 一一对应。
    periods：MAT 内的周期数组。
    period：目标周期，单位为秒。
    """
    columns = np.flatnonzero(np.isclose(periods, period, rtol=0.0, atol=1.0e-9))
    if columns.size == 1:
        return values[:, columns.item()]
    if columns.size:
        raise ValueError(f"PSHA 文件没有唯一的 T={period:g} s 原始曲线。")
    if period == RISK_PERIOD_S:
        lower, upper = RISK_INTERPOLATION_PERIODS_S
    else:
        # 在可用的正周期之间插值，PGA 的零周期不能用于双对数插值。
        below = periods[(periods > 0) & (periods < period)]
        above = periods[periods > period]
        if not below.size or not above.size:
            raise ValueError(f"PSHA 文件没有包围 T={period:g} s 的正周期。")
        lower, upper = below.max(), above.min()
    lower_sa = _period_ordinates(values, periods, lower)
    upper_sa = _period_ordinates(values, periods, upper)
    # 同行对应同一个超越率，保留其纵坐标，只插值横坐标 Sa。
    weight = np.log(period / lower) / np.log(upper / lower)
    if np.any(lower_sa < 0) or np.any(upper_sa < 0):
        raise ValueError("周期插值两端的谱值必须非负。")
    return lower_sa ** (1.0 - weight) * upper_sa ** weight


def load_discrete_hazard(mat_path: Path | None = None, periods_to_read: tuple[float, ...] = PLOT_PERIODS_S + (RISK_PERIOD_S,)) -> tuple[pd.DataFrame, dict[tuple[str, float], tuple[np.ndarray, np.ndarray]]]:
    """读取离散危险性曲线；mat_path 为 MAT 路径，默认使用原始文件；periods_to_read 为所需周期。"""
    mat_path = mat_path or PSHA_MAT or ORIGINAL_PSHA_MAT
    if not mat_path.is_file():
        raise FileNotFoundError(f"缺少离散危险性曲线源文件：{mat_path}。请放入 Goda 的 full_v2 MAT 文件。")
    fields = ["T", "F", "prob_level"] + [field for _, uhs, curve in MODELS.values() for field in (uhs, curve)]
    data = loadmat(mat_path, variable_names=fields, simplify_cells=True)
    missing = set(fields) - data.keys()
    if missing:
        raise ValueError(f"PSHA 文件缺少字段：{', '.join(sorted(missing))}")
    periods = np.atleast_1d(data["T"])
    return_periods = np.atleast_1d(data["prob_level"])
    rates = 1.0 - np.asarray(data["F"], dtype=float).reshape(-1)
    if rates.size < 2 or np.any(~np.isfinite(rates)) or np.any(rates < 0) or np.any(rates > 1) or np.any(np.diff(rates) > 0):
        raise ValueError("PSHA 超越纵坐标应为有限、非负的递减序列。")
    points, curves = [], {}
    for period in periods_to_read:
        for model, (label, uhs, curve) in MODELS.items():
            ordinates = np.asarray(data[curve], dtype=float)
            if ordinates.shape != (rates.size, periods.size):
                raise ValueError(f"{curve} 的行列数与 F、T 不一致。")
            sa = _period_ordinates(ordinates, periods, period)
            if np.any(~np.isfinite(sa)) or np.any(sa < 0) or np.any(np.diff(sa) < 0):
                raise ValueError(f"{curve} 在 T={period:g} s 应为有限、非负的递增强度序列。")
            curves[model, period] = sa, rates
            values = _period_ordinates(np.asarray(data[uhs]), periods, period)
            points.extend({"model": model, "model_label": label, "period_s": period, "return_period_years": int(rp), "sa_g": float(value), "annual_exceedance_rate": 1.0 / rp} for rp, value in zip(return_periods, values))
    return pd.DataFrame(points), curves


def _risk_integration_curve(sa: np.ndarray, rates: np.ndarray, minimum_sa: float) -> tuple[np.ndarray, np.ndarray, float | None]:
    """将曲线延伸或截断到积分起点，并返回采用的双对数外推斜率。

    sa：按递增顺序排列的谱加速度离散点，单位为 g。
    rates：对应的年超越率。
    minimum_sa：积分起点，单位为 g。
    """
    if sa[0] <= minimum_sa:
        # 积分起点在原曲线范围内时，保留起点及以上强度。
        above = sa > minimum_sa
        return np.r_[minimum_sa, sa[above]], np.r_[np.interp(minimum_sa, sa, rates), rates[above]], None

    # 双对数拟合以原曲线首点为锚点，保证外推段与原曲线连续。
    log_sa = np.log(sa[:LOW_INTENSITY_FIT_POINTS] / sa[0])
    log_rates = np.log(rates[:LOW_INTENSITY_FIT_POINTS] / rates[0])
    slope = float((log_sa @ log_rates) / (log_sa @ log_sa))
    extension_sa = np.geomspace(minimum_sa, sa[0], 256, endpoint=False)
    extension_rates = rates[0] * (extension_sa / sa[0]) ** slope
    return np.r_[extension_sa, sa], np.r_[extension_rates, rates], slope


def calculate_damage_state_rates(curves: dict, fragilities: pd.DataFrame, *, period_s: float = RISK_PERIOD_S, models: tuple[str, ...] = tuple(MODELS)) -> pd.DataFrame:
    """在离散危险性范围内计算损伤超越率。

    curves：由 (模型, 周期) 映射到 (Sa, 年超越率)。
    fragilities：各损伤状态的易损性参数。
    period_s：危险性和易损性共同采用的谱周期，单位为秒。
    models：参与积分的危险性模型键。
    """
    rows = []
    for model in models:
        sa, rates = curves[model, period_s]
        # 各强度区间的年发生率由相邻超越率之差给出，取两端易损性概率的均值。
        bin_rates = rates[:-1] - rates[1:]
        for state in fragilities.to_dict("records"):
            median_g, beta = state["median_im_g"], state["log_standard_deviation"]
            probabilities = np.zeros_like(sa)
            positive = sa > 0
            probabilities[positive] = norm.cdf(np.log(sa[positive] / median_g) / beta)
            rate = float(np.dot(bin_rates, (probabilities[1:] + probabilities[:-1]) / 2.0))
            rows.append({"model": model, "damage_state": state["damage_state"], "description": state["description"], "period_s": period_s, "median_im_g": median_g, "log_standard_deviation": beta, "annual_exceedance_rate": rate, "mean_recurrence_interval_years": 1.0 / rate if rate else np.inf, "probability_50_years": -np.expm1(-50.0 * rate), "min_hazard_sa_g": sa[0], "max_hazard_sa_g": sa[-1], "rate_above_max_hazard_sa": rates[-1]})
    return pd.DataFrame(rows)


def plot_hazard_curves() -> None:
    """从 MAT 的原始离散点绘制 PGA、0.3、1.0 和 3.0 s 的曲线。"""
    points, curves = load_discrete_hazard(PSHA_MAT or ORIGINAL_PSHA_MAT, PLOT_PERIODS_S)
    FIGURE_DIR.mkdir(parents=True, exist_ok=True)
    _plot_hazard_curves(points, curves)


def _plot_hazard_curves(points: pd.DataFrame, curves: dict) -> None:
    """绘制各源模型危险性曲线并将共享图例单列竖排置于图外右侧；对 combined 模型额外导出 SVG 与 600 dpi PNG。

    points：各模型在目标周期与重现期下的 UHS 散点数据表。
    curves：由 (模型键, 周期) 映射到 (Sa 数组, 年超越率数组) 的字典。
    """
    # 设置四种周期线型与三种重现期空心符号句柄，并在两组图例间插入空行分隔
    styles = ("-", "--", "-.", ":")
    period_markers = dict(zip(UHS_RETURN_PERIODS_YEARS, ("o", "s", "^")))
    period_handles = [Line2D([], [], color="#000000", linestyle="none", marker=marker, markerfacecolor="white", markeredgewidth=0.9, markersize=4.5, label=f"{years} years") for years, marker in period_markers.items()]
    spacer_handle = Line2D([], [], linestyle="none", marker="none", label="")
    # 遵循个人科研绘图规范：Calibri 字体、纯黑主文字、PDF 嵌入矢量字体、SVG 文字转路径
    plt.rcParams.update({"font.family": "Calibri", "font.size": FONT_SIZE_PT, "axes.linewidth": 0.7, "pdf.fonttype": 42, "svg.fonttype": "path", "text.color": "#000000", "axes.labelcolor": "#000000", "xtick.color": "#000000", "ytick.color": "#000000"})
    for model in MODELS:
        fig, ax = plt.subplots(figsize=tuple(value / 2.54 for value in FIGURE_SIZE_CM))
        for period, color, style in zip(PLOT_PERIODS_S, COLORS, styles):
            values = points.loc[(points["model"] == model) & (points["period_s"] == period)]
            label = "PGA" if period == 0 else rf"$S_a({period:.1f}\,\mathrm{{s}})$"
            sa, rate = curves[model, period]
            positive = (sa > 0) & (rate > 0)
            ax.loglog(sa[positive], rate[positive], color=color, ls=style, lw=1.3, label=label)
            # 重现期决定符号形状，强度指标决定符号边框颜色。
            for years, marker in period_markers.items():
                ordinate = values.loc[values["return_period_years"] == years]
                ax.scatter(ordinate["sa_g"], ordinate["annual_exceedance_rate"], s=22, marker=marker, facecolor="white", edgecolor=color, linewidth=0.9, zorder=4)
        ax.set(xscale="log", yscale="log", xlabel=r"PGA or $S_a$ (g)", ylabel=r"Exceedance rate (yr$^{-1}$)")
        ax.set(xlim=PLOT_SA_LIMITS_G, ylim=PLOT_RATE_LIMITS)
        ax.tick_params(which="both", direction="in", top=True, right=True)
        curve_handles, _ = ax.get_legend_handles_labels()
        # 将全部 7 项图例单列竖排紧贴坐标轴框外右侧并垂直居中
        handles = curve_handles + [spacer_handle] + period_handles
        ax.legend(handles=handles, loc="center left", bbox_to_anchor=(1.03, 0.5), ncol=1, frameon=False, fontsize=LEGEND_FONT_SIZE_PT, handlelength=1.8, handletextpad=0.5, labelspacing=0.42, borderaxespad=0.0)
        path = FIGURE_DIR / f"seismic_hazard_curve_{model}.pdf"
        fig.savefig(path, bbox_inches="tight", pad_inches=0.02)
        if model == "combined":
            # 主图的额外格式单独存放，论文仍使用 PDF。
            exports = FIGURE_DIR / "exports"
            exports.mkdir(exist_ok=True)
            fig.savefig(exports / "seismic_hazard_curve_combined.svg", bbox_inches="tight", pad_inches=0.02)
            fig.savefig(exports / "seismic_hazard_curve_combined.png", dpi=600, bbox_inches="tight", pad_inches=0.02)
            sync_paper_pdf(path, PAPER_DIR / "figures")
        plt.close(fig)


def _write_paper_table(rates: pd.DataFrame) -> None:
    """生成论文可直接 input 的四行风险表；rates 为三模型、四损伤状态的计算结果。"""
    pivot = rates.pivot(index="damage_state", columns="model", values="annual_exceedance_rate")
    lines = [r"% 由 seismic_risk_analysis.py 自动生成，单位 yr^-1。", r"\begin{table}[pos=!htbp]", r"\centering", rf"\caption{{Mean annual frequencies of exceeding damage states integrated from \({RISK_MIN_SA_G:g}\,g\) to the maximum available intensity at \(T={RISK_PERIOD_S:g}\) s (yr\(^{-1}\)).}}", r"\label{tab:damage-state-annual-risk}", r"\begin{tabular}{lrrr}", r"\toprule", r"Damage state & Smoothed seismicity & Seismic zone & Combined \\", r"\midrule"]
    for state, values in pivot.iterrows():
        # 年均超越次数用普通小数表示，保留两位有效数字。
        cells = [format(Decimal(f"{values[model]:.1e}"), "f") for model in MODELS]
        lines.append(state + " & " + " & ".join(cells) + r" \\")
    lines += [r"\bottomrule", r"\end{tabular}", r"\end{table}"]
    table = "\n".join(lines) + "\n"
    (OUTPUT_DIR / "damage_state_annual_exceedance_table.tex").write_text(table, encoding="utf-8")
    table_dir = PAPER_DIR / "tables"
    table_dir.mkdir(exist_ok=True)
    (table_dir / "damage_state_annual_exceedance.tex").write_text(table, encoding="utf-8")


def main() -> None:
    """依次读取离散曲线、积分、出图和导出论文表格；不会触发任何结构重分析。"""
    points, curves = load_discrete_hazard()
    for folder in (OUTPUT_DIR, FIGURE_DIR):
        folder.mkdir(parents=True, exist_ok=True)
    ida_metadata = json.loads(IDA_METADATA_JSON.read_text(encoding="utf-8"))
    if not np.isclose(ida_metadata["conditioning_period_s"], RISK_PERIOD_S):
        raise ValueError("风险计算周期必须与已完成 IDA 一致")
    low_intensity_extrapolation = {}
    for model in MODELS:
        key = model, RISK_PERIOD_S
        source_sa, source_rates = curves[key]
        sa, hazard_rates, slope = _risk_integration_curve(source_sa, source_rates, RISK_MIN_SA_G)
        curves[key] = sa, hazard_rates
        low_intensity_extrapolation[model] = {"first_source_sa_g": float(source_sa[0]), "log_log_slope": slope, "annual_exceedance_rate_at_lower_bound": float(hazard_rates[0])}
    rates = calculate_damage_state_rates(curves, pd.read_json(FRAGILITY_JSON))
    plot_hazard_curves()
    curve_table = pd.concat([pd.DataFrame({"model": model, "period_s": period, "sa_g": sa, "annual_exceedance_rate": rate}) for (model, period), (sa, rate) in curves.items()], ignore_index=True)
    for name, frame in (("hazard_points", points), ("hazard_curves", curve_table), ("damage_state_annual_exceedance", rates)):
        frame.to_csv(OUTPUT_DIR / f"{name}.csv", index=False, encoding="utf-8-sig")
    (OUTPUT_DIR / "damage_state_annual_exceedance.json").write_text(rates.to_json(orient="records", indent=2, double_precision=14), encoding="utf-8")
    metadata = {"hazard_source": str(PSHA_MAT or ORIGINAL_PSHA_MAT), "risk_period_s": RISK_PERIOD_S, "period_interpolation": "Use native 0.4 s if present, otherwise log-log Sa versus period between 0.3 and 0.5 s at fixed exceedance ordinate", "hazard_definition": "Original PSHA ordinates (1 - F)", "risk_definition": "Sum of interval exceedance-rate differences times mean endpoint fragility probabilities", "minimum_integration_sa_g": RISK_MIN_SA_G, "low_intensity_fit_points": LOW_INTENSITY_FIT_POINTS, "low_intensity_extrapolation": low_intensity_extrapolation, "coverage": "Integrated from the specified lower bound to the highest source intensity. No high-intensity extrapolation."}
    (OUTPUT_DIR / "analysis_metadata.json").write_text(json.dumps(metadata, ensure_ascii=False, indent=2), encoding="utf-8")
    _write_paper_table(rates)
    print(rates.pivot(index="damage_state", columns="model", values="annual_exceedance_rate").to_string())
    print(f"风险积分由 {RISK_MIN_SA_G:g} g 起算，低强度端按双对数直线外推。")


if __name__ == "__main__":
    main()
