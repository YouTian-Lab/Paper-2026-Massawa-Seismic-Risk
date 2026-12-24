"""根据双向静力推覆得到的层间位移角阈值拟合单体建筑损伤易损性。

功能：自动读取 ``hysteretic_calibration`` 输出的 X/Y 向 DS1--DS4 阈值；任一方向任一楼层达到该方向阈值即判定状态超越，并拟合对数正态易损性。
使用流程：先完成双向静力推覆标定和双向 IDA，再直接运行本文件；程序不重复执行 OpenSees 动力分析。
输入：``damage_state_thresholds.json`` 和 ``ida_bidir.csv``。
输出：损伤状态定义与拟合参数 CSV/JSON，以及损伤易损性 PDF。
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
from scipy.optimize import minimize
from scipy.stats import norm

from single_building.ifc_ida_analysis import IDA_CONDITIONING_PERIOD_S, OUTPUT_CSV as ORIGINAL_IDA_CSV


PROJECT_ROOT = Path(__file__).resolve().parents[2]
DAMAGE_STATE_THRESHOLDS_JSON = PROJECT_ROOT / "results" / "single_building" / "bim" / "hysteretic_calibration" / "damage_state_thresholds.json"
IDA_CSV = ORIGINAL_IDA_CSV
OUTPUT_DIR = PROJECT_ROOT / "results" / "single_building" / "bim" / "damage_fragility_analysis"
FIGURE_STEM = PROJECT_ROOT / "figures" / "single_building" / "building_damage_fragility"
PAPER_FIGURE_DIR = PROJECT_ROOT / "论文" / "latex source files" / "figures"


@dataclass(frozen=True)
class DamageState:
    """保存由双向静力推覆定义的一个损伤状态。

    参数：
        name：损伤状态英文名称。
        symbol：论文表格采用的状态符号。
        drift_limit_x：X 向最大层间位移角限值。
        drift_limit_y：Y 向最大层间位移角限值。
        definition：状态限值与推覆骨架特征点的关系。
    """

    name: str
    symbol: str
    drift_limit_x: float
    drift_limit_y: float
    definition: str


def _parse_ida_array(raw_value: object) -> np.ndarray:
    """解析 IDA CSV 中采用 NumPy 空格分隔格式保存的一维数组。

    参数：
        raw_value：CSV 单元格字符串或现成数组。
    """
    if isinstance(raw_value, str):
        return np.fromstring(raw_value.strip().strip("[]").replace(",", " "), sep=" ", dtype=float)
    return np.asarray(raw_value, dtype=float).reshape(-1)


def _maximum_directional_drift(raw_value: object) -> float:
    """返回一个方向全部楼层最大层间位移角的绝对值。

    参数：
        raw_value：IDA 中一个方向的逐层最大层间位移角数组。
    """
    values = _parse_ida_array(raw_value)
    return float(np.max(np.abs(values)))


def define_damage_states(threshold_json: Path = DAMAGE_STATE_THRESHOLDS_JSON) -> tuple[DamageState, ...]:
    """自动读取 X/Y 向推覆后处理得到的 DS1--DS4 层间位移角阈值。

    参数：
        threshold_json：``hysteretic_calibration`` 输出的双向损伤状态阈值 JSON。
    """
    threshold_rows = json.loads(threshold_json.read_text(encoding="utf-8"))
    rows_by_state_direction = {(str(row["damage_state"]), str(row["direction"]).upper()): row for row in threshold_rows if bool(row["reached"])}
    states: list[DamageState] = []
    for symbol in ("DS1", "DS2", "DS3", "DS4"):
        row_x = rows_by_state_direction[(symbol, "X")]
        row_y = rows_by_state_direction[(symbol, "Y")]
        states.append(DamageState(str(row_x["description"]), symbol, float(row_x["maximum_interstory_drift_ratio"]), float(row_y["maximum_interstory_drift_ratio"]), str(row_x["definition"])))
    return tuple(states)


def _fit_lognormal_fragility(im_g: np.ndarray, exceedance: np.ndarray) -> tuple[float, float]:
    """用逐工况 Bernoulli 最大似然估计对数正态易损性参数。

    参数：
        im_g：各工况的谱加速度强度，单位 g。
        exceedance：各工况是否达到或超过当前损伤状态的 0/1 数组。
    """
    im_g = np.asarray(im_g, dtype=float)
    exceedance = np.asarray(exceedance, dtype=float)

    def objective(parameters: np.ndarray) -> float:
        """返回给定对数参数下的负对数似然。"""
        median_g, beta = np.exp(parameters)
        probabilities = np.clip(norm.cdf(np.log(im_g / median_g) / beta), 1.0e-12, 1.0 - 1.0e-12)
        return float(-np.sum(exceedance * np.log(probabilities) + (1.0 - exceedance) * np.log(1.0 - probabilities)))

    transition_im = float(np.median(im_g[exceedance > 0.5])) if np.any(exceedance > 0.5) else float(np.median(im_g))
    result = minimize(objective, np.log((transition_im, 0.5)), method="L-BFGS-B", bounds=((np.log(im_g.min() * 0.1), np.log(im_g.max() * 10.0)), (np.log(0.05), np.log(3.0))))
    if not result.success:
        raise RuntimeError(f"损伤易损性最大似然拟合失败：{result.message}")
    median_g, beta = np.exp(result.x)
    return float(median_g), float(beta)


def analyze_damage_fragility(ida_csv: Path = IDA_CSV, threshold_json: Path = DAMAGE_STATE_THRESHOLDS_JSON, *, use_actual_sa: bool = False) -> tuple[pd.DataFrame, pd.DataFrame]:
    """计算各损伤状态经验超越概率和对数正态拟合参数。

    参数：
        ida_csv：双向 IDA 结果 CSV。
        threshold_json：包含 X/Y 向 DS1--DS4 最大层间位移角阈值的 JSON。
        use_actual_sa：有 ActualSa_g 时用实际调幅强度拟合，经验概率仍按目标 IM 分组。
    """
    ida = pd.read_csv(ida_csv)
    ida = ida.loc[:, ~ida.columns.str.contains(r"^Unnamed")].copy()
    im = ida["ActualSa_g"].fillna(ida["IM"]) if use_actual_sa and "ActualSa_g" in ida else ida["IM"]
    ida["maximum_drift_x"] = ida["MaxDrift_X"].map(_maximum_directional_drift)
    ida["maximum_drift_y"] = ida["MaxDrift_Y"].map(_maximum_directional_drift)
    parameter_rows: list[dict[str, object]] = []
    probability_rows: list[dict[str, object]] = []
    for state in define_damage_states(threshold_json):
        # 任意方向的任意一层达到该方向阈值，就认为当前工况达到相应损伤状态。
        exceedance = (ida["maximum_drift_x"] >= state.drift_limit_x) | (ida["maximum_drift_y"] >= state.drift_limit_y)
        median_g, beta = _fit_lognormal_fragility(im.to_numpy(dtype=float), exceedance.to_numpy(dtype=bool))
        parameter_rows.append({"damage_state": state.symbol, "description": state.name, "pushover_definition": state.definition, "drift_limit_x": state.drift_limit_x, "drift_limit_y": state.drift_limit_y, "median_im_g": median_g, "log_standard_deviation": beta})
        for im_g, group in ida.assign(exceedance=exceedance).groupby("IM", sort=True):
            probability_rows.append({"damage_state": state.symbol, "IM_g": float(im_g), "analysis_count": len(group), "exceedance_count": int(group["exceedance"].sum()), "empirical_probability": float(group["exceedance"].mean()), "fitted_probability": float(norm.cdf(np.log(float(im_g) / median_g) / beta))})
    return pd.DataFrame(parameter_rows), pd.DataFrame(probability_rows)


def plot_other_damage_states(parameters: pd.DataFrame, probabilities: pd.DataFrame, path_stem: Path = FIGURE_STEM) -> Path:
    """绘制 DS1--DS3 易损性曲线和各强度点经验超越概率。

    参数：
        parameters：损伤状态限值和易损性参数表。
        probabilities：各强度点的经验与拟合超越概率表。
        path_stem：PDF 不带扩展名的输出路径。
    """
    path_stem.parent.mkdir(parents=True, exist_ok=True)
    colors = {"DS1": "#4C78A8", "DS2": "#F2A541", "DS3": "#E45756"}
    im_curve_g = np.geomspace(max(float(probabilities["IM_g"].min()) * 0.5, 1.0e-5), float(probabilities["IM_g"].max()) * 1.2, 500)
    plt.rcParams.update({"font.family": "Calibri", "font.size": 10.0, "axes.linewidth": 0.8})
    figure, axis = plt.subplots(figsize=(7.5 / 2.54, 6.0 / 2.54))
    for _, row in parameters.loc[parameters["damage_state"] != "DS4"].iterrows():
        state = str(row["damage_state"])
        median_g = float(row["median_im_g"])
        beta = float(row["log_standard_deviation"])
        state_probability = probabilities.loc[probabilities["damage_state"] == state]
        axis.plot(im_curve_g, norm.cdf(np.log(im_curve_g / median_g) / beta), color=colors[state], linewidth=1.5, label=f"{state}: {row['description']}")
        axis.scatter(state_probability["IM_g"], state_probability["empirical_probability"], s=14, facecolor="white", edgecolor=colors[state], linewidth=0.8, zorder=3)
    axis.set_xlabel(fr"Spectral acceleration, $S_a({IDA_CONDITIONING_PERIOD_S:g}\,\mathrm{{s}})$ (g)")
    axis.set_ylabel("Probability of exceedance")
    axis.set_xlim(left=0.0)
    axis.set_ylim(0.0, 1.02)
    axis.grid(color="#D9D9D9", linewidth=0.5, alpha=0.7)
    for spine in axis.spines.values():
        spine.set_visible(True)
    axis.tick_params(direction="in", top=True, right=True)
    axis.legend(frameon=False, loc="lower right")
    figure.tight_layout()
    pdf_path = path_stem.with_suffix(".pdf")
    figure.savefig(pdf_path, bbox_inches="tight")
    sync_paper_pdf(pdf_path, PAPER_FIGURE_DIR)
    plt.close(figure)
    return pdf_path


def main() -> None:
    """拟合 DS1--DS4 易损性并生成论文图9(b)及表格数据。"""
    parameters, probabilities = analyze_damage_fragility()
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    parameters.to_csv(OUTPUT_DIR / "damage_state_fragility_parameters.csv", index=False, encoding="utf-8-sig")
    probabilities.to_csv(OUTPUT_DIR / "damage_state_probabilities.csv", index=False, encoding="utf-8-sig")
    (OUTPUT_DIR / "damage_state_fragility_parameters.json").write_text(parameters.to_json(orient="records", force_ascii=False, indent=2), encoding="utf-8")
    pdf_path = plot_other_damage_states(parameters, probabilities)
    print(parameters.to_string(index=False))
    print(f"图9(b)：{pdf_path}")


if __name__ == "__main__":
    main()


__all__ = ["DamageState", "analyze_damage_fragility", "define_damage_states", "plot_other_damage_states"]
