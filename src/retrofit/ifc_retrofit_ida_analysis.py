"""执行加固 Massawa 建筑的双向增量动力分析。

流程：建立加固模型并计算一阶周期，读取 475 年 Combined UHS，按指定倍率并行分析，再绘制 X/Y 曲线。
输入：现有加固 IFC、0.3 s CMS 筛选的 30 对主震、Combined UHS MAT 和本模块顶部的烈度倍率。
输出：逐工况更新的 IDA 汇总 CSV、元数据、时程响应缓存、加固结构 IDA 图，以及同步到论文的 X/Y 向加固前后对比图。
"""

import json
from pathlib import Path

import pandas as pd

from retrofit import ifc_retrofit_dynamic_analysis as dynamic
from single_building.ifc_ida_analysis import _maximum_drift_percent, plot_ifc_ida_results
from single_building.paper_figures import sync_paper_pdf
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from matplotlib.patches import Patch
import numpy as np


OUTPUT_DIR = dynamic.PROJECT_ROOT / "results/single_building/bim/ifc_retrofit_ida_analysis"
TEMP_DIR = dynamic.PROJECT_ROOT / "tmp/single_building/bim/ifc_retrofit_ida_analysis"
FIGURE_PATH_STEM = dynamic.FIGURE_DIR / "building_retrofit_ida"
IDA_IM_MULTIPLIERS_475 = (0.02, 0.06, 0.10, 0.20, 0.40, 0.50, 0.60, 0.75, 0.85, 1.0, 1.25, 1.65, 2.1, 3.0)  # 相对于加固模型一阶周期的 475 年 Sa。
IDA_NUM_PROCESSES = 6
IDA_RECORD_LIMIT = None  # None 使用全部记录；可改为 1 做快速试算。
FORCE_RECOMPUTE = False  # True 从头计算并替换汇总 CSV；False 从该 CSV 续算。
PLOT_ONLY = False  # True 读取保存的汇总结果，只重新绘图。


def run_retrofit_ida(*, force_recompute: bool = False) -> tuple[pd.DataFrame, dict]:
    """执行或续算加固结构的多烈度 IDA，并写出完整结果。

    force_recompute：True 时使用新的时程缓存，并从头写入汇总 CSV。
    """
    result, metadata = dynamic.run_retrofit_ida_cases(output_dir=OUTPUT_DIR, temp_dir=TEMP_DIR, im_multipliers=IDA_IM_MULTIPLIERS_475, num_processes=IDA_NUM_PROCESSES, record_limit=IDA_RECORD_LIMIT, force_recompute=force_recompute, resume_from_csv=True)
    metadata["record_selection_period_s"] = 0.30
    dynamic._write_json(OUTPUT_DIR / "ida_metadata.json", metadata)
    return result, metadata


def plot_combined_ida_curves(original_csv: Path = dynamic.ORIGINAL_IDA_CSV, retrofit_csv: Path = OUTPUT_DIR / "ida_bidir.csv", path_stem: Path = dynamic.FIGURE_DIR / "building_ida") -> list[Path]:
    """在同一坐标轴中叠加绘制原结构与加固结构的 X/Y 向 IDA 曲线（浅色单条线、16%–84% 阴影带与实线中值），同步导出 PDF/SVG/600 dpi PNG 并将 PDF 复制到论文目录。

    参数：
        original_csv：原结构双向 IDA 汇总 CSV 路径（T1=0.40 s）。
        retrofit_csv：加固结构双向 IDA 汇总 CSV 路径（T1=0.31 s）。
        path_stem：两方向输出文件共用的无扩展名路径前缀。
    """
    # 读取原结构与加固结构 IDA 汇总表，消除 CSV 往返浮点尾差
    original = pd.read_csv(original_csv)
    retrofit = pd.read_csv(retrofit_csv)
    original["IM"] = pd.to_numeric(original["IM"]).round(10)
    retrofit["IM"] = pd.to_numeric(retrofit["IM"]).round(10)
    # 遵循低饱和度-yt 配色规范：原结构使用绿色系，加固结构使用玫瑰色系
    series_settings = (
        ("Original", original, "#B3D1CB", "#81B3A9", "#61867F", "o", 3.2, 0.60, 0.22, 1, 2, 5),
        ("Retrofitted", retrofit, "#F7ADA7", "#F1766D", "#B55952", "s", 3.0, 0.55, 0.20, 1.5, 2.5, 6),
    )
    # 预计算两个方向共用的坐标上限，涵盖两结构的全部有限峰值
    common_x_max = 0.0
    common_y_max = 0.0
    for direction in ("Y", "X"):
        for _, data, *_ in series_settings:
            drift = data[f"MaxDrift_{direction}"].map(_maximum_drift_percent)
            valid = data.loc[np.isfinite(drift)]
            if not valid.empty:
                common_x_max = max(common_x_max, float(drift.loc[valid.index].max()))
                common_y_max = max(common_y_max, float(valid["IM"].max()))
    # PDF 保留在分析图目录，其他导出格式单独存放。
    exports = path_stem.parent / "exports"
    exports.mkdir(parents=True, exist_ok=True)
    outputs: list[Path] = []
    # 纯黑主文字、Calibri 字体、PDF 保留 TrueType 字体、SVG 文字转矢量路径
    with plt.rc_context({"font.family": "sans-serif", "font.sans-serif": ["Calibri", "Arial", "DejaVu Sans"], "font.size": 10.0, "axes.labelsize": 10.0, "xtick.labelsize": 10.0, "ytick.labelsize": 10.0, "axes.linewidth": 0.8, "pdf.fonttype": 42, "svg.fonttype": "path", "text.color": "#000000", "axes.labelcolor": "#000000", "xtick.color": "#000000", "ytick.color": "#000000"}):
        for direction in ("Y", "X"):
            fig, ax = plt.subplots(figsize=(7.5 / 2.54, 6.0 / 2.54))
            for label, data, line_color, band_color, med_color, marker, msize, line_alpha, band_alpha, z_line, z_band, z_med in series_settings:
                work = data.copy()
                work["maximum_drift_percent"] = work[f"MaxDrift_{direction}"].map(_maximum_drift_percent)
                work = work.loc[np.isfinite(work["maximum_drift_percent"])]
                # 绘制每组地震动的浅色单条 IDA 轨迹
                for _, record_rows in work.groupby(["EQRecord_X", "EQRecord_Y"], sort=False):
                    record_rows = record_rows.sort_values("IM")
                    ax.plot(record_rows["maximum_drift_percent"], record_rows["IM"], color=line_color, linewidth=0.55, alpha=line_alpha, zorder=z_line)
                # 统计各强度级的 16%/50%/84% 分位数，绘制半透明阴影带、±1σ 虚线边界与实线中值曲线
                stats = work.groupby("IM")["maximum_drift_percent"].agg(median="median", lower=lambda values: values.quantile(0.16), upper=lambda values: values.quantile(0.84)).reset_index().sort_values("IM")
                ax.fill_betweenx(stats["IM"], stats["lower"], stats["upper"], color=band_color, alpha=band_alpha, linewidth=0.0, zorder=z_band)
                ax.plot(stats["lower"], stats["IM"], linestyle="--", color=med_color, linewidth=1.1, alpha=0.85, zorder=z_band + 1.0)
                ax.plot(stats["upper"], stats["IM"], linestyle="--", color=med_color, linewidth=1.1, alpha=0.85, zorder=z_band + 1.0)
                ax.plot(stats["median"], stats["IM"], linestyle="-", color=med_color, linewidth=1.9, marker=marker, markersize=msize, zorder=z_med)
            # 横坐标固定为 [0.0, 1.0]，纵坐标保留两结构合并最大值余量
            ax.set(xlabel="Maximum interstory drift ratio (%)", ylabel=r"$S_a(T_1)$ (g)", xlim=(0.0, 1.0), xticks=(0.0, 0.2, 0.4, 0.6, 0.8, 1.0), ylim=(0.0, common_y_max * 1.05))
            ax.grid(color="#D9D9D9", linewidth=0.5, alpha=0.7)
            for spine in ax.spines.values():
                spine.set_visible(True)
            ax.tick_params(direction="in", top=True, right=True)
            fig.tight_layout()
            direction_stem = path_stem.with_name(f"{path_stem.name}_{direction.lower()}")
            pdf_path = direction_stem.with_suffix(".pdf")
            fig.savefig(pdf_path, bbox_inches="tight")
            fig.savefig(exports / direction_stem.with_suffix(".svg").name, bbox_inches="tight")
            fig.savefig(exports / direction_stem.with_suffix(".png").name, dpi=600, bbox_inches="tight")
            plt.close(fig)
            sync_paper_pdf(pdf_path, dynamic.PAPER_FIGURE_DIR)
            outputs.append(pdf_path)
        # 2×3 共享底图例：按列序传入使第 1 行为 Original、第 2 行为 Retrofitted，RGBA 填充确保虚线边框锐利不透明
        legend_handles = (
            Line2D([0], [0], color="#B3D1CB", linewidth=0.9, label="Original individual"),
            Line2D([0], [0], color="#F7ADA7", linewidth=0.9, label="Retrofitted individual"),
            Line2D([0], [0], color="#61867F", linestyle="-", marker="o", markersize=3.2, linewidth=1.9, label="Original median"),
            Line2D([0], [0], color="#B55952", linestyle="-", marker="s", markersize=3.0, linewidth=1.9, label="Retrofitted median"),
            Patch(facecolor=(0.506, 0.702, 0.663, 0.28), edgecolor="#61867F", linestyle="--", linewidth=1.1, label=r"Original 16th–84th pct. ($\pm1\sigma$)"),
            Patch(facecolor=(0.945, 0.463, 0.427, 0.26), edgecolor="#B55952", linestyle="--", linewidth=1.1, label=r"Retrofitted 16th–84th pct. ($\pm1\sigma$)"),
        )
        legend_fig = plt.figure(figsize=(15.5 / 2.54, 1.35 / 2.54))
        legend_fig.legend(handles=legend_handles, loc="center", ncol=3, frameon=False, fontsize=9.5, handlelength=2.0, columnspacing=1.5, labelspacing=0.45)
        legend_stem = path_stem.with_name(f"{path_stem.name}_legend")
        legend_pdf = legend_stem.with_suffix(".pdf")
        legend_fig.savefig(legend_pdf, bbox_inches="tight", pad_inches=0.02, transparent=True)
        legend_fig.savefig(exports / legend_stem.with_suffix(".svg").name, bbox_inches="tight", pad_inches=0.02, transparent=True)
        legend_fig.savefig(exports / legend_stem.with_suffix(".png").name, dpi=600, bbox_inches="tight", pad_inches=0.02, facecolor="white")
        plt.close(legend_fig)
        sync_paper_pdf(legend_pdf, dynamic.PAPER_FIGURE_DIR)
        outputs.append(legend_pdf)
    return outputs


def main() -> None:
    """按顶部设置执行 IDA 或仅复用汇总 CSV 出图。"""
    if PLOT_ONLY:
        result = OUTPUT_DIR / "ida_bidir.csv"
        metadata = json.loads((OUTPUT_DIR / "ida_metadata.json").read_text(encoding="utf-8"))
    else:
        result, metadata = run_retrofit_ida(force_recompute=FORCE_RECOMPUTE)
    for path in plot_ifc_ida_results(result, FIGURE_PATH_STEM, period_s=metadata["conditioning_period_s"]):
        print(f"加固结构 IDA 曲线：{path}")
    # 单独运行云端加固 IDA 时可能没有原结构数据，此时只保留加固结果。
    if not dynamic.ORIGINAL_IDA_CSV.is_file():
        print(f"缺少原结构 IDA，跳过对比图：{dynamic.ORIGINAL_IDA_CSV}")
        return
    for path in plot_combined_ida_curves(dynamic.ORIGINAL_IDA_CSV, OUTPUT_DIR / "ida_bidir.csv", FIGURE_PATH_STEM.with_name("building_ida")):
        print(f"加固前后 IDA 对比图：{path}")


if __name__ == "__main__":
    main()
