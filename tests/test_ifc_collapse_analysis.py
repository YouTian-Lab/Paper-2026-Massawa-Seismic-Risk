"""验证单体建筑倒塌概率模块对三维双向 IDA 结果的判定、拟合和输出。

输入：测试临时目录中构造的简化双向 IDA CSV。
输出：不运行 OpenSees，仅检查 MDOFModel 倒塌筛选、易损性参数、概率表和图件。
"""

from pathlib import Path

import pandas as pd

from single_building.ifc_collapse_analysis import IfcCollapseConfig
from single_building.ifc_collapse_analysis import run_ifc_collapse_analysis


def _write_synthetic_ida_results(output_csv: Path) -> None:
    """写入同时包含未倒塌、漂移超限和不收敛工况的简化 IDA 数据。

    参数：
        output_csv：测试 IDA CSV 输出路径。
    """
    rows: list[dict[str, object]] = []
    collapse_counts = {0.1: 0, 0.2: 1, 0.4: 2, 0.8: 3, 1.6: 4}
    for im_g, collapse_count in collapse_counts.items():
        for record_index in range(4):
            is_collapse = record_index < collapse_count
            rows.append({
                "IM": im_g,
                "EQRecord_X": f"H1_{record_index + 1}",
                "EQRecord_Y": f"H2_{record_index + 1}",
                "MaxDrift_X": "[0.025, 0.004]" if is_collapse else "[0.006, 0.004]",
                "MaxDrift_Y": "[0.005, 0.003]",
                "Iffinish": not (im_g == 0.8 and record_index == 0),
            })
    pd.DataFrame(rows).to_csv(output_csv, index=False)


def test_run_ifc_collapse_analysis_uses_3d_drift_and_writes_results(tmp_path: Path) -> None:
    """任一方向漂移超限或分析未完成均应计为倒塌，并输出拟合结果。"""
    ida_csv = tmp_path / "ida_bidir.csv"
    _write_synthetic_ida_results(ida_csv)
    config = IfcCollapseConfig(
        ida_csv=ida_csv,
        collapse_drift_limit_x=0.02,
        collapse_drift_limit_y=0.02,
        normalized_ida_csv=tmp_path / "results" / "ida_direction_normalized.csv",
        output_csv=tmp_path / "results" / "collapse_probability.csv",
        filtered_ida_csv=tmp_path / "results" / "noncollapse_ida.csv",
        summary_json=tmp_path / "results" / "collapse_fragility.json",
        figure_path_stem=tmp_path / "figures" / "collapse_fragility",
    )

    result = run_ifc_collapse_analysis(config)

    assert result.total_analysis_count == 20
    assert result.collapse_count == 10
    assert result.median_im_g > 0.0
    assert result.log_standard_deviation > 0.0
    assert result.probability_table["collapse_count"].tolist() == [0, 1, 2, 3, 4]
    assert config.output_csv.exists()
    assert config.filtered_ida_csv.exists()
    assert config.summary_json.exists()
    assert config.figure_path_stem.with_suffix(".pdf").exists()
