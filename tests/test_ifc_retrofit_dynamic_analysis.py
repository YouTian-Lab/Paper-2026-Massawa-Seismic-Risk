"""用合成数据核对加固动力分析，不建立或运行真实建筑模型。

流程：pytest本文件；输入合成UHS、地震记录、楼层响应及模拟求解器；输出调幅、需求、续算与绘图断言。
"""

import json
from dataclasses import dataclass
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pandas as pd
import pytest
from scipy.io import savemat

from retrofit import ifc_retrofit_dynamic_analysis as dynamic


@dataclass
class ElasticRetrofitFactory:
    """可供spawn子进程序列化的极小弹性工厂，不创建IFC或真实加固模型。

    参数：total_weight_N：提供给wrapper的模拟重量。
    """

    total_weight_N: float = 60.0

    def __call__(self):
        """建立三个独立楼层双水平自由度，以及一个无质量单自由度内部节点。"""
        ops = dynamic.ops
        ops.wipe()
        ops.model("basic", "-ndm", 3, "-ndf", 6)
        ops.node(1, 0, 0, 0)
        ops.fix(1, 1, 1, 1, 1, 1, 1)
        for node in (2, 3, 4):
            ops.node(node, 0, 0, 0)
            ops.fix(node, 0, 0, 1, 1, 1, 1)
            ops.mass(node, 2, 3, 0, 0, 0, 0)
            ops.uniaxialMaterial("Elastic", node * 2, 400 * node)
            ops.uniaxialMaterial("Elastic", node * 2 + 1, 700 * node)
            ops.element("zeroLength", node, 1, node, "-mat", node * 2, node * 2 + 1, "-dir", 1, 2)
        ops.model("basic", "-ndm", 3, "-ndf", 1)
        ops.node(99, 0, 0, 0)
        ops.fix(99, 1)
        ops.loadConst("-time", 0)


class ElasticTestWrapper(dynamic.RetrofitBidirectionalGeneralModelWrapper):
    """小模型采用解析频率，避免低维罚约束与零质量测试节点影响ARPACK；动力方法仍完全继承。"""

    def ModalAnalysis(self, num_modes=5, ifprint=False):
        """返回测试工厂六个独立弹性振子的解析频率。

        参数：num_modes：模态数；ifprint：兼容父类打印开关。
        """
        omega = np.sqrt(sorted([400 * n / 2 for n in (2, 3, 4)] + [700 * n / 3 for n in (2, 3, 4)]))[:num_modes]
        return omega.tolist(), (2 * np.pi / omega).tolist()


def _elastic_wrapper(tmp_path):
    """建立合成记录与可调用真实原wrapper的极小模型。

    参数：tmp_path：临时目录。
    """
    pairs = []
    for index in (1, 2):
        pair = tuple(str(tmp_path / f"MS_H{dof}_{index}") for dof in (1, 2))
        t = np.arange(0, 0.101, 0.01)
        for dof, stem in enumerate(pair, start=1):
            np.savetxt(stem + ".txt", np.column_stack((t, index * dof * 0.01 * np.sin(t * 60))))
        pairs.append(pair)
    config = SimpleNamespace(penalty_factor=1.0e12)
    wrapper = ElasticTestWrapper(config, pairs, build_model_func=ElasticRetrofitFactory(), floor_nodes=[2, 3, 4], story_heights=[1000] * 3, dof=1, base_nodes=[1], g_factor=9810)
    wrapper.TmpDir = tmp_path / "opensees"
    return wrapper, pairs


@pytest.mark.parametrize("info_name", ["Info.mat", "Record_MassawaInfo.mat"])
def test_signature_accepts_both_record_metadata_names(tmp_path, monkeypatch, info_name):
    """缓存签名必须与原IDA共用元数据定位规则，不能写死Info.mat。

    参数：tmp_path：临时目录；monkeypatch：替换路径与哈希；info_name：两种合法元数据文件名。
    """
    @dataclass
    class Config:
        """提供缓存签名序列化所需的最小配置。"""

        initialize_pier_capacity_from_gravity: bool = False

    record_dir = tmp_path / "Record_Massawa"
    record_dir.mkdir()
    info = record_dir / info_name
    info.write_bytes(b"record metadata")
    hashed = []

    def capture_hash(path):
        """验证真实传入的文件存在，且记录哈希所用路径。

        参数：path：即将计算内容哈希的文件。
        """
        assert path.is_file()
        hashed.append(path)
        return "test-hash"

    monkeypatch.setattr(dynamic, "RECORD_DIR", record_dir)
    monkeypatch.setattr(dynamic, "_file_hash", capture_hash)
    assert len(dynamic._analysis_signature(Config())) == 64
    assert info in hashed


def test_475_uhs_interpolation_at_new_period(tmp_path):
    """只取475年Combined谱，并在谱周期之间做log-log插值，不外推。

    参数：tmp_path：pytest临时目录。
    """
    path = tmp_path / "hazard.mat"
    savemat(path, {"T": [0, 0.1, 0.4], "prob_level": [475, 975, 2475], "PSA_fractile_CDF_combined": [[0.1, 0.8, 0.2], [0.2, 1.6, 0.4], [0.3, 2.4, 0.6]]})
    assert dynamic.target_sa_g(0.2, path) == pytest.approx(0.4)
    assert dynamic.target_sa_g(0.4, path) == pytest.approx(0.2)
    with pytest.raises(ValueError, match="不能直接外推"):
        dynamic.target_sa_g(0.01, path)


def test_shared_factor_preserves_component_ratio(tmp_path):
    """H2是H1的两倍，调幅必须保持比例且几何平均Sa达到目标。

    参数：tmp_path：pytest临时目录。
    """
    t = np.arange(0, 3, 0.01)
    pair = tuple(str(tmp_path / f"H{i}") for i in (1, 2))
    for i, stem in enumerate(pair, start=1):
        np.savetxt(stem + ".txt", np.column_stack((t, i * 0.1 * np.sin(2 * np.pi * t / 0.35))))
    scale, spectral = dynamic.pair_scale_factor(pair, 0.24, 0.37)
    assert spectral[1] / spectral[0] == pytest.approx(2)
    assert scale * np.sqrt(np.prod(spectral)) == pytest.approx(0.37)




def _original_csv(path: Path) -> None:
    """构造含两组记录和两种强度的原结构结果。

    参数：path：CSV保存路径。
    """
    rows = []
    for im in (dynamic.ORIGINAL_IM_G, 0.5):
        for i in (1, 2):
            row = {"IM": im, "Iffinish": True, "EQRecord_X": f"C:/records/MS_H1_{i}"}
            for direction in ("X", "Y"):
                row.update({f"MaxDrift_{direction}": json.dumps([im * i] * 3), f"MaxAbsAccel_{direction}": json.dumps([100, 9810 * i, 9810 * i, 9810 * i]), f"ResidualDrift_{direction}": json.dumps([0.01 * i] * 3), f"ResDrift_{direction}": 0.01 * i})
            rows.append(row)
    pd.DataFrame(rows).to_csv(path, index=False)


def test_unfinished_peaks_enter_medians_but_not_residuals(tmp_path):
    """两批记录编号不重合也可对比，未完成加固记录只参与峰值，PFA 去掉基础项。

    参数：tmp_path：pytest临时目录。
    """
    path = tmp_path / "original.csv"
    _original_csv(path)
    row = {"record_id": 20, "finished": True, **{f"{metric}_{direction}": [0.1, 0.2, 0.3] for metric in ("PIDR", "PFA", "RIDR") for direction in ("X", "Y")}}
    unfinished = {"record_id": 10, "finished": False, **{f"{metric}_{direction}": [0.5, 0.6, 0.7] for metric in ("PIDR", "PFA") for direction in ("X", "Y")}, "RIDR_X": None, "RIDR_Y": None}
    medians, counts = dynamic.comparison_medians([unfinished, row], path)
    assert counts == {"original": {"PIDR": 2, "PFA": 2, "RIDR": 2}, "retrofitted": {"PIDR": 2, "PFA": 2, "RIDR": 1}}
    assert medians["Original_PIDR_X"] == pytest.approx([1.5 * dynamic.ORIGINAL_IM_G] * 3)
    assert medians["Original_PFA_X"] == pytest.approx([1.5] * 3)
    assert medians["Retrofitted_PIDR_X"] == pytest.approx([0.3, 0.4, 0.5])
    assert medians["Retrofitted_PFA_Y"] == pytest.approx([0.3, 0.4, 0.5])
    assert medians["Original_RIDR_X"] == pytest.approx([0.015] * 3)
    assert medians["Retrofitted_RIDR_Y"] == pytest.approx([0.1, 0.2, 0.3])


def test_six_response_profiles_share_legend(tmp_path, monkeypatch):
    """六张子图含逐记录响应及中值，共用图例单独输出。

    参数：tmp_path：pytest临时目录；monkeypatch：pytest替换工具。
    """
    path = tmp_path / "original.csv"
    _original_csv(path)
    row = {"record_id": 1, "finished": True, **{f"{metric}_{direction}": [0.01, 0.02, 0.03] for metric in ("PIDR", "PFA", "RIDR") for direction in ("X", "Y")}}
    inspected = []
    legends = []
    original_close = dynamic.plt.close

    def capture(figure):
        """保存关闭前的轴设置。

        参数：figure：即将关闭的图。
        """
        if hasattr(figure, "axes") and figure.axes:
            axis = figure.axes[0]
            assert axis.get_legend() is None
            inspected.append((len(axis.lines), axis.xaxis.label.get_fontsize(), axis.get_ylim(), len(axis.lines[0].get_xdata())))
        elif hasattr(figure, "legends"):
            legends.extend([[text.get_text() for text in legend.get_texts()] for legend in figure.legends])
        original_close(figure)

    monkeypatch.setattr(dynamic.plt, "close", capture)
    # 正文仅引用一张子图和图例，注释中的图不应同步。
    (tmp_path / "manuscript.tex").write_text(r"""
    \includegraphics[width=5cm]{figures/design_level_engineering_demand_profiles_pidr_y.pdf}
    % \includegraphics{figures/design_level_engineering_demand_profiles_pidr_x.pdf}
    \includegraphics{figures/design_level_engineering_demand_profiles_legend}
    """, encoding="utf-8")
    outputs = dynamic.plot_comparison([row], tmp_path / "figures", tmp_path / "paper", path)
    assert len(outputs) == 7
    assert inspected == [(5, 10, (0, 3), 6)] * 6
    assert len(legends) == 1 and len(legends[0]) == 6
    assert all(output.read_bytes().startswith(b"%PDF") for output in outputs)
    assert sorted(f.name for f in (tmp_path / "paper").iterdir()) == ["design_level_engineering_demand_profiles_legend.pdf", "design_level_engineering_demand_profiles_pidr_y.pdf"]


def test_plot_only_does_not_build_or_solve(tmp_path, monkeypatch):
    """只绘图模式不得调用动力分析入口。

    参数：tmp_path：pytest临时目录；monkeypatch：pytest替换工具。
    """
    (tmp_path / "dynamic_demands.json").write_text('{"records": []}', encoding="utf-8")
    monkeypatch.setattr(dynamic, "OUTPUT_DIR", tmp_path)
    monkeypatch.setattr(dynamic, "PLOT_ONLY", True)
    monkeypatch.setattr(dynamic, "run_retrofit_dynamic_analysis", lambda **kwargs: pytest.fail("不应运行分析"))
    monkeypatch.setattr(dynamic, "plot_comparison", lambda rows: ())
    dynamic.main()




def test_nodal_excitation_skips_internal_dof_and_preserves_inertia_sign(monkeypatch):
    """两方向仅给六自由度质点施加负质量系数，跳过内部自由度，不调用UniformExcitation。

    参数：monkeypatch：pytest替换工具。
    """
    patterns, loads = [], []
    masses = {1: [0] * 6, 2: [2, 3, 0, 0, 0, 0], 3: [0], 4: [5, 5, 0, 0, 0, 0]}
    fake = SimpleNamespace(pattern=lambda *args: patterns.append(args), getNodeTags=lambda: list(masses), nodeMass=lambda node: masses[node], load=lambda *args: loads.append(args))
    monkeypatch.setattr(dynamic, "ops", fake)
    assert dynamic._apply_nodal_ground_excitation(1001, 1) == pytest.approx(7)
    assert loads == [(2, -2, 0, 0, 0, 0, 0), (4, -5, 0, 0, 0, 0, 0)]
    loads.clear()
    assert dynamic._apply_nodal_ground_excitation(1002, 2) == pytest.approx(8)
    assert loads == [(2, 0, -3, 0, 0, 0, 0), (4, 0, -5, 0, 0, 0, 0)]
    assert patterns == [("Plain", 1001, 1001), ("Plain", 1002, 1002)]


def test_equivalent_nodal_excitation_matches_uniform_on_elastic_lumped_model():
    """极小弹性质点模型核对双向位移及相对加速度等价性，不运行建筑时程。"""
    ops = dynamic.ops

    def response(with_internal_node):
        """建立一个双水平自由度质点并计算六个弹性步。

        参数：with_internal_node：True时加入固定的单自由度内部节点并使用新节点惯性荷载；否则使用UniformExcitation作参照。
        """
        ops.wipe()
        ops.model("basic", "-ndm", 3, "-ndf", 6)
        ops.node(1, 0, 0, 0)
        ops.node(2, 0, 0, 0)
        ops.fix(1, 1, 1, 1, 1, 1, 1)
        ops.fix(2, 0, 0, 1, 1, 1, 1)
        ops.mass(2, 2, 3, 0, 0, 0, 0)
        ops.uniaxialMaterial("Elastic", 1, 400)
        ops.element("zeroLength", 1, 1, 2, "-mat", 1, 1, "-dir", 1, 2)
        if with_internal_node:
            ops.model("basic", "-ndm", 3, "-ndf", 1)
            ops.node(99, 0, 0, 0)
            ops.fix(99, 1)
        for dof in (1, 2):
            ops.timeSeries("Path", 1000 + dof, "-dt", 0.01, "-values", 0, 10 * dof, -10 * dof, 5 * dof, 0, 0, 0)
            if with_internal_node:
                dynamic._apply_nodal_ground_excitation(1000 + dof, dof)
            else:
                ops.pattern("UniformExcitation", 1000 + dof, dof, "-accel", 1000 + dof)
        ops.constraints("Transformation")
        ops.numberer("RCM")
        ops.system("UmfPack")
        ops.test("NormDispIncr", 1.0e-12, 10)
        ops.algorithm("Newton")
        ops.integrator("Newmark", 0.5, 0.25)
        ops.analysis("Transient")
        values = []
        for _ in range(6):
            assert ops.analyze(1, 0.01) == 0
            values.append([ops.nodeDisp(2, 1), ops.nodeDisp(2, 2), ops.nodeAccel(2, 1), ops.nodeAccel(2, 2)])
        return np.asarray(values)

    try:
        expected = response(False)
        actual = response(True)
        np.testing.assert_allclose(actual, expected, rtol=1.0e-10, atol=1.0e-12)
    finally:
        ops.wipe()


def test_real_parent_wrapper_simultaneous_inputs_and_shared_cache(tmp_path):
    """实际调用原wrapper的积分/后处理；Y请求复用X已算的双向缓存而不重建。

    参数：tmp_path：临时目录。
    """
    wrapper, pairs = _elastic_wrapper(tmp_path)
    original_pattern = dynamic.ops.pattern
    try:
        ok_x, tx, duration = wrapper.DynamicAnalysis(pairs[0][0], 1.0, delta_t=0.01)
        assert ok_x
        assert len(wrapper.MaxDrift) == 3
        assert len(wrapper.MaxAbsAccel) == 4
        assert np.all(np.isfinite(wrapper.MaxAbsAccel))
        path = wrapper._response_cache_path(wrapper._record_key(pairs[0][0]), wrapper._record_key(pairs[0][1]), 1.0)
        cached = json.loads(path.read_text(encoding="utf-8"))
        assert cached["X"]["MaxDrift"] != cached["Y"]["MaxDrift"]
        modified = path.stat().st_mtime_ns
        ok_y, ty, _ = wrapper.DynamicAnalysis(pairs[0][1], 1.0, delta_t=0.01)
        assert ok_y and tx == ty and duration >= tx
        assert path.stat().st_mtime_ns == modified
        assert wrapper.MaxDrift == cached["Y"]["MaxDrift"]
        assert dynamic.ops.pattern is original_pattern
    finally:
        dynamic.ops.wipe()


def test_original_ida_two_process_dispatch_with_picklable_factory(tmp_path, monkeypatch):
    """实际走库的两个spawn进程，只算两个0.1秒弹性小模型，验证并行和CSV断点。

    参数：tmp_path：临时目录；monkeypatch：设置子进程可写的临时目录。
    """
    import tempfile

    monkeypatch.setenv("TMP", str(tmp_path))
    monkeypatch.setenv("TEMP", str(tmp_path))
    monkeypatch.setattr(tempfile, "tempdir", str(tmp_path))
    wrapper, pairs = _elastic_wrapper(tmp_path)
    checkpoint = tmp_path / "ida_bidir.csv"
    try:
        result = dynamic.IDA_2D.IDAAnalysis(wrapper).Analyze(IM_list=[0.02], period=0.25, records=pairs, DeltaT=0.01, NumPool=2, ExtraEDP={"ResidualDrift": "ResidualDrifts"}, output_csv=checkpoint, restart=False)
        assert len(result) == 2
        assert result.Iffinish.all()
        rows = dynamic._demand_rows(result, 0.25)
        assert len(rows) == 2
        assert all(len(row["PFA_X"]) == 3 and row["RIDR_Y"] is not None for row in rows)
        saved_time = checkpoint.stat().st_mtime_ns
        resumed = dynamic.IDA_2D.IDAAnalysis(wrapper).Analyze(IM_list=[0.02], period=0.25, records=pairs, DeltaT=0.01, NumPool=2, output_csv=checkpoint, restart=False)
        assert len(resumed) == 2 and checkpoint.stat().st_mtime_ns == saved_time
    finally:
        dynamic.ops.wipe()


def test_filter_checkpoint_retries_failed_and_changed_records(tmp_path):
    """保留同内容成功记录，去掉失败行和已修改记录，不误当作已完成。

    参数：tmp_path：临时目录。
    """
    checkpoint = tmp_path / "ida.csv"
    pairs = [(f"X_{i}", f"Y_{i}") for i in (1, 2, 3)]
    pd.DataFrame([{"EQRecord_X": rx, "EQRecord_Y": ry, "Iffinish": i != 2, "IM": 0.3} for i, (rx, ry) in enumerate(pairs, start=1)]).to_csv(checkpoint, index=False)
    previous = {rx: "old" for rx, _ in pairs}
    dynamic._write_json(checkpoint.with_suffix(".records.json"), previous)
    dynamic._filter_checkpoint(checkpoint, pairs, {"X_1": "old", "X_2": "old", "X_3": "changed"})
    assert pd.read_csv(checkpoint).EQRecord_X.tolist() == ["X_1"]

    # 多烈度时只有完整的烈度网格才能跳过调度，重复行不能凑足数量。
    rows = [(1, 0.3, True), (1, 0.5, False), (2, 0.3, True), (2, 0.3, True), (3, 0.3, True), (3, 0.5, True)]
    pd.DataFrame([{"EQRecord_X": f"X_{i}", "EQRecord_Y": f"Y_{i}", "Iffinish": finished, "IM": level} for i, level, finished in rows]).to_csv(checkpoint, index=False)
    dynamic._write_json(checkpoint.with_suffix(".records.json"), previous)
    dynamic._filter_checkpoint(checkpoint, pairs, {"X_1": "old", "X_2": "old", "X_3": "changed"}, (0.3, 0.5), retry_failed=False)
    kept = pd.read_csv(checkpoint)
    assert kept.EQRecord_X.tolist() == ["X_1", "X_1"]
    assert kept.Iffinish.tolist() == [True, False]


def test_wrapper_restores_pattern_after_parent_exception(tmp_path, monkeypatch):
    """父类异常时也恢复全局OpenSees API，避免污染后续重力/时程。

    参数：tmp_path：临时目录；monkeypatch：替换父类动力方法。
    """
    wrapper, pairs = _elastic_wrapper(tmp_path)
    original = dynamic.ops.pattern

    def fail(*args, **kwargs):
        """模拟父类失败。

        参数：args：位置参数；kwargs：关键字参数。
        """
        raise RuntimeError("simulated failure")

    monkeypatch.setattr(dynamic.ida.IfcBidirectionalGeneralModelWrapper, "DynamicAnalysis", fail)
    with pytest.raises(RuntimeError, match="simulated failure"):
        wrapper.DynamicAnalysis(pairs[0][0], 1.0)
    assert dynamic.ops.pattern is original
    dynamic.ops.wipe()


def test_main_dispatches_only_new_period_475_level_and_keeps_forced_runs(tmp_path, monkeypatch):
    """主流程确实调用原IDAAnalysis并传入单强度、新周期及进程数，强制重算另存目录。

    参数：tmp_path：临时目录；monkeypatch：替换几何和结构计算，绝不运行建筑分析。
    """
    @dataclass
    class Config:
        """提供测试调度所需的最小配置。"""

        initialize_pier_capacity_from_gravity: bool = False

    class Factory:
        """替代实际加固模型工厂。"""

        last_model = None

        def __call__(self):
            """只保存占位索引。"""
            self.last_model = object()

    calls = []
    record = tmp_path / "MS_H1_1"
    secondary = tmp_path / "MS_H2_1"
    pairs = [(str(record), str(secondary))]
    for stem in (record, secondary):
        stem.with_suffix(".txt").write_text("0 0\n0.01 1", encoding="utf-8")

    class Analysis:
        """记录调度参数，并模拟库的逐记录落盘。"""

        def __init__(self, wrapper):
            """检查传入的是准备好的包装器。

            参数：wrapper：包装器占位对象。
            """
            assert wrapper == "wrapper"

        def Analyze(self, **kwargs):
            """产生最小双向结果并写入库的目标CSV。

            参数：kwargs：实际传给IDAAnalysis.Analyze的全部参数。
            """
            calls.append(kwargs)
            rows = []
            for level in kwargs["IM_list"]:
                row = {"IM": level, "EQRecord_X": str(record), "EQRecord_Y": str(secondary), "Iffinish": True, "Iffinish_X": True, "Iffinish_Y": True, "tCurrent_X": 0.1, "tCurrent_Y": 0.1, "TotalTime": 0.1}
                for direction in ("X", "Y"):
                    row.update({f"MaxDrift_{direction}": [0.001] * 3, f"MaxAbsAccel_{direction}": [9810] * 4, f"ResidualDrift_{direction}": [0.0001] * 3})
                rows.append(row)
            result = pd.DataFrame(rows)
            result.to_csv(kwargs["output_csv"], index=False)
            return result

    monkeypatch.setattr(dynamic, "OUTPUT_DIR", tmp_path / "results")
    monkeypatch.setattr(dynamic, "TEMP_DIR", tmp_path / "tmp")
    monkeypatch.setattr(dynamic, "NUM_PROCESSES", 3)
    monkeypatch.setattr(dynamic, "_make_config", lambda output_dir: Config())
    monkeypatch.setattr(dynamic, "_analysis_signature", lambda config: "signature")
    monkeypatch.setattr(dynamic.ida, "prepare_mainshock_record_pairs", lambda *args, **kwargs: pairs)
    monkeypatch.setattr(dynamic, "build_ifc_all_walls_layouts", lambda path: object())
    monkeypatch.setattr(dynamic.retrofit, "extract_overlay_strips", lambda path: ())
    monkeypatch.setattr(dynamic.retrofit, "match_overlay_segments", lambda *args: ())
    monkeypatch.setattr(dynamic, "_RetrofitModelFactory", lambda *args: Factory())
    monkeypatch.setattr(dynamic, "_modal_periods", lambda: np.array([0.24, 0.18, 0.15]))
    monkeypatch.setattr(dynamic, "target_sa_g", lambda period: 0.37 if period == 0.24 else pytest.fail("用了旧周期"))
    monkeypatch.setattr(dynamic, "_build_retrofit_wrapper", lambda *args: "wrapper")
    monkeypatch.setattr(dynamic.IDA_2D, "IDAAnalysis", Analysis)
    rows = dynamic.run_retrofit_dynamic_analysis()
    assert calls[0]["IM_list"] == [0.37]
    assert calls[0]["period"] == 0.24 and calls[0]["NumPool"] == 3
    assert calls[0]["records"] == pairs and calls[0]["restart"] is False
    assert rows[0]["PFA_X"] == [1.0] * 3
    dynamic.run_retrofit_dynamic_analysis(force_recompute=True)
    assert calls[1]["output_csv"] != calls[0]["output_csv"]
    assert calls[0]["output_csv"].exists() and calls[1]["output_csv"].exists()

    # 多烈度入口共享同一求解流程，输出与 475 年单烈度流程隔离。
    from retrofit import ifc_retrofit_ida_analysis as retrofit_ida

    monkeypatch.setattr(retrofit_ida, "OUTPUT_DIR", tmp_path / "full_ida")
    monkeypatch.setattr(retrofit_ida, "TEMP_DIR", tmp_path / "full_ida_tmp")
    monkeypatch.setattr(retrofit_ida, "FIGURE_PATH_STEM", tmp_path / "figures" / "retrofit_ida")
    # 用上一步生成的模拟数据作对照，论文图也只写入本次测试的临时目录。
    monkeypatch.setattr(dynamic, "ORIGINAL_IDA_CSV", calls[0]["output_csv"])
    monkeypatch.setattr(dynamic, "PAPER_FIGURE_DIR", tmp_path / "paper")
    (tmp_path / "manuscript.tex").write_text("\n".join(r"\includegraphics{figures/building_ida_" + part + ".pdf}" for part in ("x", "y", "legend")), encoding="utf-8")
    monkeypatch.setattr(retrofit_ida, "IDA_IM_MULTIPLIERS_475", (0.5, 1.0, 2.0))
    monkeypatch.setattr(retrofit_ida, "IDA_NUM_PROCESSES", 2)
    retrofit_ida.main()
    assert calls[2]["IM_list"] == pytest.approx([0.185, 0.37, 0.74])
    assert calls[2]["period"] == pytest.approx(0.24) and calls[2]["NumPool"] == 2
    assert calls[2]["output_csv"].is_relative_to(retrofit_ida.OUTPUT_DIR)
    assert len(pd.read_csv(retrofit_ida.OUTPUT_DIR / "ida_bidir.csv")) == 3
    metadata = json.loads((retrofit_ida.OUTPUT_DIR / "ida_metadata.json").read_text(encoding="utf-8"))
    assert metadata["conditioning_period_s"] == pytest.approx(0.24)
    assert metadata["record_selection_period_s"] == pytest.approx(0.3)
    for axis in ("x", "y"):
        assert (tmp_path / "figures" / f"retrofit_ida_{axis}.pdf").read_bytes().startswith(b"%PDF")
    monkeypatch.setattr(retrofit_ida, "PLOT_ONLY", True)
    retrofit_ida.main()
    assert len(calls) == 3
    assert len(list((tmp_path / "paper").iterdir())) == 3
    for axis in ("x", "y", "legend"):
        name = f"building_ida_{axis}.pdf"
        assert (tmp_path / "paper" / name).read_bytes() == (tmp_path / "figures" / name).read_bytes()
