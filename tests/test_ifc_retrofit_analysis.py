"""加固建模的轻量测试，不执行整栋建筑推覆。

流程：pytest tests/test_ifc_retrofit_analysis.py。
输入：合成矩形 RC 条带、单柱结构及当前 IFC；输出：几何、截面、分阶段激活与基底反力断言。
"""

from types import SimpleNamespace

import numpy as np
import openseespy.opensees as ops
import pytest

from retrofit import ifc_retrofit_analysis as retrofit
from single_building.ifc_auto_builder import DEFAULT_IFC_PATH, build_ifc_all_walls_layouts, is_retrofit_wall


def test_aci_phi_uses_yield_strain(monkeypatch):
    """改变钢筋强度时，受拉控制边界必须跟随屈服应变改变。

    参数：
        monkeypatch：pytest 临时变量替换工具。
    """
    monkeypatch.setattr(retrofit, "STEEL_YIELD_MPA", 500.0)
    assert retrofit._aci_phi(0.0025) == pytest.approx(0.65)
    assert retrofit._aci_phi(0.0040) == pytest.approx(0.775)
    assert retrofit._aci_phi(0.0055) == pytest.approx(0.90)


def test_bars_and_section_pure_compression():
    """检查双面配筋、钢筋面积及第三方名义轴压公式，不能只固定某个输出数字。"""
    width = 3000.0
    bars = retrofit._reinforcing_bars(width)
    assert len(bars) % 2 == 0
    assert sum(y * area for y, _, area in bars) == pytest.approx(0.0, abs=1.0e-6)
    positions = sorted(set(y for y, _, _ in bars))
    assert max(np.diff(positions)) <= retrofit.VERTICAL_BAR_SPACING_MM + 1.0e-9
    result = retrofit.section_interaction(width)
    steel_area = sum(area for _, _, area in bars)
    expected_p0 = (0.85 * retrofit.CONCRETE_STRENGTH_MPA * (width * retrofit.OVERLAY_THICKNESS_MM - steel_area) + retrofit.STEEL_YIELD_MPA * steel_area) / 1000
    assert result["points"][-1]["Pn_kN"] == pytest.approx(expected_p0, abs=0.01)
    assert result["points"][-1]["phiPn_kN"] == pytest.approx(0.65 * 0.80 * expected_p0, abs=0.01)
    assert retrofit._capacity_at_axial(result, 0.0) > 0
    assert retrofit._capacity_at_axial(result, expected_p0) == 0


def test_retrofit_type_is_excluded_from_masonry():
    """实际 IFC 中的加固墙不能进入原砌体来源，也不改变楼层高度。"""
    import ifcopenshell

    document = ifcopenshell.open(str(DEFAULT_IFC_PATH))
    retrofit_ids = {wall.id() for wall in document.by_type("IfcWall") if is_retrofit_wall(wall)}
    if not retrofit_ids:
        pytest.skip("当前 IFC 不包含加固墙")
    macro = build_ifc_all_walls_layouts(DEFAULT_IFC_PATH)
    assert not retrofit_ids.intersection(i for wall in macro.walls.values() for i in wall.source_wall_ids)
    strips = retrofit.extract_overlay_strips(DEFAULT_IFC_PATH)
    segments = retrofit.match_overlay_segments(strips, macro)
    assert {s.strip.ifc_id for s in segments} == retrofit_ids
    for strip in strips:
        assert sum(s.top_mm - s.bottom_mm for s in segments if s.strip.guid == strip.guid) == pytest.approx(strip.top_mm - strip.bottom_mm, abs=2.0)
    assert all(s.host_overlap_ratio >= 0.99 for s in segments)


def test_partial_height_is_not_silently_extended():
    """非整层加固带必须报错，不能自动扩展到楼层顶底。"""
    strip = retrofit.OverlayStrip("test", 1, (0.0, 0.0), (1.0, 0.0), 1000.0, 0.0, 2000.0)
    storey = SimpleNamespace(id="L1", z_bottom_mm=0.0, z_top_mm=3000.0)
    macro = SimpleNamespace(layouts={"W": SimpleNamespace(wall=SimpleNamespace(storeys=(storey,)))})
    with pytest.raises(ValueError, match="未覆盖整层"):
        retrofit.match_overlay_segments((strip,), macro)


def test_pin_uses_actual_pier_floor_node():
    """宿主楼层节点即使已有刚臂约束，也不能替换为不同位置主节点的平动。"""
    pier = SimpleNamespace(id="P1", x_center_mm=0)
    wall = SimpleNamespace(layout=SimpleNamespace(piers=(pier,)), node_tags={(0.0, 3000.0): 2}, rigid_links=((99, 2),))
    model = SimpleNamespace(wall_models={"W": wall})
    strip = retrofit.OverlayStrip("test", 1, (0, 100), (1, 0), 1000, 0, 3000)
    segment = retrofit.OverlaySegment(strip, "L1", "W", "P1", 0, 3000, 1)
    assert retrofit._host_boundary_node(model, segment, 3000) == 2


def test_history_selects_only_accepted_steps_in_loading_order():
    """去掉重复记录和失败试步，同时允许软化阶段荷载系数下降。"""
    history = np.array([[0, 10], [0, 10], [1, 20], [1, 20], [2, 30], [2, 30], [1.5, 25], [1.5, 25], [-99, 99999]])
    accepted = retrofit._accepted_history(history, np.array([0.0, 1.0, 2.0, 1.5]))
    assert accepted[:, 1] == pytest.approx([10, 20, 30, 25])
    with pytest.raises(ValueError, match="找不到已接受"):
        retrofit._accepted_history(history, np.array([0.0, 1.2]))


def test_story_curve_sums_forces_and_removes_gravity_and_failed_trial(tmp_path):
    """分层曲线要扣重力剪力、合计各墙贡献，并兼容全局与旧局部 recorder。

    参数：
        tmp_path：独立输出目录，不接触正式推覆结果。
    """
    points = [{"step": step, "load_factor": step, "storey_1_drift_ratio": step * 0.001, "converged_to_target": False} for step in range(3)]
    retrofit._write_rows(tmp_path / "pushover_x.csv", points)
    index = [{"element": tag, "ifc_id": tag, "storey": "L1", "bottom_mm": 0, "top_mm": 3000, "tangent_x": 1, "tangent_y": 0} for tag in (10, 11)]
    retrofit._write_rows(tmp_path / "rc_element_index_x.csv", index)
    directory = tmp_path / "rc_response_x"
    directory.mkdir()
    global_history = np.zeros((4, 13))
    global_history[:, 0] = [0, 1, 2, -99]
    global_history[:, 1] = [-10, -20, -40, -99999]
    np.savetxt(directory / "element_10_global_forces.txt", global_history)
    local_history = np.zeros((4, 13))
    local_history[:, 0] = [0, 1, 2, -99]
    local_history[:, 2] = [-10, -20, -30, -99999]
    np.savetxt(directory / "element_11_forces.txt", local_history)
    curves, walls = retrofit.build_rc_storey_curves(tmp_path, "X")
    assert [row["rc_story_shear_N"] for row in curves] == pytest.approx([0, 20, 50])
    assert curves[-1]["interstory_displacement_mm"] == pytest.approx(6.0)
    assert len(walls) == 6
    assert {row["force_source"] for row in walls} == {"globalForce", "localForce_projection"}


def test_story_plot_uses_only_latest_retrofit_results(tmp_path, monkeypatch):
    """没有任何原结构文件时，新图也必须从最新加固总响应和 RC 贡献正确出图。

    参数：
        tmp_path：独立绘图测试目录。
        monkeypatch：替换 RC 曲线提取并捕获实际绘制数据。
    """
    from matplotlib.figure import Figure

    monkeypatch.setattr(retrofit, "PAPER_FIGURE_DIR", tmp_path / "paper_figures")
    (tmp_path / "manuscript.tex").write_text("\n".join(r"\includegraphics{figures/building_retrofit_storey_drift_pushover_" + axis + ".pdf}" for axis in ("x", "y")), encoding="utf-8")
    retrofit._write_rows(tmp_path / "overlay_mapping.csv", [{"storey": "L1", "top_mm": 3000}])
    for direction in ("x", "y"):
        retrofit._write_rows(tmp_path / f"lateral_load_pattern_{direction}.csv", [{"storey": "L1", "story_shear_factor": 1.0}])
        retrofit._write_rows(tmp_path / f"pushover_{direction}.csv", [{"step": 0, "base_shear_N": 0}, {"step": 1, "base_shear_N": 2000000}])

    def fake_curves(directory, direction):
        """提供同次分析的 RC 曲线；directory 为结果目录，direction 为加载方向。"""
        return [{"step": step, "story_index": 1, "interstory_drift_ratio": step * 0.001, "rc_story_shear_N": step * 500000, "converged_to_target": True} for step in (0, 1)], [{"direction": direction, "shear_N": 500000}]

    captured = {}
    save = Figure.savefig

    def capture(figure, path, **kwargs):
        """捕获绘图数据；figure 为图对象，path 为 PDF 路径，kwargs 为保存选项。"""
        captured[path.name] = {"forces": [line.get_ydata().tolist() for line in figure.axes[0].lines], "colors": [line.get_color() for line in figure.axes[0].lines], "legend": [text.get_text() for text in figure.axes[0].get_legend().get_texts()]}
        return save(figure, path, **kwargs)

    monkeypatch.setattr(retrofit, "build_rc_storey_curves", fake_curves)
    monkeypatch.setattr(Figure, "savefig", capture)
    paths = retrofit.plot_retrofit_storey_pushover(tmp_path, tmp_path / "figures")
    assert [path.name for path in paths] == [f"building_retrofit_storey_drift_pushover_{direction}.pdf" for direction in ("x", "y")]
    for path in paths:
        assert path.exists()
        assert (retrofit.PAPER_FIGURE_DIR / path.name).read_bytes() == path.read_bytes()
        plotted = captured[path.name]
        assert plotted["forces"] == [[0, 1.5], [0, 0.5]]
        assert plotted["colors"] == ["#81B3A9", "#F1766D"]
        assert plotted["legend"] == ["Masonry, Story 1", "RC, Story 1"]


@pytest.mark.parametrize("tangent", [(1.0, 0.0), (0.0, 1.0)])
def test_sfi_staged_activation_and_horizontal_pin(tmp_path, tangent):
    """小模型检查 SFI 激活、水平铰接、剪弯响应与自重平衡。

    参数：
        tmp_path：临时响应目录，不写正式结果。
        tangent：沿全局 X 或 Y 的墙长方向。
    """
    ops.wipe()
    ops.model("basic", "-ndm", 3, "-ndf", 6)
    ops.node(1, 0, 0, 0)
    ops.node(2, 0, 0, 3000)
    ops.fix(1, 1, 1, 1, 1, 1, 1)
    ops.fix(2, 0, 0, 0, 1, 1, 1)
    ops.geomTransf("Linear", 1, 0, 1, 0)
    ops.uniaxialMaterial("Elastic", 1, 1400)
    ops.element("elasticBeamColumn", 1, 1, 2, 300000, 1400, 470, 1e10, 1e10, 1e10, 1)
    ops.timeSeries("Linear", 1)
    ops.pattern("Plain", 1, 1)
    ops.load(2, 0, 0, -100000, 0, 0, 0)
    config = SimpleNamespace(constraint_handler="Penalty", penalty_factor=1e14, displacement_convergence_tolerance_mm=1e-8, convergence_max_iterations=100, gravity_mm_s2=9810, gravity_step_count=10)
    retrofit.base._configure_static_analysis(handler="Penalty", penalty_factor=1e14, displacement_tolerance_mm=1e-8)
    ops.integrator("LoadControl", 1)
    ops.analysis("Static")
    assert ops.analyze(1) == 0
    ops.loadConst("-time", 0)
    pier = SimpleNamespace(id="P1", x_center_mm=0)
    wall = SimpleNamespace(layout=SimpleNamespace(piers=(pier,)), node_tags={(0.0, 0.0): 1, (0.0, 3000.0): 2}, material_tags={"P1": {"axial": 1}}, rigid_links=())
    model = SimpleNamespace(wall_models={"W": wall}, base_node_tags=(1,))
    strip = retrofit.OverlayStrip("test", 1, (0, 100), tangent, 1000, 0, 3000)
    segment = retrofit.OverlaySegment(strip, "L1", "W", "P1", 0, 3000, 1)
    records = retrofit.activate_rc_overlays(model, (segment,))
    record = records[0]
    # SFI 另外创建面板内部自由度节点；前四个才是外部角节点。
    assert set(ops.eleNodes(record["element"])[:4]) == set(record["nodes"])
    model.base_node_tags = (1, *record["bottom_nodes"])
    retrofit.base._configure_static_analysis(handler="Penalty", penalty_factor=1e14, displacement_tolerance_mm=1e-8)
    ops.integrator("LoadControl", 0)
    ops.analysis("Static")
    assert ops.analyze(1) == 0
    assert max(abs(v) for v in ops.eleResponse(record["element"], "globalForce")) < 1
    weight = retrofit._apply_overlay_weight(model, config, records)
    assert weight["total_base_reaction_N"] == pytest.approx(100000 + weight["added_weight_N"], rel=1e-4)
    # 竖向不与宿主绑定：原柱只承受旧重力；新墙承担自身重量。
    assert ops.nodeDisp(2, 3) == pytest.approx(-100000 * 3000 / (300000 * 1400), rel=1e-5)
    initial_disp = ops.nodeDisp(2, 1 if tangent[0] else 2)
    retrofit._start_rc_recorders(tmp_path, records)
    # 同时开启实际推覆使用的 PVD，检查四节点墙及内部一自由度节点不会破坏输出流程。
    retrofit.base._start_static_pvd_recorder(tmp_path / "pvd")
    ops.timeSeries("Linear", 200)
    ops.pattern("Plain", 200, 200)
    ops.load(2, 1000 * tangent[0], 1000 * tangent[1], 0, 0, 0, 0)
    ops.integrator("LoadControl", 1)
    assert ops.analyze(1) == 0
    ops.remove("recorders")
    retrofit._repair_sfi_pvd_geometry(tmp_path / "pvd", records)
    import xml.etree.ElementTree as ET
    sfi_pieces = []
    for path in (tmp_path / "pvd").glob("*.vtu"):
        piece = ET.parse(path).find(".//Piece")
        tags = piece.find("CellData/DataArray[@Name='ElementTag']")
        if tags is not None and tags.text.split() == [str(record["element"])]:
            sfi_pieces.append(piece)
    assert sfi_pieces
    assert all(piece.get("NumberOfPoints") == "4" for piece in sfi_pieces)
    assert all(piece.find("Cells/DataArray[@Name='types']").text.split() == ["9"] for piece in sfi_pieces)
    report = retrofit._summarize_rc_demands(tmp_path, records, {"test": retrofit.section_interaction(1000)})
    assert report[0]["max_abs_shear_N"] > 0
    assert report[0]["max_panel_principal_compression_strain"] > 0
    assert report[0]["max_panel_shear_strain"] > 0
    assert report[0]["max_abs_steel_strain"] > 0
    # 回归检查此前遗漏的接口错误：专用面板应变和应力必须随加载变化。
    for response in ("panel_strain", "panel_stress"):
        panel_history = retrofit._rc_history(tmp_path, record["element"], response, 1)
        assert np.max(np.abs(panel_history[-1, 1:] - panel_history[0, 1:])) > 1e-9
    corners = np.loadtxt(tmp_path / f"element_{record['element']}_corner_disp.txt", ndmin=2)
    assert corners.shape[1] == 25
    history = retrofit._rc_history(tmp_path, record["element"], "globalForce")
    assert history.shape[1] == 25
    left, right = record["top_nodes"]
    assert ops.nodeDisp(left, 1) == pytest.approx(ops.nodeDisp(right, 1), abs=1e-8)
    assert abs(ops.nodeDisp(left, 3) - ops.nodeDisp(right, 3)) > 1e-8
    # 铰接只传水平力：不存在把 pier 转角强加到墙边缘的刚接。
    assert np.isfinite(report[0]["max_PM_design_ratio_screen"])
    # 用同一次轻量试算的记录验证离线恢复，不调用 analyze，也不伪造迭代次数。
    import json
    direction = "x" if tangent[0] else "y"
    (tmp_path / "pvd").rename(tmp_path / f"pushover_{direction}")
    response = tmp_path / f"rc_response_{direction}"
    response.mkdir()
    np.savetxt(response / f"element_{record['element']}_global_forces.txt", history)
    retrofit._write_rows(tmp_path / f"rc_element_index_{direction}.csv", [{"element": record["element"]}])
    (tmp_path / f"metadata_{direction}.json").write_text(json.dumps({"signature": "original", "status": "running"}), encoding="utf-8")
    model.diaphragm_master_node_tags = {"Ground": 2}
    recovered = retrofit.recover_saved_pushover(tmp_path, model, records, direction)
    assert len(recovered.points) == 2
    assert recovered.points[-1].roof_displacement_mm == pytest.approx(ops.nodeDisp(2, 1 if direction == "x" else 2) - initial_disp)
    assert recovered.points[-1].iterations == ""
    with pytest.raises(FileExistsError):
        retrofit.recover_saved_pushover(tmp_path, model, records, direction)
    ops.wipe()


@pytest.mark.parametrize("angle", [0.0, np.pi / 4, np.pi / 2])
@pytest.mark.parametrize("motion,axial_strain", [("translation", 0.0), ("shear", -1e-5), pytest.param("shear", 0.0, marks=pytest.mark.xfail(strict=True, reason="当前 FSAM Stage1 在 ex=ey=0 且 gamma 非零时切线含除零项；保留可复现的上游数值限制"))])
def test_sfi_rigid_motion_and_pure_shear_equilibrium(angle, motion, axial_strain):
    """核对旋转后的刚体运动和带轴压纯剪切；显式保留零轴压剪切的已知源码缺陷。

    参数：
        angle：墙长相对全局 X 的平面角度，弧度。
        motion：translation 为整体平移，shear 为顶端平移、上下端竖向及转角固定。
        axial_strain：试件均匀竖向应变，零值剪切作为上游缺陷复现，不能据此给实际模型添加预压。
    """
    ops.wipe()
    ops.model("basic", "-ndm", 3, "-ndf", 6)
    width, height, delta = 1000.0, 3000.0, 0.001
    tangent = np.array([np.cos(angle), np.sin(angle), 0.0])
    # 输入严格按左下、右下、右上、左上逆时针排列。
    for tag, (side, elevation) in enumerate(((-1, 0), (1, 0), (1, height), (-1, height)), 1):
        xyz = side * width / 2 * tangent + np.array([0, 0, elevation])
        ops.node(tag, *xyz)
        ops.fix(tag, 0, 0, 0, 1, 1, 1)
    panels = retrofit._create_rc_panels(width, 100)
    ops.element("SFI_MVLEM_3D", 1, 1, 2, 3, 4, retrofit.WALL_MACRO_FIBERS, "-thick", *([retrofit.OVERLAY_THICKNESS_MM] * retrofit.WALL_MACRO_FIBERS), "-width", *([width / retrofit.WALL_MACRO_FIBERS] * retrofit.WALL_MACRO_FIBERS), "-mat", *panels, "-CoR", retrofit.WALL_CENTER_OF_ROTATION, "-ThickMod", retrofit.OUT_OF_PLANE_THICKNESS_FACTOR, "-Poisson", retrofit.CONCRETE_POISSON_RATIO)
    ops.timeSeries("Linear", 1)
    ops.pattern("Plain", 1, 1)
    for node in range(1, 5):
        shift = delta if motion == "translation" or node in (3, 4) else 0.0
        for dof in (1, 2):
            ops.sp(node, dof, float(shift * tangent[dof - 1]))
        ops.sp(node, 3, float(axial_strain * ops.nodeCoord(node, 3)))
    ops.constraints("Transformation")
    ops.numberer("RCM")
    ops.system("UmfPack")
    ops.test("NormDispIncr", 1e-12, 100)
    ops.algorithm("Newton")
    ops.integrator("LoadControl", 1)
    ops.analysis("Static")
    assert ops.analyze(1) == 0
    strains = np.array([ops.eleResponse(1, "RCPanel", p, "panel_strain") for p in range(1, retrofit.WALL_MACRO_FIBERS + 1)])
    stresses = np.array([ops.eleResponse(1, "RCPanel", p, "panel_stress") for p in range(1, retrofit.WALL_MACRO_FIBERS + 1)])
    forces = np.array(ops.eleResponse(1, "globalForce")).reshape(4, 6)
    if motion == "translation":
        assert np.max(np.abs(strains)) < 1e-10
        assert np.max(np.abs(forces)) < 1e-3
    else:
        assert strains[:, 2] == pytest.approx(delta / height, abs=1e-10)
        integrated_shear = stresses[:, 2].sum() * width / retrofit.WALL_MACRO_FIBERS * retrofit.OVERLAY_THICKNESS_MM
        bottom_shear = -forces[:2, :3].sum(axis=0) @ tangent
        assert bottom_shear > 0
        assert integrated_shear == pytest.approx(bottom_shear, rel=1e-6)
        assert np.linalg.norm(forces[:, :3].sum(axis=0)) < 1e-3
        positions = np.array([ops.nodeCoord(node) for node in ops.eleNodes(1)[:4]])
        assert np.linalg.norm((np.cross(positions, forces[:, :3]) + forces[:, 3:]).sum(axis=0)) < 1e-2
        assert float(ops.eleResponse(1, "ShearDef")[0]) == pytest.approx(delta, abs=1e-8)
    ops.wipe()


def test_real_ifc_sfi_model_builds_without_tag_collisions(tmp_path):
    """只组装真实 IFC 的墙与连接，检查多层共节点及内部节点编号，不执行整栋分析。"""
    macro = build_ifc_all_walls_layouts(DEFAULT_IFC_PATH)
    strips = retrofit.extract_overlay_strips(DEFAULT_IFC_PATH)
    segments = retrofit.match_overlay_segments(strips, macro)
    model = retrofit.base.build_analysis_model(retrofit.base.default_analysis_config(), macro_model=macro)
    records = retrofit.activate_rc_overlays(model, segments)
    assert len(records) == len(segments)
    for record in records:
        assert len(ops.eleNodes(record["element"])) == 4 + retrofit.WALL_MACRO_FIBERS
    for strip in strips:
        ordered = sorted((r for r in records if r["segment"].strip.guid == strip.guid), key=lambda r: r["segment"].bottom_mm)
        for lower, upper in zip(ordered, ordered[1:]):
            assert lower["top_nodes"] == upper["bottom_nodes"]
    # 全部 15 个墙段同时开记录器，文件流必须远低于 Windows CRT 默认 512 上限。
    retrofit._start_rc_recorders(tmp_path, records)
    ops.remove("recorders")
    assert len(list(tmp_path.glob("*.txt"))) == 3 + 6 * retrofit.WALL_MACRO_FIBERS + len(records)
    assert len(list(tmp_path.glob("*.txt"))) < 100
    history = retrofit._rc_history(tmp_path, records[-1]["element"], "panel_strain", retrofit.WALL_MACRO_FIBERS)
    assert history.shape[1] == 4
    assert np.isfinite(history).all()
    ops.wipe()


def test_missing_rc_response_is_explicitly_incomplete(tmp_path):
    """缺失材料记录不能中断整个方向或被替换成零。

    参数：
        tmp_path：不含响应文件的临时目录。
    """
    strip = retrofit.OverlayStrip("test", 1, (0, 0), (1, 0), 1000, 0, 3000)
    segment = retrofit.OverlaySegment(strip, "Ground", "W", "P1", 0, 3000, 1)
    rows = retrofit._summarize_rc_demands(tmp_path, ({"segment": segment, "element": 10},), {})
    assert not rows[0]["response_complete"]
    assert np.isnan(rows[0]["max_concrete_compression_strain"])
    assert "not found" in rows[0]["recording_error"]


def test_sfi_story_curve_sums_both_bottom_corners(tmp_path):
    """四节点墙的层剪力必须包含底部两个角节点，不包含顶部力。

    参数：
        tmp_path：临时目录。
    """
    retrofit._write_rows(tmp_path / "pushover_x.csv", [{"step": i, "load_factor": i, "storey_1_drift_ratio": i * .001, "converged_to_target": True} for i in (0, 1)])
    retrofit._write_rows(tmp_path / "rc_element_index_x.csv", [{"element": 10, "ifc_id": 1, "storey": "L1", "bottom_mm": 0, "top_mm": 3000, "tangent_x": 1, "tangent_y": 0}])
    directory = tmp_path / "rc_response_x"
    directory.mkdir()
    history = np.zeros((2, 25))
    history[:, 0] = (0, 1)
    history[1, [1, 7, 13, 19]] = (-30, -70, 40, 60)
    np.savetxt(directory / "element_10_global_forces.txt", history)
    curves, _ = retrofit.build_rc_storey_curves(tmp_path, "X")
    assert curves[-1]["rc_story_shear_N"] == pytest.approx(100)
