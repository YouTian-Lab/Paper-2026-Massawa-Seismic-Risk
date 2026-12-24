"""测试加固墙的独立承载力后处理，不运行建筑分析。

流程：pytest tests/test_retrofit_capacity_analysis.py；输入合成端力与截面；输出单位、力臂、折减和柱状图断言。
"""

import numpy as np
import pytest
from mento import Concrete_ACI_318_19, Forces, ShearWall, SteelBar, MPa, mm, kN

from retrofit import ifc_retrofit_analysis as capacity
from retrofit import ifc_retrofit_analysis as retrofit


def test_wall_resultants_include_vertical_force_couple():
    """两个方向均应计入竖向力偶，且上下端轴压力符号一致。"""
    for tx, ty in ((1.0, 0.0), (0.0, 1.0)):
        nodal = np.zeros((1, 4, 6))
        nodal[0, :, 2] = [100, -80, -100, 80]
        nodal[0, :2, :2] = [tx * 5, ty * 5]
        history = np.column_stack(([0], nodal.reshape(1, 24)))
        result = capacity._wall_forces(history, {"width_mm": 2000, "tangent_x": tx, "tangent_y": ty})
        assert result[0, :, 0] == pytest.approx([20, 20])
        assert result[0, :, 1] == pytest.approx([10, 0])
        assert result[0, :, 2] == pytest.approx([-180000, 180000])


def test_pure_bending_matches_existing_section_near_zero_axial():
    """纯弯仅去掉轴力，不丢掉墙中间的分布钢筋。"""
    settings = {name: getattr(retrofit, name) for name in ("VERTICAL_BAR_DIAMETER_MM", "VERTICAL_BAR_SPACING_MM", "CLEAR_COVER_MM", "CONCRETE_STRENGTH_MPA", "STEEL_YIELD_MPA", "STEEL_ELASTIC_MODULUS_MPA")}
    actual = capacity._pure_bending_capacity(3400, retrofit.OVERLAY_THICKNESS_MM, settings)
    expected = retrofit._capacity_at_axial(retrofit.section_interaction(3400), 0.0)
    assert actual == pytest.approx(expected, rel=0.01)


def test_mento_shear_uses_two_curtains_and_design_reduction():
    """核对 mento 公共接口的双面配筋、设计折减和轴拉影响。"""
    wall = ShearWall(concrete=Concrete_ACI_318_19(name="C30", f_c=30 * MPa), steel_bar=SteelBar(name="S400", f_y=400 * MPa), c_c=35 * mm, thickness=400 * mm, length=3400 * mm, height=12800 * mm)
    wall.set_horizontal_rebar(10 * mm, 200 * mm)
    wall.set_vertical_rebar(10 * mm, 200 * mm)
    compression, tension = wall.shear_check_results([Forces(label="zero", V_z=100 * kN), Forces(label="tension", V_z=100 * kN, N_x=-100 * kN)])
    rho = 2 * np.pi * 10**2 / 4 / (400 * 200)
    expected = 0.75 * (0.17 * np.sqrt(30) + rho * 400) * 3400 * 400 / 1000
    assert compression.mesh.horizontal.n_curtains == 2
    assert compression.V_capacity.to(kN).magnitude == pytest.approx(expected)
    assert compression.DCR == pytest.approx(100 / expected)
    assert tension.V_capacity < compression.V_capacity


def test_pure_bending_uses_standard_steel_modulus():
    """用独立应变协调解验证统一 Es=200000 MPa 的纯弯计算。"""
    from scipy.optimize import brentq

    width, thickness, fc, fy, diameter, es = 3400.0, 300.0, 30.0, 400.0, 20.0, 200000.0
    settings = {"VERTICAL_BAR_DIAMETER_MM": diameter, "VERTICAL_BAR_SPACING_MM": 150.0, "CLEAR_COVER_MM": 35.0, "CONCRETE_STRENGTH_MPA": fc, "STEEL_YIELD_MPA": fy, "STEEL_ELASTIC_MODULUS_MPA": es}
    bars = np.repeat(np.linspace(45, width - 45, int(np.ceil((width - 90) / 150)) + 1), 2)
    area = np.pi * diameter**2 / 4
    beta = max(0.65, 0.85 - 0.05 * max(fc - 28, 0) / 7)

    def resultants(c):
        """逐根钢筋按真实模量求力，返回截面轴力和弯矩。

        参数：
            c：中和轴距受压边缘的距离，mm。
        """
        depth = min(beta * c, width)
        concrete = 0.85 * fc * thickness * depth
        steel = area * (np.clip(es * 0.003 * (c - bars) / c, -fy, fy) - np.where(bars <= depth, 0.85 * fc, 0.0))
        return concrete + steel.sum(), concrete * (width / 2 - depth / 2) + np.sum(steel * (width / 2 - bars))

    neutral_axis = brentq(lambda c: resultants(c)[0], 1, width)
    strain = 0.003 * (bars.max() - neutral_axis) / neutral_axis
    phi = 0.65 + 0.25 * np.clip((strain - fy / es) / 0.003, 0, 1)
    expected = phi * abs(resultants(neutral_axis)[1]) / 1e6
    assert capacity._pure_bending_capacity(width, thickness, settings) == pytest.approx(expected, rel=0.002)


def test_capacity_plots_are_two_separate_pdfs(tmp_path):
    """X 向只画九个墙段，Y 向只画六个墙段，不把正交墙混入图中。

    参数：
        tmp_path：pytest 提供的临时输出目录。
    """
    rows = [{"direction": direction, "ifc_id": wall, "bottom_mm": story * 4000, "shear_demand_kN": 100, "shear_design_capacity_kN": 200, "moment_demand_kNm": 300, "moment_design_capacity_P0_kNm": 250} for direction in ("X", "Y") for wall in range(5) for story in range(3)]
    for row in rows:
        row["wall_direction"] = "X" if row["ifc_id"] < 3 else "Y"
        row["center_x_mm"], row["center_y_mm"] = row["ifc_id"] * 1000, 0
    assert len(capacity._directional_wall_rows(rows, "X")) == 9
    assert len(capacity._directional_wall_rows(rows, "Y")) == 6
    paths = capacity.plot_capacity_checks(rows, tmp_path)
    assert len(paths) == 2
    assert all(path.read_bytes().startswith(b"%PDF") for path in paths)


def test_plot_only_automatically_updates_capacity(monkeypatch, tmp_path):
    """仅绘图入口也更新承载力，不运行 IFC 提取或推覆。

    参数：
        monkeypatch：pytest 的临时替换工具。
        tmp_path：临时输出目录。
    """
    calls = []
    monkeypatch.setattr(retrofit, "PLOT_ONLY", True)
    monkeypatch.setattr(retrofit, "OUTPUT_DIR", tmp_path)
    monkeypatch.setattr(retrofit, "FIGURE_DIR", tmp_path)
    monkeypatch.setattr(retrofit, "plot_retrofit_pushover", lambda *args: "roof.pdf")
    monkeypatch.setattr(retrofit, "plot_retrofit_storey_pushover", lambda *args: ())
    monkeypatch.setattr(retrofit, "check_saved_capacity", lambda path: calls.append(("check", path)) or [{"direction": "X"}])
    monkeypatch.setattr(retrofit, "_write_capacity_table", lambda rows: tmp_path / "ratios.tex")
    monkeypatch.setattr(retrofit, "plot_capacity_checks", lambda rows, path: calls.append(("plot", path)) or ())
    monkeypatch.setattr(retrofit.base, "extract_ifc_floor_areas", lambda *args: pytest.fail("仅绘图不应提取 IFC 或执行分析"))
    retrofit.main()
    assert calls == [("check", tmp_path), ("plot", tmp_path)]


def test_signature_excludes_capacity_but_keeps_analysis():
    """验算与自动调用的变化不影响旧缓存，数值函数的变化仍影响缓存。"""
    import ast

    old = 'def run():\n    tree = ast.parse(source)\n    solve(1)\n'
    merged = 'def run():\n    tree = _analysis_signature_tree(source)\n    solve(1)\n    _update_capacity_outputs(out, figs)\ndef check_saved_capacity(path):\n    return 100\n'
    assert ast.dump(retrofit._analysis_signature_tree(merged)) == ast.dump(ast.parse(old))
    assert ast.dump(retrofit._analysis_signature_tree(merged.replace("solve(1)", "solve(2)"))) != ast.dump(ast.parse(old))


def test_paper_copy_is_limited_to_cited_response_plots(tmp_path, monkeypatch):
    """只复制正文引用的响应 PDF，不覆盖手绘图或柱状图。

    参数：
        tmp_path：临时源文件和论文目录。
        monkeypatch：把论文目录指向测试目录。
    """
    monkeypatch.setattr(retrofit, "PAPER_FIGURE_DIR", tmp_path / "paper")
    (tmp_path / "manuscript.tex").write_text(r"\includegraphics{figures/building_retrofit_monotonic_pushover.pdf}\includegraphics{figures/RetrofitWalls.pdf}", encoding="utf-8")
    for name in ("building_retrofit_monotonic_pushover.pdf", "building_retrofit_storey_drift_pushover_x.pdf", "building_retrofit_storey_drift_pushover_y.pdf", "RetrofitWalls.pdf", "building_retrofit_shear_demand_capacity.pdf"):
        source = tmp_path / name
        source.write_bytes(b"%PDF-test")
        retrofit._copy_response_plot_to_paper(source)
    assert sorted(path.name for path in retrofit.PAPER_FIGURE_DIR.iterdir()) == ["building_retrofit_monotonic_pushover.pdf"]


def test_paper_table_uses_demand_over_capacity(tmp_path, monkeypatch):
    """表中显示设计承载力及需求比，仅保留同向墙，并加粗需求比超过1的项。

    参数：
        tmp_path：临时论文目录。
        monkeypatch：替换论文图目录。
    """
    monkeypatch.setattr(retrofit, "PAPER_FIGURE_DIR", tmp_path / "figures")
    manuscript = tmp_path / "manuscript.tex"
    manuscript.write_text("Before table\n% BEGIN RETROFIT_CAPACITY_TABLE\nold table\n% END RETROFIT_CAPACITY_TABLE\nAfter table\n", encoding="utf-8")
    rows = [{"direction": "X", "wall_direction": direction, "ifc_id": wall, "bottom_mm": 0, "shear_DCR": 0.25, "moment_DCR_P0": 2.0, "shear_design_capacity_kN": 400, "moment_design_capacity_P0_kNm": 250} for direction, wall in (("X", 1), ("Y", 2))]
    for row in rows:
        row["center_x_mm"], row["center_y_mm"] = row["ifc_id"] * 1000, 0
    text = retrofit._write_capacity_table(rows).read_text(encoding="utf-8")
    assert r"X & A & 1 & 400 & 0.25 & 250 & \textbf{2.00}" in text
    assert "X & D" not in text
    assert text.startswith("Before table\n") and text.endswith("After table\n")
    assert "old table" not in text
    assert not (tmp_path / "tables/retrofit_capacity_ratios.tex").exists()


def test_wall_letters_follow_plan_position_not_ifc_number():
    """按平面从左到右命名，不能按 IFC ID 排序。"""
    rows = [{"ifc_id": wall, "wall_direction": direction, "center_x_mm": x, "center_y_mm": y} for wall, direction, x, y in ((5424, "X", -11926, -1124), (5527, "X", 9350, 1771), (5504, "X", 15449, -1124), (5481, "Y", -3827, -3890), (5458, "Y", 12725, -2961))]
    retrofit._name_capacity_walls(rows)
    assert {row["ifc_id"]: row["wall_label"] for row in rows} == {5424: "A", 5527: "B", 5504: "C", 5481: "D", 5458: "E"}
