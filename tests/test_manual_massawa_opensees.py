"""手动 Massawa OpenSeesPy 模板测试。"""

from pathlib import Path

import pytest

import single_building.manual_massawa_opensees as manual_model


def test_output_directory_is_independent_of_working_directory(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    """单体建筑结果目录不应随程序启动工作目录发生变化。"""
    expected = Path(manual_model.__file__).resolve().parents[2] / "results" / "single_building" / "manual_opensees"

    monkeypatch.chdir(tmp_path)

    assert manual_model.OUTPUT_DIR == expected
    assert manual_model.OUTPUT_DIR != tmp_path / "results" / "single_building" / "manual_opensees"


def test_manual_input_is_valid() -> None:
    """默认手动模板中的示例节点和构件应自洽。"""
    manual_model.validate_manual_input()
    assert len(manual_model.NODES) >= 2
    assert len(manual_model.ELEMENTS) >= 1


def test_vertical_pier_requires_wall_axis(monkeypatch: pytest.MonkeyPatch) -> None:
    """竖向 pier 必须显式定义墙在平面内的方向。"""
    elements = [dict(element) for element in manual_model.ELEMENTS]
    elements[0].pop("wall_axis", None)
    monkeypatch.setattr(manual_model, "ELEMENTS", elements)
    with pytest.raises(ValueError, match="wall_axis"):
        manual_model.validate_manual_input()


def test_rigid_diaphragms_cover_manual_floor_nodes() -> None:
    """三个刚性楼板应覆盖对应标高的全部手动节点，并排除主节点。"""
    assert len(manual_model.RIGID_DIAPHRAGMS) == 3
    expected_by_z = {4600.0: 55, 8800.0: 47, 12600.0: 44}
    for diaphragm, z_mm in zip(manual_model.RIGID_DIAPHRAGMS, expected_by_z, strict=True):
        master = int(diaphragm["master"])
        slaves = [int(tag) for tag in diaphragm["slaves"]]
        assert int(diaphragm["perp_dir"]) == 3
        assert master not in slaves
        assert len(slaves) == expected_by_z[z_mm]
        assert all(float(manual_model._node_by_tag(tag)["z_mm"]) == z_mm for tag in slaves)
        assert all(not manual_model._node_by_tag(tag).get("generated", False) for tag in slaves)


def test_floor_mass_is_evenly_distributed_to_diaphragm_nodes() -> None:
    """每层估算质量应平均分配，并保持各层总质量不变。"""
    for estimate, diaphragm in zip(
        manual_model.FLOOR_MASS_ESTIMATES,
        manual_model.RIGID_DIAPHRAGMS,
        strict=True,
    ):
        node_tags = [int(diaphragm["master"]), *[int(tag) for tag in diaphragm["slaves"]]]
        masses = [manual_model.NODE_MASSES_TONNE[tag] for tag in node_tags]
        expected_total_tonne = estimate["area_m2"] * estimate["surface_mass_kg_m2"] / 1000.0

        assert len({mass[0] for mass in masses}) == 1
        assert sum(mass[0] for mass in masses) == pytest.approx(expected_total_tonne)
        assert all(mass[0] == mass[1] and mass[2:] == (0.0, 0.0, 0.0, 0.0) for mass in masses)


def test_wall_supported_nodes_have_only_vertical_restraint() -> None:
    """第一层落在下方墙中部的35-57号节点应仅约束全局UZ。"""
    expected_tags = tuple(manual_model.node_tag(1, node_index) for node_index in range(35, 58))
    assert manual_model.VERTICAL_SUPPORT_NODE_TAGS == expected_tags
    for tag in expected_tags:
        node = manual_model._node_by_tag(tag)
        assert manual_model._restraints_for_node(node) == (0, 0, 1, 0, 0, 0)


def test_manual_model_builds_with_openseespy() -> None:
    """默认模型应使用Timoshenko砌体单元和Euler数值刚域。"""
    manual_model.build_model()
    manual_model.print_model_summary()

    for element_type in ("pier", "spandrel", "solid_wall"):
        element = next(item for item in manual_model.ELEMENTS if item["type"] == element_type)
        assert manual_model.ops.eleType(int(element["tag"])) == "ElasticTimoshenkoBeam3d"
    rigid_link = next(item for item in manual_model.ELEMENTS if item["type"] == "rigid_link")
    assert manual_model.ops.eleType(int(rigid_link["tag"])) == "ElasticBeam3d"



def test_default_material_by_element_type() -> None:
    """构件未填写 material 时，应按单元类型自动选择默认材料。"""
    assert manual_model._material_name_for_element({"type": "pier"}) == "masonry"
    assert manual_model._material_name_for_element({"type": "spandrel"}) == "masonry"
    assert manual_model._material_name_for_element({"type": "solid_wall"}) == "masonry"
    assert manual_model._material_name_for_element({"type": "rigid_link"}) == "rigid"
def test_element_factory_functions(monkeypatch: pytest.MonkeyPatch) -> None:
    """构件工厂函数应自动生成单元号、类型和节点号。"""
    monkeypatch.setattr(manual_model, "_NEXT_ELEMENT_TAG", 100)

    pier = manual_model.make_pier(0, 2, 1, 2, "X", 1500.0, 500.0)
    spandrel_group = manual_model.make_spandrel(1, 2, 1, 3, 2000.0, 1000.0, 500.0)
    rigid_link = manual_model.make_rigid_link(1, 2, 11, 2, "X")

    assert pier["tag"] == 100
    assert pier["type"] == "pier"
    assert pier["i"] == manual_model.node_tag(0, 2)
    assert pier["j"] == manual_model.node_tag(1, 2)
    assert pier["wall_axis"] == "X"
    assert [element["type"] for element in spandrel_group] == ["rigid_link", "spandrel", "rigid_link"]
    assert [element["tag"] for element in spandrel_group] == [101, 102, 103]
    assert rigid_link["tag"] == 104
    assert rigid_link["type"] == "rigid_link"
    assert rigid_link["wall_axis"] == "X"
    assert "width_mm" not in rigid_link
    assert "depth_mm" not in rigid_link


def test_make_spandrel_centers_deformable_member_and_adds_rigid_links(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """窗间墙应位于输入节点中间，并自动生成两端共线刚域。"""
    nodes = [dict(node) for node in manual_model.NODES]
    monkeypatch.setattr(manual_model, "NODES", nodes)
    group = manual_model.make_spandrel(1, 2, 1, 3, 2000.0, 1000.0, 500.0)

    left_link, spandrel, right_link = group
    left_node = manual_model._node_by_tag(int(spandrel["i"]))
    right_node = manual_model._node_by_tag(int(spandrel["j"]))
    assert float(right_node["x_mm"]) - float(left_node["x_mm"]) == pytest.approx(2000.0)
    assert float(left_node["y_mm"]) == pytest.approx(float(right_node["y_mm"]))
    assert left_link["j"] == spandrel["i"]
    assert right_link["i"] == spandrel["j"]
    assert left_link["wall_axis_vector"] == pytest.approx((1.0, 0.0))
    assert right_link["wall_axis_vector"] == pytest.approx((1.0, 0.0))


def test_make_spandrel_rejects_invalid_length() -> None:
    """可变形窗间墙长度必须严格小于两输入节点间距。"""
    with pytest.raises(ValueError, match="length_mm"):
        manual_model.make_spandrel(1, 2, 1, 3, 5000.0, 1000.0, 500.0)


def test_make_pier_accepts_2d_wall_axis_vector() -> None:
    """斜墙 pier 应能使用二维平面向量定义墙轴方向。"""
    pier = manual_model.make_pier(
        0,
        2,
        1,
        2,
        width_mm=1500.0,
        depth_mm=500.0,
        wall_axis_vector=(3.0, 4.0),
    )
    assert pier["wall_axis_vector"] == (3.0, 4.0)
    assert "wall_axis" not in pier
    assert manual_model._wall_axis_vector(pier) == pytest.approx((0.6, 0.8, 0.0))


def test_make_pier_rejects_ambiguous_or_zero_direction() -> None:
    """墙方向必须二选一，并且方向向量不能为零。"""
    with pytest.raises(ValueError, match="必须且只能填写一个"):
        manual_model.make_pier(0, 2, 1, 2, "X", 1500.0, 500.0, wall_axis_vector=(1.0, 1.0))
    with pytest.raises(ValueError, match="零向量"):
        manual_model.make_pier(0, 2, 1, 2, width_mm=1500.0, depth_mm=500.0, wall_axis_vector=(0.0, 0.0))


def test_pier_and_spandrel_use_timoshenko_sections() -> None:
    """墙肢和窗间墙应具有墙内大惯性矩、剪切面积和微小扭转刚度。"""
    pier = next(element for element in manual_model.ELEMENTS if element["type"] == "pier")
    spandrel = next(element for element in manual_model.ELEMENTS if element["type"] == "spandrel")

    for element in (pier, spandrel):
        section = manual_model._section_for_element(element)
        expected_shear_area = manual_model.DEFAULT_MASONRY_SHEAR_AREA_FACTOR * section.area_mm2
        assert section.iy_mm4 > section.iz_mm4
        assert section.avy_mm2 == pytest.approx(expected_shear_area)
        assert section.avz_mm2 == pytest.approx(expected_shear_area)
        assert section.j_mm4 == pytest.approx(
            manual_model.IGNORED_TORSION_RATIO * min(section.iy_mm4, section.iz_mm4)
        )


def test_rigid_link_is_stiff_only_in_wall_plane() -> None:
    """刚域的墙内等效弯曲刚度应远大于墙外方向。"""
    rigid_link = manual_model.make_rigid_link(1, 2, 11, 2, "X")
    section = manual_model._section_for_element(rigid_link)
    assert section.iy_mm4 > section.iz_mm4 * 1000.0


def _make_isolated_solid_wall(monkeypatch: pytest.MonkeyPatch) -> list[dict[str, object]]:
    """复制四个现有端点，并生成一组不污染默认模型的完整墙构件。"""
    endpoint_tags = {
        manual_model.node_tag(0, 14),
        manual_model.node_tag(0, 15),
        manual_model.node_tag(1, 14),
        manual_model.node_tag(1, 15),
    }
    nodes = [dict(node) for node in manual_model.NODES if int(node["tag"]) in endpoint_tags]
    monkeypatch.setattr(manual_model, "NODES", nodes)
    monkeypatch.setattr(manual_model, "_NODE_COORDS", {})
    monkeypatch.setattr(manual_model, "_NEXT_GENERATED_NODE_TAG", 990001)
    monkeypatch.setattr(manual_model, "_NEXT_ELEMENT_TAG", 8000)
    return manual_model.make_wall(
        manual_model.node_tag(0, 14),
        manual_model.node_tag(0, 15),
        manual_model.node_tag(1, 14),
        manual_model.node_tag(1, 15),
        400.0,
    )


def test_make_wall_creates_centerline_timoshenko_group(monkeypatch: pytest.MonkeyPatch) -> None:
    """四节点完整墙应生成两个中心节点、一根剪切梁和四根墙内刚臂。"""
    group = _make_isolated_solid_wall(monkeypatch)
    assert [element["type"] for element in group] == [
        "rigid_link",
        "rigid_link",
        "solid_wall",
        "rigid_link",
        "rigid_link",
    ]
    assert [element["tag"] for element in group] == [8000, 8001, 8002, 8003, 8004]

    wall = group[2]
    bottom_center = manual_model._node_by_tag(int(wall["i"]))
    top_center = manual_model._node_by_tag(int(wall["j"]))
    assert (bottom_center["x_mm"], bottom_center["y_mm"], bottom_center["z_mm"]) == pytest.approx(
        ((5393.0 + 9792.0) / 2.0, 5493.0, -1500.0)
    )
    assert (top_center["x_mm"], top_center["y_mm"], top_center["z_mm"]) == pytest.approx(
        ((5393.0 + 9792.0) / 2.0, 5493.0, 4600.0)
    )
    assert wall["width_mm"] == pytest.approx(4399.0)
    assert wall["depth_mm"] == pytest.approx(400.0)
    assert wall["wall_axis_vector"] == pytest.approx((1.0, 0.0))
    assert len(manual_model.NODES) == 6


def test_solid_wall_section_includes_shear_and_negligible_torsion(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """完整墙截面应使用整墙EA/EI、5A/6剪切面积和很小的数值扭转刚度。"""
    wall = _make_isolated_solid_wall(monkeypatch)[2]
    section = manual_model._section_for_element(wall)
    length = 4399.0
    thickness = 400.0
    area = length * thickness
    iy = thickness * length**3 / 12.0
    iz = length * thickness**3 / 12.0

    assert section.area_mm2 == pytest.approx(area)
    assert section.iy_mm4 == pytest.approx(iy)
    assert section.iz_mm4 == pytest.approx(iz)
    assert section.avy_mm2 == pytest.approx(5.0 * area / 6.0)
    assert section.avz_mm2 == pytest.approx(5.0 * area / 6.0)
    assert section.j_mm4 == pytest.approx(1.0e-4 * min(iy, iz))
    assert 0.0 < section.j_mm4 < min(iy, iz)


def test_make_wall_rejects_invalid_geometry(monkeypatch: pytest.MonkeyPatch) -> None:
    """完整墙应拒绝零长度、错误节点顺序、非竖直墙和不一致的上下边。"""
    with pytest.raises(ValueError, match="不能重合"):
        manual_model.make_wall(
            manual_model.node_tag(0, 14),
            manual_model.node_tag(0, 14),
            manual_model.node_tag(1, 14),
            manual_model.node_tag(1, 14),
            400.0,
        )
    with pytest.raises(ValueError, match="方向必须一致"):
        manual_model.make_wall(
            manual_model.node_tag(0, 14),
            manual_model.node_tag(0, 15),
            manual_model.node_tag(1, 15),
            manual_model.node_tag(1, 14),
            400.0,
        )
    with pytest.raises(ValueError, match="长度必须一致"):
        manual_model.make_wall(
            manual_model.node_tag(0, 14),
            manual_model.node_tag(0, 15),
            manual_model.node_tag(1, 14),
            manual_model.node_tag(1, 16),
            400.0,
        )

    endpoint_tags = {
        manual_model.node_tag(0, 14),
        manual_model.node_tag(0, 15),
        manual_model.node_tag(1, 14),
        manual_model.node_tag(1, 15),
    }
    shifted_nodes = [dict(node) for node in manual_model.NODES if int(node["tag"]) in endpoint_tags]
    for node in shifted_nodes:
        if int(node["tag"]) // 1000 == 1:
            node["x_mm"] = float(node["x_mm"]) + 100.0
    monkeypatch.setattr(manual_model, "NODES", shifted_nodes)
    with pytest.raises(ValueError, match="竖直对齐"):
        manual_model.make_wall(
            manual_model.node_tag(0, 14),
            manual_model.node_tag(0, 15),
            manual_model.node_tag(1, 14),
            manual_model.node_tag(1, 15),
            400.0,
        )


def test_complete_wall_inventory_and_opening_frame_are_preserved() -> None:
    """默认输入应包含140段明确完整墙，并原样保留洞口墙框架。"""
    type_counts = {
        element_type: sum(1 for element in manual_model.ELEMENTS if element["type"] == element_type)
        for element_type in ("pier", "spandrel", "rigid_link", "solid_wall")
    }
    assert type_counts == {"pier": 49, "spandrel": 32, "rigid_link": 676, "solid_wall": 140}
    assert len(manual_model.OPENING_FRAME_ELEMENTS) == 197
    assert len(manual_model.SOLID_WALL_ELEMENTS) == 140 * 5
    assert len(manual_model.ELEMENTS) == 897
    assert all(
        [element["type"] for element in manual_model.SOLID_WALL_ELEMENTS[index : index + 5]]
        == ["rigid_link", "rigid_link", "solid_wall", "rigid_link", "rigid_link"]
        for index in range(0, len(manual_model.SOLID_WALL_ELEMENTS), 5)
    )
    assert all(
        int(element["j"]) // 1000 in {11, 12, 13}
        for element in manual_model.ELEMENTS
        if element["type"] == "pier"
    )


def test_solid_wall_builds_and_has_positive_eigenvalue(monkeypatch: pytest.MonkeyPatch) -> None:
    """隔离完整墙应建立三维Timoshenko单元，并具有正的第一阶特征值。"""
    group = _make_isolated_solid_wall(monkeypatch)
    wall = group[2]
    top_tags = (manual_model.node_tag(1, 14), manual_model.node_tag(1, 15))
    monkeypatch.setattr(manual_model, "ELEMENTS", group)
    monkeypatch.setattr(manual_model, "RIGID_DIAPHRAGMS", [])
    monkeypatch.setattr(manual_model, "VERTICAL_SUPPORT_NODE_TAGS", ())
    monkeypatch.setattr(
        manual_model,
        "NODE_MASSES_TONNE",
        {tag: (1.0, 1.0, 1.0, 1.0e-6, 1.0e-6, 1.0e-6) for tag in top_tags},
    )

    manual_model.build_model()
    assert manual_model.ops.eleType(int(wall["tag"])) == "ElasticTimoshenkoBeam3d"
    eigenvalue = float(manual_model.ops.eigen("-fullGenLapack", 1)[0])
    assert eigenvalue > 0.0
    manual_model.ops.wipe()


def test_main_runs_modal_analysis_with_complete_walls(capsys: pytest.CaptureFixture[str]) -> None:
    """完整墙加入后，默认脚本应成功建立模型并输出前三阶周期。"""
    manual_model.main()
    output = capsys.readouterr().out
    assert "solid_wall: 140" in output
    assert "mode 1: T =" in output
    assert "mode 3: T =" in output


def test_node_2017_is_directly_above_node_1017() -> None:
    """节点 2017 应位于 1017 正上方，避免 135/136 号 pier 斜连。"""
    x_1, y_1, _ = manual_model.node_xyz(1, 17)
    x_2, y_2, _ = manual_model.node_xyz(2, 17)
    assert (x_2, y_2) == pytest.approx((x_1, y_1))


def test_node_2027_is_directly_above_node_1027() -> None:
    """节点 2027 应位于 1027 正上方，避免 178/179 号 pier 斜连。"""
    x_1, y_1, _ = manual_model.node_xyz(1, 27)
    x_2, y_2, _ = manual_model.node_xyz(2, 27)
    assert (x_2, y_2) == pytest.approx((x_1, y_1))


def test_node_coordinate_lookup() -> None:
    """节点坐标查询 helper 应能通过层号和层内节点号返回坐标。"""
    x_mm, y_mm = manual_model.node_xy(0, 2)
    assert x_mm == 5393.0
    assert y_mm == 0.0
    assert manual_model.offset_xy(0, 2, dx_mm=100.0) == (5493.0, 0.0)









