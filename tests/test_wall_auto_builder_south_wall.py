"""验证 IFC 南立面主墙到二维砌体 OpenSees 宏模型的自动建模。

功能：检查南立面主墙选择、非矩形洞口近似、pier/spandrel 划分和 OpenSees 单元创建。
使用流程：既可由 pytest 收集，也可用 Python 直接运行本文件；测试从项目 data 目录读取 Massawa IFC。
输入：DEFAULT_IFC_PATH（Massawa Brick Masonry Building.ifc）和测试内定义的砌体材料参数。
输出：无持久化文件；通过断言验证南立面墙模型。
"""

from pathlib import Path

import openseespy.opensees as ops
import pytest

import single_building.wall_auto_builder as wall_auto_builder
from single_building.ifc_auto_builder import DEFAULT_IFC_PATH, approximate_opening_as_rectangle, build_ifc_building_layouts
from single_building.wall_auto_builder import MasonryModelParameters, build_wall_opensees_model


@pytest.fixture(scope="module")
def south_wall_model():
    """一次读取 IFC，并返回南立面的提取与划分结果。"""
    return build_ifc_building_layouts(DEFAULT_IFC_PATH, facades=("south",))


def test_non_rectangular_opening_is_approximated_by_bounding_rectangle() -> None:
    """拱形或多边形洞口应使用全部轮廓点的最小包围矩形。"""
    opening = approximate_opening_as_rectangle("arch", "L1", (1000.0, 1600.0, 2200.0, 1900.0), (0.0, 2400.0, 0.0, 1800.0))

    assert opening.x_left_mm == 1000.0
    assert opening.x_right_mm == 2200.0
    assert opening.z_bottom_mm == 0.0
    assert opening.z_top_mm == 2400.0


def test_south_wall_is_partitioned(south_wall_model) -> None:
    """南立面应提取十五个正式洞口及对应宏构件，且无划分警告。"""
    extraction = south_wall_model.facades["south"]
    layout = south_wall_model.layouts["south"]

    assert extraction.source_wall_ids == (175, 198, 221, 1300, 1374, 2699, 3900, 3946, 4820)
    assert extraction.inferred_window_ids == ()
    assert extraction.inferred_geometry_opening_ids == ()
    assert len(extraction.wall.openings) == 15
    assert len(layout.piers) == 20
    assert len(layout.spandrels) == 15
    assert not layout.warnings


def test_multiple_ground_floor_doors_share_one_spandrel_band(south_wall_model) -> None:
    """首层多个门对应二层同一个大窗时，只应生成一排连续标高的 spandrel。"""
    layout = south_wall_model.layouts["south"]
    grouped_door_ids = {"IFC_6016", "IFC_6031", "IFC_6046", "IFC_6061"}
    grouped_spandrels = tuple(spandrel for spandrel in layout.spandrels if spandrel.lower_opening_id in grouped_door_ids)

    assert len(grouped_spandrels) == 4
    assert {spandrel.upper_opening_id for spandrel in grouped_spandrels} == {"IFC_6811"}
    assert len({round(spandrel.z_center_mm, 6) for spandrel in grouped_spandrels}) == 1
    assert all(spandrel.match_kind == "paired" for spandrel in grouped_spandrels)


def test_south_wall_contains_large_balcony_openings(south_wall_model) -> None:
    """南立面二、三层的大阳台洞应被识别并上下匹配。"""
    extraction = south_wall_model.facades["south"]
    layout = south_wall_model.layouts["south"]
    openings = {opening.id: opening for opening in extraction.wall.openings}
    lower_balcony = openings["IFC_6811"]
    upper_balcony = openings["IFC_7426"]
    matched_pairs = {(match.lower_opening_id, match.upper_opening_id) for match in layout.opening_matches}

    assert lower_balcony.x_right_mm - lower_balcony.x_left_mm == pytest.approx(15_000.0, abs=1.0)
    assert lower_balcony.z_top_mm - lower_balcony.z_bottom_mm == pytest.approx(3400.0, abs=1.0)
    assert (lower_balcony.id, upper_balcony.id) in matched_pairs


def test_south_wall_builds_opensees_macro_elements(south_wall_model, monkeypatch: pytest.MonkeyPatch) -> None:
    """南立面划分结果应创建宏单元、rigidLink 和 Penalty 约束处理器。

    参数：
        south_wall_model：南立面 IFC 提取与宏观划分结果。
        monkeypatch：记录 OpenSees 约束处理器调用的 pytest 工具。
    """
    layout = south_wall_model.layouts["south"]
    parameters = MasonryModelParameters(1900.0, 570.0, 6.3, 0.23, 0.345, 65.0, 250.0, 0.2)
    constraint_calls: list[tuple[object, ...]] = []
    equal_dof_calls: list[tuple[object, ...]] = []
    monkeypatch.setattr(wall_auto_builder.ops, "constraints", lambda *arguments: constraint_calls.append(arguments))
    monkeypatch.setattr(wall_auto_builder.ops, "equalDOF", lambda *arguments: equal_dof_calls.append(arguments))
    model = build_wall_opensees_model(layout, parameters, for_print_model_json=True, rigid_floor_in_plane=True)
    macro_element_tags = (*model.pier_element_tags.values(), *model.spandrel_element_tags.values())

    assert len(model.pier_element_tags) == len(layout.piers)
    assert len(model.spandrel_element_tags) == len(layout.spandrels)
    assert all(ops.eleType(element_tag) == "MasonryMacro2D" for element_tag in macro_element_tags)
    assert len(ops.getEleTags()) == len(macro_element_tags)
    assert model.rigid_links
    assert len({constrained_node for _, constrained_node in model.rigid_links}) == len(model.rigid_links)
    assert constraint_calls == [("Penalty", 1.0e12, 1.0e12)]
    assert equal_dof_calls
    assert all(arguments[2:] == (1,) for arguments in equal_dof_calls)
    assert model.base_node_tags


def main() -> int:
    """直接运行当前南立面墙测试文件，并返回 pytest 退出码。"""
    return int(pytest.main([str(Path(__file__).resolve()), "-v"]))


if __name__ == "__main__":
    raise SystemExit(main())
