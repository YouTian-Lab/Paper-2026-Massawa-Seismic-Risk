"""验证 IFC 西立面主墙到二维砌体 OpenSees 宏模型的自动建模。

功能：检查西立面主墙选择、错层洞口匹配、pier/spandrel 划分和 OpenSees 单元创建。
使用流程：既可由 pytest 收集，也可用 Python 直接运行本文件；测试从项目 data 目录读取 Massawa IFC。
输入：DEFAULT_IFC_PATH（Massawa Brick Masonry Building.ifc）和测试内定义的砌体材料参数。
输出：无持久化文件；通过断言验证西立面墙模型。
"""

from pathlib import Path

import openseespy.opensees as ops
import pytest

from single_building.ifc_auto_builder import DEFAULT_IFC_PATH, build_ifc_building_layouts
from single_building.wall_auto_builder import MasonryModelParameters, build_wall_opensees_model


@pytest.fixture(scope="module")
def west_wall_model():
    """一次读取 IFC，并返回西立面的提取与划分结果。"""
    return build_ifc_building_layouts(DEFAULT_IFC_PATH, facades=("west",))


def test_west_wall_is_partitioned(west_wall_model) -> None:
    """西立面应提取九个正式洞口及对应宏构件，且无划分警告。"""
    extraction = west_wall_model.facades["west"]
    layout = west_wall_model.layouts["west"]

    assert extraction.source_wall_ids == (152, 71, 475, 1638, 1712, 1603, 4119, 4165, 4096)
    assert extraction.inferred_window_ids == ()
    assert extraction.inferred_geometry_opening_ids == ()
    assert len(extraction.wall.openings) == 9
    assert len(layout.piers) == 17
    assert len(layout.spandrels) == 9
    assert not layout.warnings


def test_west_wall_matches_vertically_aligned_windows(west_wall_model) -> None:
    """西立面各层窗洞应通过水平重叠自动建立上下对应关系。"""
    layout = west_wall_model.layouts["west"]
    matched_pairs = {(match.lower_opening_id, match.upper_opening_id) for match in layout.opening_matches}

    assert len(matched_pairs) == 6
    assert ("IFC_5851", "IFC_6346") in matched_pairs
    assert ("IFC_6316", "IFC_6931") in matched_pairs


def test_west_wall_builds_opensees_macro_elements(west_wall_model) -> None:
    """西立面划分结果应创建完整的二维宏单元和刚性杆。"""
    layout = west_wall_model.layouts["west"]
    parameters = MasonryModelParameters(1900.0, 570.0, 6.3, 0.23, 0.345, 65.0, 250.0, 0.2)
    model = build_wall_opensees_model(layout, parameters, for_print_model_json=True)
    macro_element_tags = (*model.pier_element_tags.values(), *model.spandrel_element_tags.values())

    assert len(model.pier_element_tags) == len(layout.piers)
    assert len(model.spandrel_element_tags) == len(layout.spandrels)
    assert all(ops.eleType(element_tag) == "MasonryMacro2D" for element_tag in macro_element_tags)
    assert len(ops.getEleTags()) == len(macro_element_tags)
    assert model.rigid_links
    assert len({constrained_node for _, constrained_node in model.rigid_links}) == len(model.rigid_links)
    assert model.base_node_tags


def main() -> int:
    """直接运行当前西立面墙测试文件，并返回 pytest 退出码。"""
    return int(pytest.main([str(Path(__file__).resolve()), "-v"]))


if __name__ == "__main__":
    raise SystemExit(main())
