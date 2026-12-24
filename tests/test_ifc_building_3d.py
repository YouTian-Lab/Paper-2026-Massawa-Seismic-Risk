"""验证 IFC 四个主立面能够直接装配为三维 OpenSees 砌体模型。

功能：检查二维墙局部坐标到 IFC 三维坐标的映射、MasonryMacro3D、基础固定和刚性楼板。
使用流程：既可由 pytest 收集，也可用 Python 直接运行本文件。
输入：Massawa IFC 和测试内定义的统一砌体材料参数。
输出：无持久化文件；通过断言验证三维主立面模型拓扑。
"""

from pathlib import Path

import openseespy.opensees as ops
import pytest

from single_building.ifc_auto_builder import DEFAULT_IFC_PATH, DEFAULT_STRUCTURAL_STOREYS, build_ifc_building_opensees_model
from single_building.wall_auto_builder import MasonryModelParameters


@pytest.fixture(scope="module")
def building_3d_model():
    """一次读取 IFC，并装配四个连续主立面的三维模型。"""
    parameters = MasonryModelParameters(1900.0, 570.0, 6.3, 0.23, 0.345, 65.0, 250.0, 0.2)
    floor_masses = dict(zip(DEFAULT_STRUCTURAL_STOREYS, (100.0, 90.0, 80.0)))
    return build_ifc_building_opensees_model(DEFAULT_IFC_PATH, parameters, floor_mass_by_storey_tonne=floor_masses)


def test_ifc_building_creates_3d_macro_elements(building_3d_model) -> None:
    """四个主立面的全部 pier 和 spandrel 应创建为 MasonryMacro3D。"""
    expected_count = sum(len(layout.piers) + len(layout.spandrels) for layout in building_3d_model.macro_model.layouts.values())

    assert ops.getNDM() == [3]
    assert len(ops.getEleTags()) == expected_count
    assert all(ops.eleType(element_tag) == "MasonryMacro3D" for element_tag in ops.getEleTags())
    assert set(building_3d_model.wall_models) == {"south", "west", "north", "east"}


def test_ifc_building_uses_ifc_wall_planes(building_3d_model) -> None:
    """南北墙和东西墙应分别沿全局 X、Y 方向布置。"""
    south_plane = building_3d_model.wall_planes["south"]
    west_plane = building_3d_model.wall_planes["west"]

    assert south_plane.tangent_vector == (1.0, 0.0, 0.0)
    assert south_plane.normal_vector == (0.0, 1.0, 0.0)
    assert west_plane.tangent_vector == (0.0, 1.0, 0.0)
    assert west_plane.normal_vector == (1.0, 0.0, 0.0)


def test_ifc_building_creates_base_and_floor_constraints(building_3d_model) -> None:
    """基础节点应固定，各楼层应建立共面的刚性楼板主从节点。"""
    assert set(building_3d_model.diaphragm_master_node_tags) == set(DEFAULT_STRUCTURAL_STOREYS)
    assert building_3d_model.base_node_tags
    for storey_id, master_node in building_3d_model.diaphragm_master_node_tags.items():
        master_z_mm = ops.nodeCoord(master_node)[2]
        slave_nodes = building_3d_model.diaphragm_slave_node_tags[storey_id]
        assert slave_nodes
        assert all(ops.nodeCoord(node_tag)[2] == pytest.approx(master_z_mm) for node_tag in slave_nodes)


def main() -> int:
    """直接运行当前 IFC 三维建筑测试，并返回 pytest 退出码。"""
    return int(pytest.main([str(Path(__file__).resolve()), "-v"]))


if __name__ == "__main__":
    raise SystemExit(main())
