"""验证单面墙自动模型的洞口分组与刚性约束拓扑。

功能：检查多门对单窗的 spandrel 分组，以及有洞层与无洞层交界处的 retained node。
使用流程：可由 pytest 收集，也可直接运行本文件。
输入：本文件内定义的墙体、洞口和统一砌体参数。
输出：无持久化文件；通过断言验证 rigidLink 的主从节点关系。
"""

from pathlib import Path

import pytest

from single_building.wall_auto_builder import MasonryModelParameters, OpeningInput, StoreyInput, WallInput, build_wall_macro_layout, build_wall_opensees_model


def test_multiple_doors_to_one_window_use_one_vertical_spandrel_band() -> None:
    """两个首层门对应一个上层窗时，应保留两个水平单元但共用同一竖向墙带。"""
    wall = WallInput(
        width_mm=10000.0,
        thickness_mm=500.0,
        storeys=(StoreyInput("L1", 0.0, 3000.0), StoreyInput("L2", 3000.0, 6000.0)),
        openings=(
            OpeningInput("D1", "L1", 2000.0, 4000.0, 0.0, 2200.0),
            OpeningInput("D2", "L1", 5000.0, 7000.0, 0.0, 2200.0),
            OpeningInput("W1", "L2", 1800.0, 7200.0, 3800.0, 5200.0),
        ),
    )

    layout = build_wall_macro_layout(wall)
    interface_spandrels = tuple(spandrel for spandrel in layout.spandrels if spandrel.interface_id == "I_L1_L2")

    assert len(interface_spandrels) == 2
    assert {(spandrel.lower_opening_id, spandrel.upper_opening_id) for spandrel in interface_spandrels} == {("D1", "W1"), ("D2", "W1")}
    assert {spandrel.z_bottom_mm for spandrel in interface_spandrels} == {2200.0}
    assert {spandrel.z_top_mm for spandrel in interface_spandrels} == {3800.0}
    assert not layout.warnings


def test_solid_pier_is_retained_node_at_open_to_solid_interface() -> None:
    """有洞层连接无洞整墙时，应以整墙 pier 的交界节点作为刚性组主节点。"""
    wall = WallInput(
        width_mm=6000.0,
        thickness_mm=500.0,
        storeys=(StoreyInput("L1", 0.0, 3000.0), StoreyInput("L2", 3000.0, 6000.0)),
        openings=(OpeningInput("O1", "L1", 2000.0, 4000.0, 1000.0, 2200.0),),
    )
    parameters = MasonryModelParameters(1900.0, 570.0, 6.3, 0.23, 0.345, 65.0, 250.0, 0.2)
    layout = build_wall_macro_layout(wall)
    model = build_wall_opensees_model(layout, parameters)
    upper_pier = next(pier for pier in layout.piers if pier.storey_id == "L2")
    lower_piers = tuple(pier for pier in layout.piers if pier.storey_id == "L1")
    upper_bottom_node = model.node_tags[(round(upper_pier.x_center_mm, 6), round(upper_pier.z_bottom_mm, 6))]
    lower_top_nodes = {model.node_tags[(round(pier.x_center_mm, 6), round(pier.z_top_mm, 6))] for pier in lower_piers}
    constrained_nodes = {constrained_node for _, constrained_node in model.rigid_links}

    assert upper_bottom_node not in constrained_nodes
    assert {(upper_bottom_node, lower_top_node) for lower_top_node in lower_top_nodes} <= set(model.rigid_links)


def main() -> int:
    """直接运行当前刚性约束测试文件，并返回 pytest 退出码。"""
    return int(pytest.main([str(Path(__file__).resolve()), "-v"]))


def test_rigid_floor_ties_horizontal_displacement_only(monkeypatch: pytest.MonkeyPatch) -> None:
    """刚性楼板连接各墙段的主节点，仅约束水平自由度，不重复约束刚性杆从节点。

    参数：
        monkeypatch：记录 OpenSees equalDOF 调用的测试工具。
    """
    import openseespy.opensees as ops

    wall = WallInput(6000.0, 500.0, (StoreyInput("L1", 0.0, 3000.0),), (OpeningInput("O1", "L1", 2000.0, 4000.0, 0.0, 2200.0),))
    parameters = MasonryModelParameters(1900.0, 570.0, 6.3, 0.23, 0.345, 65.0, 250.0, 0.2)
    floor_constraints = []
    original_equal_dof = ops.equalDOF

    def record_equal_dof(master: int, slave: int, *dofs: int) -> None:
        """记录楼层约束；master 为主节点、slave 为从节点、dofs 为约束自由度。"""
        floor_constraints.append((master, slave, dofs))
        original_equal_dof(master, slave, *dofs)

    monkeypatch.setattr(ops, "equalDOF", record_equal_dof)
    model = build_wall_opensees_model(build_wall_macro_layout(wall), parameters, rigid_floor_in_plane=True)
    rigid_slaves = {slave for _, slave in model.rigid_links}
    assert floor_constraints
    assert all(dofs == (1,) and master not in rigid_slaves and slave not in rigid_slaves for master, slave, dofs in floor_constraints)


if __name__ == "__main__":
    raise SystemExit(main())
