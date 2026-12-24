"""测试 IFC 三维模型的质量、重力荷载计算和往复加载制度。

功能：验证墙体净面积、Y 向往复目标序列，以及重力端力向 pier 轴压力的转换。
使用流程：在项目根目录运行 ``pytest tests/test_ifc_analysis.py``。
输入：测试中构造的单层矩形墙体、洞口和屋顶高度。
输出：墙体净面积、往复目标序列及 pier 初始轴力断言。
"""

from types import SimpleNamespace

import pytest

from single_building.ifc_pushover_analysis import _storey_net_wall_area_mm2, build_y_cyclic_targets, distribute_pier_axial_forces_with_uniform_storey_stress, extract_gravity_pier_axial_forces_N
from single_building.wall_auto_builder import OpeningInput, StoreyInput, WallInput


def test_storey_net_wall_area_deducts_union_of_openings() -> None:
    """净墙面积应扣除洞口并避免对重叠范围重复扣减。"""
    storey = StoreyInput("L1", 0.0, 3000.0)
    wall = WallInput(
        5000.0,
        250.0,
        (storey,),
        (
            OpeningInput("O1", "L1", 1000.0, 2000.0, 1000.0, 2000.0),
            OpeningInput("O2", "L1", 1500.0, 2500.0, 1000.0, 2000.0),
        ),
    )

    gross_area_mm2 = 5000.0 * 3000.0
    opening_union_area_mm2 = 1500.0 * 1000.0
    assert _storey_net_wall_area_mm2(wall, storey) == pytest.approx(gross_area_mm2 - opening_union_area_mm2)


def test_build_y_cyclic_targets_creates_reduced_seven_cycle_protocol() -> None:
    """缩减加载制度应生成 7 个完整循环和 28 个顺序目标点。"""
    protocol = ((0.0005, 1), (0.0020, 1), (0.0050, 2), (0.0100, 2), (0.0150, 1))
    targets = build_y_cyclic_targets(8800.0, protocol)

    assert len(targets) == 28
    assert [target.displacement_mm for target in targets[:4]] == pytest.approx([4.4, 0.0, -4.4, 0.0])
    assert [target.displacement_mm for target in targets[-4:]] == pytest.approx([132.0, 0.0, -132.0, 0.0])
    assert targets[0].branch == "positive_peak"
    assert targets[-1].branch == "negative_zero"
    assert [target.target_index for target in targets] == list(range(1, 29))


def test_extract_gravity_pier_axial_forces_projects_vertical_end_forces(monkeypatch: pytest.MonkeyPatch) -> None:
    """重力端力沿 pier 轴线投影后应得到正值轴压力。"""
    model = SimpleNamespace(wall_models={"wall-1": SimpleNamespace(pier_element_tags={"pier-1": 101})})
    monkeypatch.setattr("single_building.ifc_pushover_analysis.ops.eleNodes", lambda element_tag: (1, 2))
    monkeypatch.setattr("single_building.ifc_pushover_analysis.ops.nodeCoord", lambda node_tag: (0.0, 0.0, 0.0) if node_tag == 1 else (0.0, 0.0, 3000.0))
    monkeypatch.setattr("single_building.ifc_pushover_analysis.ops.eleForce", lambda element_tag: (0.0, 0.0, 120000.0, 0.0, 0.0, 0.0, 0.0, 0.0, -120000.0, 0.0, 0.0, 0.0))

    axial_forces_N = extract_gravity_pier_axial_forces_N(model)

    assert axial_forces_N[("wall-1", "pier-1")] == pytest.approx(120000.0)


def test_distribute_pier_axial_forces_keeps_storey_total_and_uniform_stress() -> None:
    """同层 pier 应按截面面积分担该层总轴压力，得到相同平均压应力。"""
    wall_1 = SimpleNamespace(layout=SimpleNamespace(wall=SimpleNamespace(thickness_mm=200.0), piers=(SimpleNamespace(id="P1", storey_id="L1", width_mm=1000.0),)))
    wall_2 = SimpleNamespace(layout=SimpleNamespace(wall=SimpleNamespace(thickness_mm=300.0), piers=(SimpleNamespace(id="P2", storey_id="L1", width_mm=2000.0),)))
    model = SimpleNamespace(wall_models={"W1": wall_1, "W2": wall_2})
    gravity_forces_N = {("W1", "P1"): 30000.0, ("W2", "P2"): 50000.0}

    distributed = distribute_pier_axial_forces_with_uniform_storey_stress(model, gravity_forces_N)

    assert sum(distributed.values()) == pytest.approx(80000.0)
    assert distributed[("W1", "P1")] / (1000.0 * 200.0) == pytest.approx(distributed[("W2", "P2")] / (2000.0 * 300.0))
