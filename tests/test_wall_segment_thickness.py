"""验证分段墙体的厚度、空隙、串并联连接与净体积，不执行结构分析。

流程：运行 pytest tests/test_wall_segment_thickness.py。
输入：人工构造的不同厚度墙段、楼层和洞口。
输出：宏构件几何、材料厚度、连接节点及质量体积断言。
"""

import pytest
from types import SimpleNamespace

import single_building.wall_auto_builder as builder
from single_building.ifc_pushover_analysis import _storey_net_wall_area_mm2, _storey_net_wall_volume_mm3, distribute_pier_axial_forces_with_uniform_storey_stress
from single_building.wall_auto_builder import MasonryModelParameters, OpeningInput, StoreyInput, WallInput, WallSegmentInput, build_wall_macro_layout, build_wall_opensees_model, storey_wall_segments


def test_segment_gap_is_not_filled_or_rigidly_bridged() -> None:
    """实体间隙不生成 pier，也不连接两侧墙段的刚性区域。"""
    wall = WallInput(6000.0, 500.0, (StoreyInput("L1", 0.0, 3000.0), StoreyInput("L2", 3000.0, 6000.0)), (), tuple(WallSegmentInput(level, left, right, thickness) for level in ("L1", "L2") for left, right, thickness in ((0.0, 2000.0, 500.0), (3000.0, 6000.0, 300.0))))
    layout = build_wall_macro_layout(wall)
    assert len(layout.piers) == 4
    assert not any(pier.x_left_mm < 3000.0 and pier.x_right_mm > 2000.0 for pier in layout.piers)
    assert not any(region.x_left_mm < 2000.0 and region.x_right_mm > 3000.0 for region in layout.rigid_regions)
    assert _storey_net_wall_area_mm2(wall, wall.storeys[0]) == pytest.approx(5000.0 * 3000.0)


def test_thickness_change_splits_solid_pier_into_parallel_parts() -> None:
    """连续实心墙的厚度变化处产生并联 pier，上下端分别刚接。"""
    wall = WallInput(6000.0, 400.0, (StoreyInput("L1", 0.0, 3000.0),), (), (WallSegmentInput("L1", 0.0, 3000.0, 500.0), WallSegmentInput("L1", 3000.0, 6000.0, 300.0)))
    layout = build_wall_macro_layout(wall)
    assert [pier.thickness_mm for pier in layout.piers] == [500.0, 300.0]
    assert len({pier.partition_group_id for pier in layout.piers}) == 1
    transfers = [region for region in layout.rigid_regions if region.kind == "interface_transfer"]
    assert {region.z_bottom_mm for region in transfers} == {0.0, 3000.0}


def test_spandrel_crossing_storeys_uses_section_area_equivalent_thickness() -> None:
    """跨层 spandrel 的上下半截分别为 500/300 mm 时，面积等效厚度为 400 mm。"""
    wall = WallInput(6000.0, 500.0, (StoreyInput("L1", 0.0, 3000.0), StoreyInput("L2", 3000.0, 6000.0)), (OpeningInput("O1", "L1", 2000.0, 4000.0, 0.0, 2200.0), OpeningInput("O2", "L2", 2000.0, 4000.0, 3800.0, 5200.0)), (WallSegmentInput("L1", 0.0, 6000.0, 500.0), WallSegmentInput("L2", 0.0, 6000.0, 300.0)))
    layout = build_wall_macro_layout(wall)
    paired = next(beam for beam in layout.spandrels if beam.match_kind == "paired")
    assert paired.thickness_mm == pytest.approx(400.0)
    assert {pier.thickness_mm for pier in layout.piers if pier.storey_id == "L2"} == {300.0}


def test_spandrel_thickness_parts_share_node_and_materials_receive_actual_thickness(monkeypatch: pytest.MonkeyPatch) -> None:
    """变厚度梁段串联共用端节点；构件创建接收各自厚度而非墙体默认厚度。

    参数：
        monkeypatch：记录构件创建参数，仍调用真实建模函数，不执行求解。
    """
    wall = WallInput(6000.0, 400.0, (StoreyInput("L1", 0.0, 3000.0),), (OpeningInput("O1", "L1", 1000.0, 5000.0, 1000.0, 2000.0),), (WallSegmentInput("L1", 0.0, 3000.0, 500.0), WallSegmentInput("L1", 3000.0, 6000.0, 300.0)))
    layout = build_wall_macro_layout(wall)
    original_pier, original_beam = builder.create_pier_coupled_element, builder.create_spandrel_coupled_element
    pier_thicknesses, beam_thicknesses = [], []

    def capture_pier(*args, **kwargs):
        """args 为构件位置参数，kwargs 为标签和材料开关；记录实际 pier 厚度。"""
        pier_thicknesses.append(args[8])
        return original_pier(*args, **kwargs)

    def capture_beam(*args, **kwargs):
        """args 为构件位置参数，kwargs 为标签和材料开关；记录实际 spandrel 厚度。"""
        beam_thicknesses.append(args[7])
        return original_beam(*args, **kwargs)

    monkeypatch.setattr(builder, "create_pier_coupled_element", capture_pier)
    monkeypatch.setattr(builder, "create_spandrel_coupled_element", capture_beam)
    model = build_wall_opensees_model(layout, MasonryModelParameters(1400.0, 470.0, 3.2, 0.07, 0.10, 65.0, 250.0, 0.20, axial_force_interaction=False), for_print_model_json=True)
    assert pier_thicknesses == [500.0, 300.0]
    assert beam_thicknesses == [500.0, 300.0]
    splice_node = model.node_tags[(3000.0, 2500.0)]
    assert all(splice_node not in pair for pair in model.rigid_links)
    assert layout.spandrels[0].x_right_mm == layout.spandrels[1].x_left_mm


def test_net_volume_uses_segment_thickness_and_deducts_openings() -> None:
    """净墙体体积逐段积分，而非用中位厚度乘总面积。"""
    wall = WallInput(6000.0, 100.0, (StoreyInput("L1", 0.0, 3000.0),), (OpeningInput("O1", "L1", 2000.0, 4000.0, 1000.0, 2000.0),), (WallSegmentInput("L1", 0.0, 3000.0, 500.0), WallSegmentInput("L1", 3000.0, 6000.0, 300.0)))
    assert _storey_net_wall_volume_mm3(wall, wall.storeys[0]) == pytest.approx(6.4e9)


def test_projected_overlap_is_not_counted_twice() -> None:
    """墙段投影重叠时采用最大厚度一次计入，不叠加两段厚度。"""
    wall = WallInput(6000.0, 100.0, (StoreyInput("L1", 0.0, 3000.0),), (), (WallSegmentInput("L1", 0.0, 4000.0, 500.0), WallSegmentInput("L1", 3000.0, 6000.0, 300.0)))
    segments = storey_wall_segments(wall, wall.storeys[0])
    assert [(segment.x_left_mm, segment.x_right_mm, segment.thickness_mm) for segment in segments] == [(0.0, 4000.0, 500.0), (4000.0, 6000.0, 300.0)]
    assert _storey_net_wall_volume_mm3(wall, wall.storeys[0]) == pytest.approx((4000.0 * 500.0 + 2000.0 * 300.0) * 3000.0)


def test_uniform_stress_distribution_uses_each_pier_thickness() -> None:
    """同层两肢宽度相同、厚度为 500/300 mm 时，初始轴压力应按 5:3 分配。"""
    wall = WallInput(6000.0, 100.0, (StoreyInput("L1", 0.0, 3000.0),), (), (WallSegmentInput("L1", 0.0, 3000.0, 500.0), WallSegmentInput("L1", 3000.0, 6000.0, 300.0)))
    layout = build_wall_macro_layout(wall)
    model = SimpleNamespace(wall_models={"W": SimpleNamespace(layout=layout)})
    forces = distribute_pier_axial_forces_with_uniform_storey_stress(model, {("W", layout.piers[0].id): 20000.0, ("W", layout.piers[1].id): 80000.0})
    assert list(forces.values()) == pytest.approx([62500.0, 37500.0])
