"""测试 IFC 自动建模中的超宽墙轴切分。

功能：验证超宽墙轴会等分为不超过指定上限的相邻墙片，并正确转换楼层、洞口和世界坐标。
使用流程：在项目根目录运行 ``pytest tests/test_ifc_auto_builder_wall_split.py``。
输入：测试中构造的墙轴提取结果和最大墙宽。
输出：墙片宽度、局部几何、洞口裁剪和全局原点断言。
"""

import pytest

from single_building.ifc_auto_builder import IfcWallAxisExtraction, _split_wall_axis_extraction
from single_building.wall_auto_builder import OpeningInput, StoreyInput, WallInput, WallSegmentInput


def _make_wide_wall_extraction() -> IfcWallAxisExtraction:
    """构造一条包含局部退缩楼层和跨分界洞口的 12 m 墙轴。"""
    wall = WallInput(
        12000.0,
        250.0,
        (
            StoreyInput("L1", 0.0, 3000.0, 0.0, 12000.0),
            StoreyInput("L2", 3000.0, 6000.0, 1000.0, 11000.0),
        ),
        (
            OpeningInput("O1", "L1", 3500.0, 4500.0, 0.0, 2200.0, "STACK_1"),
            OpeningInput("O2", "L2", 9000.0, 10000.0, 3800.0, 5200.0, "STACK_2"),
        ),
    )
    return IfcWallAxisExtraction("WALL_AXIS_001", wall, (11, 12), (21,), (31,), ("G1",), (100.0, 200.0, 0.0), (250.0,), (1.0, 0.0, 0.0), (0.0, 1.0, 0.0))


def test_split_wall_axis_limits_width_and_transforms_local_geometry() -> None:
    """12 m 墙轴在 5 m 上限下应等分为三个 4 m 墙片。"""
    pieces = _split_wall_axis_extraction(_make_wide_wall_extraction(), maximum_wall_width_mm=5000.0, geometry_tolerance_mm=1.0)

    assert [piece.wall_axis_id for piece in pieces] == ["WALL_AXIS_001_PART_01", "WALL_AXIS_001_PART_02", "WALL_AXIS_001_PART_03"]
    assert [piece.wall.width_mm for piece in pieces] == pytest.approx([4000.0, 4000.0, 4000.0])
    assert all(piece.wall.width_mm <= 5000.0 for piece in pieces)
    assert [piece.local_origin_global_mm for piece in pieces] == [(100.0, 200.0, 0.0), (4100.0, 200.0, 0.0), (8100.0, 200.0, 0.0)]

    first_l2 = next(storey for storey in pieces[0].wall.storeys if storey.id == "L2")
    second_l2 = next(storey for storey in pieces[1].wall.storeys if storey.id == "L2")
    third_l2 = next(storey for storey in pieces[2].wall.storeys if storey.id == "L2")
    assert (first_l2.x_left_mm, first_l2.x_right_mm) == pytest.approx((1000.0, 4000.0))
    assert (second_l2.x_left_mm, second_l2.x_right_mm) == pytest.approx((0.0, 4000.0))
    assert (third_l2.x_left_mm, third_l2.x_right_mm) == pytest.approx((0.0, 3000.0))

    first_opening = next(opening for opening in pieces[0].wall.openings if opening.id == "O1")
    second_opening = next(opening for opening in pieces[1].wall.openings if opening.id == "O1")
    assert (first_opening.x_left_mm, first_opening.x_right_mm) == pytest.approx((3500.0, 4000.0))
    assert (second_opening.x_left_mm, second_opening.x_right_mm) == pytest.approx((0.0, 500.0))
    assert first_opening.stack_id == "STACK_1"
    assert second_opening.stack_id == "STACK_1"


def test_wall_axis_within_limit_is_not_split() -> None:
    """不超过上限的墙轴应保留原对象和原编号。"""
    extraction = _make_wide_wall_extraction()
    narrow_wall = WallInput(5000.0, extraction.wall.thickness_mm, extraction.wall.storeys, extraction.wall.openings)
    narrow_extraction = IfcWallAxisExtraction(extraction.wall_axis_id, narrow_wall, extraction.source_wall_ids, extraction.source_opening_ids, extraction.inferred_window_ids, extraction.inferred_geometry_opening_ids, extraction.local_origin_global_mm, extraction.source_thicknesses_mm, extraction.tangent_vector, extraction.normal_vector)

    assert _split_wall_axis_extraction(narrow_extraction, maximum_wall_width_mm=5000.0, geometry_tolerance_mm=1.0) == (narrow_extraction,)


def test_width_split_preserves_segment_thickness() -> None:
    """墙宽切分后，源墙段的实际厚度和局部位置应随墙片保留。"""
    from dataclasses import replace

    extraction = _make_wide_wall_extraction()
    segments = (WallSegmentInput("L1", 0.0, 6000.0, 500.0), WallSegmentInput("L1", 6000.0, 12000.0, 300.0), WallSegmentInput("L2", 1000.0, 11000.0, 200.0))
    extraction = replace(extraction, wall=replace(extraction.wall, segments=segments))
    pieces = _split_wall_axis_extraction(extraction, maximum_wall_width_mm=5000.0, geometry_tolerance_mm=1.0)
    middle_segments = [segment for segment in pieces[1].wall.segments if segment.storey_id == "L1"]
    assert [(segment.x_left_mm, segment.x_right_mm, segment.thickness_mm) for segment in middle_segments] == [(0.0, 2000.0, 500.0), (2000.0, 4000.0, 300.0)]
