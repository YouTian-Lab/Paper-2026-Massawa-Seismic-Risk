"""检查新 BIM 模型的楼层几何与楼面质量输入，不执行 OpenSees 分析。

流程：运行 pytest tests/test_bim_model_inputs.py。
输入：项目中的 Massawa Brick Masonry Building.ifc。
输出：楼层名称、层高、楼板面积及质量的断言。
"""

import pytest

from single_building.ifc_auto_builder import DEFAULT_IFC_PATH, DEFAULT_STRUCTURAL_STOREYS, build_ifc_building_layouts, extract_ifc_floor_areas, extract_ifc_storey_geometry
from single_building.ifc_pushover_analysis import FLOOR_LEVEL_BY_STOREY, FLOOR_SURFACE_MASS_KG_PER_M2, default_analysis_config


def test_bim_geometry_uses_actual_wall_heights() -> None:
    """新模型按墙体实际顶标高建模，而非沿用旧模型层高。"""
    geometry = extract_ifc_storey_geometry(DEFAULT_IFC_PATH)
    assert tuple(geometry) == DEFAULT_STRUCTURAL_STOREYS
    assert [top - bottom for bottom, top in geometry.values()] == pytest.approx([4600.0, 4200.0, 4000.0])
    assert geometry["Second floor"][1] == pytest.approx(12800.0)


def test_bim_floor_area_and_mass() -> None:
    """三块楼板分别提供墙顶楼面质量，不能统一沿用首块楼板面积。"""
    areas = extract_ifc_floor_areas(DEFAULT_IFC_PATH)
    assert areas["First floor"] == pytest.approx(344.526374752)
    assert areas["Second floor"] == pytest.approx(373.395069011)
    assert areas["Third floor"] == pytest.approx(373.395069011)
    config = default_analysis_config()
    assert config.ifc_path == DEFAULT_IFC_PATH
    assert config.output_dir.parent.name == "bim"
    assert tuple(config.floor_mass_by_storey_tonne) == DEFAULT_STRUCTURAL_STOREYS
    assert list(config.floor_mass_by_storey_tonne.values()) == pytest.approx([areas[level] * FLOOR_SURFACE_MASS_KG_PER_M2 / 1000.0 for level in FLOOR_LEVEL_BY_STOREY.values()])


def test_bim_floor_area_override(monkeypatch: pytest.MonkeyPatch) -> None:
    """人工覆盖仅改变指定墙体楼层对应的楼面面积。

    参数：
        monkeypatch：临时设置面积覆盖值，测试结束后恢复。
    """
    monkeypatch.setattr("single_building.ifc_pushover_analysis.FLOOR_AREA_BY_STOREY_M2", {"Second floor": 320.0})
    config = default_analysis_config()
    assert config.floor_mass_by_storey_tonne["Second floor"] == pytest.approx(320.0 * FLOOR_SURFACE_MASS_KG_PER_M2 / 1000.0)
    assert config.floor_mass_by_storey_tonne["First floor"] == pytest.approx(373.395069011 * FLOOR_SURFACE_MASS_KG_PER_M2 / 1000.0)


def test_facade_layouts_share_building_storey_interfaces() -> None:
    """墙顶因楼板厚度降低时，南、西单墙仍应采用整栋模型的连续楼层界面。"""
    geometry = extract_ifc_storey_geometry(DEFAULT_IFC_PATH)
    model = build_ifc_building_layouts(DEFAULT_IFC_PATH, facades=("west", "south"))
    assert len(model.facades["south"].source_wall_ids) == 9
    assert len(model.facades["west"].source_wall_ids) == 9
    assert {round(pier.thickness_mm) for pier in model.layouts["south"].piers} == {400, 500}
    assert {round(pier.thickness_mm) for pier in model.layouts["west"].piers} == {300, 400, 500}
    for extraction in model.facades.values():
        for storey in extraction.wall.storeys:
            assert (storey.z_bottom_mm, storey.z_top_mm) == pytest.approx(geometry[storey.id])
        for lower, upper in zip(extraction.wall.storeys, extraction.wall.storeys[1:]):
            assert lower.z_top_mm == pytest.approx(upper.z_bottom_mm)
    assert all(layout.piers for layout in model.layouts.values())
