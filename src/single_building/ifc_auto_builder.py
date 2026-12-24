"""从 IFC 自动提取建筑主立面，并生成砌体墙宏观模型。

功能：读取 IFC 世界坐标几何，可提取四个主立面，也可按墙轴方向、中心线位置和跨层连通性识别全部外墙与内墙；将正式洞口及缺少宿主关系的窗投影为矩形，对超宽墙轴分段后调用墙体自动划分与 OpenSees 建模函数。
使用流程：调用 ``extract_ifc_facade_wall`` 检查单个立面；调用 ``build_ifc_all_walls_layouts`` 检查全部墙轴分组；直接运行本文件可对项目内 Massawa IFC 的全部墙体建立三维模型并打印摘要。
输入：IFC 文件路径、立面方向、参与建模的楼层名称及墙体/材料参数。
输出：带 IFC 来源索引的 ``IfcFacadeExtraction``、单立面 OpenSees 模型或 ``IfcBuildingMacroModel``。
单位：IfcOpenShell 世界坐标由 m 转换为 mm；OpenSees 模型采用 N-mm-MPa。
"""

from __future__ import annotations

from dataclasses import dataclass
from math import ceil, sin, radians
from pathlib import Path
from statistics import median
from typing import Literal
import warnings

import ifcopenshell
import ifcopenshell.geom
from ifcopenshell.util.placement import get_local_placement
from ifcopenshell.util.element import get_type
import numpy as np
from shapely.geometry import Polygon, box
from shapely.ops import unary_union

import openseespy.opensees as ops

from single_building.wall_auto_builder import MasonryModelParameters, OpeningInput, StoreyInput, WallInput, WallSegmentInput, WallMacroLayout, WallOpenSeesModel, WallPlane3D, build_wall_macro_layout, build_wall_opensees_model


FacadeName = Literal["south", "west", "north", "east"]
DEFAULT_IFC_PATH = Path(__file__).resolve().parents[2] / "data" / "Ar. Tesfai  - YT BIM and OpenSees modeling" / "Massawa Brick Masonry Building.ifc"
DEFAULT_STRUCTURAL_STOREYS = ("Ground", "First floor", "Second floor")
RETROFIT_WALL_TYPE_PREFIX = "RETROFIT_RC"  # 独立混凝土加固层不能作为原砌体墙提取。
# IFC 可能遗漏门窗洞口；限制单个建模墙片宽度可避免生成不现实的超宽整片墙。
DEFAULT_MAXIMUM_WALL_WIDTH_MM = 50000.0
DEFAULT_MODEL_REVISION = "wall-segments-v1"  # 厚度与实体范围建模改变时更新，用于使旧 IDA 响应缓存失效。


def extract_ifc_floor_areas(ifc_path: str | Path) -> dict[str, float]:
    """按 IFC 楼板所属标高计算水平投影净面积；同层楼板合并以避免面积重复。

    参数：
        ifc_path：待读取的 IFC 文件路径。
    输出：楼板所属标高名称与净面积（m²）的映射，保留楼梯井等贯穿洞口。
    """
    ifc_file = ifcopenshell.open(str(ifc_path))
    settings = ifcopenshell.geom.settings()
    settings.set(settings.USE_WORLD_COORDS, True)
    polygons_by_level: dict[str, list[Polygon]] = {}
    for slab in ifc_file.by_type("IfcSlab"):
        level_name = _wall_storey_name(slab)
        shape = ifcopenshell.geom.create_shape(settings, slab)
        vertices = np.asarray(shape.geometry.verts).reshape(-1, 3)
        faces = np.asarray(shape.geometry.faces).reshape(-1, 3)
        polygons = [Polygon(vertices[face, :2]) for face in faces]
        polygons_by_level.setdefault(level_name, []).extend(polygon for polygon in polygons if polygon.area > 1.0e-8)
    return {name: float(unary_union(polygons).area) for name, polygons in polygons_by_level.items()}


def extract_ifc_storey_geometry(ifc_path: str | Path, storey_names: tuple[str, ...] = DEFAULT_STRUCTURAL_STOREYS) -> dict[str, tuple[float, float]]:
    """读取墙体实际底、顶标高，供标定与逐层响应换算使用。

    参数：
        ifc_path：待读取的 IFC 文件路径。
        storey_names：从低到高排列的墙体楼层名称。
    输出：各层墙体底、顶标高（mm），采用与宏模型相同的中位数界面。
    """
    ifc_file = ifcopenshell.open(str(ifc_path))
    settings = ifcopenshell.geom.settings()
    settings.set(settings.USE_WORLD_COORDS, True)
    geometries = _collect_axis_wall_geometries(ifc_file, settings, storey_names)
    return _storey_geometry_from_walls(geometries, storey_names)


def _storey_geometry_from_walls(geometries: tuple[_AxisWallGeometry | _WallGeometry, ...], storey_names: tuple[str, ...]) -> dict[str, tuple[float, float]]:
    """统一墙体楼层界面。

    参数：
        geometries：墙体世界坐标几何。
        storey_names：由低到高的结构楼层名称。
    """
    elevations = {name: (float(median(w.z_bottom_mm for w in geometries if w.storey_name == name)), float(median(w.z_top_mm for w in geometries if w.storey_name == name))) for name in storey_names}
    for lower, upper in zip(storey_names, storey_names[1:]):
        interface = float(median([w.z_top_mm for w in geometries if w.storey_name == lower] + [w.z_bottom_mm for w in geometries if w.storey_name == upper]))
        elevations[lower] = (elevations[lower][0], interface)
        elevations[upper] = (interface, elevations[upper][1])
    return elevations


@dataclass(frozen=True)
class IfcFacadeExtraction:
    """保存一个 IFC 主立面的墙体输入及其来源信息。"""

    facade: FacadeName
    wall: WallInput
    source_wall_ids: tuple[int, ...]
    source_opening_ids: tuple[int, ...]
    inferred_window_ids: tuple[int, ...]
    inferred_geometry_opening_ids: tuple[str, ...]
    local_origin_global_mm: tuple[float, float, float]
    source_thicknesses_mm: tuple[float, ...]


@dataclass(frozen=True)
class IfcFacadeModel:
    """汇总一个 IFC 立面的提取结果、宏观划分和 OpenSees 模型。"""

    extraction: IfcFacadeExtraction
    layout: WallMacroLayout
    opensees_model: WallOpenSeesModel


@dataclass(frozen=True)
class IfcBuildingMacroModel:
    """保存整栋建筑各主立面的宏观几何模型。"""

    ifc_path: Path
    facades: dict[FacadeName, IfcFacadeExtraction]
    layouts: dict[FacadeName, WallMacroLayout]


@dataclass(frozen=True)
class IfcBuildingOpenSeesModel:
    """保存四个主立面装配后的三维 OpenSees 模型索引。"""

    macro_model: IfcBuildingMacroModel
    wall_models: dict[FacadeName, WallOpenSeesModel]
    wall_planes: dict[FacadeName, WallPlane3D]
    diaphragm_master_node_tags: dict[str, int]
    diaphragm_slave_node_tags: dict[str, tuple[int, ...]]
    base_node_tags: tuple[int, ...]


@dataclass(frozen=True)
class IfcWallAxisExtraction:
    """保存一条墙轴上的跨层墙片、洞口及三维方向。"""

    wall_axis_id: str
    wall: WallInput
    source_wall_ids: tuple[int, ...]
    source_opening_ids: tuple[int, ...]
    inferred_window_ids: tuple[int, ...]
    inferred_geometry_opening_ids: tuple[str, ...]
    local_origin_global_mm: tuple[float, float, float]
    source_thicknesses_mm: tuple[float, ...]
    tangent_vector: tuple[float, float, float]
    normal_vector: tuple[float, float, float]


@dataclass(frozen=True)
class IfcAllWallsMacroModel:
    """保存 IFC 中按墙轴分组后的全部墙片宏观几何模型。"""

    ifc_path: Path
    walls: dict[str, IfcWallAxisExtraction]
    layouts: dict[str, WallMacroLayout]


@dataclass(frozen=True)
class IfcAllWallsOpenSeesModel:
    """保存 IFC 全部墙片装配后的三维 OpenSees 模型索引。"""

    macro_model: IfcAllWallsMacroModel
    wall_models: dict[str, WallOpenSeesModel]
    wall_planes: dict[str, WallPlane3D]
    diaphragm_master_node_tags: dict[str, int]
    diaphragm_slave_node_tags: dict[str, tuple[int, ...]]
    base_node_tags: tuple[int, ...]


@dataclass(frozen=True)
class _WallGeometry:
    """保存 IFC 墙体计算选择所需的世界坐标包围盒。"""

    entity: object
    storey_name: str
    minimum_mm: tuple[float, float, float]
    maximum_mm: tuple[float, float, float]

    @property
    def z_bottom_mm(self) -> float:
        """返回墙底标高，供单墙与整栋模型统一楼层界面。"""
        return self.minimum_mm[2]

    @property
    def z_top_mm(self) -> float:
        """返回墙顶标高，供单墙与整栋模型统一楼层界面。"""
        return self.maximum_mm[2]


@dataclass(frozen=True)
class _AxisWallGeometry:
    """保存单个 IfcWall 在自身墙轴坐标下的几何范围。"""

    entity: object
    storey_name: str
    vertices_mm: tuple[tuple[float, float, float], ...]
    tangent_vector: tuple[float, float]
    normal_vector: tuple[float, float]
    tangent_min_mm: float
    tangent_max_mm: float
    normal_center_mm: float
    thickness_mm: float
    z_bottom_mm: float
    z_top_mm: float


def _entity_bounds_mm(settings: ifcopenshell.geom.settings, entity: object) -> tuple[np.ndarray, np.ndarray]:
    """取得 IFC 构件的世界坐标包围盒，并统一转换为 mm。

    参数：
        settings：已经启用世界坐标的 IfcOpenShell 几何设置。
        entity：需要计算几何的 IFC 实体。
    """
    shape = ifcopenshell.geom.create_shape(settings, entity)
    vertices_mm = np.asarray(shape.geometry.verts, dtype=float).reshape(-1, 3) * 1000.0
    return vertices_mm.min(axis=0), vertices_mm.max(axis=0)


def _wall_storey_name(wall: object) -> str:
    """读取墙体所属空间容器的楼层名称。

    参数：
        wall：目标 IfcWall 实体。
    """
    return next((relation.RelatingStructure.Name or "" for relation in wall.ContainedInStructure if relation.RelatingStructure.is_a("IfcBuildingStorey")), "")


def is_retrofit_wall(wall: object) -> bool:
    """按 IFC 类型名称识别独立加固层。

    参数：
        wall：待识别的 IFC 墙实体，优先读取关联类型，缺失时读取 ObjectType。
    """
    wall_type = get_type(wall)
    name = (wall_type.Name if wall_type else wall.ObjectType) or ""
    return any(part.strip().upper().startswith(RETROFIT_WALL_TYPE_PREFIX) for part in name.split(":"))


def _collect_wall_geometries(ifc_file: object, settings: ifcopenshell.geom.settings, storey_names: tuple[str, ...]) -> tuple[_WallGeometry, ...]:
    """收集指定楼层全部墙体的世界坐标包围盒。

    参数：
        ifc_file：已经打开的 IFC 文件。
        settings：IfcOpenShell 几何设置。
        storey_names：参与结构建模的楼层名称。
    """
    geometries: list[_WallGeometry] = []
    for wall in ifc_file.by_type("IfcWall"):
        if is_retrofit_wall(wall):
            continue
        storey_name = _wall_storey_name(wall)
        if storey_name not in storey_names:
            continue
        minimum_mm, maximum_mm = _entity_bounds_mm(settings, wall)
        geometries.append(_WallGeometry(wall, storey_name, tuple(minimum_mm), tuple(maximum_mm)))
    return tuple(geometries)


def _collect_axis_wall_geometries(ifc_file: object, settings: ifcopenshell.geom.settings, storey_names: tuple[str, ...]) -> tuple[_AxisWallGeometry, ...]:
    """读取全部指定楼层墙体，并转换到各自的墙轴坐标。

    参数：
        ifc_file：已经打开的 IFC 文件。
        settings：已经启用世界坐标的 IfcOpenShell 几何设置。
        storey_names：参与建模的楼层名称。
    """
    geometries: list[_AxisWallGeometry] = []
    for wall in ifc_file.by_type("IfcWall"):
        if is_retrofit_wall(wall):
            continue
        storey_name = _wall_storey_name(wall)
        if storey_name not in storey_names:
            continue
        shape = ifcopenshell.geom.create_shape(settings, wall)
        vertices_mm_array = np.asarray(shape.geometry.verts, dtype=float).reshape(-1, 3) * 1000.0
        placement = get_local_placement(wall.ObjectPlacement)
        tangent = np.asarray(placement[:2, 0], dtype=float)
        tangent /= np.linalg.norm(tangent)
        if tangent[0] < -1.0e-9 or (abs(tangent[0]) <= 1.0e-9 and tangent[1] < 0.0):
            tangent *= -1.0
        normal = np.asarray((-tangent[1], tangent[0]), dtype=float)
        tangent_coordinates = vertices_mm_array[:, :2] @ tangent
        normal_coordinates = vertices_mm_array[:, :2] @ normal
        geometries.append(_AxisWallGeometry(wall, storey_name, tuple(tuple(float(value) for value in vertex) for vertex in vertices_mm_array), tuple(float(value) for value in tangent), tuple(float(value) for value in normal), float(tangent_coordinates.min()), float(tangent_coordinates.max()), float(0.5 * (normal_coordinates.min() + normal_coordinates.max())), float(normal_coordinates.max() - normal_coordinates.min()), float(vertices_mm_array[:, 2].min()), float(vertices_mm_array[:, 2].max())))
    return tuple(geometries)


def _axis_interval_on_tangent(geometry: _AxisWallGeometry, tangent: np.ndarray) -> tuple[float, float]:
    """把墙段端点投影到给定墙轴方向。

    参数：
        geometry：单个墙段几何。
        tangent：目标墙轴单位切向量。
    """
    vertices_xy = np.asarray(geometry.vertices_mm, dtype=float)[:, :2]
    coordinates = vertices_xy @ tangent
    return float(coordinates.min()), float(coordinates.max())


def _group_walls_by_axis(geometries: tuple[_AxisWallGeometry, ...], storey_names: tuple[str, ...], *, angle_tolerance_degrees: float, axis_tolerance_mm: float, connection_tolerance_mm: float) -> tuple[tuple[_AxisWallGeometry, ...], ...]:
    """按方向、轴线位置和跨层水平连通性把 IfcWall 组成墙片。

    参数：
        geometries：全部单墙几何。
        storey_names：人工确认顺序的楼层名称。
        angle_tolerance_degrees：两墙视为平行的方向角容差。
        axis_tolerance_mm：两墙视为同轴的中心线距离容差。
        connection_tolerance_mm：同层相邻墙段允许的端点间隙。
    """
    storey_index = {name: index for index, name in enumerate(storey_names)}
    adjacency = {index: set() for index in range(len(geometries))}
    direction_tolerance = sin(radians(angle_tolerance_degrees))
    for first_index, first in enumerate(geometries):
        first_tangent = np.asarray(first.tangent_vector)
        first_normal = np.asarray(first.normal_vector)
        first_center = first_tangent * (0.5 * (first.tangent_min_mm + first.tangent_max_mm)) + first_normal * first.normal_center_mm
        for second_index in range(first_index + 1, len(geometries)):
            second = geometries[second_index]
            if abs(storey_index[first.storey_name] - storey_index[second.storey_name]) > 1:
                continue
            second_tangent = np.asarray(second.tangent_vector)
            direction_cross = first_tangent[0] * second_tangent[1] - first_tangent[1] * second_tangent[0]
            if abs(float(direction_cross)) > direction_tolerance:
                continue
            second_normal = np.asarray(second.normal_vector)
            second_center = second_tangent * (0.5 * (second.tangent_min_mm + second.tangent_max_mm)) + second_normal * second.normal_center_mm
            if abs(float((second_center - first_center) @ first_normal)) > axis_tolerance_mm:
                continue
            first_left, first_right = _axis_interval_on_tangent(first, first_tangent)
            second_left, second_right = _axis_interval_on_tangent(second, first_tangent)
            overlap_mm = min(first_right, second_right) - max(first_left, second_left)
            same_storey = first.storey_name == second.storey_name
            if (same_storey and overlap_mm >= -connection_tolerance_mm) or (not same_storey and overlap_mm >= connection_tolerance_mm):
                adjacency[first_index].add(second_index)
                adjacency[second_index].add(first_index)

    groups: list[tuple[_AxisWallGeometry, ...]] = []
    unvisited = set(adjacency)
    while unvisited:
        seed = min(unvisited)
        component: set[int] = set()
        pending = [seed]
        while pending:
            current = pending.pop()
            if current in component:
                continue
            component.add(current)
            pending.extend(adjacency[current] - component)
        unvisited -= component
        groups.append(tuple(geometries[index] for index in sorted(component)))
    return tuple(groups)


def _facade_axes(facade: FacadeName) -> tuple[int, int, bool]:
    """返回立面的墙内轴、墙外轴和是否取墙外轴最大值。

    参数：
        facade：南、西、北或东立面。
    """
    if facade == "south":
        return 0, 1, False
    if facade == "west":
        return 1, 0, False
    if facade == "north":
        return 0, 1, True
    if facade == "east":
        return 1, 0, True
    raise ValueError(f"不支持的立面方向：{facade}")


def _select_principal_walls(geometries: tuple[_WallGeometry, ...], facade: FacadeName, storey_names: tuple[str, ...], facade_tolerance_mm: float) -> tuple[_WallGeometry, ...]:
    """在每层提取靠建筑外缘的全部同向墙段，允许退进后投影到同一墙面。

    参数：
        geometries：指定楼层的全部墙体几何。
        facade：目标立面方向。
        storey_names：参与建模并决定输出顺序的楼层名称。
        facade_tolerance_mm：墙外表面距建筑最外缘的允许距离。
    """
    in_plane_axis, outward_axis, use_maximum = _facade_axes(facade)
    oriented = tuple(geometry for geometry in geometries if geometry.maximum_mm[in_plane_axis] - geometry.minimum_mm[in_plane_axis] >= 3.0 * (geometry.maximum_mm[outward_axis] - geometry.minimum_mm[outward_axis]))
    if not oriented:
        raise ValueError(f"IFC 中没有识别到 {facade} 方向墙体")
    extreme_mm = max(geometry.maximum_mm[outward_axis] for geometry in oriented) if use_maximum else min(geometry.minimum_mm[outward_axis] for geometry in oriented)
    selected: list[_WallGeometry] = []
    for storey_name in storey_names:
        candidates = [geometry for geometry in oriented if geometry.storey_name == storey_name and ((extreme_mm - geometry.maximum_mm[outward_axis]) if use_maximum else (geometry.minimum_mm[outward_axis] - extreme_mm)) <= facade_tolerance_mm]
        if not candidates:
            raise ValueError(f"楼层 {storey_name} 没有识别到 {facade} 主墙面")
        selected.extend(sorted(candidates, key=lambda geometry: (geometry.minimum_mm[in_plane_axis], geometry.entity.id())))
    return tuple(selected)


def _merge_overlapping_openings(openings: list[OpeningInput], tolerance_mm: float) -> tuple[OpeningInput, ...]:
    """合并同层水平投影重叠的 IFC 洞口包围盒。

    参数：
        openings：同一立面已投影的全部矩形洞口。
        tolerance_mm：判断水平重叠的几何容差。
    """
    merged: list[OpeningInput] = []
    for opening in sorted(openings, key=lambda item: (item.storey_id, item.x_left_mm)):
        previous = merged[-1] if merged else None
        if previous is None or previous.storey_id != opening.storey_id or opening.x_left_mm >= previous.x_right_mm - tolerance_mm:
            merged.append(opening)
            continue
        merged[-1] = OpeningInput(f"{previous.id}_{opening.id}", previous.storey_id, min(previous.x_left_mm, opening.x_left_mm), max(previous.x_right_mm, opening.x_right_mm), min(previous.z_bottom_mm, opening.z_bottom_mm), max(previous.z_top_mm, opening.z_top_mm))
    return tuple(merged)


def approximate_opening_as_rectangle(opening_id: str, storey_id: str, x_coordinates_mm: tuple[float, ...], z_coordinates_mm: tuple[float, ...]) -> OpeningInput:
    """用洞口轮廓在墙面内的最小包围矩形近似任意形状洞口。

    参数：
        opening_id：输出矩形洞口 id。
        storey_id：已经人工或按 IFC 容器确定的所属楼层 id。
        x_coordinates_mm：洞口轮廓点的全部墙面内水平坐标。
        z_coordinates_mm：洞口轮廓点的全部竖向坐标。
    """
    if not x_coordinates_mm or not z_coordinates_mm:
        raise ValueError("洞口轮廓坐标不能为空")
    return OpeningInput(opening_id, storey_id, float(min(x_coordinates_mm)), float(max(x_coordinates_mm)), float(min(z_coordinates_mm)), float(max(z_coordinates_mm)))


def _opening_overlap_ratio(first: OpeningInput, second: OpeningInput) -> float:
    """计算两个矩形洞口重叠面积相对于较小洞口面积的比例。

    参数：
        first：第一个矩形洞口。
        second：第二个矩形洞口。
    """
    if first.storey_id != second.storey_id:
        return 0.0
    overlap_width_mm = max(0.0, min(first.x_right_mm, second.x_right_mm) - max(first.x_left_mm, second.x_left_mm))
    overlap_height_mm = max(0.0, min(first.z_top_mm, second.z_top_mm) - max(first.z_bottom_mm, second.z_bottom_mm))
    first_area_mm2 = (first.x_right_mm - first.x_left_mm) * (first.z_top_mm - first.z_bottom_mm)
    second_area_mm2 = (second.x_right_mm - second.x_left_mm) * (second.z_top_mm - second.z_bottom_mm)
    return overlap_width_mm * overlap_height_mm / min(first_area_mm2, second_area_mm2)


def _infer_wall_geometry_openings(settings: ifcopenshell.geom.settings, selected_walls: tuple[_WallGeometry, ...], storeys: tuple[StoreyInput, ...], in_plane_axis: int, local_minimum_mm: float, wall_width_mm: float, existing_openings: list[OpeningInput], geometry_tolerance_mm: float) -> tuple[list[OpeningInput], list[str]]:
    """从墙体三角网格投影的实体补集中识别没有 IFC 关系的内部洞口。

    参数：
        settings：IfcOpenShell 世界坐标几何设置。
        selected_walls：目标立面逐层选中的主墙。
        storeys：目标立面的楼层竖向范围。
        in_plane_axis：墙面内水平坐标轴索引。
        local_minimum_mm：墙面局部水平坐标原点。
        wall_width_mm：墙面总宽度。
        existing_openings：已经由正式 IFC 关系提取的洞口。
        geometry_tolerance_mm：几何相交和边界判断容差。
    """
    inferred_openings: list[OpeningInput] = []
    inferred_ids: list[str] = []
    storey_by_id = {storey.id: storey for storey in storeys}
    for wall_geometry in selected_walls:
        storey = storey_by_id[wall_geometry.storey_name]
        shape = ifcopenshell.geom.create_shape(settings, wall_geometry.entity)
        vertices_mm = np.asarray(shape.geometry.verts, dtype=float).reshape(-1, 3) * 1000.0
        faces = np.asarray(shape.geometry.faces, dtype=int).reshape(-1, 3)
        projected_triangles: list[Polygon] = []
        for face in faces:
            polygon = Polygon([(float(vertices_mm[index, in_plane_axis]), float(vertices_mm[index, 2])) for index in face])
            if polygon.area > geometry_tolerance_mm**2:
                projected_triangles.append(polygon)
        with warnings.catch_warnings():
            warnings.simplefilter("ignore", RuntimeWarning)
            solid_projection = unary_union(projected_triangles).buffer(0)
        outer_rectangle = box(float(vertices_mm[:, in_plane_axis].min()), float(vertices_mm[:, 2].min()), float(vertices_mm[:, in_plane_axis].max()), float(vertices_mm[:, 2].max()))
        void_geometry = outer_rectangle.difference(solid_projection).buffer(0)
        void_polygons = list(void_geometry.geoms) if hasattr(void_geometry, "geoms") else [void_geometry]
        candidates = []
        for polygon in void_polygons:
            x_left_global_mm, z_bottom_mm, x_right_global_mm, z_top_mm = polygon.bounds
            width_mm = x_right_global_mm - x_left_global_mm
            height_mm = z_top_mm - z_bottom_mm
            # 仅接受墙体内部且具有工程尺度的洞，排除墙脚砖孔、网格缝和外轮廓缺口。
            if width_mm < 300.0 or height_mm < 300.0 or polygon.area < 200_000.0:
                continue
            if x_left_global_mm <= outer_rectangle.bounds[0] + geometry_tolerance_mm or x_right_global_mm >= outer_rectangle.bounds[2] - geometry_tolerance_mm:
                continue
            if z_bottom_mm <= storey.z_bottom_mm + geometry_tolerance_mm or z_top_mm >= storey.z_top_mm - geometry_tolerance_mm:
                continue
            candidates.append((x_left_global_mm, z_bottom_mm, x_right_global_mm, z_top_mm))
        for index, (x_left_global_mm, z_bottom_mm, x_right_global_mm, z_top_mm) in enumerate(sorted(candidates), start=1):
            opening_id = f"IFC_GEOMETRY_VOID_{wall_geometry.entity.id()}_{index}"
            opening = approximate_opening_as_rectangle(opening_id, storey.id, (max(0.0, x_left_global_mm - local_minimum_mm), min(wall_width_mm, x_right_global_mm - local_minimum_mm)), (z_bottom_mm, z_top_mm))
            if any(_opening_overlap_ratio(opening, existing) >= 0.5 for existing in existing_openings):
                continue
            inferred_openings.append(opening)
            inferred_ids.append(opening_id)
    return inferred_openings, inferred_ids


def _infer_unhosted_window_openings(ifc_file: object, settings: ifcopenshell.geom.settings, selected_walls: tuple[_WallGeometry, ...], storeys: tuple[StoreyInput, ...], in_plane_axis: int, outward_axis: int, local_minimum_mm: float, wall_width_mm: float, existing_openings: list[OpeningInput], geometry_tolerance_mm: float) -> tuple[list[OpeningInput], list[int]]:
    """根据几何相交关系把没有 IfcOpeningElement 的窗推断为矩形洞口。

    参数：
        ifc_file：已经打开的 IFC 文件。
        settings：IfcOpenShell 世界坐标几何设置。
        selected_walls：目标立面逐层选中的主墙。
        storeys：目标立面的楼层竖向范围。
        in_plane_axis：墙面内水平坐标轴索引。
        outward_axis：墙面法向坐标轴索引。
        local_minimum_mm：墙面局部水平坐标原点。
        wall_width_mm：墙面总宽度。
        existing_openings：正式洞口及墙体网格已经识别出的洞口。
        geometry_tolerance_mm：几何相交和裁剪容差。
    """
    filled_element_ids = {relation.RelatedBuildingElement.id() for relation in ifc_file.by_type("IfcRelFillsElement")}
    walls_by_storey = {storey.id: tuple(geometry for geometry in selected_walls if geometry.storey_name == storey.id) for storey in storeys}
    storey_by_id = {storey.id: storey for storey in storeys}
    inferred_openings: list[OpeningInput] = []
    inferred_window_ids: list[int] = []
    for window in ifc_file.by_type("IfcWindow"):
        if window.id() in filled_element_ids:
            continue
        storey_id = _wall_storey_name(window)
        if storey_id not in walls_by_storey:
            continue
        minimum_mm, maximum_mm = _entity_bounds_mm(settings, window)
        in_plane_span_mm = maximum_mm[in_plane_axis] - minimum_mm[in_plane_axis]
        outward_span_mm = maximum_mm[outward_axis] - minimum_mm[outward_axis]
        matching_walls = [geometry for geometry in walls_by_storey[storey_id] if min(min(maximum_mm[axis], geometry.maximum_mm[axis]) - max(minimum_mm[axis], geometry.minimum_mm[axis]) for axis in (in_plane_axis, outward_axis, 2)) > geometry_tolerance_mm]
        if in_plane_span_mm < 3.0 * outward_span_mm or not matching_walls:
            continue
        storey = storey_by_id[storey_id]
        x_left_mm = max(0.0, minimum_mm[in_plane_axis] - local_minimum_mm)
        x_right_mm = min(wall_width_mm, maximum_mm[in_plane_axis] - local_minimum_mm)
        z_bottom_mm = max(storey.z_bottom_mm, minimum_mm[2])
        z_top_mm = min(storey.z_top_mm, maximum_mm[2])
        inferred_window_ids.append(window.id())
        opening = approximate_opening_as_rectangle(f"IFC_WINDOW_{window.id()}", storey.id, (float(x_left_mm), float(x_right_mm)), (float(z_bottom_mm), float(z_top_mm)))
        if not any(_opening_overlap_ratio(opening, existing) >= 0.5 for existing in existing_openings):
            inferred_openings.append(opening)
    return inferred_openings, inferred_window_ids


def _infer_axis_geometry_openings(settings: ifcopenshell.geom.settings, selected_walls: tuple[_AxisWallGeometry, ...], storey_by_id: dict[str, StoreyInput], tangent: np.ndarray, local_minimum_mm: float, existing_openings: list[OpeningInput], geometry_tolerance_mm: float) -> tuple[list[OpeningInput], list[str]]:
    """从任意方向墙体网格的墙面投影补集中识别矩形洞口。

    参数：
        settings：IfcOpenShell 世界坐标几何设置。
        selected_walls：同一墙轴上的全部墙段。
        storey_by_id：楼层名称到墙体楼层输入的映射。
        tangent：墙轴单位切向量。
        local_minimum_mm：墙片局部水平原点的全局投影坐标。
        existing_openings：正式 IFC 洞口。
        geometry_tolerance_mm：几何判断容差。
    """
    inferred_openings: list[OpeningInput] = []
    inferred_ids: list[str] = []
    for wall_geometry in selected_walls:
        shape = ifcopenshell.geom.create_shape(settings, wall_geometry.entity)
        vertices_mm = np.asarray(shape.geometry.verts, dtype=float).reshape(-1, 3) * 1000.0
        faces = np.asarray(shape.geometry.faces, dtype=int).reshape(-1, 3)
        local_x_mm = vertices_mm[:, :2] @ tangent - local_minimum_mm
        projected_triangles = [Polygon([(float(local_x_mm[index]), float(vertices_mm[index, 2])) for index in face]) for face in faces]
        projected_triangles = [polygon for polygon in projected_triangles if polygon.is_valid and polygon.area > geometry_tolerance_mm**2]
        with warnings.catch_warnings():
            warnings.simplefilter("ignore", RuntimeWarning)
            solid_projection = unary_union(projected_triangles).buffer(0)
        outer_rectangle = box(float(local_x_mm.min()), float(vertices_mm[:, 2].min()), float(local_x_mm.max()), float(vertices_mm[:, 2].max()))
        void_geometry = outer_rectangle.difference(solid_projection).buffer(0)
        void_polygons = list(void_geometry.geoms) if hasattr(void_geometry, "geoms") else [void_geometry]
        storey = storey_by_id[wall_geometry.storey_name]
        candidates: list[tuple[float, float, float, float]] = []
        for polygon in void_polygons:
            x_left_mm, z_bottom_mm, x_right_mm, z_top_mm = polygon.bounds
            if x_right_mm - x_left_mm < 300.0 or z_top_mm - z_bottom_mm < 300.0 or polygon.area < 200_000.0:
                continue
            if x_left_mm <= outer_rectangle.bounds[0] + geometry_tolerance_mm or x_right_mm >= outer_rectangle.bounds[2] - geometry_tolerance_mm:
                continue
            if z_bottom_mm <= storey.z_bottom_mm + geometry_tolerance_mm or z_top_mm >= storey.z_top_mm - geometry_tolerance_mm:
                continue
            candidates.append((x_left_mm, z_bottom_mm, x_right_mm, z_top_mm))
        for index, bounds in enumerate(sorted(candidates), start=1):
            opening_id = f"IFC_GEOMETRY_VOID_{wall_geometry.entity.id()}_{index}"
            opening = approximate_opening_as_rectangle(opening_id, storey.id, (bounds[0], bounds[2]), (bounds[1], bounds[3]))
            if any(_opening_overlap_ratio(opening, existing) >= 0.5 for existing in (*existing_openings, *inferred_openings)):
                continue
            inferred_openings.append(opening)
            inferred_ids.append(opening_id)
    return inferred_openings, inferred_ids


def _infer_axis_unhosted_window_openings(ifc_file: object, settings: ifcopenshell.geom.settings, selected_walls: tuple[_AxisWallGeometry, ...], storey_by_id: dict[str, StoreyInput], tangent: np.ndarray, normal: np.ndarray, local_minimum_mm: float, existing_openings: list[OpeningInput], geometry_tolerance_mm: float) -> tuple[list[OpeningInput], list[int]]:
    """按任意墙轴方向识别没有 IfcOpeningElement 宿主关系的窗洞。

    参数：
        ifc_file：已经打开的 IFC 文件。
        settings：IfcOpenShell 世界坐标几何设置。
        selected_walls：同一墙轴上的全部墙段。
        storey_by_id：楼层名称到墙体楼层输入的映射。
        tangent：墙轴单位切向量。
        normal：墙轴单位法向量。
        local_minimum_mm：墙片局部水平原点的全局投影坐标。
        existing_openings：正式洞口和网格洞口。
        geometry_tolerance_mm：几何相交容差。
    """
    filled_element_ids = {relation.RelatedBuildingElement.id() for relation in ifc_file.by_type("IfcRelFillsElement")}
    inferred_openings: list[OpeningInput] = []
    inferred_ids: list[int] = []
    for window in ifc_file.by_type("IfcWindow"):
        if window.id() in filled_element_ids:
            continue
        storey_id = _wall_storey_name(window)
        if storey_id not in storey_by_id:
            continue
        minimum_mm, maximum_mm = _entity_bounds_mm(settings, window)
        shape = ifcopenshell.geom.create_shape(settings, window)
        vertices_mm = np.asarray(shape.geometry.verts, dtype=float).reshape(-1, 3) * 1000.0
        tangent_coordinates = vertices_mm[:, :2] @ tangent
        normal_coordinates = vertices_mm[:, :2] @ normal
        matching_walls = [geometry for geometry in selected_walls if geometry.storey_name == storey_id and min(tangent_coordinates.max(), _axis_interval_on_tangent(geometry, tangent)[1]) - max(tangent_coordinates.min(), _axis_interval_on_tangent(geometry, tangent)[0]) > geometry_tolerance_mm and min(normal_coordinates.max(), geometry.normal_center_mm + 0.5 * geometry.thickness_mm) - max(normal_coordinates.min(), geometry.normal_center_mm - 0.5 * geometry.thickness_mm) > geometry_tolerance_mm]
        if not matching_walls or tangent_coordinates.max() - tangent_coordinates.min() < 3.0 * (normal_coordinates.max() - normal_coordinates.min()):
            continue
        storey = storey_by_id[storey_id]
        opening = approximate_opening_as_rectangle(f"IFC_WINDOW_{window.id()}", storey.id, (max(storey.x_left_mm, float(tangent_coordinates.min() - local_minimum_mm)), min(storey.x_right_mm if storey.x_right_mm is not None else float("inf"), float(tangent_coordinates.max() - local_minimum_mm))), (max(storey.z_bottom_mm, float(minimum_mm[2])), min(storey.z_top_mm, float(maximum_mm[2]))))
        if opening.x_right_mm - opening.x_left_mm <= geometry_tolerance_mm or opening.z_top_mm - opening.z_bottom_mm <= geometry_tolerance_mm:
            continue
        inferred_ids.append(window.id())
        if not any(_opening_overlap_ratio(opening, existing) >= 0.5 for existing in (*existing_openings, *inferred_openings)):
            inferred_openings.append(opening)
    return inferred_openings, inferred_ids


def _extract_axis_group(ifc_file: object, settings: ifcopenshell.geom.settings, wall_axis_id: str, selected_walls: tuple[_AxisWallGeometry, ...], storey_names: tuple[str, ...], storey_elevations_mm: dict[str, tuple[float, float]], geometry_tolerance_mm: float) -> IfcWallAxisExtraction:
    """把一组同轴且连通的 IfcWall 转换为跨层墙片输入。

    参数：
        ifc_file：已经打开的 IFC 文件。
        settings：IfcOpenShell 世界坐标几何设置。
        wall_axis_id：输出墙片编号。
        selected_walls：同轴且连通的墙段。
        storey_names：人工确认顺序的楼层名称。
        storey_elevations_mm：各楼层统一后的底部和顶部标高。
        geometry_tolerance_mm：洞口裁剪和合并容差。
    """
    tangent = np.mean(np.asarray([geometry.tangent_vector for geometry in selected_walls]), axis=0)
    tangent /= np.linalg.norm(tangent)
    normal = np.asarray((-tangent[1], tangent[0]))
    all_vertices = np.concatenate([np.asarray(geometry.vertices_mm) for geometry in selected_walls])
    tangent_coordinates = all_vertices[:, :2] @ tangent
    local_minimum_mm = float(tangent_coordinates.min())
    local_maximum_mm = float(tangent_coordinates.max())
    width_mm = local_maximum_mm - local_minimum_mm
    normal_center_mm = float(median(float(np.asarray(geometry.vertices_mm)[:, :2].mean(axis=0) @ normal) for geometry in selected_walls))
    storeys: list[StoreyInput] = []
    for storey_name in storey_names:
        storey_walls = tuple(geometry for geometry in selected_walls if geometry.storey_name == storey_name)
        if not storey_walls:
            continue
        storey_vertices = np.concatenate([np.asarray(geometry.vertices_mm) for geometry in storey_walls])
        storey_x = storey_vertices[:, :2] @ tangent - local_minimum_mm
        z_bottom_mm, z_top_mm = storey_elevations_mm[storey_name]
        storeys.append(StoreyInput(storey_name, z_bottom_mm, z_top_mm, float(storey_x.min()), float(storey_x.max())))
    storey_by_id = {storey.id: storey for storey in storeys}
    openings: list[OpeningInput] = []
    source_opening_ids: list[int] = []
    for geometry in selected_walls:
        storey = storey_by_id[geometry.storey_name]
        for relation in geometry.entity.HasOpenings:
            opening_entity = relation.RelatedOpeningElement
            shape = ifcopenshell.geom.create_shape(settings, opening_entity)
            vertices_mm = np.asarray(shape.geometry.verts, dtype=float).reshape(-1, 3) * 1000.0
            opening_x = vertices_mm[:, :2] @ tangent - local_minimum_mm
            x_left_mm = max(storey.x_left_mm, float(opening_x.min()))
            x_right_mm = min(storey.x_right_mm if storey.x_right_mm is not None else width_mm, float(opening_x.max()))
            z_bottom_mm = max(storey.z_bottom_mm, float(vertices_mm[:, 2].min()))
            z_top_mm = min(storey.z_top_mm, float(vertices_mm[:, 2].max()))
            if x_right_mm - x_left_mm <= geometry_tolerance_mm or z_top_mm - z_bottom_mm <= geometry_tolerance_mm:
                continue
            source_opening_ids.append(opening_entity.id())
            openings.append(approximate_opening_as_rectangle(f"IFC_{opening_entity.id()}", storey.id, (x_left_mm, x_right_mm), (z_bottom_mm, z_top_mm)))
    geometry_openings, geometry_opening_ids = _infer_axis_geometry_openings(settings, selected_walls, storey_by_id, tangent, local_minimum_mm, openings, geometry_tolerance_mm)
    openings.extend(geometry_openings)
    # 全墙体入口优先以墙体实体网格补集识别缺少宿主关系的窗洞，避免每条墙轴重复生成全部窗几何。
    window_ids: list[int] = []
    origin_xy = tangent * local_minimum_mm + normal * normal_center_mm
    origin = (float(origin_xy[0]), float(origin_xy[1]), min(storey.z_bottom_mm for storey in storeys))
    thicknesses_mm = tuple(geometry.thickness_mm for geometry in selected_walls)
    segments = tuple(WallSegmentInput(geometry.storey_name, float(_axis_interval_on_tangent(geometry, tangent)[0] - local_minimum_mm), float(_axis_interval_on_tangent(geometry, tangent)[1] - local_minimum_mm), geometry.thickness_mm) for geometry in selected_walls)
    wall = WallInput(width_mm, float(median(thicknesses_mm)), tuple(storeys), _merge_overlapping_openings(openings, geometry_tolerance_mm), segments)
    return IfcWallAxisExtraction(wall_axis_id, wall, tuple(geometry.entity.id() for geometry in selected_walls), tuple(source_opening_ids), tuple(window_ids), tuple(geometry_opening_ids), origin, thicknesses_mm, (float(tangent[0]), float(tangent[1]), 0.0), (float(normal[0]), float(normal[1]), 0.0))


def _split_wall_axis_extraction(extraction: IfcWallAxisExtraction, maximum_wall_width_mm: float, geometry_tolerance_mm: float) -> tuple[IfcWallAxisExtraction, ...]:
    """把超宽墙轴等分为若干相邻墙片，并裁剪各片的楼层范围和洞口。

    分段墙片沿原墙轴连续排列，宽度均不超过 ``maximum_wall_width_mm``；跨越
    分界线的洞口会在相邻墙片中分别保留其裁剪部分。后续三维装配使用共享节点
    注册表，因此相邻墙片在公共边界处保持几何连接。

    参数：
        extraction：完成洞口识别的原始墙轴提取结果。
        maximum_wall_width_mm：单个建模墙片允许的最大宽度，单位 mm。
        geometry_tolerance_mm：判断楼层或洞口与分段相交的几何容差，单位 mm。

    输出：
        tuple[IfcWallAxisExtraction, ...]：原墙轴或分段后的墙片提取结果。
    """
    if maximum_wall_width_mm <= 0.0:
        raise ValueError("maximum_wall_width_mm 必须大于 0")
    if extraction.wall.width_mm <= maximum_wall_width_mm + geometry_tolerance_mm:
        return (extraction,)

    segment_count = int(ceil(extraction.wall.width_mm / maximum_wall_width_mm))
    segment_width_mm = extraction.wall.width_mm / segment_count
    tangent = np.asarray(extraction.tangent_vector[:2], dtype=float)
    pieces: list[IfcWallAxisExtraction] = []
    for segment_index in range(segment_count):
        segment_left_mm = segment_index * segment_width_mm
        segment_right_mm = extraction.wall.width_mm if segment_index == segment_count - 1 else (segment_index + 1) * segment_width_mm
        segment_storeys: list[StoreyInput] = []
        segment_storey_ranges: dict[str, tuple[float, float]] = {}
        for storey in extraction.wall.storeys:
            storey_right_mm = extraction.wall.width_mm if storey.x_right_mm is None else storey.x_right_mm
            clipped_left_mm = max(storey.x_left_mm, segment_left_mm)
            clipped_right_mm = min(storey_right_mm, segment_right_mm)
            if clipped_right_mm - clipped_left_mm <= geometry_tolerance_mm:
                continue
            segment_storeys.append(StoreyInput(storey.id, storey.z_bottom_mm, storey.z_top_mm, clipped_left_mm - segment_left_mm, clipped_right_mm - segment_left_mm))
            segment_storey_ranges[storey.id] = (clipped_left_mm, clipped_right_mm)
        if not segment_storeys:
            continue

        segment_openings: list[OpeningInput] = []
        for opening in extraction.wall.openings:
            if opening.storey_id not in segment_storey_ranges:
                continue
            storey_left_mm, storey_right_mm = segment_storey_ranges[opening.storey_id]
            clipped_left_mm = max(opening.x_left_mm, storey_left_mm)
            clipped_right_mm = min(opening.x_right_mm, storey_right_mm)
            if clipped_right_mm - clipped_left_mm <= geometry_tolerance_mm:
                continue
            segment_openings.append(OpeningInput(opening.id, opening.storey_id, clipped_left_mm - segment_left_mm, clipped_right_mm - segment_left_mm, opening.z_bottom_mm, opening.z_top_mm, opening.stack_id))

        shifted_origin_xy = np.asarray(extraction.local_origin_global_mm[:2], dtype=float) + tangent * segment_left_mm
        segment_id = f"{extraction.wall_axis_id}_PART_{segment_index + 1:02d}"
        thickness_segments = tuple(WallSegmentInput(segment.storey_id, max(segment.x_left_mm, segment_left_mm) - segment_left_mm, min(segment.x_right_mm, segment_right_mm) - segment_left_mm, segment.thickness_mm) for segment in extraction.wall.segments if segment.storey_id in segment_storey_ranges and min(segment.x_right_mm, segment_right_mm) - max(segment.x_left_mm, segment_left_mm) > geometry_tolerance_mm)
        segment_wall = WallInput(segment_right_mm - segment_left_mm, extraction.wall.thickness_mm, tuple(segment_storeys), _merge_overlapping_openings(segment_openings, geometry_tolerance_mm), thickness_segments)
        pieces.append(IfcWallAxisExtraction(segment_id, segment_wall, extraction.source_wall_ids, extraction.source_opening_ids, extraction.inferred_window_ids, extraction.inferred_geometry_opening_ids, (float(shifted_origin_xy[0]), float(shifted_origin_xy[1]), extraction.local_origin_global_mm[2]), extraction.source_thicknesses_mm, extraction.tangent_vector, extraction.normal_vector))
    return tuple(pieces)


def _extract_facade_from_open_file(ifc_file: object, settings: ifcopenshell.geom.settings, geometries: tuple[_WallGeometry, ...], facade: FacadeName, storey_names: tuple[str, ...], facade_tolerance_mm: float, geometry_tolerance_mm: float) -> IfcFacadeExtraction:
    """从已经打开的 IFC 文件提取一个连续主立面。

    参数：
        ifc_file：已经打开的 IFC 文件。
        settings：IfcOpenShell 世界坐标几何设置。
        geometries：指定楼层的墙体包围盒。
        facade：目标立面方向。
        storey_names：参与结构建模的楼层名称。
        facade_tolerance_mm：主墙面距建筑最外缘的允许距离。
        geometry_tolerance_mm：裁剪和合并洞口的几何容差。
    """
    in_plane_axis, outward_axis, _ = _facade_axes(facade)
    selected = _select_principal_walls(geometries, facade, storey_names, facade_tolerance_mm)
    local_minimum_mm = min(geometry.minimum_mm[in_plane_axis] for geometry in selected)
    local_maximum_mm = max(geometry.maximum_mm[in_plane_axis] for geometry in selected)
    width_mm = float(local_maximum_mm - local_minimum_mm)
    thicknesses_mm = tuple(float(geometry.maximum_mm[outward_axis] - geometry.minimum_mm[outward_axis]) for geometry in selected)
    # 墙顶可能附着在楼板底面；使用全部墙体确定的共享楼层界面，避免把板厚当成层间断开。
    storey_elevations_mm = _storey_geometry_from_walls(geometries, storey_names)
    storeys = tuple(StoreyInput(name, *storey_elevations_mm[name], min(geometry.minimum_mm[in_plane_axis] for geometry in selected if geometry.storey_name == name) - local_minimum_mm, max(geometry.maximum_mm[in_plane_axis] for geometry in selected if geometry.storey_name == name) - local_minimum_mm) for name in storey_names)
    storey_by_id = {storey.id: storey for storey in storeys}
    openings: list[OpeningInput] = []
    source_opening_ids: list[int] = []
    for geometry in selected:
        storey = storey_by_id[geometry.storey_name]
        for relation in geometry.entity.HasOpenings:
            opening = relation.RelatedOpeningElement
            minimum_mm, maximum_mm = _entity_bounds_mm(settings, opening)
            x_left_mm = max(0.0, minimum_mm[in_plane_axis] - local_minimum_mm)
            x_right_mm = min(width_mm, maximum_mm[in_plane_axis] - local_minimum_mm)
            z_bottom_mm = max(storey.z_bottom_mm, minimum_mm[2])
            z_top_mm = min(storey.z_top_mm, maximum_mm[2])
            if x_right_mm - x_left_mm <= geometry_tolerance_mm or z_top_mm - z_bottom_mm <= geometry_tolerance_mm:
                continue
            source_opening_ids.append(opening.id())
            # 不论原洞口轮廓是否规则，统一采用世界坐标包围盒的墙面投影矩形。
            openings.append(approximate_opening_as_rectangle(f"IFC_{opening.id()}", storey.id, (float(x_left_mm), float(x_right_mm)), (float(z_bottom_mm), float(z_top_mm))))
    geometry_openings, inferred_geometry_opening_ids = _infer_wall_geometry_openings(settings, selected, storeys, in_plane_axis, local_minimum_mm, width_mm, openings, geometry_tolerance_mm)
    openings.extend(geometry_openings)
    inferred_openings, inferred_window_ids = _infer_unhosted_window_openings(ifc_file, settings, selected, storeys, in_plane_axis, outward_axis, local_minimum_mm, width_mm, openings, geometry_tolerance_mm)
    openings.extend(inferred_openings)
    origin = [0.0, 0.0, min(storey.z_bottom_mm for storey in storeys)]
    origin[in_plane_axis] = local_minimum_mm
    origin[outward_axis] = float(median((geometry.minimum_mm[outward_axis] + geometry.maximum_mm[outward_axis]) / 2.0 for geometry in selected))
    segments = tuple(WallSegmentInput(geometry.storey_name, float(geometry.minimum_mm[in_plane_axis] - local_minimum_mm), float(geometry.maximum_mm[in_plane_axis] - local_minimum_mm), float(geometry.maximum_mm[outward_axis] - geometry.minimum_mm[outward_axis])) for geometry in selected)
    wall = WallInput(width_mm, float(median(thicknesses_mm)), storeys, _merge_overlapping_openings(openings, geometry_tolerance_mm), segments)
    return IfcFacadeExtraction(facade, wall, tuple(geometry.entity.id() for geometry in selected), tuple(source_opening_ids), tuple(inferred_window_ids), tuple(inferred_geometry_opening_ids), tuple(float(value) for value in origin), thicknesses_mm)


def extract_ifc_facade_wall(ifc_path: str | Path, facade: FacadeName, *, storey_names: tuple[str, ...] = DEFAULT_STRUCTURAL_STOREYS, facade_tolerance_mm: float = 1200.0, geometry_tolerance_mm: float = 1.0) -> IfcFacadeExtraction:
    """从 IFC 提取一个方向的连续主墙面及矩形化洞口。

    参数：
        ifc_path：IFC 文件路径。
        facade：南、西、北或东立面。
        storey_names：参与结构建模且已经人工确认顺序的楼层名称。
        facade_tolerance_mm：主墙面距建筑最外缘的允许距离。
        geometry_tolerance_mm：裁剪和合并洞口的几何容差。
    """
    path = Path(ifc_path)
    ifc_file = ifcopenshell.open(str(path))
    settings = ifcopenshell.geom.settings()
    settings.set(settings.USE_WORLD_COORDS, True)
    geometries = _collect_wall_geometries(ifc_file, settings, storey_names)
    return _extract_facade_from_open_file(ifc_file, settings, geometries, facade, storey_names, facade_tolerance_mm, geometry_tolerance_mm)


def build_ifc_facade_opensees_model(ifc_path: str | Path, facade: FacadeName, parameters: MasonryModelParameters, *, storey_names: tuple[str, ...] = DEFAULT_STRUCTURAL_STOREYS, facade_tolerance_mm: float = 1200.0, geometry_tolerance_mm: float = 1.0, overlap_threshold: float = 0.2, min_pier_width_mm: float = 300.0, axial_force_by_pier_N: dict[str, float] | None = None, for_print_model_json: bool = False) -> IfcFacadeModel:
    """从 IFC 直接建立一个主立面的二维 OpenSees 宏模型。

    参数：
        ifc_path：IFC 文件路径。
        facade：目标立面方向。
        parameters：砌体力学参数。
        storey_names：参与结构建模且已经人工确认顺序的楼层名称。
        facade_tolerance_mm：主墙面距建筑最外缘的允许距离。
        geometry_tolerance_mm：洞口裁剪和节点合并容差。
        overlap_threshold：上下层洞口自动匹配所需的最小重叠率。
        min_pier_width_mm：窄 pier 警告阈值。
        axial_force_by_pier_N：各 pier 的初始轴压力。
        for_print_model_json：是否向宏单元写入模型 JSON 所需尺寸。
    """
    extraction = extract_ifc_facade_wall(ifc_path, facade, storey_names=storey_names, facade_tolerance_mm=facade_tolerance_mm, geometry_tolerance_mm=geometry_tolerance_mm)
    layout = build_wall_macro_layout(extraction.wall, overlap_threshold=overlap_threshold, min_pier_width_mm=min_pier_width_mm, tolerance_mm=geometry_tolerance_mm)
    opensees_model = build_wall_opensees_model(layout, parameters, axial_force_by_pier_N=axial_force_by_pier_N, for_print_model_json=for_print_model_json)
    return IfcFacadeModel(extraction, layout, opensees_model)


def build_ifc_building_layouts(ifc_path: str | Path, *, facades: tuple[FacadeName, ...] = ("south", "west", "north", "east"), storey_names: tuple[str, ...] = DEFAULT_STRUCTURAL_STOREYS, facade_tolerance_mm: float = 1200.0, geometry_tolerance_mm: float = 1.0, overlap_threshold: float = 0.2, min_pier_width_mm: float = 300.0) -> IfcBuildingMacroModel:
    """一次读取 IFC 并生成整栋建筑各主立面的宏观几何模型。

    参数：
        ifc_path：IFC 文件路径。
        facades：需要提取的主立面方向。
        storey_names：参与结构建模且已经人工确认顺序的楼层名称。
        facade_tolerance_mm：主墙面距建筑最外缘的允许距离。
        geometry_tolerance_mm：洞口裁剪和几何比较容差。
        overlap_threshold：上下层洞口自动匹配所需的最小重叠率。
        min_pier_width_mm：窄 pier 警告阈值。
    """
    path = Path(ifc_path)
    ifc_file = ifcopenshell.open(str(path))
    settings = ifcopenshell.geom.settings()
    settings.set(settings.USE_WORLD_COORDS, True)
    geometries = _collect_wall_geometries(ifc_file, settings, storey_names)
    extractions = {facade: _extract_facade_from_open_file(ifc_file, settings, geometries, facade, storey_names, facade_tolerance_mm, geometry_tolerance_mm) for facade in facades}
    layouts = {facade: build_wall_macro_layout(extraction.wall, overlap_threshold=overlap_threshold, min_pier_width_mm=min_pier_width_mm, tolerance_mm=geometry_tolerance_mm) for facade, extraction in extractions.items()}
    return IfcBuildingMacroModel(path, extractions, layouts)


def build_ifc_all_walls_layouts(ifc_path: str | Path, *, storey_names: tuple[str, ...] = DEFAULT_STRUCTURAL_STOREYS, angle_tolerance_degrees: float = 2.0, axis_tolerance_mm: float = 220.0, connection_tolerance_mm: float = 100.0, geometry_tolerance_mm: float = 1.0, overlap_threshold: float = 0.2, min_pier_width_mm: float = 300.0, maximum_wall_width_mm: float = DEFAULT_MAXIMUM_WALL_WIDTH_MM) -> IfcAllWallsMacroModel:
    """读取 IFC 全部墙体，按墙轴分组并生成跨层宏观几何模型。

    参数：
        ifc_path：IFC 文件路径。
        storey_names：参与结构建模且已经人工确认顺序的楼层名称。
        angle_tolerance_degrees：平行墙方向角分组容差。
        axis_tolerance_mm：上下层墙中心线视为同轴的距离容差。
        connection_tolerance_mm：同层墙段端点连接及跨层投影重叠容差。
        geometry_tolerance_mm：洞口裁剪和几何比较容差。
        overlap_threshold：上下层洞口自动匹配所需的最小重叠率。
        min_pier_width_mm：窄 pier 警告阈值。
        maximum_wall_width_mm：单个建模墙片的最大宽度，超过该值的墙轴会等分为若干相邻墙片，单位 mm。
    """
    path = Path(ifc_path)
    ifc_file = ifcopenshell.open(str(path))
    settings = ifcopenshell.geom.settings()
    settings.set(settings.USE_WORLD_COORDS, True)
    geometries = _collect_axis_wall_geometries(ifc_file, settings, storey_names)
    groups = _group_walls_by_axis(geometries, storey_names, angle_tolerance_degrees=angle_tolerance_degrees, axis_tolerance_mm=axis_tolerance_mm, connection_tolerance_mm=connection_tolerance_mm)
    storey_elevations_mm = _storey_geometry_from_walls(geometries, storey_names)
    extracted_axes = tuple(_extract_axis_group(ifc_file, settings, f"WALL_AXIS_{index:03d}", group, storey_names, storey_elevations_mm, geometry_tolerance_mm) for index, group in enumerate(groups, start=1))
    extractions = {piece.wall_axis_id: piece for extraction in extracted_axes for piece in _split_wall_axis_extraction(extraction, maximum_wall_width_mm, geometry_tolerance_mm)}
    layouts = {wall_axis_id: build_wall_macro_layout(extraction.wall, overlap_threshold=overlap_threshold, min_pier_width_mm=min_pier_width_mm, tolerance_mm=geometry_tolerance_mm) for wall_axis_id, extraction in extractions.items()}
    return IfcAllWallsMacroModel(path, extractions, layouts)


def _facade_wall_plane(extraction: IfcFacadeExtraction) -> WallPlane3D:
    """根据立面方向建立墙体局部坐标到 IFC 世界坐标的映射。

    参数：
        extraction：一个主立面的 IFC 提取结果。
    """
    if extraction.facade in {"south", "north"}:
        return WallPlane3D(extraction.local_origin_global_mm, (1.0, 0.0, 0.0), (0.0, 1.0, 0.0))
    return WallPlane3D(extraction.local_origin_global_mm, (0.0, 1.0, 0.0), (1.0, 0.0, 0.0))


def build_ifc_building_opensees_model(ifc_path: str | Path, parameters: MasonryModelParameters, *, facades: tuple[FacadeName, ...] = ("south", "west", "north", "east"), storey_names: tuple[str, ...] = DEFAULT_STRUCTURAL_STOREYS, facade_tolerance_mm: float = 1200.0, geometry_tolerance_mm: float = 1.0, overlap_threshold: float = 0.2, min_pier_width_mm: float = 300.0, floor_mass_by_storey_tonne: dict[str, float] | None = None, floor_rotational_mass_by_storey_tonne_mm2: dict[str, float] | None = None, node_tag_start: int = 1, element_tag_start: int = 1, material_tag_start: int = 1, penalty_alpha_S: float = 1.0e12, penalty_alpha_M: float = 1.0e12, for_print_model_json: bool = False) -> IfcBuildingOpenSeesModel:
    """从 IFC 四个主立面直接装配三维六自由度 OpenSees 砌体模型。

    当前入口装配已经验证的连续主立面；退台墙、侧翼墙和内部墙将在墙轴分组阶段继续加入。每层楼板使用全局 Z 法向的刚性楼板，质量集中在楼板主节点。

    参数：
        ifc_path：IFC 文件路径。
        parameters：全部主墙采用的砌体力学参数。
        facades：参与三维装配的主立面方向。
        storey_names：参与结构建模且已经人工确认顺序的楼层名称。
        facade_tolerance_mm：主墙面距建筑最外缘的允许距离。
        geometry_tolerance_mm：洞口、节点和标高比较容差。
        overlap_threshold：上下层洞口自动匹配所需的最小重叠率。
        min_pier_width_mm：窄 pier 警告阈值。
        floor_mass_by_storey_tonne：按墙体楼层名称指定的楼板平动质量。
        floor_rotational_mass_by_storey_tonne_mm2：按墙体楼层名称指定的楼板绕 Z 轴转动质量。
        node_tag_start：模型节点 tag 起始值。
        element_tag_start：宏单元 tag 起始值。
        material_tag_start：材料 tag 起始值。
        penalty_alpha_S：单点约束 Penalty 罚因子。
        penalty_alpha_M：多点约束 Penalty 罚因子。
        for_print_model_json：是否向宏单元传入 JSON 输出尺寸。
    """
    macro_model = build_ifc_building_layouts(ifc_path, facades=facades, storey_names=storey_names, facade_tolerance_mm=facade_tolerance_mm, geometry_tolerance_mm=geometry_tolerance_mm, overlap_threshold=overlap_threshold, min_pier_width_mm=min_pier_width_mm)
    ops.wipe()
    ops.model("basic", "-ndm", 3, "-ndf", 6)
    shared_node_registry: dict[tuple[float, float, float], int] = {}
    wall_models: dict[FacadeName, WallOpenSeesModel] = {}
    wall_planes: dict[FacadeName, WallPlane3D] = {}
    next_node_tag = int(node_tag_start)
    next_element_tag = int(element_tag_start)
    next_material_tag = int(material_tag_start)
    for facade in facades:
        extraction = macro_model.facades[facade]
        layout = macro_model.layouts[facade]
        plane = _facade_wall_plane(extraction)
        wall_model = build_wall_opensees_model(layout, parameters, node_tag_start=next_node_tag, element_tag_start=next_element_tag, material_tag_start=next_material_tag, initialize_model=False, fix_base=False, penalty_alpha_S=penalty_alpha_S, penalty_alpha_M=penalty_alpha_M, for_print_model_json=for_print_model_json, coordinate_precision_digits=6, plane_3d=plane, shared_node_registry=shared_node_registry, configure_constraints=False)
        wall_models[facade] = wall_model
        wall_planes[facade] = plane
        next_node_tag = max(shared_node_registry.values(), default=next_node_tag - 1) + 1
        macro_element_count = len(layout.piers) + len(layout.spandrels)
        next_element_tag += macro_element_count
        next_material_tag += 3 * macro_element_count

    base_node_tags = tuple(sorted({node_tag for wall_model in wall_models.values() for node_tag in wall_model.base_node_tags}))
    wall_node_fixities = {node_tag: [0, 0, 0, 0, 0, 0] for wall_model in wall_models.values() for node_tag in wall_model.global_node_coordinates}
    for facade, wall_model in wall_models.items():
        # MasonryMacro3D 只提供墙面内刚度，约束绕墙轴的无刚度转动，水平平动由楼板在墙间传递。
        tangent_rotation_index = 3 if wall_planes[facade].tangent_vector[0] else 4
        for node_tag in wall_model.global_node_coordinates:
            wall_node_fixities[node_tag][tangent_rotation_index] = 1
    for node_tag in base_node_tags:
        wall_node_fixities[node_tag] = [1, 1, 1, 1, 1, 1]
    for node_tag, fixity in wall_node_fixities.items():
        if any(fixity):
            ops.fix(node_tag, *fixity)

    floor_mass_by_storey_tonne = floor_mass_by_storey_tonne or {}
    floor_rotational_mass_by_storey_tonne_mm2 = floor_rotational_mass_by_storey_tonne_mm2 or {}
    constrained_wall_nodes = {constrained_node for wall_model in wall_models.values() for _, constrained_node in wall_model.rigid_links}
    all_coordinates = {node_tag: coordinates for wall_model in wall_models.values() for node_tag, coordinates in wall_model.global_node_coordinates.items()}
    diaphragm_master_node_tags: dict[str, int] = {}
    diaphragm_slave_node_tags: dict[str, tuple[int, ...]] = {}
    reference_storeys = macro_model.layouts[facades[0]].wall.storeys
    for storey in reference_storeys:
        floor_z_mm = round(storey.z_top_mm, 6)
        slave_nodes = tuple(sorted(node_tag for node_tag, coordinates in all_coordinates.items() if node_tag not in constrained_wall_nodes and abs(coordinates[2] - floor_z_mm) <= geometry_tolerance_mm))
        if not slave_nodes:
            continue
        master_node = next_node_tag
        next_node_tag += 1
        master_x_mm = sum(all_coordinates[node_tag][0] for node_tag in slave_nodes) / len(slave_nodes)
        master_y_mm = sum(all_coordinates[node_tag][1] for node_tag in slave_nodes) / len(slave_nodes)
        ops.node(master_node, master_x_mm, master_y_mm, floor_z_mm)
        ops.fix(master_node, 0, 0, 1, 1, 1, 0)
        ops.rigidDiaphragm(3, master_node, *slave_nodes)
        floor_mass_tonne = floor_mass_by_storey_tonne.get(storey.id, 0.0)
        rotational_mass = floor_rotational_mass_by_storey_tonne_mm2.get(storey.id, 0.0)
        if floor_mass_tonne > 0.0 or rotational_mass > 0.0:
            ops.mass(master_node, floor_mass_tonne, floor_mass_tonne, 0.0, 0.0, 0.0, rotational_mass)
        diaphragm_master_node_tags[storey.id] = master_node
        diaphragm_slave_node_tags[storey.id] = slave_nodes

    ops.constraints("Penalty", penalty_alpha_S, penalty_alpha_M)
    return IfcBuildingOpenSeesModel(macro_model, wall_models, wall_planes, diaphragm_master_node_tags, diaphragm_slave_node_tags, base_node_tags)


def build_ifc_all_walls_opensees_model(ifc_path: str | Path, parameters: MasonryModelParameters, *, storey_names: tuple[str, ...] = DEFAULT_STRUCTURAL_STOREYS, angle_tolerance_degrees: float = 2.0, axis_tolerance_mm: float = 220.0, connection_tolerance_mm: float = 100.0, geometry_tolerance_mm: float = 1.0, overlap_threshold: float = 0.2, min_pier_width_mm: float = 300.0, maximum_wall_width_mm: float = DEFAULT_MAXIMUM_WALL_WIDTH_MM, floor_mass_by_storey_tonne: dict[str, float] | None = None, floor_rotational_mass_by_storey_tonne_mm2: dict[str, float] | None = None, node_tag_start: int = 1, element_tag_start: int = 1, material_tag_start: int = 1, penalty_alpha_S: float = 1.0e12, penalty_alpha_M: float = 1.0e12, fix_upper_start_wall_in_plane_rotation: bool = True, fix_diaphragm_vertical_rotation: bool = False, axial_force_by_pier_N: dict[tuple[str, str], float] | None = None, for_print_model_json: bool = False, macro_model: IfcAllWallsMacroModel | None = None) -> IfcAllWallsOpenSeesModel:
    """从 IFC 全部墙体按墙轴分组并装配三维六自由度 OpenSees 模型。

    参数：
        ifc_path：IFC 文件路径。
        parameters：全部墙体采用的砌体力学参数。
        storey_names：参与结构建模且已经人工确认顺序的楼层名称。
        angle_tolerance_degrees：平行墙方向角分组容差。
        axis_tolerance_mm：上下层墙中心线同轴判断容差。
        connection_tolerance_mm：同层墙段端点连接及跨层投影重叠容差。
        geometry_tolerance_mm：洞口、节点和标高比较容差。
        overlap_threshold：上下层洞口匹配所需的最小重叠率。
        min_pier_width_mm：窄 pier 警告阈值。
        maximum_wall_width_mm：单个建模墙片的最大宽度，超过该值的墙轴会等分为若干相邻墙片，单位 mm；传入 ``macro_model`` 时沿用其中已有的切分结果。
        floor_mass_by_storey_tonne：各层楼板平动质量。
        floor_rotational_mass_by_storey_tonne_mm2：各层楼板绕 Z 轴转动质量。
        node_tag_start：模型节点 tag 起始值。
        element_tag_start：宏单元 tag 起始值。
        material_tag_start：材料 tag 起始值。
        penalty_alpha_S：单点约束 Penalty 罚因子。
        penalty_alpha_M：多点约束 Penalty 罚因子。
        fix_upper_start_wall_in_plane_rotation：是否把下层无连续墙的上起墙底端墙面内转角简化为固接。
        fix_diaphragm_vertical_rotation：是否固定各层楼板主节点绕全局 Z 轴的转动，以形成无扭转的纯平动模型。
        axial_force_by_pier_N：以“墙轴 id、pier id”为键的材料骨架初始轴压力；未提供时采用统一初始竖向应力。
        for_print_model_json：是否向宏单元传入 JSON 输出尺寸。
        macro_model：可选的已提取墙轴宏观模型；IDA 重复建模时传入它以避免反复解析 IFC。
    """
    if macro_model is None:
        macro_model = build_ifc_all_walls_layouts(ifc_path, storey_names=storey_names, angle_tolerance_degrees=angle_tolerance_degrees, axis_tolerance_mm=axis_tolerance_mm, connection_tolerance_mm=connection_tolerance_mm, geometry_tolerance_mm=geometry_tolerance_mm, overlap_threshold=overlap_threshold, min_pier_width_mm=min_pier_width_mm, maximum_wall_width_mm=maximum_wall_width_mm)
    ops.wipe()
    ops.model("basic", "-ndm", 3, "-ndf", 6)
    shared_node_registry: dict[tuple[float, float, float], int] = {}
    wall_models: dict[str, WallOpenSeesModel] = {}
    wall_planes: dict[str, WallPlane3D] = {}
    next_node_tag = int(node_tag_start)
    next_element_tag = int(element_tag_start)
    next_material_tag = int(material_tag_start)
    axial_force_by_pier_N = axial_force_by_pier_N or {}
    for wall_axis_id, extraction in macro_model.walls.items():
        layout = macro_model.layouts[wall_axis_id]
        plane = WallPlane3D(extraction.local_origin_global_mm, extraction.tangent_vector, extraction.normal_vector)
        wall_axial_forces_N = {pier.id: axial_force_by_pier_N[(wall_axis_id, pier.id)] for pier in layout.piers if (wall_axis_id, pier.id) in axial_force_by_pier_N}
        wall_model = build_wall_opensees_model(layout, parameters, axial_force_by_pier_N=wall_axial_forces_N, node_tag_start=next_node_tag, element_tag_start=next_element_tag, material_tag_start=next_material_tag, initialize_model=False, fix_base=False, penalty_alpha_S=penalty_alpha_S, penalty_alpha_M=penalty_alpha_M, for_print_model_json=for_print_model_json, coordinate_precision_digits=6, plane_3d=plane, shared_node_registry=shared_node_registry, configure_constraints=False)
        wall_models[wall_axis_id] = wall_model
        wall_planes[wall_axis_id] = plane
        next_node_tag = max(shared_node_registry.values(), default=next_node_tag - 1) + 1
        macro_element_count = len(layout.piers) + len(layout.spandrels)
        next_element_tag += macro_element_count
        next_material_tag += 3 * macro_element_count

    all_coordinates = {node_tag: coordinates for wall_model in wall_models.values() for node_tag, coordinates in wall_model.global_node_coordinates.items()}
    constrained_wall_nodes = {constrained_node for wall_model in wall_models.values() for _, constrained_node in wall_model.rigid_links}
    storey_top_by_name = {storey.id: storey.z_top_mm for layout in macro_model.layouts.values() for storey in layout.wall.storeys}
    global_base_z_mm = min(coordinates[2] for coordinates in all_coordinates.values())
    base_node_tags = tuple(sorted(node_tag for node_tag, coordinates in all_coordinates.items() if node_tag not in constrained_wall_nodes and abs(coordinates[2] - global_base_z_mm) <= geometry_tolerance_mm))
    wall_node_fixities = {node_tag: [0, 0, 0, 0, 0, 0] for node_tag in all_coordinates}
    active_horizontal_dofs = {node_tag: set() for node_tag in all_coordinates}
    active_rotation_dofs = {node_tag: set() for node_tag in all_coordinates}
    upper_start_rotation_fixities: set[tuple[int, int]] = set()
    retained_node_by_constrained_node = {constrained_node: retained_node for wall_model in wall_models.values() for retained_node, constrained_node in wall_model.rigid_links}
    for wall_axis_id, wall_model in wall_models.items():
        tangent = wall_planes[wall_axis_id].tangent_vector
        normal = wall_planes[wall_axis_id].normal_vector
        tangent_translation_index = 0 if abs(tangent[0]) >= abs(tangent[1]) else 1
        normal_rotation_index = 3 if abs(normal[0]) >= abs(normal[1]) else 4
        wall_base_node_tags = set(wall_model.base_node_tags)
        wall_starts_above_global_base = min(all_coordinates[node_tag][2] for node_tag in wall_base_node_tags) > global_base_z_mm + geometry_tolerance_mm
        for node_tag in wall_model.global_node_coordinates:
            active_horizontal_dofs[node_tag].add(tangent_translation_index)
            active_rotation_dofs[node_tag].add(normal_rotation_index)
            if fix_upper_start_wall_in_plane_rotation and wall_starts_above_global_base and node_tag in wall_base_node_tags:
                # 下层无连续墙时，把楼板或转换构件对上起墙底部的墙面内转动支承简化为固接。
                upper_start_rotation_fixities.add((retained_node_by_constrained_node.get(node_tag, node_tag), normal_rotation_index))
    # rigidLink 组的有效自由度统一归并到 retained node，避免墙角共享节点或刚域连接节点被误固定。
    for constrained_node, retained_node in retained_node_by_constrained_node.items():
        active_horizontal_dofs[retained_node].update(active_horizontal_dofs[constrained_node])
        active_rotation_dofs[retained_node].update(active_rotation_dofs[constrained_node])
    # 楼板从节点的 UX、UY、RZ 由 rigidDiaphragm 约束到主节点，此处不能再固接同一自由度。
    floor_elevations_mm = tuple(round(storey_top_by_name[storey_name], 6) for storey_name in storey_names if storey_name in storey_top_by_name)
    diaphragm_slave_candidates = {node_tag for node_tag, coordinates in all_coordinates.items() if node_tag not in constrained_wall_nodes and any(abs(coordinates[2] - floor_z_mm) <= geometry_tolerance_mm for floor_z_mm in floor_elevations_mm)}
    for node_tag in all_coordinates:
        if node_tag in constrained_wall_nodes:
            continue
        if node_tag not in diaphragm_slave_candidates:
            for horizontal_index in (0, 1):
                if horizontal_index not in active_horizontal_dofs[node_tag]:
                    wall_node_fixities[node_tag][horizontal_index] = 1
            # 宏单元不使用绕全局竖轴转动；楼层间节点的 RZ 无刚度来源，直接固接。
            wall_node_fixities[node_tag][5] = 1
        for rotation_index in (3, 4):
            if rotation_index not in active_rotation_dofs[node_tag]:
                wall_node_fixities[node_tag][rotation_index] = 1
    for node_tag, rotation_index in upper_start_rotation_fixities:
        if node_tag not in constrained_wall_nodes:
            wall_node_fixities[node_tag][rotation_index] = 1
    for node_tag in base_node_tags:
        wall_node_fixities[node_tag] = [1, 1, 1, 1, 1, 1]
    for node_tag, fixity in wall_node_fixities.items():
        if any(fixity):
            ops.fix(node_tag, *fixity)

    floor_mass_by_storey_tonne = floor_mass_by_storey_tonne or {}
    floor_rotational_mass_by_storey_tonne_mm2 = floor_rotational_mass_by_storey_tonne_mm2 or {}
    diaphragm_master_node_tags: dict[str, int] = {}
    diaphragm_slave_node_tags: dict[str, tuple[int, ...]] = {}
    for storey_name in storey_names:
        if storey_name not in storey_top_by_name:
            continue
        floor_z_mm = round(storey_top_by_name[storey_name], 6)
        slave_nodes = tuple(sorted(node_tag for node_tag, coordinates in all_coordinates.items() if node_tag not in constrained_wall_nodes and abs(coordinates[2] - floor_z_mm) <= geometry_tolerance_mm))
        if not slave_nodes:
            continue
        master_node = next_node_tag
        next_node_tag += 1
        master_x_mm = sum(all_coordinates[node_tag][0] for node_tag in slave_nodes) / len(slave_nodes)
        master_y_mm = sum(all_coordinates[node_tag][1] for node_tag in slave_nodes) / len(slave_nodes)
        ops.node(master_node, master_x_mm, master_y_mm, floor_z_mm)
        # 常规模型保留楼板整体扭转；纯平动推覆可通过主节点 RZ 固定消除平面扭转。
        ops.fix(master_node, 0, 0, 0, 1, 1, int(fix_diaphragm_vertical_rotation))
        ops.rigidDiaphragm(3, master_node, *slave_nodes)
        # 楼板竖向协调：上起墙底等楼面节点的 UZ 经主节点由落地墙传至基础。
        for slave_node in slave_nodes:
            ops.equalDOF(master_node, slave_node, 3)
        floor_mass_tonne = floor_mass_by_storey_tonne.get(storey_name, 0.0)
        rotational_mass = floor_rotational_mass_by_storey_tonne_mm2.get(storey_name, 0.0)
        if floor_mass_tonne > 0.0 or rotational_mass > 0.0:
            ops.mass(master_node, floor_mass_tonne, floor_mass_tonne, 0.0, 0.0, 0.0, rotational_mass)
        diaphragm_master_node_tags[storey_name] = master_node
        diaphragm_slave_node_tags[storey_name] = slave_nodes

    ops.constraints("Penalty", penalty_alpha_S, penalty_alpha_M)
    return IfcAllWallsOpenSeesModel(macro_model, wall_models, wall_planes, diaphragm_master_node_tags, diaphragm_slave_node_tags, base_node_tags)


def print_ifc_building_model_summary(model: IfcBuildingOpenSeesModel) -> None:
    """打印三维建筑模型的几何提取和 OpenSees 拓扑摘要。

    参数：
        model：已经完成装配的 IFC 三维 OpenSees 模型。
    """
    facade_names = {"south": "南立面", "west": "西立面", "north": "北立面", "east": "东立面"}
    print("\nMassawa IFC 三维 OpenSees 模型已建立")
    print(f"IFC 文件：{model.macro_model.ifc_path}")
    print(f"模型维数：{ops.getNDM()[0]}D，节点自由度：{ops.getNDF()[0]}")
    print(f"节点数：{len(ops.getNodeTags())}，MasonryMacro3D 单元数：{len(ops.getEleTags())}")
    print(f"基础节点数：{len(model.base_node_tags)}，刚性楼板数：{len(model.diaphragm_master_node_tags)}")
    for facade, layout in model.macro_model.layouts.items():
        extraction = model.macro_model.facades[facade]
        print(f"{facade_names[facade]}：墙体 {len(extraction.source_wall_ids)}，洞口 {len(layout.wall.openings)}，pier {len(layout.piers)}，spandrel {len(layout.spandrels)}，需复核提示 {len(layout.warnings)}")
    print("当前范围：四个连续主立面；尚未加入退台墙、侧翼墙、内部墙和楼板质量。")


def print_ifc_all_walls_model_summary(model: IfcAllWallsOpenSeesModel) -> None:
    """打印全部墙轴三维模型的提取和 OpenSees 拓扑摘要。

    参数：
        model：已经完成装配的 IFC 全墙体三维模型。
    """
    source_wall_ids = {wall_id for extraction in model.macro_model.walls.values() for wall_id in extraction.source_wall_ids}
    opening_count = sum(len(layout.wall.openings) for layout in model.macro_model.layouts.values())
    pier_count = sum(len(layout.piers) for layout in model.macro_model.layouts.values())
    spandrel_count = sum(len(layout.spandrels) for layout in model.macro_model.layouts.values())
    warning_count = sum(len(layout.warnings) for layout in model.macro_model.layouts.values())
    macro_element_count = pier_count + spandrel_count
    print("\nMassawa IFC 全墙体三维 OpenSees 模型已建立")
    print(f"IFC 文件：{model.macro_model.ifc_path}")
    print(f"模型维数：{ops.getNDM()[0]}D，节点自由度：{ops.getNDF()[0]}")
    print(f"IFC 墙体数：{len(source_wall_ids)}，建模墙片数：{len(model.macro_model.walls)}")
    print(f"洞口数：{opening_count}，pier 数：{pier_count}，spandrel 数：{spandrel_count}")
    print(f"节点数：{len(ops.getNodeTags())}，MasonryMacro3D 单元数：{macro_element_count}")
    print(f"基础节点数：{len(model.base_node_tags)}，刚性楼板数：{len(model.diaphragm_master_node_tags)}，需复核提示：{warning_count}")
    print("当前模型已包含指定三个结构楼层中的全部 IfcWall；楼板质量仍需根据建筑数据另行输入。")


def main() -> None:
    """对项目内 Massawa IFC 直接建立三维砌体 OpenSees 模型。"""
    ifc_path = DEFAULT_IFC_PATH
    parameters = MasonryModelParameters(
        elastic_modulus_MPa=1400.0,
        shear_modulus_MPa=470.0,
        compressive_strength_MPa=3.2,
        cohesion_MPa=0.07,
        diagonal_tensile_strength_MPa=0.10,
        brick_course_height_mm=65.0,
        effective_interlocking_length_mm=250.0,
        initial_vertical_stress_MPa=0.20,
        axial_force_interaction=True,
    )
    model = build_ifc_all_walls_opensees_model(ifc_path, parameters, for_print_model_json=True)
    print_ifc_all_walls_model_summary(model)


__all__ = [
    "DEFAULT_IFC_PATH",
    "DEFAULT_MODEL_REVISION",
    "extract_ifc_floor_areas",
    "extract_ifc_storey_geometry",
    "DEFAULT_MAXIMUM_WALL_WIDTH_MM",
    "DEFAULT_STRUCTURAL_STOREYS",
    "FacadeName",
    "IfcBuildingMacroModel",
    "IfcBuildingOpenSeesModel",
    "IfcAllWallsMacroModel",
    "IfcAllWallsOpenSeesModel",
    "IfcFacadeExtraction",
    "IfcFacadeModel",
    "approximate_opening_as_rectangle",
    "build_ifc_building_layouts",
    "build_ifc_building_opensees_model",
    "build_ifc_all_walls_layouts",
    "build_ifc_all_walls_opensees_model",
    "build_ifc_facade_opensees_model",
    "extract_ifc_facade_wall",
    "print_ifc_building_model_summary",
    "print_ifc_all_walls_model_summary",
]


if __name__ == "__main__":
    main()
