"""根据单面砌体墙的楼层和洞口信息自动划分等效框架几何。

功能：逐层识别 pier，在相邻楼层洞口之间识别 spandrel，生成刚性区域，并把划分结果转换成二维 OpenSees 宏模型。
使用流程：建立 ``WallInput``，调用 ``build_wall_macro_layout`` 检查几何，再调用 ``build_wall_opensees_model`` 创建节点、宏单元和刚性杆。
输入：墙宽、默认墙厚、楼层标高、已归层矩形洞口，以及可选的 WallSegmentInput 分段厚度；实体空隙不生成构件，重叠投影不重复计入。
输出：``WallMacroLayout`` 几何布局，或已经写入当前 OpenSeesPy Domain 的 ``WallOpenSeesModel`` 标签索引。
单位：全部长度采用 mm。
"""

from __future__ import annotations

from dataclasses import dataclass, replace
from math import tan, radians
from typing import Literal

import openseespy.opensees as ops

from .component_builder import create_pier_coupled_element, create_spandrel_coupled_element
from .rinaldin_spring_parameters import effective_pier_height_mm


@dataclass(frozen=True)
class StoreyInput:
    """定义一个楼层的墙体竖向范围及该层实际存在的水平范围。"""

    id: str
    z_bottom_mm: float
    z_top_mm: float
    x_left_mm: float = 0.0
    x_right_mm: float | None = None


@dataclass(frozen=True)
class OpeningInput:
    """定义一个已经人工指定所属楼层的矩形门窗洞口。"""

    id: str
    storey_id: str
    x_left_mm: float
    x_right_mm: float
    z_bottom_mm: float
    z_top_mm: float
    stack_id: str | None = None


@dataclass(frozen=True)
class WallSegmentInput:
    """定义实体墙段：storey_id 为楼层，x_left_mm/x_right_mm 为投影范围，thickness_mm 为实际厚度。"""

    storey_id: str  # 墙段所属楼层 id。
    x_left_mm: float  # 同平面投影后的墙段左端坐标，mm。
    x_right_mm: float  # 同平面投影后的墙段右端坐标，mm。
    thickness_mm: float  # 该墙段的实际厚度，mm。


@dataclass(frozen=True)
class WallInput:
    """定义墙体与洞口；segments 提供分层实体范围和厚度，thickness_mm 兼容原统一厚度输入。"""

    width_mm: float
    thickness_mm: float
    storeys: tuple[StoreyInput, ...]
    openings: tuple[OpeningInput, ...]
    segments: tuple[WallSegmentInput, ...] = ()  # 空元组兼容原来的整层统一厚度输入。


@dataclass(frozen=True)
class PierRegion:
    """保存一个楼层内 pier 的几何范围和 Rinaldin 有效段。"""

    id: str
    storey_id: str
    kind: Literal["pier", "solid_pier"]
    x_left_mm: float
    x_right_mm: float
    x_center_mm: float
    width_mm: float
    z_bottom_mm: float
    z_top_mm: float
    effective_z_bottom_mm: float
    effective_z_top_mm: float
    effective_height_mm: float
    adjacent_opening_ids: tuple[str, ...]
    thickness_mm: float | None = None  # 此 pier 墙段的厚度；None 兼容旧布局。
    partition_group_id: str | None = None  # 同一实心 pier 因厚度变化分出的并联子段。


@dataclass(frozen=True)
class SpandrelRegion:
    """保存上下洞口之间或单侧洞口上方、下方的 spandrel。"""

    id: str
    interface_id: str
    match_kind: Literal["paired", "lower_only", "upper_only", "roof"]
    lower_opening_id: str | None
    upper_opening_id: str | None
    x_left_mm: float
    x_right_mm: float
    x_center_mm: float
    length_mm: float
    z_bottom_mm: float
    z_top_mm: float
    z_center_mm: float
    depth_mm: float
    connected_pier_ids: tuple[str, ...]
    thickness_mm: float | None = None  # 高度内变厚度时为截面面积等效厚度。


@dataclass(frozen=True)
class RigidRegion:
    """保存 pier/spandrel 有效段之外的刚性节点区或楼层传力区。"""

    id: str
    kind: Literal["pier_bottom", "pier_top", "spandrel_left", "spandrel_right", "interface_transfer"]
    x_left_mm: float
    x_right_mm: float
    z_bottom_mm: float
    z_top_mm: float
    connected_component_ids: tuple[str, ...]


@dataclass(frozen=True)
class OpeningMatch:
    """保存一个楼层交界面上已经确定的上下洞口对应关系。"""

    lower_opening_id: str
    upper_opening_id: str
    method: Literal["stack_id", "overlap"]
    overlap_ratio: float


@dataclass(frozen=True)
class _OpeningMatchGroup:
    """保存由水平重叠关系连成的一组上下层洞口。"""

    lower_opening_ids: tuple[str, ...]
    upper_opening_ids: tuple[str, ...]
    method: Literal["stack_id", "overlap"]


@dataclass(frozen=True)
class GeometryWarning:
    """保存需要人工复核的几何问题。"""

    code: str
    message: str
    related_ids: tuple[str, ...]


@dataclass(frozen=True)
class WallMacroLayout:
    """汇总一面墙的等效框架几何划分结果。"""

    wall: WallInput
    piers: tuple[PierRegion, ...]
    spandrels: tuple[SpandrelRegion, ...]
    rigid_regions: tuple[RigidRegion, ...]
    opening_matches: tuple[OpeningMatch, ...]
    warnings: tuple[GeometryWarning, ...]


@dataclass(frozen=True)
class MasonryModelParameters:
    """定义生成 OpenSees 宏单元所需的砌体力学参数。

    参数：
        elastic_modulus_MPa：砌体弹性模量。
        shear_modulus_MPa：砌体剪切模量。
        compressive_strength_MPa：砌体抗压强度。
        cohesion_MPa：灰缝黏聚力。
        diagonal_tensile_strength_MPa：砌体对角抗拉强度。
        brick_course_height_mm：砖层高度。
        effective_interlocking_length_mm：有效咬合长度。
        initial_vertical_stress_MPa：建立材料初始骨架时采用的竖向压应力。
        axial_force_interaction：是否在分析中按宏单元实时轴力更新弯曲和剪切承载力。
    """

    elastic_modulus_MPa: float
    shear_modulus_MPa: float
    compressive_strength_MPa: float
    cohesion_MPa: float
    diagonal_tensile_strength_MPa: float
    brick_course_height_mm: float
    effective_interlocking_length_mm: float
    initial_vertical_stress_MPa: float
    axial_force_interaction: bool = True


@dataclass(frozen=True)
class WallPlane3D:
    """定义二维墙面局部坐标在三维模型中的位置和方向。"""

    origin_global_mm: tuple[float, float, float]
    tangent_vector: tuple[float, float, float]
    normal_vector: tuple[float, float, float]


@dataclass(frozen=True)
class WallOpenSeesModel:
    """保存单片墙 OpenSees 模型的节点、单元、材料和刚性连接。"""

    layout: WallMacroLayout
    node_tags: dict[tuple[float, float], int]
    global_node_coordinates: dict[int, tuple[float, ...]]
    pier_element_tags: dict[str, int]
    spandrel_element_tags: dict[str, int]
    rigid_links: tuple[tuple[int, int], ...]
    material_tags: dict[str, dict[str, int]]
    base_node_tags: tuple[int, ...]


def storey_wall_segments(wall: WallInput, storey: StoreyInput) -> tuple[WallSegmentInput, ...]:
    """按水平范围合并实体投影，重叠处取最大厚度，避免退进墙投影后重复计入。

    参数：
        wall：带可选分段厚度的墙体输入。
        storey：需要提取实体范围的楼层。
    """
    if not wall.segments:
        return (WallSegmentInput(storey.id, storey.x_left_mm, wall.width_mm if storey.x_right_mm is None else storey.x_right_mm, wall.thickness_mm),)
    segments = [segment for segment in wall.segments if segment.storey_id == storey.id]
    boundaries = sorted({value for segment in segments for value in (segment.x_left_mm, segment.x_right_mm)})
    result: list[WallSegmentInput] = []
    for left, right in zip(boundaries, boundaries[1:]):
        active = [segment for segment in segments if segment.x_left_mm < right and segment.x_right_mm > left]
        if not active:
            continue
        thickness = max(segment.thickness_mm for segment in active)
        if result and abs(result[-1].x_right_mm - left) < 1.0e-6 and abs(result[-1].thickness_mm - thickness) < 1.0e-6:
            result[-1] = replace(result[-1], x_right_mm=right)
        else:
            result.append(WallSegmentInput(storey.id, left, right, thickness))
    return tuple(result)


def pier_thickness_mm(wall: WallInput, pier: PierRegion) -> float:
    """读取 pier 实际厚度；旧布局未指定时使用墙体统一厚度。

    参数：
        wall：pier 所属墙体。
        pier：目标 pier 几何。
    """
    return getattr(pier, "thickness_mm", None) or wall.thickness_mm


def _validate_wall_input(wall: WallInput, tolerance_mm: float) -> tuple[StoreyInput, ...]:
    """检查墙体输入并返回按标高排列的楼层。

    参数：
        wall：待检查的墙体输入。
        tolerance_mm：几何比较容差。
    """
    if wall.width_mm <= 0.0 or wall.thickness_mm <= 0.0:
        raise ValueError("墙宽和墙厚必须大于 0")
    if not wall.storeys:
        raise ValueError("墙体至少需要一个楼层")

    storeys = tuple(sorted(wall.storeys, key=lambda item: item.z_bottom_mm))
    if len({storey.id for storey in storeys}) != len(storeys):
        raise ValueError("楼层 id 不能重复")
    for storey in storeys:
        if storey.z_top_mm <= storey.z_bottom_mm:
            raise ValueError(f"楼层 {storey.id} 的顶部标高必须高于底部标高")
        storey_right_mm = wall.width_mm if storey.x_right_mm is None else storey.x_right_mm
        if storey.x_left_mm < -tolerance_mm or storey_right_mm > wall.width_mm + tolerance_mm or storey_right_mm <= storey.x_left_mm:
            raise ValueError(f"楼层 {storey.id} 的墙体水平范围必须位于整面墙范围内")
    for lower, upper in zip(storeys, storeys[1:]):
        if abs(lower.z_top_mm - upper.z_bottom_mm) > tolerance_mm:
            raise ValueError(f"相邻楼层 {lower.id} 和 {upper.id} 的交界标高不一致")

    storey_by_id = {storey.id: storey for storey in storeys}
    for segment in wall.segments:
        if segment.storey_id not in storey_by_id or segment.thickness_mm <= 0.0:
            raise ValueError("墙段必须属于已有楼层且厚度为正")
        storey = storey_by_id[segment.storey_id]
        if segment.x_left_mm < storey.x_left_mm - tolerance_mm or segment.x_right_mm > (wall.width_mm if storey.x_right_mm is None else storey.x_right_mm) + tolerance_mm or segment.x_right_mm <= segment.x_left_mm:
            raise ValueError("墙段水平范围必须位于所属楼层内")
    if len({opening.id for opening in wall.openings}) != len(wall.openings):
        raise ValueError("洞口 id 不能重复")
    for opening in wall.openings:
        if opening.storey_id not in storey_by_id:
            raise ValueError(f"洞口 {opening.id} 引用了不存在的楼层 {opening.storey_id}")
        storey = storey_by_id[opening.storey_id]
        storey_right_mm = wall.width_mm if storey.x_right_mm is None else storey.x_right_mm
        if opening.x_left_mm < storey.x_left_mm - tolerance_mm or opening.x_right_mm > storey_right_mm + tolerance_mm or opening.x_right_mm <= opening.x_left_mm:
            raise ValueError(f"洞口 {opening.id} 的水平范围无效")
        if opening.z_bottom_mm < storey.z_bottom_mm - tolerance_mm or opening.z_top_mm > storey.z_top_mm + tolerance_mm or opening.z_top_mm <= opening.z_bottom_mm:
            raise ValueError(f"洞口 {opening.id} 的竖向范围不在所属楼层内")

    for storey in storeys:
        openings = sorted((opening for opening in wall.openings if opening.storey_id == storey.id), key=lambda item: item.x_left_mm)
        for left, right in zip(openings, openings[1:]):
            if right.x_left_mm < left.x_right_mm - tolerance_mm:
                raise ValueError(f"楼层 {storey.id} 的洞口 {left.id} 和 {right.id} 水平投影重叠")
        stack_ids = [opening.stack_id for opening in openings if opening.stack_id is not None]
        if len(stack_ids) != len(set(stack_ids)):
            raise ValueError(f"楼层 {storey.id} 中同一个 stack_id 只能出现一次")
    return storeys


def _openings_by_storey(wall: WallInput, storeys: tuple[StoreyInput, ...]) -> dict[str, tuple[OpeningInput, ...]]:
    """按楼层整理并水平排序洞口。

    参数：
        wall：墙体输入。
        storeys：已经按标高排序的楼层。
    """
    return {storey.id: tuple(sorted((opening for opening in wall.openings if opening.storey_id == storey.id), key=lambda item: item.x_left_mm)) for storey in storeys}


def _effective_pier_segment(storey: StoreyInput, x_center_mm: float, width_mm: float, adjacent_openings: tuple[OpeningInput, ...]) -> tuple[float, float, float]:
    """根据相邻洞口角点的 30°投影计算 pier 有效段。

    参数：
        storey：pier 所在楼层。
        x_center_mm：pier 中心横坐标。
        width_mm：pier 墙面内宽度。
        adjacent_openings：pier 左右直接相邻的洞口。
    """
    storey_height_mm = storey.z_top_mm - storey.z_bottom_mm
    if not adjacent_openings:
        return storey.z_bottom_mm, storey.z_top_mm, storey_height_mm

    projected_bottoms: list[float] = []
    projected_tops: list[float] = []
    slope = tan(radians(30.0))
    for opening in adjacent_openings:
        if opening.x_right_mm <= x_center_mm:
            horizontal_distance_mm = x_center_mm - opening.x_right_mm
        else:
            horizontal_distance_mm = opening.x_left_mm - x_center_mm
        projected_bottoms.append(max(storey.z_bottom_mm, opening.z_bottom_mm - horizontal_distance_mm * slope))
        projected_tops.append(min(storey.z_top_mm, opening.z_top_mm + horizontal_distance_mm * slope))

    conventional_bottom_mm = min(projected_bottoms)
    conventional_top_mm = max(projected_tops)
    conventional_height_mm = conventional_top_mm - conventional_bottom_mm
    effective_height = effective_pier_height_mm(conventional_height_mm, storey_height_mm, width_mm)
    center_mm = 0.5 * (conventional_bottom_mm + conventional_top_mm)
    effective_bottom_mm = center_mm - effective_height / 2.0
    effective_top_mm = center_mm + effective_height / 2.0
    if effective_bottom_mm < storey.z_bottom_mm:
        effective_top_mm += storey.z_bottom_mm - effective_bottom_mm
        effective_bottom_mm = storey.z_bottom_mm
    if effective_top_mm > storey.z_top_mm:
        effective_bottom_mm -= effective_top_mm - storey.z_top_mm
        effective_top_mm = storey.z_top_mm
    return effective_bottom_mm, effective_top_mm, effective_height


def _build_piers(storeys: tuple[StoreyInput, ...], openings_by_storey: dict[str, tuple[OpeningInput, ...]], wall: WallInput, min_pier_width_mm: float, tolerance_mm: float, warnings: list[GeometryWarning]) -> list[PierRegion]:
    """逐层用洞口水平投影的补集生成 pier。

    参数：
        storeys：按标高排序的楼层。
        openings_by_storey：各楼层已经排序的洞口。
        wall：墙体总宽度及各层实际墙段。
        min_pier_width_mm：自动接受的最小 pier 宽度。
        tolerance_mm：几何比较容差。
        warnings：追加几何警告的列表。
    """
    piers: list[PierRegion] = []
    for storey in storeys:
        openings = openings_by_storey[storey.id]
        storey_right_mm = wall.width_mm if storey.x_right_mm is None else storey.x_right_mm
        boundaries = (storey.x_left_mm, *(value for opening in openings for value in (opening.x_left_mm, opening.x_right_mm)), storey_right_mm)
        solid_intervals = [(boundaries[index], boundaries[index + 1]) for index in range(0, len(boundaries) - 1, 2)]
        segments: list[tuple[float, float, float, str]] = []
        for interval_index, (left, right) in enumerate(solid_intervals):
            previous_right = None
            group_index = 0
            for segment in storey_wall_segments(wall, storey):
                piece_left, piece_right = max(left, segment.x_left_mm), min(right, segment.x_right_mm)
                if piece_right - piece_left <= tolerance_mm:
                    continue
                if previous_right is None or piece_left - previous_right > tolerance_mm:
                    group_index += 1
                segments.append((piece_left, piece_right, segment.thickness_mm, f"PART_{storey.id}_{interval_index}_{group_index}"))
                previous_right = piece_right
        for index, (x_left_mm, x_right_mm, thickness_mm, group_id) in enumerate(segments, start=1):
            width_mm = x_right_mm - x_left_mm
            if width_mm <= tolerance_mm:
                continue
            pier_id = f"P_{storey.id}_{index}"
            if width_mm < min_pier_width_mm:
                warnings.append(GeometryWarning("narrow_pier", f"pier {pier_id} 宽度 {width_mm:g} mm 小于设定下限 {min_pier_width_mm:g} mm", (pier_id,)))
            adjacent_openings = tuple(opening for opening in openings if abs(opening.x_right_mm - x_left_mm) <= tolerance_mm or abs(opening.x_left_mm - x_right_mm) <= tolerance_mm)
            effective_bottom_mm, effective_top_mm, effective_height = _effective_pier_segment(storey, 0.5 * (x_left_mm + x_right_mm), width_mm, adjacent_openings)
            piers.append(PierRegion(pier_id, storey.id, "solid_pier" if not openings else "pier", x_left_mm, x_right_mm, 0.5 * (x_left_mm + x_right_mm), width_mm, storey.z_bottom_mm, storey.z_top_mm, effective_bottom_mm, effective_top_mm, effective_height, tuple(opening.id for opening in adjacent_openings), thickness_mm, group_id))
    return piers


def _overlap_ratio(lower: OpeningInput, upper: OpeningInput) -> float:
    """计算两个洞口水平投影相对于较窄洞口的重叠率。

    参数：
        lower：下层洞口。
        upper：上层洞口。
    """
    overlap_mm = max(0.0, min(lower.x_right_mm, upper.x_right_mm) - max(lower.x_left_mm, upper.x_left_mm))
    return overlap_mm / min(lower.x_right_mm - lower.x_left_mm, upper.x_right_mm - upper.x_left_mm)


def _match_openings(lower_openings: tuple[OpeningInput, ...], upper_openings: tuple[OpeningInput, ...], overlap_threshold: float) -> tuple[list[_OpeningMatchGroup], list[OpeningMatch], set[str], set[str]]:
    """使用 stack_id 和水平重叠连通组匹配相邻楼层洞口。

    参数：
        lower_openings：交界面下方楼层洞口。
        upper_openings：交界面上方楼层洞口。
        overlap_threshold：允许自动匹配的最小水平重叠率。
    """
    groups: list[_OpeningMatchGroup] = []
    matches: list[OpeningMatch] = []
    used_lower: set[str] = set()
    used_upper: set[str] = set()
    upper_by_stack = {opening.stack_id: opening for opening in upper_openings if opening.stack_id is not None}
    for lower in lower_openings:
        upper = upper_by_stack.get(lower.stack_id) if lower.stack_id is not None else None
        if upper is not None:
            groups.append(_OpeningMatchGroup((lower.id,), (upper.id,), "stack_id"))
            matches.append(OpeningMatch(lower.id, upper.id, "stack_id", _overlap_ratio(lower, upper)))
            used_lower.add(lower.id)
            used_upper.add(upper.id)

    candidates: list[tuple[OpeningInput, OpeningInput, float]] = []
    for lower in lower_openings:
        if lower.id in used_lower:
            continue
        for upper in upper_openings:
            if upper.id in used_upper:
                continue
            ratio = _overlap_ratio(lower, upper)
            if ratio >= overlap_threshold:
                candidates.append((lower, upper, ratio))

    # 把一对多、多对一及多对多关系视为二分图连通组，避免同一墙带在交界面上下各生成一套 spandrel。
    adjacency: dict[tuple[str, str], set[tuple[str, str]]] = {}
    ratio_by_pair: dict[tuple[str, str], float] = {}
    for lower, upper, ratio in candidates:
        lower_key = ("lower", lower.id)
        upper_key = ("upper", upper.id)
        adjacency.setdefault(lower_key, set()).add(upper_key)
        adjacency.setdefault(upper_key, set()).add(lower_key)
        ratio_by_pair[(lower.id, upper.id)] = ratio

    unvisited = set(adjacency)
    while unvisited:
        pending = [min(unvisited)]
        component: set[tuple[str, str]] = set()
        while pending:
            node = pending.pop()
            if node in component:
                continue
            component.add(node)
            pending.extend(adjacency[node] - component)
        unvisited -= component
        lower_ids = tuple(sorted(node_id for side, node_id in component if side == "lower"))
        upper_ids = tuple(sorted(node_id for side, node_id in component if side == "upper"))
        groups.append(_OpeningMatchGroup(lower_ids, upper_ids, "overlap"))
        used_lower.update(lower_ids)
        used_upper.update(upper_ids)
        for lower_id in lower_ids:
            for upper_id in upper_ids:
                ratio = ratio_by_pair.get((lower_id, upper_id))
                if ratio is not None:
                    matches.append(OpeningMatch(lower_id, upper_id, "overlap", ratio))
    return groups, matches, used_lower, used_upper


def _flanking_piers(opening: OpeningInput, piers: tuple[PierRegion, ...], tolerance_mm: float) -> tuple[PierRegion | None, PierRegion | None]:
    """寻找一个洞口左右两侧直接相邻的 pier。

    参数：
        opening：目标洞口。
        piers：洞口所属楼层的 pier。
        tolerance_mm：几何比较容差。
    """
    left = next((pier for pier in piers if abs(pier.x_right_mm - opening.x_left_mm) <= tolerance_mm), None)
    right = next((pier for pier in piers if abs(pier.x_left_mm - opening.x_right_mm) <= tolerance_mm), None)
    return left, right


def _build_spandrels(storeys: tuple[StoreyInput, ...], openings_by_storey: dict[str, tuple[OpeningInput, ...]], piers: list[PierRegion], overlap_threshold: float, tolerance_mm: float, warnings: list[GeometryWarning]) -> tuple[list[SpandrelRegion], list[OpeningMatch]]:
    """在相邻楼层洞口之间及顶层洞口上方生成 spandrel。

    参数：
        storeys：按标高排序的楼层。
        openings_by_storey：各楼层洞口。
        piers：已经生成的全部 pier。
        overlap_threshold：洞口自动匹配的最小重叠率。
        tolerance_mm：几何比较容差。
        warnings：追加几何警告的列表。
    """
    opening_by_id = {opening.id: opening for openings in openings_by_storey.values() for opening in openings}
    piers_by_storey = {storey.id: tuple(pier for pier in piers if pier.storey_id == storey.id) for storey in storeys}
    spandrels: list[SpandrelRegion] = []
    all_matches: list[OpeningMatch] = []

    def add_spandrel(interface_id: str, match_kind: Literal["paired", "lower_only", "upper_only", "roof"], lower: OpeningInput | None, upper: OpeningInput | None, x_left_mm: float, x_right_mm: float, z_bottom_mm: float, z_top_mm: float, connected_pier_ids: tuple[str, ...] | None = None) -> None:
        """根据已经确定的洞口关系追加一个 spandrel。

        参数：
            interface_id：spandrel 所属楼层交界面。
            match_kind：洞口匹配类型。
            lower：下层洞口；单侧情况允许为 None。
            upper：上层洞口；单侧情况允许为 None。
            x_left_mm：spandrel 有效段左边界。
            x_right_mm：spandrel 有效段右边界。
            z_bottom_mm：spandrel 底部标高。
            z_top_mm：spandrel 顶部标高。
            connected_pier_ids：明确指定的相邻 pier；None 时由 lower 和 upper 自动寻找。
        """
        spandrel_id = f"S_{len(spandrels) + 1}"
        if x_right_mm - x_left_mm <= tolerance_mm or z_top_mm - z_bottom_mm <= tolerance_mm:
            related_ids = tuple(opening.id for opening in (lower, upper) if opening is not None)
            warnings.append(GeometryWarning("invalid_spandrel_region", f"{spandrel_id} 没有正的有效长度或截面高度，已跳过", related_ids))
            return
        if connected_pier_ids is None:
            connected_piers: list[PierRegion] = []
            for opening in (lower, upper):
                if opening is None:
                    continue
                left_pier, right_pier = _flanking_piers(opening, piers_by_storey[opening.storey_id], tolerance_mm)
                connected_piers.extend(pier for pier in (left_pier, right_pier) if pier is not None)
            unique_pier_ids = tuple(dict.fromkeys(pier.id for pier in connected_piers))
        else:
            unique_pier_ids = tuple(dict.fromkeys(connected_pier_ids))
        if len(unique_pier_ids) < 2:
            warnings.append(GeometryWarning("unconnected_spandrel", f"{spandrel_id} 未找到完整的左右 pier", tuple(opening.id for opening in (lower, upper) if opening is not None)))
        spandrels.append(SpandrelRegion(spandrel_id, interface_id, match_kind, lower.id if lower else None, upper.id if upper else None, x_left_mm, x_right_mm, 0.5 * (x_left_mm + x_right_mm), x_right_mm - x_left_mm, z_bottom_mm, z_top_mm, 0.5 * (z_bottom_mm + z_top_mm), z_top_mm - z_bottom_mm, unique_pier_ids))

    for lower_storey, upper_storey in zip(storeys, storeys[1:]):
        lower_openings = openings_by_storey[lower_storey.id]
        upper_openings = openings_by_storey[upper_storey.id]
        groups, matches, used_lower, used_upper = _match_openings(lower_openings, upper_openings, overlap_threshold)
        all_matches.extend(matches)
        interface_id = f"I_{lower_storey.id}_{upper_storey.id}"
        for group in groups:
            grouped_lower = tuple(sorted((opening_by_id[opening_id] for opening_id in group.lower_opening_ids), key=lambda opening: opening.x_left_mm))
            grouped_upper = tuple(sorted((opening_by_id[opening_id] for opening_id in group.upper_opening_ids), key=lambda opening: opening.x_left_mm))
            if len(grouped_lower) == len(grouped_upper) == 1:
                lower = grouped_lower[0]
                upper = grouped_upper[0]
                add_spandrel(interface_id, "paired", lower, upper, 0.5 * (lower.x_left_mm + upper.x_left_mm), 0.5 * (lower.x_right_mm + upper.x_right_mm), lower.z_top_mm, upper.z_bottom_mm)
                continue

            # 多个洞口对应另一个楼层的较少洞口时，以洞口较多的一侧划分水平单元，并统一采用整组洞口之间的竖向墙带。
            primary_openings = grouped_lower if len(grouped_lower) >= len(grouped_upper) else grouped_upper
            secondary_openings = grouped_upper if primary_openings is grouped_lower else grouped_lower
            connected_ids_by_primary: list[list[str]] = [[] for _ in primary_openings]
            for index, opening in enumerate(primary_openings):
                left_pier, right_pier = _flanking_piers(opening, piers_by_storey[opening.storey_id], tolerance_mm)
                connected_ids_by_primary[index].extend(pier.id for pier in (left_pier, right_pier) if pier is not None)
            for opening in secondary_openings:
                left_pier, right_pier = _flanking_piers(opening, piers_by_storey[opening.storey_id], tolerance_mm)
                for pier in (left_pier, right_pier):
                    if pier is None:
                        continue
                    nearest_index = min(range(len(primary_openings)), key=lambda index: abs(primary_openings[index].x_left_mm + primary_openings[index].x_right_mm - 2.0 * pier.x_center_mm))
                    connected_ids_by_primary[nearest_index].append(pier.id)

            z_bottom_mm = max(opening.z_top_mm for opening in grouped_lower)
            z_top_mm = min(opening.z_bottom_mm for opening in grouped_upper)
            for index, primary in enumerate(primary_openings):
                if primary in grouped_lower:
                    lower = primary
                    upper = max(grouped_upper, key=lambda opening: _overlap_ratio(primary, opening))
                else:
                    lower = max(grouped_lower, key=lambda opening: _overlap_ratio(opening, primary))
                    upper = primary
                add_spandrel(interface_id, "paired", lower, upper, primary.x_left_mm, primary.x_right_mm, z_bottom_mm, z_top_mm, tuple(connected_ids_by_primary[index]))
        for lower in lower_openings:
            if lower.id not in used_lower:
                add_spandrel(interface_id, "lower_only", lower, None, lower.x_left_mm, lower.x_right_mm, lower.z_top_mm, lower_storey.z_top_mm)
        for upper in upper_openings:
            if upper.id not in used_upper:
                add_spandrel(interface_id, "upper_only", None, upper, upper.x_left_mm, upper.x_right_mm, upper_storey.z_bottom_mm, upper.z_bottom_mm)

    roof_storey = storeys[-1]
    for opening in openings_by_storey[roof_storey.id]:
        add_spandrel(f"ROOF_{roof_storey.id}", "roof", opening, None, opening.x_left_mm, opening.x_right_mm, opening.z_top_mm, roof_storey.z_top_mm)
    return spandrels, all_matches


def _split_spandrels_by_thickness(wall: WallInput, spandrels: list[SpandrelRegion], piers: list[PierRegion], tolerance_mm: float) -> list[SpandrelRegion]:
    """沿水平厚度变化拆分 spandrel；截面高度内不同厚度采用面积等效厚度。

    参数：
        wall：包含分段厚度的墙体。
        spandrels：原始 spandrel 划分。
        piers：用于保留原梁左右端的 pier 连接。
        tolerance_mm：忽略零长度墙段的容差。
    """
    pier_by_id = {pier.id: pier for pier in piers}
    result: list[SpandrelRegion] = []
    for beam in spandrels:
        layers = [(storey, segment) for storey in wall.storeys for segment in storey_wall_segments(wall, storey) if min(storey.z_top_mm, beam.z_top_mm) - max(storey.z_bottom_mm, beam.z_bottom_mm) > tolerance_mm and min(segment.x_right_mm, beam.x_right_mm) - max(segment.x_left_mm, beam.x_left_mm) > tolerance_mm]
        cuts = sorted({beam.x_left_mm, beam.x_right_mm, *(max(beam.x_left_mm, min(beam.x_right_mm, x)) for _, segment in layers for x in (segment.x_left_mm, segment.x_right_mm))})
        pieces: list[tuple[float, float, float]] = []
        for left, right in zip(cuts, cuts[1:]):
            thickness = sum((min(storey.z_top_mm, beam.z_top_mm) - max(storey.z_bottom_mm, beam.z_bottom_mm)) * segment.thickness_mm for storey, segment in layers if segment.x_left_mm < right and segment.x_right_mm > left) / beam.depth_mm
            if thickness <= 0.0 or right - left <= tolerance_mm:
                continue
            if pieces and abs(pieces[-1][1] - left) <= tolerance_mm and abs(pieces[-1][2] - thickness) <= tolerance_mm:
                pieces[-1] = (pieces[-1][0], right, thickness)
            else:
                pieces.append((left, right, thickness))
        for index, (left, right, thickness) in enumerate(pieces, start=1):
            connected_ids = tuple(pier_id for pier_id in beam.connected_pier_ids if (pier_by_id[pier_id].x_center_mm < beam.x_center_mm and abs(left - beam.x_left_mm) <= tolerance_mm) or (pier_by_id[pier_id].x_center_mm >= beam.x_center_mm and abs(right - beam.x_right_mm) <= tolerance_mm))
            result.append(replace(beam, id=beam.id if len(pieces) == 1 else f"{beam.id}_PART_{index}", x_left_mm=left, x_right_mm=right, x_center_mm=0.5 * (left + right), length_mm=right - left, thickness_mm=thickness, connected_pier_ids=connected_ids))
    return result


def _build_rigid_regions(storeys: tuple[StoreyInput, ...], openings_by_storey: dict[str, tuple[OpeningInput, ...]], piers: list[PierRegion], spandrels: list[SpandrelRegion], tolerance_mm: float) -> list[RigidRegion]:
    """根据构件有效段和连接关系生成刚性区域。

    参数：
        storeys：按标高排序的楼层。
        openings_by_storey：各楼层洞口。
        piers：全部 pier。
        spandrels：全部 spandrel。
        tolerance_mm：几何比较容差。
    """
    rigid_regions: list[RigidRegion] = []
    pier_by_id = {pier.id: pier for pier in piers}
    # 同一实心墙肢按厚度分出的子肢在上下端刚接，作为并联构件，而不是互相独立的悬臂。
    partition_groups: dict[str, list[PierRegion]] = {}
    for pier in piers:
        if pier.partition_group_id is not None:
            partition_groups.setdefault(pier.partition_group_id, []).append(pier)
    for group_id, group in partition_groups.items():
        if len(group) < 2:
            continue
        for side, elevation in (("bottom", group[0].z_bottom_mm), ("top", group[0].z_top_mm)):
            rigid_regions.append(RigidRegion(f"R_{group_id}_{side}", "interface_transfer", min(pier.x_center_mm for pier in group), max(pier.x_center_mm for pier in group), elevation, elevation, tuple(pier.id for pier in group)))
    for pier in piers:
        if pier.effective_z_bottom_mm - pier.z_bottom_mm > tolerance_mm:
            rigid_regions.append(RigidRegion(f"R_{pier.id}_bottom", "pier_bottom", pier.x_left_mm, pier.x_right_mm, pier.z_bottom_mm, pier.effective_z_bottom_mm, (pier.id,)))
        if pier.z_top_mm - pier.effective_z_top_mm > tolerance_mm:
            rigid_regions.append(RigidRegion(f"R_{pier.id}_top", "pier_top", pier.x_left_mm, pier.x_right_mm, pier.effective_z_top_mm, pier.z_top_mm, (pier.id,)))

    for spandrel in spandrels:
        connected_piers = tuple(pier_by_id[pier_id] for pier_id in spandrel.connected_pier_ids)
        left_candidates = [pier for pier in connected_piers if pier.x_center_mm < spandrel.x_center_mm]
        right_candidates = [pier for pier in connected_piers if pier.x_center_mm > spandrel.x_center_mm]
        if left_candidates:
            left_joint_mm = max(pier.x_center_mm for pier in left_candidates)
            if spandrel.x_left_mm - left_joint_mm > tolerance_mm:
                rigid_regions.append(RigidRegion(f"R_{spandrel.id}_left", "spandrel_left", left_joint_mm, spandrel.x_left_mm, spandrel.z_bottom_mm, spandrel.z_top_mm, tuple(pier.id for pier in left_candidates) + (spandrel.id,)))
        if right_candidates:
            right_joint_mm = min(pier.x_center_mm for pier in right_candidates)
            if right_joint_mm - spandrel.x_right_mm > tolerance_mm:
                rigid_regions.append(RigidRegion(f"R_{spandrel.id}_right", "spandrel_right", spandrel.x_right_mm, right_joint_mm, spandrel.z_bottom_mm, spandrel.z_top_mm, tuple(pier.id for pier in right_candidates) + (spandrel.id,)))

    piers_by_storey = {storey.id: tuple(pier for pier in piers if pier.storey_id == storey.id) for storey in storeys}
    for lower, upper in zip(storeys, storeys[1:]):
        if openings_by_storey[lower.id] and openings_by_storey[upper.id]:
            continue
        interface_piers = (*piers_by_storey[lower.id], *piers_by_storey[upper.id])
        # 只连接上下层实体投影有重叠的墙肢，不能跨越没有墙体的间隙整层刚接。
        adjacency = {pier.id: set() for pier in interface_piers}
        for lower_pier in piers_by_storey[lower.id]:
            for upper_pier in piers_by_storey[upper.id]:
                if min(lower_pier.x_right_mm, upper_pier.x_right_mm) - max(lower_pier.x_left_mm, upper_pier.x_left_mm) > tolerance_mm:
                    adjacency[lower_pier.id].add(upper_pier.id)
                    adjacency[upper_pier.id].add(lower_pier.id)
        unvisited = set(adjacency)
        while unvisited:
            pending = [min(unvisited)]
            component: set[str] = set()
            while pending:
                pier_id = pending.pop()
                if pier_id not in component:
                    component.add(pier_id)
                    pending.extend(adjacency[pier_id] - component)
            unvisited -= component
            x_values = [pier_by_id[pier_id].x_center_mm for pier_id in component]
            if max(x_values) - min(x_values) > tolerance_mm:
                rigid_regions.append(RigidRegion(f"R_I_{lower.id}_{upper.id}_{min(component)}", "interface_transfer", min(x_values), max(x_values), lower.z_top_mm, lower.z_top_mm, tuple(sorted(component))))
    return rigid_regions


def build_wall_macro_layout(wall: WallInput, *, overlap_threshold: float = 0.2, min_pier_width_mm: float = 300.0, tolerance_mm: float = 1.0e-6) -> WallMacroLayout:
    """生成一面开洞砌体墙的 pier、spandrel 和刚性区域。

    参数：
        wall：墙体、楼层和已归层洞口输入。
        overlap_threshold：上下洞口自动匹配所需的最小水平重叠率。
        min_pier_width_mm：窄 pier 警告阈值。
        tolerance_mm：几何比较容差。
    """
    if not 0.0 < overlap_threshold <= 1.0:
        raise ValueError("overlap_threshold 必须位于 (0, 1] 内")
    if min_pier_width_mm <= 0.0 or tolerance_mm <= 0.0:
        raise ValueError("min_pier_width_mm 和 tolerance_mm 必须大于 0")
    storeys = _validate_wall_input(wall, tolerance_mm)
    openings_by_storey = _openings_by_storey(wall, storeys)
    warnings: list[GeometryWarning] = []
    piers = _build_piers(storeys, openings_by_storey, wall, min_pier_width_mm, tolerance_mm, warnings)
    spandrels, matches = _build_spandrels(storeys, openings_by_storey, piers, overlap_threshold, tolerance_mm, warnings)
    spandrels = _split_spandrels_by_thickness(wall, spandrels, piers, tolerance_mm)
    rigid_regions = _build_rigid_regions(storeys, openings_by_storey, piers, spandrels, tolerance_mm)
    return WallMacroLayout(wall, tuple(piers), tuple(spandrels), tuple(rigid_regions), tuple(matches), tuple(warnings))


def build_wall_opensees_model(layout: WallMacroLayout, parameters: MasonryModelParameters, *, axial_force_by_pier_N: dict[str, float] | None = None, node_tag_start: int = 1, element_tag_start: int = 1, material_tag_start: int = 1, initialize_model: bool = True, fix_base: bool = True, penalty_alpha_S: float = 1.0e12, penalty_alpha_M: float = 1.0e12, for_print_model_json: bool = False, coordinate_precision_digits: int = 6, plane_3d: WallPlane3D | None = None, shared_node_registry: dict[tuple[float, float, float], int] | None = None, configure_constraints: bool = True, spandrel_exclusive_failure_mode: bool = False, local_maximum_iterations: int = 50, local_relative_tolerance: float = 1.0e-8, rigid_floor_in_plane: bool = False) -> WallOpenSeesModel:
    """把单片墙的宏观几何划分写入当前二维或三维 OpenSeesPy 模型。

    pier 和 spandrel 使用 ``masonryMacro`` 两节点单元；有效段与楼层交界之间使用 ``rigidLink beam`` 连接，并建立 ``Penalty`` 约束处理器。函数不施加质量和荷载；调用 ``ops.wipeAnalysis()`` 后需要重新设置约束处理器。

    参数：
        layout：由 ``build_wall_macro_layout`` 得到的墙体几何划分。
        parameters：砌体弹性、强度和灰缝参数。
        axial_force_by_pier_N：各 pier 初始轴压力；未提供的 pier 按初始竖向压应力乘截面面积估算。
        node_tag_start：新建节点 tag 的起始值。
        element_tag_start：新建宏单元 tag 的起始值。
        material_tag_start：宏单元材料 tag 的起始值，每个宏单元连续占用三个 tag。
        initialize_model：是否先清空并建立 ``ndm=2, ndf=3`` 的 OpenSees 模型。
        fix_base：是否固定墙体最低标高的全部节点。
        penalty_alpha_S：Penalty 约束处理器施加单点约束的罚因子。
        penalty_alpha_M：Penalty 约束处理器施加多点约束的罚因子。
        for_print_model_json：是否向宏单元传入 JSON 打印所需截面尺寸。
        coordinate_precision_digits：合并重合节点时保留的小数位数。
        plane_3d：墙体三维平面；None 表示建立二维模型。
        shared_node_registry：多墙三维装配时共用的全局坐标—节点 tag 字典。
        configure_constraints：是否在函数末尾建立 Penalty 约束处理器。
        spandrel_exclusive_failure_mode：是否启用 spandrel 宏单元弯剪互斥破坏模式；默认关闭。
        local_maximum_iterations：每个宏单元内部平衡的最大迭代次数。
        local_relative_tolerance：每个宏单元内部平衡的相对容差。
        rigid_floor_in_plane：二维单墙是否将同一楼层的墙面内水平位移约束为相同。
    """
    if min(node_tag_start, element_tag_start, material_tag_start) <= 0:
        raise ValueError("节点、单元和材料 tag 起始值必须为正整数")
    if penalty_alpha_S <= 0.0 or penalty_alpha_M <= 0.0:
        raise ValueError("Penalty 罚因子必须大于 0")
    parameter_values = tuple(getattr(parameters, field) for field in parameters.__dataclass_fields__ if not isinstance(getattr(parameters, field), bool))
    if any(value <= 0.0 for value in parameter_values):
        raise ValueError("全部砌体模型参数必须大于 0")
    if initialize_model:
        ops.wipe()
        ops.model("basic", "-ndm", 3 if plane_3d else 2, "-ndf", 6 if plane_3d else 3)
    if rigid_floor_in_plane and plane_3d is not None:
        raise ValueError("rigid_floor_in_plane 仅用于二维单墙；三维模型应使用 rigidDiaphragm")

    axial_force_by_pier_N = axial_force_by_pier_N or {}
    next_node_tag = int(node_tag_start)
    next_element_tag = int(element_tag_start)
    next_material_tag = int(material_tag_start)
    node_tags: dict[tuple[float, float], int] = {}
    global_node_coordinates: dict[int, tuple[float, ...]] = {}
    local_x_by_node: dict[int, float] = {}
    pier_element_tags: dict[str, int] = {}
    spandrel_element_tags: dict[str, int] = {}
    material_tags: dict[str, dict[str, int]] = {}
    pier_boundary_nodes: dict[str, tuple[int, int]] = {}
    rigid_pairs: set[tuple[int, int]] = set()
    interface_retained_nodes: set[int] = set()

    def get_node(x_mm: float, z_mm: float) -> int:
        """取得坐标节点；重合坐标只创建一次。

        参数：
            x_mm：墙面内水平坐标。
            z_mm：竖向坐标。
        """
        nonlocal next_node_tag
        key = (round(x_mm, coordinate_precision_digits), round(z_mm, coordinate_precision_digits))
        if key not in node_tags:
            if plane_3d is None:
                node_tag = next_node_tag
                coordinates = (float(x_mm), float(z_mm))
                ops.node(node_tag, *coordinates)
                next_node_tag += 1
            else:
                local_z_origin_mm = min(storey.z_bottom_mm for storey in layout.wall.storeys)
                relative_z_mm = z_mm - local_z_origin_mm
                coordinates_3d = tuple(round(float(plane_3d.origin_global_mm[index] + x_mm * plane_3d.tangent_vector[index] + relative_z_mm * (1.0 if index == 2 else 0.0)), coordinate_precision_digits) for index in range(3))
                global_key = tuple(round(value, coordinate_precision_digits) for value in coordinates_3d)
                if shared_node_registry is not None and global_key in shared_node_registry:
                    node_tag = shared_node_registry[global_key]
                else:
                    node_tag = next_node_tag
                    ops.node(node_tag, *coordinates_3d)
                    if shared_node_registry is not None:
                        shared_node_registry[global_key] = node_tag
                    next_node_tag += 1
                coordinates = coordinates_3d
            node_tags[key] = node_tag
            global_node_coordinates[node_tag] = coordinates
            local_x_by_node[node_tag] = x_mm
        return node_tags[key]

    # 先创建全部 pier 宏单元，并保存有效段端点和楼层边界节点。
    for pier in layout.piers:
        i_node = get_node(pier.x_center_mm, pier.effective_z_bottom_mm)
        j_node = get_node(pier.x_center_mm, pier.effective_z_top_mm)
        bottom_node = get_node(pier.x_center_mm, pier.z_bottom_mm)
        top_node = get_node(pier.x_center_mm, pier.z_top_mm)
        thickness_mm = pier_thickness_mm(layout.wall, pier)
        axial_force_N = axial_force_by_pier_N.get(pier.id, parameters.initial_vertical_stress_MPa * pier.width_mm * thickness_mm)
        tags = create_pier_coupled_element(i_node, j_node, parameters.elastic_modulus_MPa, parameters.shear_modulus_MPa, parameters.compressive_strength_MPa, parameters.cohesion_MPa, parameters.diagonal_tensile_strength_MPa, pier.width_mm, thickness_mm, pier.effective_height_mm, axial_force_N, element_tag=next_element_tag, material_tag_start=next_material_tag, axial_force_interaction=parameters.axial_force_interaction, for_print_model_json=for_print_model_json, wall_normal_vector=plane_3d.normal_vector if plane_3d else None, maximum_iterations=local_maximum_iterations, relative_tolerance=local_relative_tolerance)
        pier_element_tags[pier.id] = next_element_tag
        material_tags[pier.id] = dict(tags["material_tags"])
        pier_boundary_nodes[pier.id] = (bottom_node, top_node)
        next_element_tag += 1
        next_material_tag += 3

    # 再创建全部 spandrel，洞口上下不对齐时仍使用划分阶段确定的有效段。
    spandrel_nodes: dict[str, tuple[int, int]] = {}
    for spandrel in layout.spandrels:
        i_node = get_node(spandrel.x_left_mm, spandrel.z_center_mm)
        j_node = get_node(spandrel.x_right_mm, spandrel.z_center_mm)
        tags = create_spandrel_coupled_element(i_node, j_node, parameters.elastic_modulus_MPa, parameters.shear_modulus_MPa, parameters.cohesion_MPa, spandrel.length_mm, spandrel.depth_mm, spandrel.thickness_mm or layout.wall.thickness_mm, parameters.brick_course_height_mm, parameters.effective_interlocking_length_mm, parameters.initial_vertical_stress_MPa, element_tag=next_element_tag, material_tag_start=next_material_tag, diagonal_tensile_strength_MPa=parameters.diagonal_tensile_strength_MPa, exclusive_failure_mode=spandrel_exclusive_failure_mode, for_print_model_json=for_print_model_json, wall_normal_vector=plane_3d.normal_vector if plane_3d else None, maximum_iterations=local_maximum_iterations, relative_tolerance=local_relative_tolerance)
        spandrel_element_tags[spandrel.id] = next_element_tag
        material_tags[spandrel.id] = dict(tags["material_tags"])
        spandrel_nodes[spandrel.id] = (i_node, j_node)
        next_element_tag += 1
        next_material_tag += 3

    def add_rigid_pair(i_node: int, j_node: int) -> None:
        """记录两个节点属于同一个刚性节点组。

        参数：
            i_node：刚性连接一端的节点 tag。
            j_node：刚性连接另一端的节点 tag。
        """
        if i_node == j_node:
            return
        rigid_pairs.add(tuple(sorted((i_node, j_node))))

    # 把各 pier 的有效段端点连到真实楼层交界标高。
    for pier in layout.piers:
        effective_nodes = (get_node(pier.x_center_mm, pier.effective_z_bottom_mm), get_node(pier.x_center_mm, pier.effective_z_top_mm))
        for effective_node, boundary_node in zip(effective_nodes, pier_boundary_nodes[pier.id]):
            add_rigid_pair(effective_node, boundary_node)

    pier_by_id = {pier.id: pier for pier in layout.piers}
    # 每根 spandrel 的左右端分别连接到上下层相邻 pier，允许洞口错位形成斜向刚性臂。
    for spandrel in layout.spandrels:
        left_node, right_node = spandrel_nodes[spandrel.id]
        for pier_id in spandrel.connected_pier_ids:
            pier = pier_by_id[pier_id]
            target_node = left_node if pier.x_center_mm < spandrel.x_center_mm else right_node
            boundary_node = pier_boundary_nodes[pier_id][0 if abs(pier.z_bottom_mm - spandrel.z_center_mm) <= abs(pier.z_top_mm - spandrel.z_center_mm) else 1]
            add_rigid_pair(target_node, boundary_node)

    # 无洞层与有洞层相接时，用交界面传力区连接错开的 pier 轴线。
    for region in layout.rigid_regions:
        if region.kind != "interface_transfer":
            continue
        interface_piers = tuple(pier_by_id[pier_id] for pier_id in region.connected_component_ids if pier_id in pier_by_id)
        interface_nodes = sorted({get_node(pier.x_center_mm, region.z_bottom_mm) for pier in interface_piers}, key=lambda node_tag: local_x_by_node[node_tag])
        for i_node, j_node in zip(interface_nodes, interface_nodes[1:]):
            add_rigid_pair(i_node, j_node)
        # 有洞层与无洞整墙相接时，以整墙 pier 的交界节点作为刚性组主节点，避免按 tag 偶然选到偏远的开洞层 pier。
        interface_retained_nodes.update(get_node(pier.x_center_mm, region.z_bottom_mm) for pier in interface_piers if pier.kind == "solid_pier")

    minimum_z_mm = min(storey.z_bottom_mm for storey in layout.wall.storeys)
    base_node_tags = tuple(sorted(node_tag for (x_mm, z_mm), node_tag in node_tags.items() if abs(z_mm - minimum_z_mm) <= 10.0 ** (-coordinate_precision_digits)))

    # 将相互连通的刚性边合并为节点组，每组只设一个 retained node，避免同一 constrained node 被重复约束。
    rigid_adjacency: dict[int, set[int]] = {}
    for i_node, j_node in rigid_pairs:
        rigid_adjacency.setdefault(i_node, set()).add(j_node)
        rigid_adjacency.setdefault(j_node, set()).add(i_node)
    pier_boundary_node_tags = {node_tag for boundary_nodes in pier_boundary_nodes.values() for node_tag in boundary_nodes}
    unvisited_nodes = set(rigid_adjacency)
    rigid_links: list[tuple[int, int]] = []
    while unvisited_nodes:
        seed_node = min(unvisited_nodes)
        component_nodes: set[int] = set()
        pending_nodes = [seed_node]
        while pending_nodes:
            node_tag = pending_nodes.pop()
            if node_tag in component_nodes:
                continue
            component_nodes.add(node_tag)
            pending_nodes.extend(rigid_adjacency[node_tag] - component_nodes)
        unvisited_nodes -= component_nodes
        base_preferred_nodes = component_nodes & set(base_node_tags)
        interface_preferred_nodes = component_nodes & interface_retained_nodes
        boundary_preferred_nodes = component_nodes & pier_boundary_node_tags
        retained_node = min(base_preferred_nodes or interface_preferred_nodes or boundary_preferred_nodes or component_nodes)
        for constrained_node in sorted(component_nodes - {retained_node}):
            ops.rigidLink("beam", retained_node, constrained_node)
            rigid_links.append((retained_node, constrained_node))

    if rigid_floor_in_plane:
        # 将刚性杆从节点映射到所属主节点，避免在同一水平自由度上叠加两个多点约束。
        retained_by_constrained = {constrained_node: retained_node for retained_node, constrained_node in rigid_links}
        wall_midpoint_mm = 0.5 * layout.wall.width_mm
        for storey in layout.wall.storeys:
            floor_nodes = {retained_by_constrained.get(node_tag, node_tag) for (x_mm, z_mm), node_tag in node_tags.items() if abs(z_mm - storey.z_top_mm) <= 10.0 ** (-coordinate_precision_digits)}
            if len(floor_nodes) < 2:
                continue
            floor_master = min(floor_nodes, key=lambda node_tag: (abs(local_x_by_node[node_tag] - wall_midpoint_mm), node_tag))
            for floor_slave in sorted(floor_nodes - {floor_master}):
                ops.equalDOF(floor_master, floor_slave, 1)

    if fix_base:
        for node_tag in base_node_tags:
            ops.fix(node_tag, *(1, 1, 1, 1, 1, 1) if plane_3d else (1, 1, 1))
    if configure_constraints:
        ops.constraints("Penalty", penalty_alpha_S, penalty_alpha_M)
    return WallOpenSeesModel(layout, dict(node_tags), global_node_coordinates, pier_element_tags, spandrel_element_tags, tuple(rigid_links), material_tags, base_node_tags)


__all__ = [
    "GeometryWarning",
    "MasonryModelParameters",
    "OpeningInput",
    "OpeningMatch",
    "PierRegion",
    "RigidRegion",
    "SpandrelRegion",
    "StoreyInput",
    "WallInput",
    "WallSegmentInput",
    "storey_wall_segments",
    "pier_thickness_mm",
    "WallMacroLayout",
    "WallOpenSeesModel",
    "WallPlane3D",
    "build_wall_macro_layout",
    "build_wall_opensees_model",
]
