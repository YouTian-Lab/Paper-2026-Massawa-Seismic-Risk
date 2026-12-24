"""Massawa 单体砌体建筑手动 OpenSeesPy 建模模板。

使用流程：
1. 在“参数与手工模型数据”区用 mm 填写楼层、节点、洞口墙框架、完整墙和楼层质量。
2. 运行本文件，程序会检查输入数据并建立 OpenSeesPy 3D 弹性等效框架模型。
3. 如需 pushover，可在文件底部的 run_pushover_analysis 中继续补充侧向荷载模式和分析参数。

输入：本文件后半部分参数区中的 Python 字典和列表。
输出：OpenSeesPy 内存模型；可选输出节点、单元和检查信息。

单位：几何采用 mm，力采用 N，应力采用 MPa = N/mm^2。
"""

from __future__ import annotations

from dataclasses import dataclass
from math import cos, isfinite, pi, radians, sin, sqrt
from pathlib import Path
from typing import Any, Literal

import openseespy.opensees as ops


# =============================================================================
# 函数与类：编号、构件生成、输入校核、建模和分析
# =============================================================================

def node_tag(floor_index: int, node_index: int) -> int:
    """按层顺序和层内编号生成可重复引用的节点号。"""
    if floor_index < 0 or node_index <= 0 or node_index >= 1000:
        raise ValueError("floor_index 需 >= 0，node_index 需在 1 到 999 之间")
    return floor_index * 1000 + node_index


def element_tag() -> int:
    """生成下一个单元号。"""
    global _NEXT_ELEMENT_TAG
    tag = _NEXT_ELEMENT_TAG
    _NEXT_ELEMENT_TAG += 1
    return tag


def make_pier(
    i_floor: int,
    i_node: int,
    j_floor: int,
    j_node: int,
    wall_axis: str | float | None = None,
    width_mm: float = 1000.0,
    depth_mm: float = 500.0,
    *,
    wall_axis_vector: tuple[float, float] | None = None,
) -> dict[str, Any]:
    """生成墙肢构件；墙方向可用 X/Y 或二维平面方向向量定义。"""
    # 使用向量时允许简写为 make_pier(..., 宽度, 厚度, wall_axis_vector=(dx, dy))。
    if wall_axis_vector is not None and isinstance(wall_axis, (int, float)):
        depth_mm = width_mm
        width_mm = float(wall_axis)
        wall_axis = None
    if (wall_axis is None) == (wall_axis_vector is None):
        raise ValueError("wall_axis 和 wall_axis_vector 必须且只能填写一个")

    element: dict[str, Any] = {
        "tag": element_tag(),
        "type": "pier",
        "i": node_tag(i_floor, i_node),
        "j": node_tag(j_floor, j_node),
        "width_mm": width_mm,
        "depth_mm": depth_mm,
    }
    if wall_axis_vector is not None:
        dx, dy = float(wall_axis_vector[0]), float(wall_axis_vector[1])
        if sqrt(dx * dx + dy * dy) <= 1.0e-12:
            raise ValueError("wall_axis_vector 不能是零向量")
        element["wall_axis_vector"] = (dx, dy)
    else:
        element["wall_axis"] = str(wall_axis).upper()
    return element


def make_spandrel(
    i_floor: int,
    i_node: int,
    j_floor: int,
    j_node: int,
    length_mm: float,
    width_mm: float,
    depth_mm: float,
) -> list[dict[str, Any]]:
    """在两输入节点中间生成窗间墙，并在两端自动生成同方向数值刚域。"""
    i_tag = node_tag(i_floor, i_node)
    j_tag = node_tag(j_floor, j_node)
    x_i, y_i, z_i = node_xyz(i_floor, i_node)
    x_j, y_j, z_j = node_xyz(j_floor, j_node)
    dx, dy, dz = x_j - x_i, y_j - y_i, z_j - z_i
    total_length = sqrt(dx * dx + dy * dy + dz * dz)
    if total_length <= 1.0e-9:
        raise ValueError("spandrel 的两个输入节点不能重合")
    if length_mm <= 0.0 or length_mm >= total_length:
        raise ValueError("spandrel 的 length_mm 必须大于 0 且小于两个输入节点间距")
    if abs(dz) > max(total_length * 1.0e-6, 1.0e-6):
        raise ValueError("spandrel 的两个输入节点必须位于同一标高")

    ux, uy, uz = dx / total_length, dy / total_length, dz / total_length
    mid_x, mid_y, mid_z = (x_i + x_j) / 2.0, (y_i + y_j) / 2.0, (z_i + z_j) / 2.0
    half_length = length_mm / 2.0
    left_tag = _make_generated_node(mid_x - ux * half_length, mid_y - uy * half_length, mid_z - uz * half_length)
    right_tag = _make_generated_node(mid_x + ux * half_length, mid_y + uy * half_length, mid_z + uz * half_length)
    wall_vector = (ux, uy)

    return [
        _make_rigid_link_by_tags(i_tag, left_tag, wall_vector),
        {
            "tag": element_tag(),
            "type": "spandrel",
            "i": left_tag,
            "j": right_tag,
            "width_mm": width_mm,
            "depth_mm": depth_mm,
        },
        _make_rigid_link_by_tags(right_tag, j_tag, wall_vector),
    ]


def make_rigid_link(
    i_floor: int,
    i_node: int,
    j_floor: int,
    j_node: int,
    wall_axis: str,
) -> dict[str, Any]:
    """生成单一墙平面方向的数值近似刚域，不需要手动输入截面尺寸。"""
    return {
        "tag": element_tag(),
        "type": "rigid_link",
        "i": node_tag(i_floor, i_node),
        "j": node_tag(j_floor, j_node),
        "wall_axis": wall_axis,
    }


def make_wall(
    bottom_left_tag: int,
    bottom_right_tag: int,
    top_left_tag: int,
    top_right_tag: int,
    thickness_mm: float,
    *,
    shear_area_factor: float = 5.0 / 6.0,
) -> list[dict[str, Any]]:
    """由墙体四个端点生成中心线剪切梁，并在上下边设置墙内刚臂。

    四个节点依次为底部左、底部右、顶部左和顶部右节点。墙体必须竖直，
    上下边长度和方向必须一致；墙长由输入节点坐标自动计算。
    """
    if thickness_mm <= 0.0:
        raise ValueError("完整墙 thickness_mm 必须大于 0")
    if not 0.0 < shear_area_factor <= 1.0:
        raise ValueError("完整墙 shear_area_factor 必须在 0 到 1 之间")

    bottom_left = _node_by_tag(int(bottom_left_tag))
    bottom_right = _node_by_tag(int(bottom_right_tag))
    top_left = _node_by_tag(int(top_left_tag))
    top_right = _node_by_tag(int(top_right_tag))
    bottom_left_xyz = tuple(float(bottom_left[key]) for key in ("x_mm", "y_mm", "z_mm"))
    bottom_right_xyz = tuple(float(bottom_right[key]) for key in ("x_mm", "y_mm", "z_mm"))
    top_left_xyz = tuple(float(top_left[key]) for key in ("x_mm", "y_mm", "z_mm"))
    top_right_xyz = tuple(float(top_right[key]) for key in ("x_mm", "y_mm", "z_mm"))
    tolerance = float(WALL_GEOMETRY_TOLERANCE_MM)

    if abs(bottom_left_xyz[2] - bottom_right_xyz[2]) > tolerance:
        raise ValueError("完整墙底部两个节点必须位于同一标高")
    if abs(top_left_xyz[2] - top_right_xyz[2]) > tolerance:
        raise ValueError("完整墙顶部两个节点必须位于同一标高")
    if top_left_xyz[2] <= bottom_left_xyz[2] + tolerance:
        raise ValueError("完整墙顶部节点必须高于底部节点")

    bottom_dx = bottom_right_xyz[0] - bottom_left_xyz[0]
    bottom_dy = bottom_right_xyz[1] - bottom_left_xyz[1]
    top_dx = top_right_xyz[0] - top_left_xyz[0]
    top_dy = top_right_xyz[1] - top_left_xyz[1]
    bottom_length = sqrt(bottom_dx**2 + bottom_dy**2)
    top_length = sqrt(top_dx**2 + top_dy**2)
    if bottom_length <= tolerance:
        raise ValueError("完整墙左右端点不能重合")
    if abs(bottom_length - top_length) > tolerance:
        raise ValueError("完整墙上下边长度必须一致")
    if sqrt((top_dx - bottom_dx) ** 2 + (top_dy - bottom_dy) ** 2) > tolerance:
        raise ValueError("完整墙上下边方向必须一致，且节点左右顺序应一致")

    # 对应端点必须竖直对齐，从而保证中心线剪切梁为竖向构件。
    for bottom_xyz, top_xyz in ((bottom_left_xyz, top_left_xyz), (bottom_right_xyz, top_right_xyz)):
        if sqrt((top_xyz[0] - bottom_xyz[0]) ** 2 + (top_xyz[1] - bottom_xyz[1]) ** 2) > tolerance:
            raise ValueError("完整墙上下对应端点必须竖直对齐")

    wall_vector = (bottom_dx / bottom_length, bottom_dy / bottom_length)
    bottom_center = tuple(
        (left + right) / 2.0 for left, right in zip(bottom_left_xyz, bottom_right_xyz, strict=True)
    )
    top_center = tuple(
        (left + right) / 2.0 for left, right in zip(top_left_xyz, top_right_xyz, strict=True)
    )
    bottom_center_tag = _make_generated_node(*bottom_center)
    top_center_tag = _make_generated_node(*top_center)

    # 按返回顺序分配单元号，便于在模型日志中检查一组完整墙构件。
    bottom_left_link = _make_rigid_link_by_tags(int(bottom_left_tag), bottom_center_tag, wall_vector)
    bottom_right_link = _make_rigid_link_by_tags(bottom_center_tag, int(bottom_right_tag), wall_vector)
    wall_element: dict[str, Any] = {
        "tag": element_tag(),
        "type": "solid_wall",
        "i": bottom_center_tag,
        "j": top_center_tag,
        "width_mm": 0.5 * (bottom_length + top_length),
        "depth_mm": float(thickness_mm),
        "wall_axis_vector": wall_vector,
        "shear_area_factor": float(shear_area_factor),
    }
    top_left_link = _make_rigid_link_by_tags(int(top_left_tag), top_center_tag, wall_vector)
    top_right_link = _make_rigid_link_by_tags(top_center_tag, int(top_right_tag), wall_vector)
    return [bottom_left_link, bottom_right_link, wall_element, top_left_link, top_right_link]


def make_node(
    floor_index: int,
    node_index: int,
    x_mm: float,
    y_mm: float,
    z_mm: float,
    fix: bool = False,
) -> dict[str, float | int | bool | str]:
    """生成节点字典并登记坐标，便于后续用 node_xy/node_xyz 查询。"""
    tag = node_tag(floor_index, node_index)
    _NODE_COORDS[tag] = (float(x_mm), float(y_mm), float(z_mm))
    return {"tag": tag, "x_mm": x_mm, "y_mm": y_mm, "z_mm": z_mm, "fix": fix}


def node_xyz(floor_index: int, node_index: int) -> tuple[float, float, float]:
    """按 node_tag(floor_index, node_index) 查询节点三维坐标。"""
    tag = node_tag(floor_index, node_index)
    if tag in _NODE_COORDS:
        return _NODE_COORDS[tag]
    for node in globals().get("NODES", []):
        if int(node["tag"]) == tag:
            coords = (float(node["x_mm"]), float(node["y_mm"]), float(node["z_mm"]))
            _NODE_COORDS[tag] = coords
            return coords
    raise KeyError(f"没有找到节点 node_tag({floor_index}, {node_index})")


def node_xy(floor_index: int, node_index: int) -> tuple[float, float]:
    """按 node_tag(floor_index, node_index) 查询节点平面坐标。"""
    x_mm, y_mm, _ = node_xyz(floor_index, node_index)
    return x_mm, y_mm


def offset_xy(floor_index: int, node_index: int, dx_mm: float = 0.0, dy_mm: float = 0.0) -> tuple[float, float]:
    """基于已有节点返回偏移后的平面坐标，方便填写相对坐标。"""
    x_mm, y_mm = node_xy(floor_index, node_index)
    return x_mm + dx_mm, y_mm + dy_mm


def _register_node_table(nodes: list[dict[str, Any]]) -> None:
    """把手写 NODES 表中的坐标登记到查询缓存中。"""
    for node in nodes:
        _NODE_COORDS[int(node["tag"])] = (float(node["x_mm"]), float(node["y_mm"]), float(node["z_mm"]))


def _make_generated_node(x_mm: float, y_mm: float, z_mm: float) -> int:
    """为自动生成的构件端点创建不会与手动节点重复的节点。"""
    global _NEXT_GENERATED_NODE_TAG
    existing_tags = {int(node["tag"]) for node in globals().get("NODES", [])}
    while _NEXT_GENERATED_NODE_TAG in existing_tags:
        _NEXT_GENERATED_NODE_TAG += 1
    tag = _NEXT_GENERATED_NODE_TAG
    _NEXT_GENERATED_NODE_TAG += 1
    node = {"tag": tag, "x_mm": x_mm, "y_mm": y_mm, "z_mm": z_mm, "fix": False, "generated": True}
    globals()["NODES"].append(node)
    _NODE_COORDS[tag] = (float(x_mm), float(y_mm), float(z_mm))
    return tag


def _make_rigid_link_by_tags(
    i_tag: int,
    j_tag: int,
    wall_axis_vector: tuple[float, float],
) -> dict[str, Any]:
    """使用已有节点号生成沿墙方向的数值近似刚域。"""
    return {
        "tag": element_tag(),
        "type": "rigid_link",
        "i": i_tag,
        "j": j_tag,
        "wall_axis_vector": wall_axis_vector,
    }

def _diaphragm_slaves_at_z(z_mm: float, master_tag: int) -> list[int]:
    """收集指定楼板标高的手动结构节点，并排除主节点和自动生成的窗间墙节点。"""
    return [
        int(node["tag"])
        for node in NODES
        if abs(float(node["z_mm"]) - z_mm) <= 1.0e-6
        and int(node["tag"]) != master_tag
        and not bool(node.get("generated", False))
    ]

def _estimate_and_distribute_node_masses() -> dict[int, tuple[float, float, float, float, float, float]]:
    """按楼面面积估算楼层质量，并平均分配给该层刚性楼板的全部节点。"""
    masses: dict[int, tuple[float, float, float, float, float, float]] = {}
    if len(FLOOR_MASS_ESTIMATES) != len(RIGID_DIAPHRAGMS):
        raise ValueError("FLOOR_MASS_ESTIMATES 必须与 RIGID_DIAPHRAGMS 一一对应")

    for estimate, diaphragm in zip(FLOOR_MASS_ESTIMATES, RIGID_DIAPHRAGMS, strict=True):
        node_tags = [int(diaphragm["master"]), *[int(tag) for tag in diaphragm["slaves"]]]  # type: ignore[index]
        if not node_tags:
            raise ValueError(f"标高 {estimate['z_mm']} mm 的刚性楼板没有节点")

        # kg/m2 x m2 / 1000 = tonne；N-mm-s 制下质量单位正好为 tonne。
        floor_mass_tonne = estimate["area_m2"] * estimate["surface_mass_kg_m2"] / 1000.0
        node_mass_tonne = floor_mass_tonne / len(node_tags)
        for tag in node_tags:
            masses[tag] = (node_mass_tonne, node_mass_tonne, 0.0, 0.0, 0.0, 0.0)
    return masses


# =============================================================================
# 输入校核
# =============================================================================


@dataclass(frozen=True)
class Section:
    """保存弹性梁柱或 Timoshenko 剪切梁所需的截面参数。"""

    area_mm2: float
    iy_mm4: float
    iz_mm4: float
    j_mm4: float
    avy_mm2: float | None = None
    avz_mm2: float | None = None


def validate_manual_input() -> None:
    """检查手工输入的节点、材料、构件、质量和刚性楼板是否自洽。"""
    node_tags = [int(node["tag"]) for node in NODES]
    if len(node_tags) != len(set(node_tags)):
        raise ValueError("NODES 中存在重复节点 tag")

    element_tags = [int(element["tag"]) for element in ELEMENTS]
    if len(element_tags) != len(set(element_tags)):
        raise ValueError("ELEMENTS 中存在重复单元 tag")

    node_tag_set = set(node_tags)
    for element in ELEMENTS:
        if int(element["i"]) not in node_tag_set or int(element["j"]) not in node_tag_set:
            raise ValueError(f"单元 {element['tag']} 引用了不存在的节点")
        material_name = _material_name_for_element(element)
        if material_name not in MATERIALS:
            raise ValueError(f"单元 {element['tag']} 引用了不存在的材料 {material_name}")
        if _is_vertical_element(element) and str(element["type"]) in {"pier", "rigid_link", "solid_wall"} and not _has_wall_axis(element):
            raise ValueError(
                f"竖向 {element['type']} 单元 {element['tag']} 必须填写 "
                "wall_axis、wall_axis_vector 或 wall_axis_angle_deg"
            )

    for diaphragm in RIGID_DIAPHRAGMS:
        master = int(diaphragm["master"])
        slaves = [int(tag) for tag in diaphragm["slaves"]]  # type: ignore[index]
        missing = [tag for tag in [master, *slaves] if tag not in node_tag_set]
        if missing:
            raise ValueError(f"rigid diaphragm 引用了不存在的节点: {missing}")

    missing_mass_nodes = [int(tag) for tag in NODE_MASSES_TONNE if int(tag) not in node_tag_set]
    if missing_mass_nodes:
        raise ValueError(f"节点质量引用了不存在的节点: {missing_mass_nodes}")

    missing_vertical_supports = [tag for tag in VERTICAL_SUPPORT_NODE_TAGS if tag not in node_tag_set]
    if missing_vertical_supports:
        raise ValueError(f"竖向支承引用了不存在的节点: {missing_vertical_supports}")


# =============================================================================
# 节点查询、构件方向与截面
# =============================================================================


def _restraints_for_node(node: dict[str, Any]) -> tuple[int, int, int, int, int, int] | None:
    """返回节点六自由度约束；基础全固定，墙上起始节点仅固定全局 UZ。"""
    if bool(node.get("fix", False)):
        return (1, 1, 1, 1, 1, 1)
    if int(node["tag"]) in VERTICAL_SUPPORT_NODE_TAGS:
        return (0, 0, 1, 0, 0, 0)
    return None


def _node_by_tag(tag: int) -> dict[str, Any]:
    """按 OpenSees 节点号查找手工或自动生成节点。"""
    for node in NODES:
        if int(node["tag"]) == tag:
            return node
    raise KeyError(f"节点 {tag} 不存在")


def _element_axis(element: dict[str, Any]) -> tuple[float, float, float]:
    """计算构件从 i 节点指向 j 节点的单位轴线。"""
    node_i = _node_by_tag(int(element["i"]))
    node_j = _node_by_tag(int(element["j"]))
    dx = float(node_j["x_mm"]) - float(node_i["x_mm"])
    dy = float(node_j["y_mm"]) - float(node_i["y_mm"])
    dz = float(node_j["z_mm"]) - float(node_i["z_mm"])
    length = max(sqrt(dx * dx + dy * dy + dz * dz), 1.0e-12)
    return dx / length, dy / length, dz / length


def _is_vertical_element(element: dict[str, Any]) -> bool:
    """判断构件是否近似竖向。"""
    return abs(_element_axis(element)[2]) > 0.90


def _has_wall_axis(element: dict[str, Any]) -> bool:
    """判断竖向构件是否已经定义墙体平面方向。"""
    return any(key in element for key in ("wall_axis", "wall_axis_vector", "wall_axis_angle_deg"))


def _wall_axis_vector(element: dict[str, Any]) -> tuple[float, float, float]:
    """读取并归一化竖向构件所在墙体的平面方向。"""
    if "wall_axis_vector" in element:
        raw = element["wall_axis_vector"]
        vector = (float(raw[0]), float(raw[1]), float(raw[2] if len(raw) > 2 else 0.0))
    elif "wall_axis_angle_deg" in element:
        angle = radians(float(element["wall_axis_angle_deg"]))
        vector = (cos(angle), sin(angle), 0.0)
    else:
        axis_name = str(element.get("wall_axis", "X")).upper()
        if axis_name == "X":
            vector = (1.0, 0.0, 0.0)
        elif axis_name == "Y":
            vector = (0.0, 1.0, 0.0)
        else:
            raise ValueError(f"wall_axis 只支持 X/Y；斜墙请用 wall_axis_vector 或 wall_axis_angle_deg: {axis_name}")

    length = max(sqrt(vector[0] ** 2 + vector[1] ** 2 + vector[2] ** 2), 1.0e-12)
    if abs(vector[2] / length) > 0.90:
        raise ValueError("wall_axis_vector 不能接近竖向，应填写墙在平面内的方向")
    return vector[0] / length, vector[1] / length, vector[2] / length


def _reference_vector_for_element(element: dict[str, Any]) -> tuple[float, float, float]:
    """返回 OpenSees vecxz 参考向量，以确定构件局部截面方向。"""
    if abs(_element_axis(element)[2]) > 0.90:
        return _wall_axis_vector(element)
    return (0.0, 0.0, 1.0)


def _define_transformations() -> dict[tuple[float, float, float], int]:
    """创建几何变换缓存。"""
    return {}


def _transformation_for_element(
    element: dict[str, Any],
    transformations: dict[tuple[float, float, float], int],
) -> int:
    """根据构件轴线和墙平面方向创建或复用三维几何变换。"""
    reference_vector = _reference_vector_for_element(element)
    key = tuple(round(value, 8) for value in reference_vector)
    if key not in transformations:
        tag = len(transformations) + 1
        transformations[key] = tag
        ops.geomTransf("PDelta", tag, *key)
    return transformations[key]


def _material_name_for_element(element: dict[str, Any]) -> str:
    """返回单元材料名；未指定时按单元类型选择默认材料。"""
    if "material" in element:
        return str(element["material"])
    if str(element["type"]) == "rigid_link":
        return "rigid"
    return "masonry"


def _section_for_element(element: dict[str, Any]) -> Section:
    """读取自定义截面，或由矩形宽度和厚度计算等效截面参数。"""
    if {"A_mm2", "Iy_mm4", "Iz_mm4", "J_mm4"}.issubset(element):
        area = float(element["A_mm2"])
        shear_area = float(element.get("shear_area_factor", DEFAULT_MASONRY_SHEAR_AREA_FACTOR)) * area
        return Section(
            area_mm2=area,
            iy_mm4=float(element["Iy_mm4"]),
            iz_mm4=float(element["Iz_mm4"]),
            j_mm4=float(element["J_mm4"]),
            avy_mm2=float(element.get("Avy_mm2", shear_area)),
            avz_mm2=float(element.get("Avz_mm2", shear_area)),
        )

    if str(element["type"]) in {"pier", "spandrel", "solid_wall"}:
        width = float(element["width_mm"])
        depth = float(element["depth_mm"])
        area = width * depth
        iy = depth * width**3 / 12.0
        iz = width * depth**3 / 12.0
        # 构件自身扭转不作为研究对象，仅保留很小的正刚度以避免数值奇异。
        torsion_j = float(IGNORED_TORSION_RATIO) * min(iy, iz)
        shear_area = float(element.get("shear_area_factor", DEFAULT_MASONRY_SHEAR_AREA_FACTOR)) * area
        return Section(
            area_mm2=area,
            iy_mm4=iy,
            iz_mm4=iz,
            j_mm4=torsion_j,
            avy_mm2=shear_area,
            avz_mm2=shear_area,
        )

    if str(element["type"]) == "rigid_link":
        # 刚域只放大墙平面内弯曲和轴向刚度，避免墙外方向同时被人为放大。
        width = 1000.0
        depth = 500.0
        stiffness_ratio = float(MATERIALS["rigid"]["E_MPa"]) / float(MATERIALS["masonry"]["E_MPa"])
        area = width * depth
        in_plane_iy = depth * width**3 / 12.0
        out_of_plane_iz = width * depth**3 / 12.0 / stiffness_ratio
        torsion_j = (in_plane_iy + width * depth**3 / 12.0) / stiffness_ratio
        return Section(area_mm2=area, iy_mm4=in_plane_iy, iz_mm4=out_of_plane_iz, j_mm4=torsion_j)

    width = float(element.get("width_mm", 1000.0))
    depth = float(element.get("depth_mm", 500.0))
    area = width * depth
    # 墙宽沿局部 z、墙厚沿局部 y，因此墙内弯曲绕局部 y，采用较大的 Iy。
    iy = depth * width**3 / 12.0
    iz = width * depth**3 / 12.0
    return Section(area_mm2=area, iy_mm4=iy, iz_mm4=iz, j_mm4=max(iy + iz, 1.0e-9))


# =============================================================================
# OpenSees 模型创建
# =============================================================================


def build_model() -> None:
    """根据当前手工输入建立三维六自由度 OpenSeesPy 等效框架模型。"""
    validate_manual_input()
    ops.wipe()
    ops.model("basic", "-ndm", 3, "-ndf", 6)

    # 依次创建节点，并施加基础或墙体提供的竖向支承约束。
    for node in NODES:
        tag = int(node["tag"])
        ops.node(tag, float(node["x_mm"]), float(node["y_mm"]), float(node["z_mm"]))
        restraints = _restraints_for_node(node)
        if restraints is not None:
            ops.fix(tag, *restraints)

    # 节点质量采用 N-mm-s 制，对应质量单位为 tonne。
    for tag, mass in NODE_MASSES_TONNE.items():
        ops.mass(int(tag), *mass)

    # 水平楼板法向为全局 Z，因此刚性楼板约束 UX、UY 和 RZ。
    for diaphragm in RIGID_DIAPHRAGMS:
        ops.rigidDiaphragm(
            int(diaphragm.get("perp_dir", 3)),
            int(diaphragm["master"]),
            *[int(tag) for tag in diaphragm["slaves"]],  # type: ignore[index]
        )

    # 可变形砌体构件考虑剪切变形；数值刚域继续使用高刚度 Euler 梁。
    transformations = _define_transformations()
    for element in ELEMENTS:
        material = MATERIALS[_material_name_for_element(element)]  # type: ignore[index]
        section = _section_for_element(element)
        transf_tag = _transformation_for_element(element, transformations)
        if str(element["type"]) in {"pier", "spandrel", "solid_wall"}:
            if section.avy_mm2 is None or section.avz_mm2 is None:
                raise ValueError(f"砌体单元 {element['tag']} 缺少剪切面积")
            ops.element(
                "ElasticTimoshenkoBeam",
                int(element["tag"]),
                int(element["i"]),
                int(element["j"]),
                float(material["E_MPa"]),
                float(material["G_MPa"]),
                section.area_mm2,
                section.j_mm4,
                section.iy_mm4,
                section.iz_mm4,
                section.avy_mm2,
                section.avz_mm2,
                transf_tag,
            )
        else:
            ops.element(
                "elasticBeamColumn",
                int(element["tag"]),
                int(element["i"]),
                int(element["j"]),
                section.area_mm2,
                float(material["E_MPa"]),
                float(material["G_MPa"]),
                section.j_mm4,
                section.iy_mm4,
                section.iz_mm4,
                transf_tag,
            )


# =============================================================================
# 分析与结果输出
# =============================================================================


def run_gravity_analysis() -> int:
    """运行占位重力分析；正式使用前需要补充竖向荷载。"""
    ops.timeSeries("Linear", 1)
    ops.pattern("Plain", 1, 1)
    ops.system("BandGeneral")
    ops.numberer("RCM")
    ops.constraints("Transformation")
    ops.integrator("LoadControl", 1.0)
    ops.algorithm("Newton")
    ops.analysis("Static")
    return int(ops.analyze(1))


def run_pushover_analysis() -> int:
    """按 PUSHOVER 设置运行占位侧推分析。"""
    control_node = int(PUSHOVER["control_node"])
    control_dof = int(PUSHOVER["control_dof"])
    target_disp = float(PUSHOVER["target_disp_mm"])
    num_steps = int(PUSHOVER["num_steps"])
    step = target_disp / max(num_steps, 1)

    ops.timeSeries("Linear", 2)
    ops.pattern("Plain", 2, 2)
    # 示例侧向荷载仅用于验证流程，正式分析应按楼层质量或振型分布替换。
    ops.load(control_node, 1.0 if control_dof == 1 else 0.0, 1.0 if control_dof == 2 else 0.0, 0.0, 0.0, 0.0, 0.0)
    ops.system("BandGeneral")
    ops.numberer("RCM")
    ops.constraints("Transformation")
    ops.integrator("DisplacementControl", control_node, control_dof, step)
    ops.algorithm("Newton")
    ops.analysis("Static")
    return int(ops.analyze(num_steps))


def eigen_analysis(number_of_modes: int = 3) -> list[float]:
    """计算指定数量的振型，打印各阶周期，并将振型结果写入 PVD 文件。"""
    # 振型文件始终写入项目根目录，避免输出位置随启动工作目录变化。
    pvd_stem = OUTPUT_DIR / "modes"
    pvd_stem.mkdir(parents=True, exist_ok=True)
    eigenvalues = [float(value) for value in ops.eigen(number_of_modes)]

    print("Modal periods")
    for mode_number, eigenvalue in enumerate(eigenvalues, start=1):
        if eigenvalue > 0.0 and isfinite(eigenvalue):
            period_s = 2.0 * pi / sqrt(eigenvalue)
            print(f"  mode {mode_number}: T = {period_s:.6f} s  (lambda = {eigenvalue:.6g})")
        else:
            print(f"  mode {mode_number}: invalid eigenvalue {eigenvalue:.6g}, period unavailable")

    ops.recorder("PVD", pvd_stem.as_posix(), "-precision", 10, "eigen", number_of_modes)
    ops.record()
    return eigenvalues


def print_model_summary() -> None:
    """打印节点数、单元数以及各类构件数量。"""
    counts: dict[str, int] = {}
    for element in ELEMENTS:
        element_type = str(element["type"])
        counts[element_type] = counts.get(element_type, 0) + 1
    print(MODEL_NAME)
    print(f"  nodes: {len(NODES)}")
    print(f"  elements: {len(ELEMENTS)}")
    for element_type, count in sorted(counts.items()):
        print(f"  {element_type}: {count}")


def main() -> None:
    """建立模型、打印摘要并执行模态分析。"""
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    if not SOLID_WALL_ELEMENTS:
        validate_manual_input()
        print_model_summary()
        print("  完整墙输入区为空：请填写 SOLID_WALL_ELEMENTS，当前跳过建模和模态分析。")
        return
    build_model()
    print_model_summary()
    eigen_analysis()
    # run_gravity_analysis()
    # run_pushover_analysis()


# =============================================================================
# 参数与手工模型数据
# =============================================================================

# =============================================================================
# 用户输入区：材料、楼层和节点
# =============================================================================

MODEL_NAME = "Massawa manual masonry equivalent frame"
# 本文件位于项目根目录下的 src/single_building，因此向上两级得到项目根目录。
PROJECT_ROOT = Path(__file__).resolve().parents[2]
OUTPUT_DIR = PROJECT_ROOT / "results" / "single_building" / "manual_opensees"

MaterialName = Literal["masonry", "rigid"]
ElementType = Literal["pier", "spandrel", "rigid_link", "solid_wall"]



# =============================================================================
# 推荐编号规则：避免节点和单元 tag 重复
# =============================================================================

# 节点编号由“层顺序 + 层内节点编号”确定，便于在 ELEMENTS 中再次引用。
# 例如 node_tag(1, 3) 表示第 1 层的第 3 个节点，返回 1003。
# 建议 floor_index: 0=基础/支座层，1=0 mm，2=4600 mm，3=8800 mm，4=12600 mm。
_NEXT_ELEMENT_TAG = 1
_NEXT_GENERATED_NODE_TAG = 900001

# 砌体剪切梁的几何校核和截面参数。
WALL_GEOMETRY_TOLERANCE_MM = 1.0e-3
DEFAULT_MASONRY_SHEAR_AREA_FACTOR = 5.0 / 6.0
IGNORED_TORSION_RATIO = 1.0e-4



_NODE_COORDS: dict[int, tuple[float, float, float]] = {}

MATERIALS: dict[MaterialName, dict[str, float]] = {
    # 砌体弹性参数。
    "masonry": {
        "E_MPa": 1200.0,
        "G_MPa": 480.0,
    },
    # 刚性连杆使用较大的等效刚度，不参与损伤判断。
    "rigid": {
        "E_MPa": 1.20e8,
        "G_MPa": 4.80e7,
    },
}


STOREYS: list[dict[str, float | str]] = [
    {"id": "S1", "name": "Fr. Fl.", "z_bottom_mm": 0.0, "z_top_mm": 4600.0},
    {"id": "S2", "name": "Sc. Fl.", "z_bottom_mm": 4600.0, "z_top_mm": 8800.0},
    {"id": "S3", "name": "Th. Fl.", "z_bottom_mm": 8800.0, "z_top_mm": 12600.0},
]


# 节点建议填写墙体两个方向中心线的交点。
# tag 为 OpenSees 节点号；fix=True 表示基础固定。
NODES: list[dict[str, float | int | bool | str]] = [
    # 示例：请按你的手动识别结果替换或继续添加。

    # GR. Fl. nodes
    make_node(0, 2, 5393, 0.0, -1500.0, fix=True),
    make_node(0, 3, (5393+4399), 0.0, -1500.0, fix=True),
    make_node(0, 4, (5393+4399+6448), 0.0, -1500.0, fix=True),
    make_node(0, 5, (5393+4399+2900+985/2), 0.0, -1500.0, fix=True),
    make_node(0, 6, (5393+4399+6448+2274), 0.0, -1500.0, fix=True),
    make_node(0, 7, (5393+4399+6448+2274+2350+1001/2), 0.0, -1500.0, fix=True),
    make_node(0, 8, (5393+4399+6448+2274+6302), 0.0, -1500.0, fix=True),
    make_node(0, 9, (5393+4399+6448+2274+6302+4648), 0.0, -1500.0, fix=True),
    make_node(0, 10, 806, 606, -1500.0, fix=True),
    make_node(0, 11, 5393, 606, -1500.0, fix=True),
    make_node(0, 12, 0, 5493, -1500.0, fix=True),
    make_node(0, 13, 806, 5493, -1500.0, fix=True),
    make_node(0, 14, 5393, 5493, -1500.0, fix=True),
    make_node(0, 15, (5393+4399), 5493, -1500.0, fix=True),
    make_node(0, 16, (5393+4399+5396), 5493, -1500.0, fix=True),
    make_node(0, 17, (5393+4399+6448), 5493, -1500.0, fix=True),
    make_node(0, 18, (5393+4399+6448+2274), 5493, -1500.0, fix=True),
    make_node(0, 19, (5393+4399+6448+2274+955), 5493, -1500.0, fix=True),
    make_node(0, 20, (5393+4399+6448+2274+6302), 5493, -1500.0, fix=True),
    make_node(0, 21, (5393+4399+6448+2274+6302+4648), 5493, -1500.0, fix=True),
    make_node(0, 22, (5393+4399+6448+2274+955), 5493+2669, -1500.0, fix=True),
    make_node(0, 23, (5393+4399+6448+2274+6302), 5493+2669, -1500.0, fix=True),
    make_node(0, 24, 0, 5493+4278, -1500.0, fix=True),
    make_node(0, 25, 5393, 5493+4278, -1500.0, fix=True),
    make_node(0, 26, (5393+4399), 5493+4278, -1500.0, fix=True),
    make_node(0, 27, (5393+4399+5396), 5493+4278, -1500.0, fix=True),
    make_node(0, 28, 0, 5493+7849, -1500.0, fix=True),
    make_node(0, 29, 5393, 5493+4278+2790, -1500.0, fix=True),
    make_node(0, 30, (5393+4399), 5493+4278+2153, -1500.0, fix=True),
    make_node(0, 31, (5393+4399+5396), 5493+4278+1371, -1500.0, fix=True),
    make_node(0, 32, (5393+4399+6448+2274+955), 5493+4278+750, -1500.0, fix=True),
    make_node(0, 33, (5393+4399+6448+2274+6302), 5493+4253, -1500.0, fix=True),
    make_node(0, 34, (5393+4399+6448+2274+6302+4648), 5493+3580, -1500.0, fix=True),

    # Nodes between 0 and 1 used for rigid link elements
    make_node(11, 10, node_xy(0,10)[0], node_xy(0,10)[1], 3500),
    make_node(11, 11, node_xy(0,11)[0], node_xy(0,11)[1], 3500),
    make_node(11, 13, node_xy(0,13)[0], node_xy(0,13)[1], 3500),
    make_node(11, 12, node_xy(0,12)[0], node_xy(0,12)[1], 3500),
    make_node(11, 24, node_xy(0,24)[0], node_xy(0,24)[1], 3500),
    make_node(11, 28, node_xy(0,28)[0], node_xy(0,28)[1], 3500),
    make_node(11, 2, node_xy(0,2)[0], node_xy(0,2)[1], 3500),
    make_node(11, 3, node_xy(0,3)[0], node_xy(0,3)[1], 3500),
    make_node(11, 5, node_xy(0,5)[0], node_xy(0,5)[1], 3500),
    make_node(11, 4, node_xy(0,4)[0], node_xy(0,4)[1], 3500),
    make_node(11, 6, node_xy(0,6)[0], node_xy(0,6)[1], 3500),
    make_node(11, 7, node_xy(0,7)[0], node_xy(0,7)[1], 3500),
    make_node(11, 8, node_xy(0,8)[0], node_xy(0,8)[1], 3500),
    make_node(11, 9, node_xy(0,9)[0], node_xy(0,9)[1], 3500),

    # FR. FL. nodes
    # 连接底层的结点
    make_node(1, 2, 5393, 0.0, 4600.0),
    make_node(1, 3, (5393+4399), 0.0, 4600.0),
    make_node(1, 4, (5393+4399+6448), 0.0, 4600.0),
    make_node(1, 5, (5393+4399+2900+985/2), 0.0, 4600.0),
    make_node(1, 6, (5393+4399+6448+2274), 0.0, 4600.0),
    make_node(1, 7, (5393+4399+6448+2274+2350+1001/2), 0.0, 4600.0),
    make_node(1, 8, (5393+4399+6448+2274+6302), 0.0, 4600.0),
    make_node(1, 9, (5393+4399+6448+2274+6302+4648), 0.0, 4600.0),
    make_node(1, 10, 806, 606, 4600.0),
    make_node(1, 11, 5393, 606, 4600.0),
    make_node(1, 12, 0, 5493, 4600.0),
    make_node(1, 13, 806, 5493, 4600.0),
    make_node(1, 14, 5393, 5493, 4600.0),
    make_node(1, 15, (5393+4399), 5493, 4600.0),
    make_node(1, 16, (5393+4399+5396), 5493, 4600.0),
    make_node(1, 17, (5393+4399+6448), 5493, 4600.0),
    make_node(1, 18, (5393+4399+6448+2274), 5493, 4600.0),
    make_node(1, 19, (5393+4399+6448+2274+955), 5493, 4600.0),
    make_node(1, 20, (5393+4399+6448+2274+6302), 5493, 4600.0),
    make_node(1, 21, (5393+4399+6448+2274+6302+4648), 5493, 4600.0),
    make_node(1, 22, (5393+4399+6448+2274+955), 5493+2669, 4600.0),
    make_node(1, 23, (5393+4399+6448+2274+6302), 5493+2669, 4600.0),
    make_node(1, 24, 0, 5493+4278, 4600.0),
    make_node(1, 25, 5393, 5493+4278, 4600.0),
    make_node(1, 26, (5393+4399), 5493+4278, 4600.0),
    make_node(1, 27, (5393+4399+5396), 5493+4278, 4600.0),
    make_node(1, 28, 0, 5493+7849, 4600.0),
    make_node(1, 29, 5393, 5493+4278+2790, 4600.0),
    make_node(1, 30, (5393+4399), 5493+4278+2153, 4600.0),
    make_node(1, 31, (5393+4399+5396), 5493+4278+1371, 4600.0),
    make_node(1, 32, (5393+4399+6448+2274+955), 5493+4278+750, 4600.0),
    make_node(1, 33, (5393+4399+6448+2274+6302), 5493+4253, 4600.0),
    make_node(1, 34, (5393+4399+6448+2274+6302+4648), 5493+3580, 4600.0),
    # 特殊的结点
    make_node(1, 35, node_xy(1, 15)[0], offset_xy(1, 15, 0.0, -3800)[1], 4600.0),
    make_node(1, 36, offset_xy(1, 35, 3596, 0)[0], node_xy(1, 35)[1], 4600.0),
    make_node(1, 37, offset_xy(1, 36, 3052, 0)[0], node_xy(1, 36)[1], 4600.0),
    make_node(1, 38, offset_xy(1, 37, 4729, 0)[0], node_xy(1, 37)[1], 4600.0),
    make_node(1, 39, offset_xy(1, 38, 3796, 0)[0], node_xy(1, 38)[1], 4600.0),
    make_node(1, 40, offset_xy(1, 39, 4500, 0)[0], node_xy(1, 39)[1], 4600.0),
    make_node(1, 41, offset_xy(1, 14, -1250, 0)[0], node_xy(1, 14)[1], 4600.0),
    make_node(1, 42, offset_xy(1, 16, -1800, 0)[0], node_xy(1, 16)[1], 4600.0),
    make_node(1, 43, offset_xy(1, 19, 1700, 0)[0], node_xy(1, 19)[1], 4600.0),
    make_node(1, 44, node_xy(1, 14)[0], offset_xy(1, 14, 0, 1537)[1], 4600.0),
    make_node(1, 45, offset_xy(1, 44, 1982, 0)[0], node_xy(1, 44)[1], 4600.0),
    make_node(1, 46, offset_xy(1, 45, 4046, 0)[0], node_xy(1, 45)[1], 4600.0),
    make_node(1, 47, offset_xy(1, 46, 1375, 0)[0], node_xy(1, 46)[1], 4600.0),
    make_node(1, 48, offset_xy(1, 47, 2375, 0)[0], node_xy(1, 47)[1], 4600.0),
    make_node(1, 50, offset_xy(1, 21, 0, 1537)[0], offset_xy(1, 21, 0, 1537)[1], 4600.0),
    make_node(1, 49, offset_xy(1, 50, -2800, 0)[0], offset_xy(1, 50, -2800, 0)[1], 4600.0),
    make_node(1, 51, offset_xy(1, 24, 4093, 0)[0], offset_xy(1, 24, 4093, 0)[1], 4600.0),
    make_node(1, 52, offset_xy(1, 51, 3330, 0)[0], offset_xy(1, 51, 3330, 0)[1], 4600.0),
    make_node(1, 53, offset_xy(1, 52, 4046, 0)[0], offset_xy(1, 52, 4046, 0)[1], 4600.0),
    make_node(1, 54, offset_xy(1, 53, 1375, 0)[0], offset_xy(1, 53, 1375, 0)[1], 4600.0),
    make_node(1, 55, offset_xy(1, 51, 0, 2978)[0], offset_xy(1, 51, 0, 2978)[1], 4600.0),
    make_node(1, 56, offset_xy(1, 52, 0, 2496)[0], offset_xy(1, 52, 0, 2496)[1], 4600.0),
    make_node(1, 57, offset_xy(1, 49, 0, 2376)[0], offset_xy(1, 49, 0, 2376)[1], 4600.0),

    # Sc. Fl. nodes
    make_node(2, 2, node_xy(1, 2)[0], node_xy(1, 2)[1], 8800.0),
    make_node(2, 3, node_xy(1, 3)[0], node_xy(1, 3)[1], 8800.0),
    make_node(2, 8, node_xy(1, 8)[0], node_xy(1, 8)[1], 8800.0),
    make_node(2, 9, node_xy(1, 9)[0], node_xy(1, 9)[1], 8800.0),
    make_node(2, 10, node_xy(1, 10)[0], node_xy(1, 10)[1], 8800.0),
    make_node(2, 11, node_xy(1, 11)[0], node_xy(1, 11)[1], 8800.0),
    make_node(2, 35, node_xy(1, 35)[0], node_xy(1, 35)[1], 8800.0),
    make_node(2, 36, node_xy(1, 36)[0], node_xy(1, 36)[1], 8800.0),
    make_node(2, 37, node_xy(1, 37)[0], node_xy(1, 37)[1], 8800.0),
    make_node(2, 38, node_xy(1, 38)[0], node_xy(1, 38)[1], 8800.0),
    make_node(2, 39, node_xy(1, 39)[0], node_xy(1, 39)[1], 8800.0),
    make_node(2, 40, node_xy(1, 40)[0], node_xy(1, 40)[1], 8800.0),
    make_node(2, 12, node_xy(1, 12)[0], node_xy(1, 12)[1], 8800.0),
    make_node(2, 13, node_xy(1, 13)[0], node_xy(1, 13)[1], 8800.0),
    make_node(2, 41, node_xy(1, 41)[0], node_xy(1, 41)[1], 8800.0),
    make_node(2, 14, node_xy(1, 14)[0], node_xy(1, 14)[1], 8800.0),
    make_node(2, 15, node_xy(1, 15)[0], node_xy(1, 15)[1], 8800.0),
    make_node(2, 42, node_xy(1, 42)[0], node_xy(1, 42)[1], 8800.0),
    make_node(2, 16, node_xy(1, 16)[0], node_xy(1, 16)[1], 8800.0),
    make_node(2, 17, node_xy(1, 17)[0], node_xy(1, 17)[1], 8800.0),
    make_node(2, 19, node_xy(1, 19)[0], node_xy(1, 19)[1], 8800.0),
    make_node(2, 43, node_xy(1, 43)[0], node_xy(1, 43)[1], 8800.0),
    make_node(2, 20, node_xy(1, 20)[0], node_xy(1, 20)[1], 8800.0),
    make_node(2, 21, node_xy(1, 21)[0], node_xy(1, 21)[1], 8800.0),
    make_node(2, 44, node_xy(1, 44)[0], node_xy(1, 44)[1], 8800.0),
    make_node(2, 45, node_xy(1, 45)[0], node_xy(1, 45)[1], 8800.0),
    make_node(2, 46, node_xy(1, 46)[0], node_xy(1, 46)[1], 8800.0),
    make_node(2, 47, node_xy(1, 47)[0], node_xy(1, 47)[1], 8800.0),
    make_node(2, 48, node_xy(1, 48)[0], node_xy(1, 48)[1], 8800.0),
    make_node(2, 49, node_xy(1, 49)[0], node_xy(1, 49)[1], 8800.0),
    make_node(2, 50, node_xy(1, 50)[0], node_xy(1, 50)[1], 8800.0),
    make_node(2, 22, node_xy(1, 22)[0], node_xy(1, 22)[1], 8800.0),
    make_node(2, 23, node_xy(1, 23)[0], node_xy(1, 23)[1], 8800.0),
    make_node(2, 24, node_xy(1, 24)[0], node_xy(1, 24)[1], 8800.0),
    make_node(2, 51, node_xy(1, 51)[0], node_xy(1, 51)[1], 8800.0),
    make_node(2, 25, node_xy(1, 25)[0], node_xy(1, 25)[1], 8800.0),
    make_node(2, 52, node_xy(1, 52)[0], node_xy(1, 52)[1], 8800.0),
    make_node(2, 53, node_xy(1, 53)[0], node_xy(1, 53)[1], 8800.0),
    make_node(2, 54, node_xy(1, 54)[0], node_xy(1, 54)[1], 8800.0),
    make_node(2, 27, node_xy(1, 27)[0], node_xy(1, 27)[1], 8800.0),
    make_node(2, 28, node_xy(1, 28)[0], node_xy(1, 28)[1], 8800.0),
    make_node(2, 55, node_xy(1, 55)[0], node_xy(1, 55)[1], 8800.0),
    make_node(2, 56, node_xy(1, 56)[0], node_xy(1, 56)[1], 8800.0),
    make_node(2, 31, node_xy(1, 31)[0], node_xy(1, 31)[1], 8800.0),
    make_node(2, 32, node_xy(1, 32)[0], node_xy(1, 32)[1], 8800.0),
    make_node(2, 33, node_xy(1, 33)[0], node_xy(1, 33)[1], 8800.0),
    make_node(2, 57, node_xy(1, 57)[0], node_xy(1, 57)[1], 8800.0),
    make_node(2, 34, node_xy(1, 34)[0], node_xy(1, 34)[1], 8800.0),

    # Nodes between 1 and 2 used for rigid link elements
    make_node(12, 10, node_xy(1, 10)[0], node_xy(1, 10)[1], 8800-1170),
    make_node(12, 11, node_xy(1, 11)[0], node_xy(1, 11)[1], 8800-1170),
    make_node(12, 2, node_xy(1, 2)[0], node_xy(1, 2)[1], 8800-1170),
    make_node(12, 3, node_xy(1, 3)[0], node_xy(1, 3)[1], 8800-1170),
    make_node(12, 8, node_xy(1, 8)[0], node_xy(1, 8)[1], 8800-1170),
    make_node(12, 9, node_xy(1, 9)[0], node_xy(1, 9)[1], 8800-1170),
    make_node(12, 35, node_xy(1, 35)[0], node_xy(1, 35)[1], 8800-1170),
    make_node(12, 36, node_xy(1, 36)[0], node_xy(1, 36)[1], 8800-1170),
    make_node(12, 37, node_xy(1, 37)[0], node_xy(1, 37)[1], 8800-1170),
    make_node(12, 38, node_xy(1, 38)[0], node_xy(1, 38)[1], 8800-1170),
    make_node(12, 39, node_xy(1, 39)[0], node_xy(1, 39)[1], 8800-1170),
    make_node(12, 40, node_xy(1, 40)[0], node_xy(1, 40)[1], 8800-1170),
    make_node(12, 12, node_xy(1, 12)[0], node_xy(1, 12)[1], 8800-1170),
    make_node(12, 13, node_xy(1, 13)[0], node_xy(1, 13)[1], 8800-1170),
    make_node(12, 24, node_xy(1, 24)[0], node_xy(1, 24)[1], 8800-1170),
    make_node(12, 28, node_xy(1, 28)[0], node_xy(1, 28)[1], 8800-1170),

    # Th. Fl. nodes
    make_node(3, 10, node_xy(2, 10)[0], node_xy(2, 10)[1], 12600.0),
    make_node(3, 11, node_xy(2, 11)[0], node_xy(2, 11)[1], 12600.0),
    make_node(3, 2, node_xy(2, 2)[0], node_xy(2, 2)[1], 12600.0),
    make_node(3, 3, node_xy(2, 3)[0], node_xy(2, 3)[1], 12600.0),
    make_node(3, 8, node_xy(2, 8)[0], node_xy(2, 8)[1], 12600.0),
    make_node(3, 9, node_xy(2, 9)[0], node_xy(2, 9)[1], 12600.0),
    make_node(3, 35, node_xy(2, 35)[0], node_xy(2, 35)[1], 12600.0),
    make_node(3, 36, node_xy(2, 36)[0], node_xy(2, 36)[1], 12600.0),
    make_node(3, 37, node_xy(2, 37)[0], node_xy(2, 37)[1], 12600.0),
    make_node(3, 38, node_xy(2, 38)[0], node_xy(2, 38)[1], 12600.0),
    make_node(3, 39, node_xy(2, 39)[0], node_xy(2, 39)[1], 12600.0),
    make_node(3, 40, node_xy(2, 40)[0], node_xy(2, 40)[1], 12600.0),
    make_node(3, 12, node_xy(2, 12)[0], node_xy(2, 12)[1], 12600.0),
    make_node(3, 13, node_xy(2, 13)[0], node_xy(2, 13)[1], 12600.0),
    make_node(3, 41, node_xy(2, 41)[0], node_xy(2, 41)[1], 12600.0),
    make_node(3, 14, node_xy(2, 14)[0], node_xy(2, 14)[1], 12600.0),
    make_node(3, 15, node_xy(2, 15)[0], node_xy(2, 15)[1], 12600.0),
    make_node(3, 42, node_xy(2, 42)[0], node_xy(2, 42)[1], 12600.0),
    make_node(3, 16, node_xy(2, 16)[0], node_xy(2, 16)[1], 12600.0),
    make_node(3, 17, node_xy(2, 17)[0], node_xy(2, 17)[1], 12600.0),
    make_node(3, 19, node_xy(2, 19)[0], node_xy(2, 19)[1], 12600.0),
    make_node(3, 43, node_xy(2, 43)[0], node_xy(2, 43)[1], 12600.0),
    make_node(3, 20, node_xy(2, 20)[0], node_xy(2, 20)[1], 12600.0),
    make_node(3, 21, node_xy(2, 21)[0], node_xy(2, 21)[1], 12600.0),
    make_node(3, 44, node_xy(2, 44)[0], node_xy(2, 44)[1], 12600.0),
    make_node(3, 45, node_xy(2, 45)[0], node_xy(2, 45)[1], 12600.0),
    make_node(3, 46, node_xy(2, 46)[0], node_xy(2, 46)[1], 12600.0),
    make_node(3, 47, node_xy(2, 47)[0], node_xy(2, 47)[1], 12600.0),
    make_node(3, 48, node_xy(2, 48)[0], node_xy(2, 48)[1], 12600.0),
    make_node(3, 22, node_xy(2, 22)[0], node_xy(2, 22)[1], 12600.0),
    make_node(3, 23, node_xy(2, 23)[0], node_xy(2, 23)[1], 12600.0),
    make_node(3, 24, node_xy(2, 24)[0], node_xy(2, 24)[1], 12600.0),
    make_node(3, 51, node_xy(2, 51)[0], node_xy(2, 51)[1], 12600.0),
    make_node(3, 25, node_xy(2, 25)[0], node_xy(2, 25)[1], 12600.0),
    make_node(3, 52, node_xy(2, 52)[0], node_xy(2, 52)[1], 12600.0),
    make_node(3, 53, node_xy(2, 53)[0], node_xy(2, 53)[1], 12600.0),
    make_node(3, 54, node_xy(2, 54)[0], node_xy(2, 54)[1], 12600.0),
    make_node(3, 27, node_xy(2, 27)[0], node_xy(2, 27)[1], 12600.0),
    make_node(3, 28, node_xy(2, 28)[0], node_xy(2, 28)[1], 12600.0),
    make_node(3, 55, node_xy(2, 55)[0], node_xy(2, 55)[1], 12600.0),
    make_node(3, 56, node_xy(2, 56)[0], node_xy(2, 56)[1], 12600.0),
    make_node(3, 31, node_xy(2, 31)[0], node_xy(2, 31)[1], 12600.0),
    make_node(3, 32, node_xy(2, 32)[0], node_xy(2, 32)[1], 12600.0),
    make_node(3, 33, node_xy(2, 33)[0], node_xy(2, 33)[1], 12600.0),
    make_node(3, 34, node_xy(2, 34)[0], node_xy(2, 34)[1], 12600.0),
    # Nodes between 2 and 3 used for rigid link elements
    make_node(13, 10, node_xy(2, 10)[0], node_xy(2, 10)[1], 12600-770),
    make_node(13, 11, node_xy(2, 11)[0], node_xy(2, 11)[1], 12600-770),
    make_node(13, 2, node_xy(2, 2)[0], node_xy(2, 2)[1], 12600-770),
    make_node(13, 3, node_xy(2, 3)[0], node_xy(2, 3)[1], 12600-770),
    make_node(13, 8, node_xy(2, 8)[0], node_xy(2, 8)[1], 12600-770),
    make_node(13, 9, node_xy(2, 9)[0], node_xy(2, 9)[1], 12600-770),
    make_node(13, 35, node_xy(2, 35)[0], node_xy(2, 35)[1], 12600-770),
    make_node(13, 36, node_xy(2, 36)[0], node_xy(2, 36)[1], 12600-770),
    make_node(13, 37, node_xy(2, 37)[0], node_xy(2, 37)[1], 12600-770),
    make_node(13, 38, node_xy(2, 38)[0], node_xy(2, 38)[1], 12600-770),
    make_node(13, 39, node_xy(2, 39)[0], node_xy(2, 39)[1], 12600-770),
    make_node(13, 40, node_xy(2, 40)[0], node_xy(2, 40)[1], 12600-770),
    make_node(13, 12, node_xy(2, 12)[0], node_xy(2, 12)[1], 12600-770),
    make_node(13, 13, node_xy(2, 13)[0], node_xy(2, 13)[1], 12600-770),
    make_node(13, 24, node_xy(2, 24)[0], node_xy(2, 24)[1], 12600-770),
    make_node(13, 28, node_xy(2, 28)[0], node_xy(2, 28)[1], 12600-770)
]

_register_node_table(NODES)

# 35-57 号节点位于第一层楼面并落在下方承重墙中部；等效框架未显式建立其下层 pier，
# 因此仅约束全局竖向位移 UZ，平动 UX/UY 和三个转动自由度保持不约束。
VERTICAL_SUPPORT_NODE_TAGS = tuple(node_tag(1, node_index) for node_index in range(35, 58))


# 刚性楼板采用全局 Z 为法向，因此约束楼层平面内的 UX、UY 和 RZ。# 暂用每层 2 号墙节点作为主节点；后续集中质量时可改为独立质心节点。
_DIAPHRAGM_MASTER_1 = node_tag(1, 2)
_DIAPHRAGM_MASTER_2 = node_tag(2, 2)
_DIAPHRAGM_MASTER_3 = node_tag(3, 2)
RIGID_DIAPHRAGMS: list[dict[str, int | list[int]]] = [
    {
        "perp_dir": 3,
        "master": _DIAPHRAGM_MASTER_1,
        "slaves": _diaphragm_slaves_at_z(4600.0, _DIAPHRAGM_MASTER_1),
    },
    {
        "perp_dir": 3,
        "master": _DIAPHRAGM_MASTER_2,
        "slaves": _diaphragm_slaves_at_z(8800.0, _DIAPHRAGM_MASTER_2),
    },
    {
        "perp_dir": 3,
        "master": _DIAPHRAGM_MASTER_3,
        "slaves": _diaphragm_slaves_at_z(12600.0, _DIAPHRAGM_MASTER_3),
    },
]


# 根据 Revit 楼面统计，三层楼面面积均暂取 303 m2。
# 历史厚墙砌体建筑缺少材料清单时，先取 1000 kg/m2 作为楼板、墙体分摊和
# 部分使用荷载的综合面质量。后续获得墙体体积、楼板构造和使用功能后应替换。
ESTIMATED_FLOOR_AREA_M2 = 303.0
ESTIMATED_SURFACE_MASS_KG_M2 = 1000.0
FLOOR_MASS_ESTIMATES: list[dict[str, float]] = [
    {"z_mm": 4600.0, "area_m2": ESTIMATED_FLOOR_AREA_M2, "surface_mass_kg_m2": ESTIMATED_SURFACE_MASS_KG_M2},
    {"z_mm": 8800.0, "area_m2": ESTIMATED_FLOOR_AREA_M2, "surface_mass_kg_m2": ESTIMATED_SURFACE_MASS_KG_M2},
    {"z_mm": 12600.0, "area_m2": ESTIMATED_FLOOR_AREA_M2, "surface_mass_kg_m2": ESTIMATED_SURFACE_MASS_KG_M2},
]


# 仅赋予楼层平面内 UX、UY 平动质量；质量分布在各节点上，楼板约束凝聚后会形成转动惯量。
NODE_MASSES_TONNE = _estimate_and_distribute_node_masses()

# =============================================================================
# 用户输入区：构件
# =============================================================================

# pier、spandrel 和完整墙使用 ElasticTimoshenkoBeam，刚域使用 elasticBeamColumn。对每个构件：
# - pier：竖向墙肢，width_mm 为墙肢等效宽度，depth_mm 为墙厚；
#   正交墙用 wall_axis="X"/"Y"；斜墙用二维 wall_axis_vector=(dx, dy)。
# - spandrel：输入可变形段长度、高度和墙厚；程序在两端自动生成同方向刚域。
# - rigid_link：单一墙平面方向的近似刚域，只需填写 wall_axis，不需填写宽度和厚度。
# - solid_wall：完整无洞墙，由 make_wall 根据四个端点自动生成。
# - pier / spandrel 默认自动使用 masonry 材料，通常不需要填写 material。
# 如果你已有截面面积和惯性矩，可直接填写 A_mm2、Iy_mm4、Iz_mm4、J_mm4 覆盖自动计算。
OPENING_FRAME_ELEMENTS: list[dict[str, Any]] = [
    # 参数依次为：i层、i节点、j层、j节点、墙轴方向、宽度、高度/厚度（mm）。

    # 1st story piers
    # 2#
    make_pier(0, 2, 11, 2, "X", 1505.0, 400.0),
    make_rigid_link(11, 2, 1, 2, "X"),
    # 3#
    make_pier(0, 3, 11, 3, "X", 2394.0, 400.0),
    make_rigid_link(11, 3, 1, 3, "X"),
    # 4#
    make_pier(0, 4, 11, 4, "X", 736, 400.0),
    make_rigid_link(11, 4, 1, 4, "X"),
    # 5#
    make_pier(0, 5, 11, 5, "X", 985, 400.0),
    make_rigid_link(11, 5, 1, 5, "X"),
    # 6#
    make_pier(0, 6, 11, 6, "X", 550, 400.0),
    make_rigid_link(11, 6, 1, 6, "X"),
    # 7#
    make_pier(0, 7, 11, 7, "X", 1001, 400.0),
    make_rigid_link(11, 7, 1, 7, "X"),
    # 8#
    make_pier(0, 8, 11, 8, "X", 2675, 400.0),
    make_rigid_link(11, 8, 1, 8, "X"),
    # 9#
    make_pier(0, 9, 11, 9, "X", 1524, 400.0),
    make_rigid_link(11, 9, 1, 9, "X"),
    # 10#
    make_pier(0, 10, 11, 10, "X", 1213.0, 400.0),
    make_rigid_link(11, 10, 1, 10, "X"),
    make_pier(0, 10, 11, 10, "Y", 1213.0, 400.0),
    make_rigid_link(11, 10, 1, 10, "Y"),
    # 11#
    make_pier(0, 11, 11, 11, "X", 1113.0, 400.0),
    make_rigid_link(11, 11, 1, 11, "X"),
    # 12#
    make_pier(0, 12, 11, 12, "Y", 1968, 400.0),
    make_rigid_link(11, 12, 1, 12, "Y"),
    # 13#
    make_pier(0, 13, 11, 13, "Y", 1413, 400.0),
    make_rigid_link(11, 13, 1, 13, "Y"),
    # 14#
    # 15#
    # 16#
    # 17#
    # 18#
    # 19#
    # 20#
    # 21#
    # 22#
    # 23#
    # 24#
    make_pier(0, 24, 11, 24, "Y", 2020, 400.0),
    make_rigid_link(11, 24, 1, 24, "Y"),
    # 25#
    # 26#
    # 27#
    # 28#
    make_pier(0, 28, 11, 28, "Y", 781/2, 400.0),
    make_rigid_link(11, 28, 1, 28, "Y"),
    # 29#
    # 30#
    # 31#
    # 32#
    # 33#
    # 34#

    # 2nd story piers
    # 10#
    make_pier(1, 10, 12, 10, "X", 745.0, 300.0),
    make_rigid_link(12, 10, 2, 10, "X"),
    make_pier(1, 10, 12, 10, "Y", 842.0, 300.0),
    make_rigid_link(12, 10, 2, 10, "Y"),
    # 11#
    make_pier(1, 11, 12, 11, "X", 372.0, 300.0),
    make_rigid_link(12, 11, 2, 11, "X"),
    # 2#
    make_pier(1, 2, 12, 2, "X", 1210.0, 300.0),
    make_rigid_link(12, 2, 2, 2, "X"),
    # 3#
    make_pier(1, 3, 12, 3, "X", 1209+531, 300.0),
    make_rigid_link(12, 3, 2, 3, "X"),
    # 8#
    make_pier(1, 8, 12, 8, "X", 1316+1523, 300.0),
    make_rigid_link(12, 8, 2, 8, "X"),
    # 9#
    make_pier(1, 9, 12, 9, "X", 1145, 300.0),
    make_rigid_link(12, 9, 2, 9, "X"),
    # 35#
    make_pier(1, 35, 12, 35, "X", 1401, 150.0),
    make_rigid_link(12, 35, 2, 35, "X"),
    # 36#
    make_pier(1, 36, 12, 36, "X", 755, 150.0),
    make_rigid_link(12, 36, 2, 36, "X"),
    # 37#
    make_pier(1, 37, 12, 37, "X", 675,150.0),
    make_rigid_link(12, 37, 2, 37, "X"),
    # 38#
    make_pier(1, 38, 12, 38, "X", 383 + 1378, 150.0),
    make_rigid_link(12, 38, 2, 38, "X"),
    # 39#
    make_pier(1, 39, 12, 39, "X", 978+1285, 150.0),
    make_rigid_link(12, 39, 2, 39, "X"),
    # 40#
    make_pier(1, 40, 12, 40, "X", 1235, 150.0),
    make_rigid_link(12, 40, 2, 40, "X"),
    # 12#
    make_pier(1, 12, 12, 12, "Y", 1429, 300.0),
    make_rigid_link(12, 12, 2, 12, "Y"),
    # 13#
    make_pier(1, 13, 12, 13, "X", 2196, 150.0),
    make_rigid_link(12, 13, 2, 13, "X"),
    make_rigid_link(12, 13, 2, 13, "Y"),
    # 41#
    # 14#
    # 15#
    # 42#
    # 16#
    # 17#
    # 19#
    # 43#
    # 20#
    # 21#
    # 44#
    # 45#
    # 46#
    # 47#
    # 48#
    # 49#
    # 50#
    # 22#
    # 23#
    # 24#
    make_pier(1, 24, 12, 24, "Y", 425+1225, 300.0),
    make_rigid_link(12, 24, 2, 24, "Y"),
    # 51#
    # 25#
    # 52#
    # 53#
    # 54#
    # 27#
    # 28#
    make_pier(1, 28, 12, 28, "Y", 366, 300.0),
    make_rigid_link(12, 28, 2, 28, "Y"),
    # 55#
    # 56#
    # 31#
    # 32#
    # 33#
    # 57#
    # 34#

    # 3rd story piers
    # 10#
    make_pier(2, 10, 13, 10, "X", 745.0, 300.0),
    make_rigid_link(13, 10, 3, 10, "X"),
    make_pier(2, 10, 13, 10, "Y", 842.0, 300.0),
    make_rigid_link(13, 10, 3, 10, "Y"),
    # 11#
    make_pier(2, 11, 13, 11, "X", 822.0, 300.0),
    make_rigid_link(13, 11, 3, 11, "X"),
    make_rigid_link(13, 11, 3, 11, "Y"),
    # 2#
    make_pier(2, 2, 13, 2, "X", 1210.0, 300.0),
    make_rigid_link(13, 2, 3, 2, "X"),
    make_rigid_link(13, 2, 3, 2, "Y"),
    # 3#
    make_pier(2, 3, 13, 3, "X", 1209+531, 300.0),
    make_rigid_link(13, 3, 3, 3, "X"),
    # 8#
    make_pier(2, 8, 13, 8, "X", 1316+1523, 300.0),
    make_rigid_link(13, 8, 3, 8, "X"),
    # 9#
    make_pier(2, 9, 13, 9, "X", 1145, 300.0),
    make_rigid_link(13, 9, 3, 9, "X"),
    # 35#
    make_pier(2, 35, 13, 35, "X", 1401, 150.0),
    make_rigid_link(13, 35, 3, 35, "X"),
    # 36#
    make_pier(2, 36, 13, 36, "X", 755, 150.0),
    make_rigid_link(13, 36, 3, 36, "X"),
    # 37#
    make_pier(2, 37, 13, 37, "X", 675, 150.0),
    make_rigid_link(13, 37, 3, 37, "X"),
    # 38#
    make_pier(2, 38, 13, 38, "X", 383 + 1378, 150.0),
    make_rigid_link(13, 38, 3, 38, "X"),
    # 39#
    make_pier(2, 39, 13, 39, "X", 978+1285, 150.0),
    make_rigid_link(13, 39, 3, 39, "X"),
    # 40#
    make_pier(2, 40, 13, 40, "X", 1235, 150.0),
    make_rigid_link(13, 40, 3, 40, "X"),
    # 12#
    make_pier(2, 12, 13, 12, "Y", 1429, 300.0),
    make_rigid_link(13, 12, 3, 12, "Y"),
    # 13#
    make_pier(2, 13, 13, 13, "Y", 1125, 300.0),
    make_rigid_link(13, 13, 3, 13, "Y"),
    # 41#
    # 14#
    # 15#
    # 42#
    # 16#
    # 17#
    # 19#
    # 43#
    # 20# 
    # 21#
    # 44#
    # 45#
    # 46#
    # 47#
    # 48#
    # 22#
    # 23#
    # 24#
    make_pier(2, 24, 13, 24, "Y", 425+1225, 300.0),
    make_rigid_link(13, 24, 3, 24, "Y"),
    # 51#
    # 25#
    # 52#
    # 53#
    # 54#
    # 27#
    # 28#
    make_pier(2, 28, 13, 28, "Y", 366, 300.0),
    make_rigid_link(13, 28, 3, 28, "Y"),
    # 55#
    # 56#
    # 31#
    # 32#
    # 33#
    # 34#

    # spandrel 不需要 wall_axis，其平面方向由两个端节点确定。因为会自动生成节点，所以需要星号来解包。
    # 1st floor spandrels
    *make_spandrel(1, 10, 1, 11, 2660, 1100, 400.0),
    *make_spandrel(1, 2, 1, 3, 1800, 1100, 400.0),
    *make_spandrel(1, 3, 1, 5, 1800, 1100, 400.0),
    *make_spandrel(1, 5, 1, 4, 1800, 1100, 400.0),
    *make_spandrel(1, 6, 1, 7, 1800, 1100, 400.0),
    *make_spandrel(1, 7, 1, 8, 1800, 1100, 400.0),
    *make_spandrel(1, 8, 1, 9, 1800, 1100, 400.0),
    *make_spandrel(1, 10, 1, 13, 2660, 1100, 400.0),
    *make_spandrel(1, 12, 1, 24, 1880, 1100, 400.0),
    *make_spandrel(1, 24, 1, 28, 1880, 1100, 400.0),
    # 2nd floor spandrels
    *make_spandrel(2, 10, 2, 11, 2970, 1170, 300.0),
    *make_spandrel(2, 2, 2, 3, 2970, 1170, 300.0),
    *make_spandrel(2, 3, 2, 8, 13177, 1170, 300.0),
    *make_spandrel(2, 8, 2, 9, 1980, 1170, 300.0),
    *make_spandrel(2, 35, 2, 36, 1480, 1170, 150.0),
    *make_spandrel(2, 37, 2, 38, 3681, 1170, 150.0),
    *make_spandrel(2, 38, 2, 39, 1460, 1170, 150.0),
    *make_spandrel(2, 39, 2, 40, 1980, 1170, 150.0),
    *make_spandrel(2, 10, 2, 13, 2970, 1170, 300.0),
    *make_spandrel(2, 12, 2, 24, 2424, 1170, 300.0),
    *make_spandrel(2, 24, 2, 28, 1980, 1170, 300.0),
    # 3rd floor spandrels
    *make_spandrel(3, 10, 3, 11, 2970, 770, 300.0),
    *make_spandrel(3, 2, 3, 3, 2970, 770, 300.0),
    *make_spandrel(3, 3, 3, 8, 13177, 770, 300.0),
    *make_spandrel(3, 8, 3, 9, 1980, 770, 300.0),
    *make_spandrel(3, 35, 3, 36, 1480, 770, 150.0),
    *make_spandrel(3, 37, 3, 38, 3681, 770, 150.0),
    *make_spandrel(3, 38, 3, 39, 1460, 770, 150.0),
    *make_spandrel(3, 39, 3, 40, 1980, 770, 150.0),
    *make_spandrel(3, 10, 3, 13, 2970, 770, 300.0),
    *make_spandrel(3, 12, 3, 24, 2424, 770, 300.0),
    *make_spandrel(3, 24, 3, 28, 1980, 770, 300.0)
]

# 完整无洞墙由四个墙体端点定义，顺序为底左、底右、顶左、顶右。
# make_wall 会自动生成墙体上下中心节点、一根 Timoshenko 剪切梁和四根墙内刚臂。
SOLID_WALL_ELEMENTS: list[dict[str, Any]] = [
    # 第一层：水平墙段（400 mm）。
    *make_wall(node_tag(0, 4), node_tag(0, 6), node_tag(1, 4), node_tag(1, 6), 400.0),
    *make_wall(node_tag(0, 12), node_tag(0, 13), node_tag(1, 12), node_tag(1, 13), 400.0),
    *make_wall(node_tag(0, 13), node_tag(0, 14), node_tag(1, 13), node_tag(1, 14), 400.0),
    *make_wall(node_tag(0, 14), node_tag(0, 15), node_tag(1, 14), node_tag(1, 15), 400.0),
    *make_wall(node_tag(0, 15), node_tag(0, 16), node_tag(1, 15), node_tag(1, 16), 400.0),
    *make_wall(node_tag(0, 16), node_tag(0, 17), node_tag(1, 16), node_tag(1, 17), 400.0),
    *make_wall(node_tag(0, 17), node_tag(0, 18), node_tag(1, 17), node_tag(1, 18), 400.0),
    *make_wall(node_tag(0, 18), node_tag(0, 19), node_tag(1, 18), node_tag(1, 19), 400.0),
    *make_wall(node_tag(0, 19), node_tag(0, 20), node_tag(1, 19), node_tag(1, 20), 400.0),
    *make_wall(node_tag(0, 20), node_tag(0, 21), node_tag(1, 20), node_tag(1, 21), 400.0),
    *make_wall(node_tag(0, 22), node_tag(0, 23), node_tag(1, 22), node_tag(1, 23), 400.0),
    *make_wall(node_tag(0, 24), node_tag(0, 25), node_tag(1, 24), node_tag(1, 25), 400.0),
    *make_wall(node_tag(0, 25), node_tag(0, 26), node_tag(1, 25), node_tag(1, 26), 400.0),
    *make_wall(node_tag(0, 26), node_tag(0, 27), node_tag(1, 26), node_tag(1, 27), 400.0),

    # 第一层：纵向墙段（400 mm）。
    *make_wall(node_tag(0, 2), node_tag(0, 11), node_tag(1, 2), node_tag(1, 11), 400.0),
    *make_wall(node_tag(0, 11), node_tag(0, 14), node_tag(1, 11), node_tag(1, 14), 400.0),
    *make_wall(node_tag(0, 3), node_tag(0, 15), node_tag(1, 3), node_tag(1, 15), 400.0),
    *make_wall(node_tag(0, 15), node_tag(0, 26), node_tag(1, 15), node_tag(1, 26), 400.0),
    *make_wall(node_tag(0, 4), node_tag(0, 17), node_tag(1, 4), node_tag(1, 17), 400.0),
    *make_wall(node_tag(0, 6), node_tag(0, 18), node_tag(1, 6), node_tag(1, 18), 400.0),
    *make_wall(node_tag(0, 8), node_tag(0, 20), node_tag(1, 8), node_tag(1, 20), 400.0),
    *make_wall(node_tag(0, 20), node_tag(0, 23), node_tag(1, 20), node_tag(1, 23), 400.0),
    *make_wall(node_tag(0, 23), node_tag(0, 33), node_tag(1, 23), node_tag(1, 33), 400.0),
    *make_wall(node_tag(0, 9), node_tag(0, 21), node_tag(1, 9), node_tag(1, 21), 400.0),
    *make_wall(node_tag(0, 21), node_tag(0, 34), node_tag(1, 21), node_tag(1, 34), 400.0),
    *make_wall(node_tag(0, 14), node_tag(0, 25), node_tag(1, 14), node_tag(1, 25), 400.0),
    *make_wall(node_tag(0, 25), node_tag(0, 29), node_tag(1, 25), node_tag(1, 29), 400.0),
    *make_wall(node_tag(0, 16), node_tag(0, 27), node_tag(1, 16), node_tag(1, 27), 400.0),
    *make_wall(node_tag(0, 19), node_tag(0, 22), node_tag(1, 19), node_tag(1, 22), 400.0),
    *make_wall(node_tag(0, 22), node_tag(0, 32), node_tag(1, 22), node_tag(1, 32), 400.0),

    # 第一层：倾斜外墙段（400 mm）。
    *make_wall(node_tag(0, 28), node_tag(0, 29), node_tag(1, 28), node_tag(1, 29), 400.0),
    *make_wall(node_tag(0, 29), node_tag(0, 30), node_tag(1, 29), node_tag(1, 30), 400.0),
    *make_wall(node_tag(0, 30), node_tag(0, 31), node_tag(1, 30), node_tag(1, 31), 400.0),
    *make_wall(node_tag(0, 31), node_tag(0, 32), node_tag(1, 31), node_tag(1, 32), 400.0),
    *make_wall(node_tag(0, 32), node_tag(0, 33), node_tag(1, 32), node_tag(1, 33), 400.0),
    *make_wall(node_tag(0, 33), node_tag(0, 34), node_tag(1, 33), node_tag(1, 34), 400.0),

    # 第二层：水平墙段。
    *make_wall(node_tag(1, 12), node_tag(1, 13), node_tag(2, 12), node_tag(2, 13), 300.0),
    *make_wall(node_tag(1, 13), node_tag(1, 41), node_tag(2, 13), node_tag(2, 41), 150.0),
    *make_wall(node_tag(1, 36), node_tag(1, 37), node_tag(2, 36), node_tag(2, 37), 150.0),
    *make_wall(node_tag(1, 41), node_tag(1, 14), node_tag(2, 41), node_tag(2, 14), 150.0),
    *make_wall(node_tag(1, 14), node_tag(1, 15), node_tag(2, 14), node_tag(2, 15), 150.0),
    *make_wall(node_tag(1, 15), node_tag(1, 42), node_tag(2, 15), node_tag(2, 42), 150.0),
    *make_wall(node_tag(1, 42), node_tag(1, 16), node_tag(2, 42), node_tag(2, 16), 150.0),
    *make_wall(node_tag(1, 16), node_tag(1, 17), node_tag(2, 16), node_tag(2, 17), 150.0),
    *make_wall(node_tag(1, 17), node_tag(1, 19), node_tag(2, 17), node_tag(2, 19), 150.0),
    *make_wall(node_tag(1, 19), node_tag(1, 43), node_tag(2, 19), node_tag(2, 43), 150.0),
    *make_wall(node_tag(1, 43), node_tag(1, 20), node_tag(2, 43), node_tag(2, 20), 150.0),
    *make_wall(node_tag(1, 20), node_tag(1, 21), node_tag(2, 20), node_tag(2, 21), 300.0),
    *make_wall(node_tag(1, 44), node_tag(1, 45), node_tag(2, 44), node_tag(2, 45), 150.0),
    *make_wall(node_tag(1, 45), node_tag(1, 46), node_tag(2, 45), node_tag(2, 46), 150.0),
    *make_wall(node_tag(1, 46), node_tag(1, 47), node_tag(2, 46), node_tag(2, 47), 150.0),
    *make_wall(node_tag(1, 47), node_tag(1, 48), node_tag(2, 47), node_tag(2, 48), 150.0),
    *make_wall(node_tag(1, 49), node_tag(1, 50), node_tag(2, 49), node_tag(2, 50), 150.0),
    *make_wall(node_tag(1, 22), node_tag(1, 23), node_tag(2, 22), node_tag(2, 23), 300.0),
    *make_wall(node_tag(1, 24), node_tag(1, 51), node_tag(2, 24), node_tag(2, 51), 300.0),
    *make_wall(node_tag(1, 51), node_tag(1, 25), node_tag(2, 51), node_tag(2, 25), 300.0),
    *make_wall(node_tag(1, 25), node_tag(1, 52), node_tag(2, 25), node_tag(2, 52), 300.0),
    *make_wall(node_tag(1, 52), node_tag(1, 53), node_tag(2, 52), node_tag(2, 53), 300.0),
    *make_wall(node_tag(1, 53), node_tag(1, 54), node_tag(2, 53), node_tag(2, 54), 300.0),
    *make_wall(node_tag(1, 54), node_tag(1, 27), node_tag(2, 54), node_tag(2, 27), 300.0),

    # 第二层：纵向墙段。
    *make_wall(node_tag(1, 2), node_tag(1, 11), node_tag(2, 2), node_tag(2, 11), 300.0),
    *make_wall(node_tag(1, 11), node_tag(1, 14), node_tag(2, 11), node_tag(2, 14), 300.0),
    *make_wall(node_tag(1, 9), node_tag(1, 40), node_tag(2, 9), node_tag(2, 40), 300.0),
    *make_wall(node_tag(1, 40), node_tag(1, 21), node_tag(2, 40), node_tag(2, 21), 300.0),
    *make_wall(node_tag(1, 35), node_tag(1, 15), node_tag(2, 35), node_tag(2, 15), 300.0),
    # 旧模型两端厚度分别为300/150 mm；按节点42和上一层同位置墙厚取150 mm。
    *make_wall(node_tag(1, 36), node_tag(1, 42), node_tag(2, 36), node_tag(2, 42), 150.0),
    *make_wall(node_tag(1, 37), node_tag(1, 17), node_tag(2, 37), node_tag(2, 17), 300.0),
    *make_wall(node_tag(1, 38), node_tag(1, 43), node_tag(2, 38), node_tag(2, 43), 150.0),
    *make_wall(node_tag(1, 39), node_tag(1, 20), node_tag(2, 39), node_tag(2, 20), 150.0),
    *make_wall(node_tag(1, 21), node_tag(1, 50), node_tag(2, 21), node_tag(2, 50), 300.0),
    *make_wall(node_tag(1, 50), node_tag(1, 34), node_tag(2, 50), node_tag(2, 34), 300.0),
    *make_wall(node_tag(1, 16), node_tag(1, 48), node_tag(2, 16), node_tag(2, 48), 300.0),
    *make_wall(node_tag(1, 48), node_tag(1, 27), node_tag(2, 48), node_tag(2, 27), 300.0),
    *make_wall(node_tag(1, 27), node_tag(1, 31), node_tag(2, 27), node_tag(2, 31), 300.0),
    *make_wall(node_tag(1, 19), node_tag(1, 22), node_tag(2, 19), node_tag(2, 22), 300.0),
    *make_wall(node_tag(1, 22), node_tag(1, 32), node_tag(2, 22), node_tag(2, 32), 300.0),
    *make_wall(node_tag(1, 23), node_tag(1, 33), node_tag(2, 23), node_tag(2, 33), 300.0),
    *make_wall(node_tag(1, 41), node_tag(1, 51), node_tag(2, 41), node_tag(2, 51), 150.0),
    *make_wall(node_tag(1, 51), node_tag(1, 55), node_tag(2, 51), node_tag(2, 55), 150.0),
    *make_wall(node_tag(1, 44), node_tag(1, 25), node_tag(2, 44), node_tag(2, 25), 150.0),
    *make_wall(node_tag(1, 45), node_tag(1, 52), node_tag(2, 45), node_tag(2, 52), 150.0),
    *make_wall(node_tag(1, 52), node_tag(1, 56), node_tag(2, 52), node_tag(2, 56), 300.0),
    *make_wall(node_tag(1, 46), node_tag(1, 53), node_tag(2, 46), node_tag(2, 53), 150.0),
    *make_wall(node_tag(1, 47), node_tag(1, 54), node_tag(2, 47), node_tag(2, 54), 150.0),
    *make_wall(node_tag(1, 49), node_tag(1, 57), node_tag(2, 49), node_tag(2, 57), 150.0),

    # 第二层：倾斜外墙段（300 mm）。
    *make_wall(node_tag(1, 28), node_tag(1, 55), node_tag(2, 28), node_tag(2, 55), 300.0),
    *make_wall(node_tag(1, 55), node_tag(1, 56), node_tag(2, 55), node_tag(2, 56), 300.0),
    *make_wall(node_tag(1, 31), node_tag(1, 32), node_tag(2, 31), node_tag(2, 32), 300.0),
    *make_wall(node_tag(1, 33), node_tag(1, 57), node_tag(2, 33), node_tag(2, 57), 300.0),
    *make_wall(node_tag(1, 57), node_tag(1, 34), node_tag(2, 57), node_tag(2, 34), 300.0),

    # 旧模型在节点13另一方向还分配了约2250 mm的洞口侧短墙，
    # 但没有记录自由端节点；获得端点坐标后再补充，当前不自动造点。

    # 第三层：水平墙段。
    *make_wall(node_tag(2, 36), node_tag(2, 37), node_tag(3, 36), node_tag(3, 37), 150.0),
    *make_wall(node_tag(2, 12), node_tag(2, 13), node_tag(3, 12), node_tag(3, 13), 300.0),
    *make_wall(node_tag(2, 13), node_tag(2, 41), node_tag(3, 13), node_tag(3, 41), 150.0),
    *make_wall(node_tag(2, 41), node_tag(2, 14), node_tag(3, 41), node_tag(3, 14), 150.0),
    *make_wall(node_tag(2, 14), node_tag(2, 15), node_tag(3, 14), node_tag(3, 15), 150.0),
    *make_wall(node_tag(2, 15), node_tag(2, 42), node_tag(3, 15), node_tag(3, 42), 150.0),
    *make_wall(node_tag(2, 42), node_tag(2, 16), node_tag(3, 42), node_tag(3, 16), 150.0),
    *make_wall(node_tag(2, 16), node_tag(2, 17), node_tag(3, 16), node_tag(3, 17), 150.0),
    *make_wall(node_tag(2, 17), node_tag(2, 19), node_tag(3, 17), node_tag(3, 19), 150.0),
    *make_wall(node_tag(2, 19), node_tag(2, 43), node_tag(3, 19), node_tag(3, 43), 150.0),
    *make_wall(node_tag(2, 43), node_tag(2, 20), node_tag(3, 43), node_tag(3, 20), 150.0),
    *make_wall(node_tag(2, 20), node_tag(2, 21), node_tag(3, 20), node_tag(3, 21), 300.0),
    *make_wall(node_tag(2, 44), node_tag(2, 45), node_tag(3, 44), node_tag(3, 45), 150.0),
    *make_wall(node_tag(2, 45), node_tag(2, 46), node_tag(3, 45), node_tag(3, 46), 150.0),
    *make_wall(node_tag(2, 46), node_tag(2, 47), node_tag(3, 46), node_tag(3, 47), 150.0),
    *make_wall(node_tag(2, 47), node_tag(2, 48), node_tag(3, 47), node_tag(3, 48), 150.0),
    *make_wall(node_tag(2, 22), node_tag(2, 23), node_tag(3, 22), node_tag(3, 23), 300.0),
    *make_wall(node_tag(2, 24), node_tag(2, 51), node_tag(3, 24), node_tag(3, 51), 300.0),
    *make_wall(node_tag(2, 51), node_tag(2, 25), node_tag(3, 51), node_tag(3, 25), 300.0),
    *make_wall(node_tag(2, 25), node_tag(2, 52), node_tag(3, 25), node_tag(3, 52), 300.0),
    *make_wall(node_tag(2, 52), node_tag(2, 53), node_tag(3, 52), node_tag(3, 53), 300.0),
    *make_wall(node_tag(2, 53), node_tag(2, 54), node_tag(3, 53), node_tag(3, 54), 300.0),
    *make_wall(node_tag(2, 54), node_tag(2, 27), node_tag(3, 54), node_tag(3, 27), 300.0),

    # 第三层：纵向墙段。
    *make_wall(node_tag(2, 2), node_tag(2, 11), node_tag(3, 2), node_tag(3, 11), 300.0),
    *make_wall(node_tag(2, 11), node_tag(2, 14), node_tag(3, 11), node_tag(3, 14), 300.0),
    *make_wall(node_tag(2, 9), node_tag(2, 40), node_tag(3, 9), node_tag(3, 40), 300.0),
    *make_wall(node_tag(2, 40), node_tag(2, 21), node_tag(3, 40), node_tag(3, 21), 300.0),
    *make_wall(node_tag(2, 21), node_tag(2, 34), node_tag(3, 21), node_tag(3, 34), 300.0),
    *make_wall(node_tag(2, 35), node_tag(2, 15), node_tag(3, 35), node_tag(3, 15), 300.0),
    *make_wall(node_tag(2, 36), node_tag(2, 42), node_tag(3, 36), node_tag(3, 42), 150.0),
    *make_wall(node_tag(2, 37), node_tag(2, 17), node_tag(3, 37), node_tag(3, 17), 300.0),
    *make_wall(node_tag(2, 38), node_tag(2, 43), node_tag(3, 38), node_tag(3, 43), 150.0),
    *make_wall(node_tag(2, 39), node_tag(2, 20), node_tag(3, 39), node_tag(3, 20), 150.0),
    *make_wall(node_tag(2, 16), node_tag(2, 48), node_tag(3, 16), node_tag(3, 48), 300.0),
    *make_wall(node_tag(2, 48), node_tag(2, 27), node_tag(3, 48), node_tag(3, 27), 300.0),
    *make_wall(node_tag(2, 27), node_tag(2, 31), node_tag(3, 27), node_tag(3, 31), 300.0),
    *make_wall(node_tag(2, 19), node_tag(2, 22), node_tag(3, 19), node_tag(3, 22), 300.0),
    *make_wall(node_tag(2, 22), node_tag(2, 32), node_tag(3, 22), node_tag(3, 32), 300.0),
    *make_wall(node_tag(2, 23), node_tag(2, 33), node_tag(3, 23), node_tag(3, 33), 300.0),
    *make_wall(node_tag(2, 41), node_tag(2, 51), node_tag(3, 41), node_tag(3, 51), 150.0),
    *make_wall(node_tag(2, 51), node_tag(2, 55), node_tag(3, 51), node_tag(3, 55), 150.0),
    *make_wall(node_tag(2, 44), node_tag(2, 25), node_tag(3, 44), node_tag(3, 25), 150.0),
    *make_wall(node_tag(2, 45), node_tag(2, 52), node_tag(3, 45), node_tag(3, 52), 150.0),
    *make_wall(node_tag(2, 52), node_tag(2, 56), node_tag(3, 52), node_tag(3, 56), 300.0),
    *make_wall(node_tag(2, 46), node_tag(2, 53), node_tag(3, 46), node_tag(3, 53), 150.0),
    *make_wall(node_tag(2, 47), node_tag(2, 54), node_tag(3, 47), node_tag(3, 54), 150.0),

    # 第三层：倾斜外墙段（300 mm）。
    *make_wall(node_tag(2, 28), node_tag(2, 55), node_tag(3, 28), node_tag(3, 55), 300.0),
    *make_wall(node_tag(2, 55), node_tag(2, 56), node_tag(3, 55), node_tag(3, 56), 300.0),
    *make_wall(node_tag(2, 31), node_tag(2, 32), node_tag(3, 31), node_tag(3, 32), 300.0),
    *make_wall(node_tag(2, 33), node_tag(2, 34), node_tag(3, 33), node_tag(3, 34), 300.0),
]

ELEMENTS: list[dict[str, Any]] = [
    *OPENING_FRAME_ELEMENTS,
    *SOLID_WALL_ELEMENTS,
]

# pushover 控制设置。需要分析时再补侧向荷载模式。
PUSHOVER = {
    "control_node": node_tag(1, 2),
    "control_dof": 1,
    "target_disp_mm": 150.0,
    "num_steps": 60,
}



# =============================================================================
# 脚本入口
# =============================================================================

if __name__ == "__main__":
    main()
