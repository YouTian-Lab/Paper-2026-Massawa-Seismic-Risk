"""从 IFC 加固墙范围建立并联混凝土墙，并对加固建筑执行双向单调推覆。

功能：按 RETROFIT_RC 类型名称提取独立加固墙；保留原砌体模型，按楼层生成连续的 SFI-MVLEM-3D 墙。
流程：调整顶部常量 → 检查提取与匹配表 → 原建筑重力 → 激活 RC → 加固层自重 → X/Y 独立推覆 → 自动验算与出图。
输入：项目 IFC、既有砌体分析配置、统一加固厚度及试配筋；上下层不要求原墙厚度相同。
输出：独立 results/single_building/bim/ifc_retrofit_sfi_analysis 目录中的匹配、截面、重力、推覆及需求表；figures/single_building 中的 PDF。
自动验算：mento 按 ACI 318-19 第11章验算普通墙面内抗剪；concretedesignpy 按实际竖筋位置计算 P=0 纯弯承载力；均使用结果保存的设置，需求取全部接受步包络，不代表某一地震强度。
假设：同一加固带跨层连续、基础固接；楼层处仅传递两个水平向的力，竖向及转角不与 pier 绑定；不模拟界面脱粘和新 RC spandrel。
限制：仅接受无洞矩形条带；面内剪弯耦合、面外弹性且二者不耦合；SFI 本身采用小变形，不含几何 P–Delta。
核对：docs/sfi_mvlem_3d_usage_audit.md；材料与锚固仍为研究假定，名义强度筛查不代表完整 ACI 验算。
单位：N、mm、MPa、tonne、s；concretedesignpy 的截面输出为 kN、kN·m。
"""

from __future__ import annotations

import csv
import ast
import hashlib
import json
from single_building.paper_figures import sync_paper_pdf
import xml.etree.ElementTree as ET
from dataclasses import asdict, dataclass, replace
from importlib.metadata import version
from math import ceil, pi, sqrt
from pathlib import Path

import ifcopenshell
import ifcopenshell.geom
import ifcopenshell.util.shape
from ifcopenshell.util.placement import get_local_placement
import numpy as np
import openseespy.opensees as ops
from concretedesignpy.calculators.column_interaction import generate_interaction_diagram

from single_building import ifc_pushover_analysis as base
from single_building.ifc_auto_builder import DEFAULT_IFC_PATH, IfcAllWallsMacroModel, IfcAllWallsOpenSeesModel, build_ifc_all_walls_layouts, is_retrofit_wall


# ============================== 用户设置区 ==============================
PROJECT_ROOT = base.PROJECT_ROOT
IFC_PATH = DEFAULT_IFC_PATH
OUTPUT_DIR = PROJECT_ROOT / "results/single_building/bim/ifc_retrofit_sfi_analysis"
FIGURE_DIR = PROJECT_ROOT / "figures/single_building"
PAPER_FIGURE_DIR = PROJECT_ROOT / "论文/latex source files/figures"
PLOT_LINE_FONT_SIZE = 14.0  # 三张响应线图的坐标轴和刻度字号。
PLOT_LINE_LEGEND_SIZE = 10.0  # 三张响应线图的图例字号。
RUN_PUSHOVER_X = True  
RUN_PUSHOVER_Y = True
FORCE_RECOMPUTE_X = True
FORCE_RECOMPUTE_Y = True
OUTPUT_PVD = False
PREPARE_ONLY = False  # True：只提取几何、输出截面与模型匹配信息，不执行结构分析。
PLOT_ONLY = False  # True：从已有结果更新屋顶、分层图及承载力验算柱状图，不重新分析或检查求解签名。

OVERLAY_THICKNESS_MM = 300.0  # 覆盖 IFC 厚度，全部楼层统一厚度，不改变用户绘制的宽度。
CONCRETE_STRENGTH_MPA = 30.0
CONCRETE_ELASTIC_MODULUS_MPA = 30000.0
CONCRETE_POISSON_RATIO = 0.20
CONCRETE_CRUSHING_STRAIN = 0.0035  # 内部混凝土压应变的独立筛查阈值，不是 ConcreteCM 包络终点或单元失效开关。
CONCRETE_DENSITY_KG_M3 = 2500.0
STEEL_YIELD_MPA = 400.0
STEEL_ELASTIC_MODULUS_MPA = 200000.0  # 与 concretedesignpy 的钢筋弹性模量统一。
STEEL_HARDENING_RATIO = 0.01
VERTICAL_BAR_DIAMETER_MM = 20.0
VERTICAL_BAR_SPACING_MM = 120.0  # 双面竖向钢筋；边缘不另设集中配筋。
HORIZONTAL_BAR_DIAMETER_MM = 20.0
HORIZONTAL_BAR_SPACING_MM = 120.0  # 双面水平分布筋，参与 FSAM 剪切及裂缝响应。
CLEAR_COVER_MM = 35.0
WALL_MACRO_FIBERS = 8  # 每层墙宽方向的 FSAM 宏纤维数量。
CONCRETE_COMPRESSION_SHAPE = 7.0  # ConcreteCM 压缩包络形状参数 rc；以下为可调整的非约束混凝土初始假定，不是 ACI 配筋设计结果。
CONCRETE_COMPRESSION_CRITICAL_RATIO = 1.035  # 压缩包络进入直线尾段的归一化应变。
CONCRETE_TENSION_SHAPE = 1.2  # ConcreteCM 拉伸包络形状参数 rt。
CONCRETE_TENSION_CRITICAL_RATIO = 10000.0  # 保留拉伸刚化的平滑下降段。
FSAM_FRICTION_COEFFICIENT = 0.30  # 裂缝骨料咬合摩擦参数，不是混凝土泊松比。
FSAM_DOWEL_COEFFICIENT = 0.01  # 钢筋销栓作用刚度系数。
WALL_CENTER_OF_ROTATION = 0.40
OUT_OF_PLANE_THICKNESS_FACTOR = 0.63  # 面外弹性抗弯约为毛截面 0.25Ig。
HORIZONTAL_CONNECTION_STIFFNESS_N_MM = 1.0e9  # 楼层水平铰接采用高刚度平动连接；不传竖向力或节点力矩。
MAXIMUM_HOST_DISTANCE_MM = 800.0
GEOMETRY_TOLERANCE_MM = 2.0

PUSHOVER_TARGET_DISPLACEMENT_MM = 128.0  # 屋顶约 1% 漂移，仅为试算目标。
PUSHOVER_INITIAL_STEP_MM = 0.05
PUSHOVER_MAXIMUM_STEP_MM = 0.5
PUSHOVER_MINIMUM_STEP_MM = 1.0e-10
PUSHOVER_STEP_GROWTH_FACTOR = 1.5
PUSHOVER_ALGORITHMS = ("Newton", "NewtonLineSearch", "KrylovNewton")
PENALTY_FACTOR = 1.0e14
CONVERGENCE_TOLERANCE_MM = 1.0e-4
MAXIMUM_ITERATIONS = 300
RESTRAIN_DIAPHRAGM_ROTATION = True


@dataclass(frozen=True)
class OverlayStrip:
    """保存一条实际加固带；坐标按 IFC 世界坐标，竖向可跨越多个楼层。

    参数：
        guid：IFC GlobalId。
        ifc_id：IFC 实体编号，仅用于定位。
        center_xy_mm：加固层实际平面中心。
        tangent：墙长方向单位向量。
        width_mm：用户绘制的墙长。
        bottom_mm：加固底标高。
        top_mm：加固顶标高。
    """

    guid: str
    ifc_id: int
    center_xy_mm: tuple[float, float]
    tangent: tuple[float, float]
    width_mm: float
    bottom_mm: float
    top_mm: float


@dataclass(frozen=True)
class OverlaySegment:
    """保存加固带在某一层的宿主匹配，不把 RC 宽度裁成砌体有效宽度。

    参数：
        strip：来源加固带。
        storey：结构楼层名称。
        wall_axis：宿主墙轴编号。
        pier_id：宿主 pier 编号。
        bottom_mm：当前层底标高。
        top_mm：当前层顶标高。
        host_overlap_ratio：加固带与宿主 pier 的平面长度重叠比例，仅用于审核。
    """

    strip: OverlayStrip
    storey: str
    wall_axis: str
    pier_id: str
    bottom_mm: float
    top_mm: float
    host_overlap_ratio: float


def extract_overlay_strips(ifc_path: Path) -> tuple[OverlayStrip, ...]:
    """读取 IFC 中无洞矩形加固带，使用真实几何而不依赖其所属楼层标签。

    参数：
        ifc_path：包含原墙及 RETROFIT_RC 墙类型的 IFC 路径。
    """
    document = ifcopenshell.open(str(ifc_path))
    settings = ifcopenshell.geom.settings()
    settings.set(settings.USE_WORLD_COORDS, True)
    strips = []
    for wall in document.by_type("IfcWall"):
        if not is_retrofit_wall(wall):
            continue
        shape = ifcopenshell.geom.create_shape(settings, wall)
        vertices = np.asarray(shape.geometry.verts).reshape(-1, 3) * 1000.0
        tangent = np.asarray(get_local_placement(wall.ObjectPlacement)[:2, 0], dtype=float)
        tangent /= np.linalg.norm(tangent)
        if tangent[0] < -1.0e-9 or (abs(tangent[0]) < 1.0e-9 and tangent[1] < 0.0):
            tangent *= -1
        normal = np.array([-tangent[1], tangent[0]])
        along, across = vertices[:, :2] @ tangent, vertices[:, :2] @ normal
        width, depth = float(np.ptp(along)), float(np.ptp(across))
        bottom, top = float(vertices[:, 2].min()), float(vertices[:, 2].max())
        solid_volume = abs(ifcopenshell.util.shape.get_volume(shape.geometry)) * 1.0e9
        if not np.isclose(solid_volume, width * depth * (top - bottom), rtol=0.01):
            raise ValueError(f"加固墙 #{wall.id()} 不是无洞矩形条带；请保留洞口并拆为实心加固带，不能以包围盒填满洞口")
        center = tangent * float(0.5 * (along.min() + along.max())) + normal * float(0.5 * (across.min() + across.max()))
        strips.append(OverlayStrip(wall.GlobalId, wall.id(), tuple(center), tuple(tangent), width, bottom, top))
    if not strips:
        raise ValueError("IFC 中未找到类型名称以 RETROFIT_RC 开头的加固墙")
    return tuple(strips)


def match_overlay_segments(strips: tuple[OverlayStrip, ...], macro_model: IfcAllWallsMacroModel) -> tuple[OverlaySegment, ...]:
    """按每层真实标高，把加固带匹配到最近且覆盖其中心的平行 pier。

    参数：
        strips：IFC 实际加固条带。
        macro_model：已经排除全部加固墙的原砌体宏观布局。
    """
    storeys = {s.id: s for layout in macro_model.layouts.values() for s in layout.wall.storeys}
    segments = []
    for strip in strips:
        covered_height = 0.0
        for storey in sorted(storeys.values(), key=lambda s: s.z_bottom_mm):
            overlap_height = min(strip.top_mm, storey.z_top_mm) - max(strip.bottom_mm, storey.z_bottom_mm)
            if overlap_height <= GEOMETRY_TOLERANCE_MM:
                continue
            if abs(overlap_height - (storey.z_top_mm - storey.z_bottom_mm)) > GEOMETRY_TOLERANCE_MM:
                raise ValueError(f"加固墙 #{strip.ifc_id} 在 {storey.id} 未覆盖整层，请把底顶约束设置到实际楼层界面")
            candidates = []
            for axis, extraction in macro_model.walls.items():
                tangent = np.asarray(extraction.tangent_vector[:2])
                normal = np.asarray(extraction.normal_vector[:2])
                if abs(float(tangent @ np.asarray(strip.tangent))) < 0.999:
                    continue
                delta = np.asarray(strip.center_xy_mm) - np.asarray(extraction.local_origin_global_mm[:2])
                distance, local_center = abs(float(delta @ normal)), float(delta @ tangent)
                if distance > MAXIMUM_HOST_DISTANCE_MM:
                    continue
                left, right = local_center - strip.width_mm / 2, local_center + strip.width_mm / 2
                for pier in macro_model.layouts[axis].piers:
                    if pier.storey_id != storey.id or not pier.x_left_mm - GEOMETRY_TOLERANCE_MM <= local_center <= pier.x_right_mm + GEOMETRY_TOLERANCE_MM:
                        continue
                    overlap = max(0.0, min(right, pier.x_right_mm) - max(left, pier.x_left_mm)) / strip.width_mm
                    candidates.append((distance, -overlap, axis, pier.id, overlap))
            if not candidates:
                raise ValueError(f"加固墙 #{strip.ifc_id} 在 {storey.id} 找不到匹配 pier；请检查位置、方向及宿主距离")
            distance, _, axis, pier_id, overlap = min(candidates)
            if overlap < 0.99:
                raise ValueError(f"加固墙 #{strip.ifc_id} 在 {storey.id} 跨越宿主 pier 边界或洞口（重叠 {overlap:.1%}）；当前并联 pier 模型要求实心加固带位于同一个 pier 范围内")
            segments.append(OverlaySegment(strip, storey.id, axis, pier_id, storey.z_bottom_mm, storey.z_top_mm, overlap))
            covered_height += overlap_height
        if abs(covered_height - (strip.top_mm - strip.bottom_mm)) > GEOMETRY_TOLERANCE_MM:
            raise ValueError(f"加固墙 #{strip.ifc_id} 的竖向范围超出当前结构楼层，无法完整建模")
    # 同一楼层的重叠加固条带不能重复叠加刚度、自重。
    for index, first in enumerate(segments):
        for second in segments[index + 1:]:
            if first.storey != second.storey or abs(np.dot(first.strip.tangent, second.strip.tangent)) < 0.999:
                continue
            delta = np.asarray(second.strip.center_xy_mm) - first.strip.center_xy_mm
            tangent = np.asarray(first.strip.tangent)
            normal = np.array([-tangent[1], tangent[0]])
            if abs(float(delta @ normal)) < OVERLAY_THICKNESS_MM - GEOMETRY_TOLERANCE_MM and abs(float(delta @ tangent)) < (first.strip.width_mm + second.strip.width_mm) / 2 - GEOMETRY_TOLERANCE_MM:
                raise ValueError(f"加固墙 #{first.strip.ifc_id} 与 #{second.strip.ifc_id} 在 {first.storey} 重叠")
    return tuple(segments)


def _reinforcing_bars(width_mm: float) -> tuple[tuple[float, float, float], ...]:
    """按双面竖筋生成截面纤维，坐标 y 沿墙长、z 沿厚度。

    参数：
        width_mm：加固带截面墙长，单位 mm。
    """
    edge = CLEAR_COVER_MM + VERTICAL_BAR_DIAMETER_MM / 2
    if min(width_mm, OVERLAY_THICKNESS_MM) <= 2 * edge:
        raise ValueError("加固截面尺寸不足以容纳当前保护层和双面配筋")
    count = ceil((width_mm - 2 * edge) / VERTICAL_BAR_SPACING_MM) + 1
    area = pi * VERTICAL_BAR_DIAMETER_MM ** 2 / 4
    return tuple((float(y), z, area) for y in np.linspace(-width_mm / 2 + edge, width_mm / 2 - edge, count) for z in (-OVERLAY_THICKNESS_MM / 2 + edge, OVERLAY_THICKNESS_MM / 2 - edge))


def _aci_phi(tensile_strain: float) -> float:
    """按 ACI 318-19 应变边界修正第三方包的非螺旋箍截面强度折减系数。

    参数：
        tensile_strain：最外层受拉钢筋的净拉应变，取非负值。
    """
    yield_strain = STEEL_YIELD_MPA / STEEL_ELASTIC_MODULUS_MPA
    return 0.65 + 0.25 * min(1.0, max(0.0, (tensile_strain - yield_strain) / 0.003))


def section_interaction(width_mm: float) -> dict:
    """调用 concretedesignpy 计算名义 P–M，并在项目侧修正设计强度系数及轴压上限。

    参数：
        width_mm：新增 RC 层的截面墙长，单位 mm，不包括原砖墙厚度。
    """
    bars = _reinforcing_bars(width_mm)
    result = generate_interaction_diagram(fc=CONCRETE_STRENGTH_MPA, fy=STEEL_YIELD_MPA, b=OVERLAY_THICKNESS_MM, h=width_mm, n_bars=len(bars), d_bar=VERTICAL_BAR_DIAMETER_MM, bar_coords=[width_mm / 2 - y for y, _, _ in bars], bar_areas=[area for _, _, area in bars], n_points=400)
    axial_cap = 0.65 * 0.80 * result["pure_compression_kn"]
    points = []
    for point in result["points"]:
        phi = _aci_phi(point["es_tension"])
        points.append({"Pn_kN": point["pn"], "Mn_kNm": point["mn"], "phi": phi, "phiPn_kN": min(phi * point["pn"], axial_cap), "phiMn_kNm": phi * point["mn"]})
    points.append({"Pn_kN": result["pure_compression_kn"], "Mn_kNm": 0.0, "phi": 0.65, "phiPn_kN": axial_cap, "phiMn_kNm": 0.0})
    return {"package_version": version("concretedesignpy"), "phi_corrected_to_ACI_318_19": True, "width_mm": width_mm, "thickness_mm": OVERLAY_THICKNESS_MM, "vertical_bar_count": len(bars), "vertical_steel_area_mm2": sum(area for _, _, area in bars), "points": points}


def _create_rc_panels(width_mm: float, tag: int) -> list[int]:
    """建立 SFI 墙宽方向各宏纤维的 FSAM 材料，双向钢筋与 ConcreteCM 耦合。

    参数：
        width_mm：墙长 mm，用于把实际竖筋面积分配至各宏纤维。
        tag：材料编号块起点，每个面板预留十个编号。
    """
    panel_width = width_mm / WALL_MACRO_FIBERS
    rho_h = 2 * pi * HORIZONTAL_BAR_DIAMETER_MM ** 2 / 4 / (HORIZONTAL_BAR_SPACING_MM * OVERLAY_THICKNESS_MM)
    areas = np.zeros(WALL_MACRO_FIBERS)
    for y, _, area in _reinforcing_bars(width_mm):
        areas[min(WALL_MACRO_FIBERS - 1, int((y + width_mm / 2) / panel_width))] += area
    materials = []
    for index, area in enumerate(areas):
        start = tag + 10 * index
        ft = 0.33 * sqrt(CONCRETE_STRENGTH_MPA)
        ops.uniaxialMaterial("ConcreteCM", start, -CONCRETE_STRENGTH_MPA, -2 * CONCRETE_STRENGTH_MPA / CONCRETE_ELASTIC_MODULUS_MPA, CONCRETE_ELASTIC_MODULUS_MPA, CONCRETE_COMPRESSION_SHAPE, CONCRETE_COMPRESSION_CRITICAL_RATIO, ft, ft / CONCRETE_ELASTIC_MODULUS_MPA, CONCRETE_TENSION_SHAPE, CONCRETE_TENSION_CRITICAL_RATIO, "-GapClose", 0)
        for steel in (start + 1, start + 2):
            ops.uniaxialMaterial("Steel02", steel, STEEL_YIELD_MPA, STEEL_ELASTIC_MODULUS_MPA, STEEL_HARDENING_RATIO, 18.0, 0.925, 0.15)
        ops.nDMaterial("FSAM", start + 3, 0.0, start + 1, start + 2, start, rho_h, float(area / (panel_width * OVERLAY_THICKNESS_MM)), FSAM_FRICTION_COEFFICIENT, FSAM_DOWEL_COEFFICIENT)
        materials.append(start + 3)
    return materials


def _host_boundary_node(model: IfcAllWallsOpenSeesModel, segment: OverlaySegment, elevation_mm: float) -> int:
    """取得宿主 pier 的实际楼层边界节点，连接其平动而非刚性组中心的平动。

    参数：
        model：已建立的原砌体模型。
        segment：当前加固层段及宿主信息。
        elevation_mm：当前端点的楼层标高。
    """
    wall_model = model.wall_models[segment.wall_axis]
    pier = next(p for p in wall_model.layout.piers if p.id == segment.pier_id)
    # 当前使用 Penalty，可连接既有刚性区域的从节点；回溯至其他位置会丢失原刚臂的转动平动贡献。
    return wall_model.node_tags[(round(pier.x_center_mm, 6), round(elevation_mm, 6))]


def activate_rc_overlays(model: IfcAllWallsOpenSeesModel, segments: tuple[OverlaySegment, ...]) -> tuple[dict, ...]:
    """原重力后激活四节点墙；共享左右边缘节点，水平铰接不限制边缘竖向拉压。

    参数：
        model：已经完成原建筑重力分析的 OpenSees 模型。
        segments：逐层加固段；每条加固带按标高从低到高排列。
    """
    node_tag = max(ops.getNodeTags()) + 1
    element_tag = max(ops.getEleTags()) + 1
    material_tag = max(tag for wall in model.wall_models.values() for materials in wall.material_tags.values() for tag in materials.values()) + 100
    nodes = {}
    records = []
    connections = []
    minimum_z = min(ops.nodeCoord(n)[2] for n in model.base_node_tags)
    for index, segment in enumerate(segments):
        ends = []
        tx, ty = segment.strip.tangent
        for elevation in (segment.bottom_mm, segment.top_mm):
            edge_nodes = []
            for side in (-1, 1):
                key = (segment.strip.guid, round(elevation, 4), side)
                if key not in nodes:
                    x, y = np.asarray(segment.strip.center_xy_mm) + side * segment.strip.width_mm / 2 * np.asarray((tx, ty))
                    ops.node(node_tag, float(x), float(y), elevation)
                    corner = node_tag
                    node_tag += 1
                    if abs(elevation - minimum_z) <= GEOMETRY_TOLERANCE_MM:
                        ops.fix(corner, 1, 1, 1, 1, 1, 1)
                    else:
                        host = _host_boundary_node(model, segment, elevation)
                        # 同坐标辅助节点只保留两个水平平动。初始应变抵消宿主已有重力位移，使新增墙从零应力激活。
                        proxy = node_tag
                        node_tag += 1
                        ops.node(proxy, *ops.nodeCoord(host))
                        ops.fix(proxy, 0, 0, 1, 1, 1, 1)
                        tag = material_tag + len(segments) * (10 * WALL_MACRO_FIBERS + 10) + 10 * len(connections)
                        for dof in (1, 2):
                            ops.uniaxialMaterial("Elastic", tag + dof, HORIZONTAL_CONNECTION_STIFFNESS_N_MM)
                            ops.uniaxialMaterial("InitStrainMaterial", tag + dof + 2, tag + dof, float(ops.nodeDisp(host, dof)))
                        ops.element("zeroLength", element_tag, host, proxy, "-mat", tag + 3, tag + 4, "-dir", 1, 2)
                        connections.append(element_tag)
                        element_tag += 1
                        ops.equalDOF(proxy, corner, 1, 2)
                    nodes[key] = corner
                edge_nodes.append(nodes[key])
            ends.append(edge_nodes)
        tag = material_tag + (10 * WALL_MACRO_FIBERS + 10) * index
        materials = _create_rc_panels(segment.strip.width_mm, tag)
        # 逆时针顺序：左下、右下、右上、左上；面板局部水平沿墙长、竖向沿楼高。
        corners = (ends[0][0], ends[0][1], ends[1][1], ends[1][0])
        ops.element("SFI_MVLEM_3D", element_tag, *corners, WALL_MACRO_FIBERS, "-thick", *([OVERLAY_THICKNESS_MM] * WALL_MACRO_FIBERS), "-width", *([segment.strip.width_mm / WALL_MACRO_FIBERS] * WALL_MACRO_FIBERS), "-mat", *materials, "-CoR", WALL_CENTER_OF_ROTATION, "-ThickMod", OUT_OF_PLANE_THICKNESS_FACTOR, "-Poisson", CONCRETE_POISSON_RATIO)
        mass = segment.strip.width_mm * OVERLAY_THICKNESS_MM * (segment.top_mm - segment.bottom_mm) * CONCRETE_DENSITY_KG_M3 / 1.0e12
        for node in ends[1]:
            old_mass = ops.nodeMass(node)
            ops.mass(node, old_mass[0] + mass / 2, old_mass[1] + mass / 2, 0.0, 0.0, 0.0, 0.0)
        # SFI 内部把输入的上部两节点交换；globalForce 按内部左下、右下、左上、右上输出。
        records.append({"segment": segment, "element": element_tag, "nodes": tuple(ops.eleNodes(element_tag)[:4]), "bottom_nodes": tuple(ends[0]), "top_nodes": tuple(ends[1]), "mass_tonne": mass})
        element_tag += 1
    return tuple(records)


def _apply_overlay_weight(model: IfcAllWallsOpenSeesModel, config: base.IfcAnalysisConfig, records: tuple[dict, ...]) -> dict:
    """仅施加新增混凝土层自重，原结构重力已由 loadConst 保留。

    参数：
        model：含新增 RC 构件的三维模型。
        config：静力约束与收敛设置。
        records：RC 构件、节点和质量索引。
    """
    ops.timeSeries("Linear", 150)
    ops.pattern("Plain", 150, 150)
    for record in records:
        for node in record["top_nodes"]:
            ops.load(node, 0.0, 0.0, -record["mass_tonne"] * config.gravity_mm_s2 / 2, 0.0, 0.0, 0.0)
    base._configure_static_analysis(handler=config.constraint_handler, penalty_factor=config.penalty_factor, displacement_tolerance_mm=config.displacement_convergence_tolerance_mm, maximum_iterations=config.convergence_max_iterations)
    ops.integrator("LoadControl", 1 / config.gravity_step_count)
    ops.analysis("Static")
    for step in range(config.gravity_step_count):
        code = int(ops.analyze(1))
        if code != 0:
            raise RuntimeError(f"新增加固层自重分析第 {step + 1} 步失败，停止推覆")
    ops.loadConst("-time", 0.0)
    ops.reactions()
    return {"added_weight_N": sum(r["mass_tonne"] for r in records) * config.gravity_mm_s2, "total_base_reaction_N": sum(ops.nodeReaction(n, 3) for n in model.base_node_tags)}


def _capacity_at_axial(interaction: dict, axial_kN: float) -> float:
    """在修正后的单向设计包络内插抗弯承载力；超出轴力范围返回零。

    参数：
        interaction：section_interaction 的输出。
        axial_kN：该截面轴压力，压为正，单位 kN。
    """
    points = interaction["points"]
    capacities = []
    for first, second in zip(points, points[1:]):
        p1, p2 = first["phiPn_kN"], second["phiPn_kN"]
        if min(p1, p2) <= axial_kN <= max(p1, p2):
            if abs(p1 - p2) < 1.0e-9:
                capacities.append(max(abs(first["phiMn_kNm"]), abs(second["phiMn_kNm"])))
            else:
                fraction = (axial_kN - p1) / (p2 - p1)
                capacities.append(abs(first["phiMn_kNm"] + fraction * (second["phiMn_kNm"] - first["phiMn_kNm"])))
    return max(capacities, default=0.0)


def _start_rc_recorders(directory: Path, records: tuple[dict, ...]) -> None:
    """记录四节点墙端力、FSAM 提交应变应力及内部钢筋、混凝土响应。

    参数：
        directory：本方向 RC 响应输出目录。
        records：加固单元索引。
    """
    directory.mkdir(parents=True, exist_ok=True)
    tags = [r["element"] for r in records]
    files = {}

    def element_recorder(key: str, width: int, *response) -> None:
        """同一响应的所有墙合写一个文件；key 为索引名，width 为每墙列数，response 为 OpenSees 响应参数。"""
        filename = f"walls_{key}.txt"
        files[key] = {"file": filename, "width": width}
        ops.recorder("Element", "-file", (directory / filename).as_posix(), "-precision", 12, "-time", "-ele", *tags, *response)

    element_recorder("globalForce", 24, "globalForce")
    for response in ("Curvature", "ShearDef"):
        element_recorder(response, 1, response)
    for panel in range(1, WALL_MACRO_FIBERS + 1):
        # 每种响应合写全部墙，避免 15 墙 × 8 面板 × 6 响应突破 Windows CRT 文件流上限。
        for response in ("panel_strain", "panel_stress", "strain_stress_steelX", "strain_stress_steelY", "strain_stress_concrete1", "strain_stress_concrete2"):
            element_recorder(f"panel_{panel}_{response}", 3 if response.startswith("panel_") else 2, "RCPanel", panel, response)
    for record in records:
        tag = record["element"]
        # 保存四角真实位移及转角，便于核对连续墙的曲率、剪切应变和连接处运动。
        ops.recorder("Node", "-file", (directory / f"element_{tag}_corner_disp.txt").as_posix(), "-precision", 12, "-time", "-node", *record["nodes"], "-dof", 1, 2, 3, 4, 5, 6, "disp")
    (directory / "recorder_index.json").write_text(json.dumps({"schema": "FSAM_grouped_v1", "elements": tags, "files": files}, indent=2), encoding="utf-8")
    ops.record()
    missing = [item["file"] for item in files.values() if not (directory / item["file"]).exists()]
    if missing:
        raise RuntimeError(f"RC 记录器创建失败，在推覆前停止；缺失：{missing}")


def _rc_history(directory: Path, tag: int, response: str, panel: int | None = None, cache: dict | None = None) -> np.ndarray:
    """读取本次合并响应并按墙切列；无合并索引时兼容旧独立文件，不插补缺失数据。

    参数：
        directory：当前方向的 RC 响应目录。
        tag：墙单元编号。
        response：globalForce、panel_strain 等响应名称。
        panel：面板序号，单元整体响应使用 None。
        cache：同次后处理的数组缓存，避免为每面墙重复解析合并大文件。
    """
    cache = {} if cache is None else cache
    index_path = directory / "recorder_index.json"
    if index_path.exists():
        if "index" not in cache:
            cache["index"] = json.loads(index_path.read_text(encoding="utf-8"))
        index = cache["index"]
        key = response if panel is None else f"panel_{panel}_{response}"
        item = index["files"][key]
        if key not in cache:
            cache[key] = np.loadtxt(directory / item["file"], ndmin=2)
        history = cache[key]
        width = item["width"]
        if history.shape[1] != 1 + len(index["elements"]) * width:
            raise ValueError(f"合并响应 {key} 的列数不完整，不能按墙提取")
        start = 1 + index["elements"].index(tag) * width
        return np.column_stack((history[:, 0], history[:, start:start + width]))
    suffix = "global_forces" if response == "globalForce" else response
    filename = f"element_{tag}_{suffix}.txt" if panel is None else f"element_{tag}_panel_{panel}_{response}.txt"
    return np.loadtxt(directory / filename, ndmin=2)


def _accepted_history(history: np.ndarray, load_factors: np.ndarray) -> np.ndarray:
    """按推覆 CSV 接受步骤的荷载系数顺序匹配 recorder，排除失败试步及重复记录。

    参数：
        history：首列为伪时间/荷载系数的 recorder 数组。
        load_factors：推覆 CSV 中逐个接受步骤的荷载系数，可在软化阶段下降。
    """
    selected = []
    cursor = 0
    for factor in load_factors:
        matches = np.flatnonzero(np.isclose(history[cursor:, 0], factor, rtol=1.0e-10, atol=1.0e-6))
        if not matches.size:
            raise ValueError(f"找不到已接受推覆步骤 load_factor={factor:g} 的 RC 记录，不能插值或使用最后失败状态代替")
        index = cursor + int(matches[0])
        # 提交时和显式 record() 可能各写一次，只取本次连续重复记录的最后一条。
        while index + 1 < len(history) and np.isclose(history[index + 1, 0], factor, rtol=1.0e-10, atol=1.0e-6):
            index += 1
        selected.append(history[index])
        cursor = index + 1
    return np.asarray(selected)


def _repair_sfi_pvd_geometry(pvd_stem: Path, records: tuple[dict, ...]) -> None:
    """把原生 PVD 中 SFI 的内部节点点集改成真实四角面，保留端力与节点结果。

    参数：
        pvd_stem：原生 PVD 的 VTU 输出目录。
        records：SFI 单元及其内部顺序的四个外部节点索引。
    """
    elements = {r["element"]: r["nodes"] for r in records}
    for path in pvd_stem.glob("*.vtu"):
        tree = ET.parse(path)
        piece = tree.find(".//Piece")
        element_tags = piece.find("CellData/DataArray[@Name='ElementTag']")
        if element_tags is None:
            continue
        tags = [int(v) for v in element_tags.text.split()]
        if not tags or not all(tag in elements for tag in tags):
            continue
        # 当前 OpenSees 把 SFI 输出为 VTK_POLY_VERTEX，且混入每个面板的一自由度内部节点。
        node_tags = [int(v) for v in piece.find("PointData/DataArray[@Name='NodeTag']").text.split()]
        point_index = {tag: i for i, tag in enumerate(node_tags)}
        corners = [elements[tag] for tag in tags]
        used = sorted({point_index[node] for nodes in corners for node in nodes})
        remap = {old: new for new, old in enumerate(used)}
        for array in [piece.find("Points/DataArray"), *piece.findall("PointData/DataArray")]:
            components = int(array.get("NumberOfComponents", "1"))
            values = np.asarray(array.text.split()).reshape(len(node_tags), components)
            array.text = "\n" + "\n".join(" ".join(row) for row in values[used]) + "\n"
        cells = piece.find("Cells")
        cells.find("DataArray[@Name='connectivity']").text = "\n" + "\n".join(" ".join(str(remap[point_index[nodes[i]]]) for i in (0, 1, 3, 2)) for nodes in corners) + "\n"
        cells.find("DataArray[@Name='offsets']").text = " ".join(str(4 * (i + 1)) for i in range(len(tags)))
        cells.find("DataArray[@Name='types']").text = " ".join("9" for _ in tags)
        piece.set("NumberOfPoints", str(len(used)))
        tree.write(path, encoding="utf-8", xml_declaration=True)


def recover_saved_pushover(output_dir: Path, model: IfcAllWallsOpenSeesModel, records: tuple[dict, ...], direction: str) -> base.PushoverResult:
    """从已提交的 RC 记录及完整节点 VTU 恢复推覆 CSV，不执行任何分析步骤。

    参数：
        output_dir：报错前保存的加固结果目录；已有推覆 CSV 时拒绝覆盖。
        model：只需组装、未求解的同一 IFC 模型，用于核对楼层及基础节点编号。
        records：与已保存索引一致的 SFI 墙记录，用于核对编号。
        direction：恢复的加载方向 X 或 Y。
    """
    stem = direction.lower()
    csv_path = output_dir / f"pushover_{stem}.csv"
    if csv_path.exists():
        raise FileExistsError(f"已有推覆 CSV，不覆盖：{csv_path}")
    saved_index = _read_csv(output_dir / f"rc_element_index_{stem}.csv")
    if [int(row["element"]) for row in saved_index] != [r["element"] for r in records]:
        raise ValueError("当前组装的墙编号与旧记录不一致，不能恢复")
    history = np.loadtxt(output_dir / f"rc_response_{stem}/element_{records[0]['element']}_global_forces.txt", ndmin=2)
    # 自动提交和显式 record 产生相同时间的连续重复行，只保留每个状态一次；不按大小重排软化段。
    factors = history[np.r_[True, np.diff(history[:, 0]) != 0], 0]
    storeys = base._ordered_storeys(model)
    masters = [model.diaphragm_master_node_tags[s] for s in storeys]
    elevations = np.asarray([ops.nodeCoord(n)[2] for n in masters])
    heights = np.diff(np.r_[min(ops.nodeCoord(n)[2] for n in model.base_node_tags), elevations])
    dof = 0 if stem == "x" else 1
    floor_states, shears = [], []
    paths = list((output_dir / f"pushover_{stem}").glob("*_P0.vtu"))
    saved_times = np.asarray([float(path.name.split("_T", 1)[1].rsplit("_P", 1)[0]) for path in paths])
    used_paths = set()
    for factor in factors:
        # recorder 为 12 位有效数，VTU 文件名为 10 位小数科学计数；不能对已舍入数再次格式化后硬拼文件名。
        closest = int(np.argmin(np.abs(saved_times - factor)))
        path = paths[closest]
        if abs(saved_times[closest] - factor) > max(1e-8, abs(factor) * 1e-10) or path in used_paths:
            raise ValueError(f"找不到唯一的节点记录 load_factor={factor:g}")
        used_paths.add(path)
        piece = ET.parse(path).find(".//Piece")
        point_data = piece.find("PointData")
        tags = np.fromstring(point_data.find("DataArray[@Name='NodeTag']").text, sep=" ", dtype=int)
        index = {int(tag): i for i, tag in enumerate(tags)}
        coordinates = np.fromstring(piece.find("Points/DataArray").text, sep=" ").reshape(-1, 3)
        if not all(np.allclose(coordinates[index[n]], ops.nodeCoord(n), atol=1e-4, rtol=0) for n in masters):
            raise ValueError("楼层节点位置与旧 VTU 不一致，不能恢复")
        displacement = np.fromstring(point_data.find("DataArray[@Name='Displacement']").text, sep=" ").reshape(-1, 3)
        reaction = np.fromstring(point_data.find("DataArray[@Name='Reaction']").text, sep=" ").reshape(-1, 3)
        floor_states.append(displacement[[index[n] for n in masters], dof])
        shears.append(-sum(reaction[index[n], dof] for n in model.base_node_tags))
    floors = np.asarray(floor_states) - floor_states[0]
    shears = np.asarray(shears) - shears[0]
    if not np.isfinite(floors).all() or not np.isfinite(shears).all() or np.any(np.diff(floors[:, -1]) <= 0):
        raise ValueError("恢复路径含非有限值或非递增屋顶位移，需要人工检查")
    points = []
    for step, (factor, floor, shear) in enumerate(zip(factors, floors, shears)):
        drifts = np.diff(np.r_[0, floor]) / heights
        critical = int(np.argmax(np.abs(drifts)))
        increment = float(floor[-1] - floors[step - 1, -1]) if step else 0.0
        # 原终端逐步算法和迭代次数未写入 VTU，留空并注明来源，不伪造迭代记录。
        points.append(base.PushoverPoint(step, float(floor[-1]), float(shear), float(factor), increment, "", "", "recovered_from_PVD", tuple(floor), tuple(drifts), float(abs(drifts[critical])), storeys[critical]))
    result = base.PushoverResult(direction.upper(), False, storeys, tuple(points))
    base.write_pushover_results(csv_path, result)
    metadata_path = output_dir / f"metadata_{stem}.json"
    metadata = json.loads(metadata_path.read_text(encoding="utf-8"))
    metadata.update(status="recovered", converged_to_target=False, recovery_source="committed RC recorders + P0 nodal VTU", recovered_points=len(points) - 1, iteration_history_available=False, warning="仅恢复已提交响应，无法恢复 OpenSees 状态以续算；保留原签名，不冒充当前模型重算结果")
    metadata_path.write_text(json.dumps(metadata, ensure_ascii=False, indent=2), encoding="utf-8")
    return result


def _summarize_rc_demands(directory: Path, records: tuple[dict, ...], interactions: dict, load_factors: np.ndarray | None = None) -> list[dict]:
    """逐墙汇总需求，缺失或过期记录明确标记不完整，不让局部输出问题中断后续方向。

    参数：
        directory：本方向 RC 响应目录。
        records：本次模型的墙索引。
        interactions：各墙 P–M 筛查包络。
        load_factors：本次 CSV 接受状态的荷载系数，None 仅用于独立小模型。
    """
    rows, cache = [], {}
    for record in records:
        try:
            row = _summarize_complete_rc_demands(directory, (record,), interactions, load_factors, cache)[0]
            row.update(response_complete=True, recording_error="")
        except (FileNotFoundError, ValueError) as error:
            segment = record["segment"]
            metrics = ("max_abs_shear_N", "nominal_shear_screen_N", "shear_over_nominal", "axial_tension_occurred", "max_PM_design_ratio_screen", "max_panel_principal_compression_strain", "max_panel_shear_strain", "max_concrete_compression_strain", "max_abs_steel_strain", "compression_strain_limit_exceeded")
            row = {"ifc_id": segment.strip.ifc_id, "storey": segment.storey, "element": record["element"], **dict.fromkeys(metrics, float("nan")), "response_complete": False, "recording_error": str(error)}
        rows.append(row)
    incomplete = [r["element"] for r in rows if not r["response_complete"]]
    if incomplete:
        print(f"RC 需求汇总不完整：单元 {incomplete} 缺失或不匹配本次记录；对应指标标为 NaN，未使用旧结果或零值替代")
    return rows


def _summarize_complete_rc_demands(directory: Path, records: tuple[dict, ...], interactions: dict, load_factors: np.ndarray | None = None, cache: dict | None = None) -> list[dict]:
    """汇总端力及 FSAM 面板、钢筋和混凝土应变；旧通用接口记录不得用于材料损伤判断。

    参数：
        directory：已关闭记录器后的本方向响应目录。
        records：加固单元索引。
        interactions：按 IFC GlobalId 保存的 RC 截面 P–M 包络。
        load_factors：推覆 CSV 接受步骤的荷载系数；None 仅供无失败试步的小模型测试。
        cache：本次汇总的合并响应缓存。
    """
    rows = []
    rho_h = 2 * pi * HORIZONTAL_BAR_DIAMETER_MM ** 2 / 4 / (HORIZONTAL_BAR_SPACING_MM * OVERLAY_THICKNESS_MM)
    for record in records:
        segment, tag = record["segment"], record["element"]
        history = _rc_history(directory, tag, "globalForce", cache=cache)
        global_forces = (history if load_factors is None else _accepted_history(history, load_factors))[:, 1:].reshape(-1, 4, 6)
        # 四角节点端力合成为上下截面的轴力、面内剪力和弯矩，不能只读取左下节点。
        tangent = np.asarray((*segment.strip.tangent, 0.0))
        normal = np.cross(tangent, (0.0, 0.0, 1.0))
        forces = np.zeros((len(global_forces), 12))
        for end, node_indices in enumerate(((0, 1), (2, 3))):
            combined = global_forces[:, node_indices, :].sum(axis=1)
            moment = combined[:, 3:].copy()
            for node_index in node_indices:
                offset = np.asarray(ops.nodeCoord(record["nodes"][node_index])) - (*segment.strip.center_xy_mm, segment.bottom_mm if end == 0 else segment.top_mm)
                moment += np.cross(offset, global_forces[:, node_index, :3])
            forces[:, 6 * end] = combined[:, 2]
            forces[:, 6 * end + 1] = combined[:, :3] @ tangent
            forces[:, 6 * end + 5] = moment @ normal
        shear = float(np.max(np.abs(forces[:, [1, 7]])))
        # 采用整条加固带的总高宽比；这里只是非轴拉条件下的名义抗剪筛查，不含容量设计放大。
        ratio = (segment.strip.top_mm - segment.strip.bottom_mm) / segment.strip.width_mm
        alpha = float(np.interp(ratio, [1.5, 2.0], [0.25, 0.17]))
        area = segment.strip.width_mm * OVERLAY_THICKNESS_MM
        vn = min(area * (alpha * sqrt(CONCRETE_STRENGTH_MPA) + rho_h * STEEL_YIELD_MPA), 0.66 * sqrt(CONCRETE_STRENGTH_MPA) * area)
        axial_tension = bool(np.any(forces[:, 0] < -1.0) or np.any(forces[:, 6] > 1.0))
        max_pm_ratio = 0.0
        for p_col, m_col, sign in ((0, 5, 1), (6, 11, -1)):
            for force in forces:
                capacity = _capacity_at_axial(interactions[segment.strip.guid], sign * force[p_col] / 1000)
                moment = abs(force[m_col]) / 1.0e6
                max_pm_ratio = max(max_pm_ratio, moment / capacity if capacity > 0 else (float("inf") if moment > 1.0e-6 else 0.0))
        minimum_strain = 0.0
        minimum_concrete_strain = 0.0
        maximum_steel_strain = 0.0
        maximum_shear_strain = 0.0
        for panel in range(1, WALL_MACRO_FIBERS + 1):
            history = _rc_history(directory, tag, "panel_strain", panel, cache)
            deformation = (history if load_factors is None else _accepted_history(history, load_factors))[:, 1:]
            if not np.isfinite(deformation).all():
                raise ValueError(f"单元 {tag} 面板 {panel} 的已接受状态包含非有限应变，不能汇总为有效需求")
            # FSAM 应变为 eps_x、eps_y、工程剪应变 gamma_xy；以下为面板最小主应变，不冒充纤维混凝土应变。
            compression = (deformation[:, 0] + deformation[:, 1]) / 2 - np.sqrt(((deformation[:, 0] - deformation[:, 1]) / 2) ** 2 + (deformation[:, 2] / 2) ** 2)
            minimum_strain = min(minimum_strain, float(compression.min()))
            maximum_shear_strain = max(maximum_shear_strain, float(np.max(np.abs(deformation[:, 2]))))
            for response in ("strain_stress_concrete1", "strain_stress_concrete2", "strain_stress_steelX", "strain_stress_steelY"):
                history = _rc_history(directory, tag, response, panel, cache)
                material_strain = (history if load_factors is None else _accepted_history(history, load_factors))[:, 1]
                if "concrete" in response:
                    minimum_concrete_strain = min(minimum_concrete_strain, float(material_strain.min()))
                else:
                    maximum_steel_strain = max(maximum_steel_strain, float(np.max(np.abs(material_strain))))
        rows.append({"ifc_id": segment.strip.ifc_id, "storey": segment.storey, "element": tag, "max_abs_shear_N": shear, "nominal_shear_screen_N": vn, "shear_over_nominal": shear / vn, "axial_tension_occurred": axial_tension, "max_PM_design_ratio_screen": max_pm_ratio, "max_panel_principal_compression_strain": -minimum_strain, "max_panel_shear_strain": maximum_shear_strain, "max_concrete_compression_strain": -minimum_concrete_strain, "max_abs_steel_strain": maximum_steel_strain, "compression_strain_limit_exceeded": -minimum_concrete_strain > CONCRETE_CRUSHING_STRAIN})
    return rows


def _write_rows(path: Path, rows: list[dict]) -> None:
    """将非空记录表写入 UTF-8 CSV。

    参数：
        path：输出 CSV 路径。
        rows：字段一致的字典记录。
    """
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8-sig", newline="") as file:
        writer = csv.DictWriter(file, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def _copy_response_plot_to_paper(path: Path) -> None:
    """只同步论文实际引用的响应线图，不复制柱状图或覆盖手绘模型图。

    参数：
        path：刚生成的响应线图 PDF。
    """
    names = {"building_retrofit_monotonic_pushover.pdf", "building_retrofit_storey_drift_pushover_x.pdf", "building_retrofit_storey_drift_pushover_y.pdf"}
    if path.name not in names:
        return
    sync_paper_pdf(path, PAPER_FIGURE_DIR)


def plot_retrofit_pushover(output_dir: Path, figure_dir: Path) -> Path:
    """绘制加固双向推覆，并用灰线对比已有原结构结果，自动同步论文响应线图。

    参数：
        output_dir：本模块推覆 CSV 所在目录。
        figure_dir：项目 PDF 输出目录。
    """
    import matplotlib.pyplot as plt

    plt.rcParams.update({"font.family": "Calibri", "font.size": PLOT_LINE_FONT_SIZE, "axes.linewidth": 0.8})
    figure, axis = plt.subplots(figsize=(10 / 2.54, 8 / 2.54))
    for direction, color in (("x", "#839dd1"), ("y", "#f1766d")):
        for path, label, style, line_color in ((base.OUTPUT_DIR / f"pushover_{direction}.csv", f"Original {direction.upper()}", "--", "#999999"), (output_dir / f"pushover_{direction}.csv", f"Retrofitted {direction.upper()}", "-", color)):
            if not path.exists():
                continue
            with path.open(encoding="utf-8-sig") as file:
                rows = list(csv.DictReader(file))
            axis.plot([float(r["roof_displacement_mm"]) for r in rows], [float(r["base_shear_N"]) / 1e6 for r in rows], style, color=line_color, linewidth=1.4, label=label)
    axis.set(xlabel="Roof displacement (mm)", ylabel="Base shear (10⁶ N)", xlim=(0, None), ylim=(0, None))
    axis.tick_params(direction="in", top=True, right=True)
    axis.legend(frameon=False, fontsize=PLOT_LINE_LEGEND_SIZE)
    figure.tight_layout()
    figure_dir.mkdir(parents=True, exist_ok=True)
    path = figure_dir / "building_retrofit_monotonic_pushover.pdf"
    figure.savefig(path)
    plt.close(figure)
    _copy_response_plot_to_paper(path)
    return path


def _read_csv(path: Path) -> list[dict]:
    """读取带 BOM 或普通 UTF-8 CSV，不进行结构分析。

    参数：
        path：待读取的 CSV 文件。
    """
    with path.open(encoding="utf-8-sig") as file:
        return list(csv.DictReader(file))


def _rc_element_index(output_dir: Path, direction: str) -> list[dict]:
    """读取逐层 RC 单元索引；兼容早期只有映射表和需求汇总的已有结果。

    参数：
        output_dir：加固分析结果目录。
        direction：小写 x 或 y。
    """
    path = output_dir / f"rc_element_index_{direction}.csv"
    if path.exists():
        return _read_csv(path)
    mapping = {(int(row["ifc_id"]), row["storey"]): row for row in _read_csv(output_dir / "overlay_mapping.csv")}
    metadata = json.loads((output_dir / f"metadata_{direction}.json").read_text(encoding="utf-8"))
    # 旧版没有保存方向向量，仅从原 IFC 补读几何方向，不重建或求解模型。
    strips = {strip.ifc_id: strip for strip in extract_overlay_strips(Path(metadata["config"]["ifc_path"]))}
    return [{**mapping[(int(row["ifc_id"]), row["storey"])], "element": int(row["element"]), "tangent_x": strips[int(row["ifc_id"])].tangent[0], "tangent_y": strips[int(row["ifc_id"])].tangent[1]} for row in _read_csv(output_dir / f"rc_demand_summary_{direction}.csv")]


def build_rc_storey_curves(output_dir: Path, direction: str) -> tuple[list[dict], list[dict]]:
    """提取每层 RC 合计剪力和各墙贡献，使用同次推覆的楼层位移角，不混用原结构变形。

    参数：
        output_dir：加固分析结果目录，含推覆 CSV 和 RC recorder。
        direction：全局加载方向 X 或 Y。

    输出：逐层合计曲线及逐墙贡献；力均扣除加固后重力状态，未完成段不延长。
    """
    direction = direction.lower()
    points = _read_csv(output_dir / f"pushover_{direction}.csv")
    index = _rc_element_index(output_dir, direction)
    storeys = sorted({(row["storey"], float(row["bottom_mm"]), float(row["top_mm"])) for row in index}, key=lambda item: item[1])
    load_factors = np.asarray([float(row["load_factor"]) for row in points])
    sums = {storey: np.zeros(len(points)) for storey, _, _ in storeys}
    wall_rows = []
    cache = {}
    for entry in index:
        element = int(entry["element"])
        directory = output_dir / f"rc_response_{direction}"
        global_path = directory / f"element_{element}_global_forces.txt"
        if (directory / "recorder_index.json").exists() or global_path.exists():
            history = _accepted_history(_rc_history(directory, element, "globalForce", cache=cache), load_factors)
            column = 1 if direction == "x" else 2
            # 四节点 SFI 墙需合计底部两角；兼容旧两节点梁柱的结果绘图。
            shear = -(history[:, column] + history[:, column + 6]) if history.shape[1] == 25 else -history[:, column]
            source = "globalForce"
        else:
            history = _accepted_history(np.loadtxt(directory / f"element_{element}_forces.txt", ndmin=2), load_factors)
            tx, ty = float(entry["tangent_x"]), float(entry["tangent_y"])
            tangent, normal = (tx, -ty) if direction == "x" else (ty, tx)
            # 兼容旧 recorder：Vy 沿墙长，Vz 沿墙法向；按未变形墙轴投影，不把两个方向剪力直接相加。
            shear = -(tangent * history[:, 2] + normal * history[:, 3])
            source = "localForce_projection"
        shear = shear - shear[0]
        sums[entry["storey"]] += shear
        for step, point in enumerate(points):
            wall_rows.append({"direction": direction.upper(), "step": int(point["step"]), "load_factor": load_factors[step], "ifc_id": int(entry["ifc_id"]), "element": element, "storey": entry["storey"], "rc_wall_shear_N": shear[step], "force_source": source})
    curves = []
    for story_index, (storey, bottom, top) in enumerate(storeys, 1):
        for step, point in enumerate(points):
            drift = float(point[f"storey_{story_index}_drift_ratio"])
            curves.append({"direction": direction.upper(), "step": int(point["step"]), "load_factor": load_factors[step], "story_index": story_index, "storey": storey, "interstory_drift_ratio": drift, "interstory_displacement_mm": drift * (top - bottom), "rc_story_shear_N": sums[storey][step], "converged_to_target": point["converged_to_target"]})
    return curves, wall_rows


def _load_retrofit_story_factors(output_dir: Path, direction: str, levels: list[tuple[str, float]]) -> tuple[float, ...]:
    """读取本次加固模型的层剪力系数；旧结果按保存配置与 IFC 几何恢复，不读取原结构结果。

    参数：
        output_dir：本次加固分析目录。
        direction：小写 x 或 y。
        levels：从低到高的楼层名称和楼板绝对标高。
    """
    path = output_dir / f"lateral_load_pattern_{direction}.csv"
    if path.exists():
        factors = {row["storey"]: float(row["story_shear_factor"]) for row in _read_csv(path)}
        return tuple(factors[name] for name, _ in levels)
    metadata = json.loads((output_dir / f"metadata_{direction}.json").read_text(encoding="utf-8"))
    config, settings = metadata["config"], metadata["settings"]
    masses = dict(config["floor_mass_by_storey_tonne"])
    # 兼容未保存侧向荷载模式的旧加固结果：只读取几何和既有参数，不创建 OpenSees 模型。
    if config["include_wall_self_weight"]:
        macro = build_ifc_all_walls_layouts(Path(config["ifc_path"]))
        for layout in macro.layouts.values():
            for storey in layout.wall.storeys:
                masses[storey.id] += base._storey_net_wall_volume_mm3(layout.wall, storey) * config["masonry_density_kg_per_m3"] / 1.0e12
    for row in _read_csv(output_dir / "overlay_mapping.csv"):
        masses[row["storey"]] += float(row["width_mm"]) * float(row["thickness_mm"]) * (float(row["top_mm"]) - float(row["bottom_mm"])) * settings["CONCRETE_DENSITY_KG_M3"] / 1.0e12
    weights = np.array([masses[name] * elevation for name, elevation in levels])
    floor_factors = weights / weights.sum()
    factors = np.cumsum(floor_factors[::-1])[::-1]
    _write_rows(path, [{"storey": name, "elevation_mm": elevation, "seismic_mass_tonne": masses[name], "floor_force_factor": floor_factors[i], "story_shear_factor": factors[i], "source": "reconstructed_from_saved_config_and_ifc"} for i, (name, elevation) in enumerate(levels)])
    return tuple(float(value) for value in factors)


def plot_retrofit_storey_pushover(output_dir: Path, figure_dir: Path) -> tuple[Path, ...]:
    """从最新加固结果分别绘制 X、Y 分层曲线，两图统一材料颜色、按线型区分楼层。

    参数：
        output_dir：加固分析结果目录，输出逐层与逐墙曲线 CSV。
        figure_dir：两个方向独立 PDF 的输出目录，并自动同步论文响应线图。

    返回：实际生成的方向图路径；只绘制存在结果的方向。
    """
    import matplotlib.pyplot as plt

    index = _read_csv(output_dir / "overlay_mapping.csv")
    levels = sorted({(row["storey"], float(row["top_mm"])) for row in index}, key=lambda item: item[1])
    colors = {"Masonry": "#81B3A9", "RC": "#F1766D"}
    styles = ("-", "--", ":")
    paths = []
    figure_dir.mkdir(parents=True, exist_ok=True)
    with plt.rc_context({"font.family": "Calibri", "font.size": PLOT_LINE_FONT_SIZE, "axes.linewidth": 0.8}):
        for direction in ("X", "Y"):
            if not (output_dir / f"pushover_{direction.lower()}.csv").exists():
                continue
            figure, axis = plt.subplots(figsize=(10 / 2.54, 8 / 2.54))
            latest = _read_csv(output_dir / f"pushover_{direction.lower()}.csv")
            factors = _load_retrofit_story_factors(output_dir, direction.lower(), levels)
            total_by_step = {int(row["step"]): float(row["base_shear_N"]) for row in latest}
            try:
                curves, wall_rows = build_rc_storey_curves(output_dir, direction)
            except (FileNotFoundError, ValueError) as error:
                print(f"{direction} 分层图未更新：本次 RC 端力记录不完整，不能混用旧文件：{error}")
                plt.close(figure)
                continue
            for row in curves:
                row["total_story_shear_N"] = total_by_step[row["step"]] * factors[row["story_index"] - 1]
                # 同次、同层、同一方向按平衡差值分离砌体贡献，不取绝对值或裁掉负值。
                row["masonry_story_shear_N"] = row["total_story_shear_N"] - row["rc_story_shear_N"]
            _write_rows(output_dir / f"rc_storey_pushover_{direction.lower()}.csv", curves)
            _write_rows(output_dir / f"rc_wall_pushover_{direction.lower()}.csv", wall_rows)
            for story_index in range(1, len(levels) + 1):
                story = [row for row in curves if row["story_index"] == story_index]
                x, y = [100 * row["interstory_drift_ratio"] for row in story], [row["rc_story_shear_N"] / 1e6 for row in story]
                masonry_y = [row["masonry_story_shear_N"] / 1e6 for row in story]
                axis.plot(x, masonry_y, color=colors["Masonry"], linestyle=styles[(story_index - 1) % 3], linewidth=1.5, label=f"Masonry, Story {story_index}")
                axis.plot(x, y, color=colors["RC"], linestyle=styles[(story_index - 1) % 3], linewidth=1.5, label=f"RC, Story {story_index}")
            # 每条曲线单独列入图例；按材料排两列，同一行对应同一楼层。
            handles = list(axis.lines[0::2]) + list(axis.lines[1::2])
            # 保留负剪力范围；没有负值时也在零线下预留少量空间。
            lower, upper = axis.get_ylim()
            axis.set(xlabel="Interstory drift ratio (%)", ylabel="Story shear (10⁶ N)", xlim=(0, 0.5), ylim=(min(lower, -0.05 * upper), upper))
            axis.grid(color="#D9D9D9", linewidth=0.5, alpha=0.7)
            axis.tick_params(direction="in", top=True, right=True)
            axis.legend(handles=handles, frameon=False, loc="upper right", ncol=2, fontsize=PLOT_LINE_LEGEND_SIZE, labelspacing=0.3, columnspacing=0.8, handlelength=1.8)
            figure.tight_layout()
            path = figure_dir / f"building_retrofit_storey_drift_pushover_{direction.lower()}.pdf"
            figure.savefig(path, bbox_inches="tight")
            plt.close(figure)
            _copy_response_plot_to_paper(path)
            paths.append(path)
    return tuple(paths)


def _pure_bending_capacity(width: float, thickness: float, settings: dict) -> float:
    """按实际双面竖筋坐标求 P=0 的设计抗弯承载力，单位 kN·m。

    参数：
        width：墙长，mm。
        thickness：墙厚，mm。
        settings：原分析保存的材料、保护层及竖筋设置。
    """
    diameter = settings["VERTICAL_BAR_DIAMETER_MM"]
    edge = settings["CLEAR_COVER_MM"] + diameter / 2
    count = ceil((width - 2 * edge) / settings["VERTICAL_BAR_SPACING_MM"]) + 1
    coordinates = np.repeat(np.linspace(edge, width - edge, count), 2)
    # 模型与截面验算统一采用 Es=200000 MPa，直接使用库默认值，不做模量换算。
    fy, es = settings["STEEL_YIELD_MPA"], 200000.0
    result = generate_interaction_diagram(fc=settings["CONCRETE_STRENGTH_MPA"], fy=fy, b=thickness, h=width, n_bars=len(coordinates), d_bar=diameter, bar_coords=coordinates.tolist(), bar_areas=[pi * diameter**2 / 4] * len(coordinates), n_points=1200)
    points = []
    for point in result["points"]:
        # 仅取 P=0 截面，不套用柱式轴压上限；按原材料屈服应变计算强度折减。
        tensile_strain = point["es_tension"]
        phi = 0.65 + 0.25 * np.clip((tensile_strain - fy / es) / 0.003, 0, 1)
        points.append({"phiPn_kN": phi * point["pn"], "phiMn_kNm": phi * point["mn"]})
    return _capacity_at_axial({"points": points}, 0.0)


def _wall_forces(history: np.ndarray, entry: dict) -> np.ndarray:
    """将四角节点全局端力合成为上下端截面 N、V、M，压为正。

    参数：
        history：接受步的 recorder 数组，首列荷载系数，其后四节点各六分量。
        entry：保存的墙长、平面方向和单元编号。
    """
    nodal = history[:, 1:].reshape(-1, 4, 6)
    tangent = np.array([float(entry["tangent_x"]), float(entry["tangent_y"]), 0.0])
    normal = np.cross(tangent, (0.0, 0.0, 1.0))
    forces = np.empty((len(history), 2, 3))
    for end, indices in enumerate(((0, 1), (2, 3))):
        combined = nodal[:, indices, :].sum(axis=1)
        moment = combined[:, 3:].copy()
        # globalForce 的内部节点顺序是左下、右下、左上、右上；计入竖向端力的力臂。
        for side, node in zip((-1, 1), indices):
            moment += np.cross(side * float(entry["width_mm"]) / 2 * tangent, nodal[:, node, :3])
        forces[:, end, 0] = combined[:, 2] * (1 if end == 0 else -1)
        forces[:, end, 1] = combined[:, :3] @ tangent
        forces[:, end, 2] = moment @ normal
    return forces


def check_saved_capacity(output_dir: Path) -> list[dict]:
    """按原分析设置检查全部墙段，保存每项控制步、端部及配筋警告。

    参数：
        output_dir：已有加固分析结果目录。
    """
    from mento import Concrete_ACI_318_19, Forces, ShearWall, SteelBar, MPa, mm, kN

    rows = []
    for direction in ("x", "y"):
        if not (output_dir / f"pushover_{direction}.csv").exists():
            continue
        metadata = json.loads((output_dir / f"metadata_{direction}.json").read_text(encoding="utf-8"))
        settings = metadata["settings"]
        entries = _rc_element_index(output_dir, direction)
        points = _read_csv(output_dir / f"pushover_{direction}.csv")
        load_factors = np.array([float(row["load_factor"]) for row in points])
        concrete = Concrete_ACI_318_19(name="Saved RC", f_c=settings["CONCRETE_STRENGTH_MPA"] * MPa)
        steel = SteelBar(name="Saved reinforcement", f_y=settings["STEEL_YIELD_MPA"] * MPa)
        cache, direction_rows = {}, []
        for entry in entries:
            print(f"{direction.upper()} 承载力验算：墙 #{entry['ifc_id']} / {entry['storey']}")
            width, thickness = float(entry["width_mm"]), float(entry["thickness_mm"])
            same_wall = [row for row in entries if row["ifc_id"] == entry["ifc_id"]]
            height = max(float(row["top_mm"]) for row in same_wall) - min(float(row["bottom_mm"]) for row in same_wall)
            wall = ShearWall(concrete=concrete, steel_bar=steel, c_c=settings["CLEAR_COVER_MM"] * mm, thickness=thickness * mm, length=width * mm, height=height * mm, label=str(entry["ifc_id"]))
            wall.set_horizontal_rebar(settings["HORIZONTAL_BAR_DIAMETER_MM"] * mm, settings["HORIZONTAL_BAR_SPACING_MM"] * mm)
            wall.set_vertical_rebar(settings["VERTICAL_BAR_DIAMETER_MM"] * mm, settings["VERTICAL_BAR_SPACING_MM"] * mm)
            history = _accepted_history(_rc_history(output_dir / f"rc_response_{direction}", int(entry["element"]), "globalForce", cache=cache), load_factors)
            forces = _wall_forces(history, entry)
            combinations = [Forces(label=f"step={step},end={end}", N_x=forces[step, end, 0] / 1000 * kN, V_z=abs(forces[step, end, 1]) / 1000 * kN) for step in range(len(points)) for end in range(2)]
            checks = wall.shear_check_results(combinations)
            shear_index = int(np.argmax([check.DCR for check in checks]))
            check = checks[shear_index]
            shear_step, shear_end = divmod(shear_index, 2)
            moment_step, moment_end = np.unravel_index(np.argmax(np.abs(forces[:, :, 2])), forces[:, :, 2].shape)
            moment = abs(forces[moment_step, moment_end, 2]) / 1e6
            capacity = _pure_bending_capacity(width, thickness, settings)
            row = {"direction": direction.upper(), "ifc_id": int(entry["ifc_id"]), "storey": entry["storey"], "element": int(entry["element"]), "bottom_mm": float(entry["bottom_mm"]), "width_mm": width, "thickness_mm": thickness, "shear_demand_kN": float(check.V_u.to(kN).magnitude), "shear_design_capacity_kN": float(check.V_capacity.to(kN).magnitude), "shear_DCR": check.DCR, "shear_step": int(points[shear_step]["step"]), "shear_end": ("bottom", "top")[shear_end], "shear_axial_compression_kN": float(check.N_u.to(kN).magnitude), "moment_demand_kNm": moment, "moment_design_capacity_P0_kNm": capacity, "moment_DCR_P0": moment / capacity, "moment_step": int(points[moment_step]["step"]), "moment_end": ("bottom", "top")[moment_end], "actual_axial_at_moment_kN": forces[moment_step, moment_end, 0] / 1000, "min_axial_compression_kN": forces[:, :, 0].min() / 1000, "max_axial_compression_kN": forces[:, :, 0].max() / 1000, "mento_warnings": ";".join(sorted({warning.code for warning in wall.warnings})), "converged_to_target": metadata["converged_to_target"]}
            # 墙方向与加载方向是两个概念；验算表保留全模型，绘图只选对应方向的墙。
            row["wall_direction"] = "X" if abs(float(entry["tangent_x"])) >= abs(float(entry["tangent_y"])) else "Y"
            row["center_x_mm"] = float(entry["center_x_mm"])
            row["center_y_mm"] = float(entry["center_y_mm"])
            direction_rows.append(row)
        _name_capacity_walls(direction_rows)
        _write_rows(output_dir / f"rc_capacity_check_{direction}.csv", direction_rows)
        rows.extend(direction_rows)
    (output_dir / "rc_capacity_check_info.json").write_text(json.dumps({"mento_version": version("mento"), "concretedesignpy_version": version("concretedesignpy"), "shear_scope": "ACI 318-19 Chapter 11 ordinary wall; actual simultaneous axial load", "moment_assumption": "P=0; actual distributed vertical bars; strain-compatible section", "demand_scope": "all accepted pushover steps including gravity; not a specified hazard-level demand", "shear_plot": "demand and capacity at maximum shear DCR; not independently enveloped", "analysis_recomputed": False}, indent=2), encoding="utf-8")
    return rows


def _name_capacity_walls(rows: list[dict]) -> None:
    """按平面全局 X 坐标从左到右命名：X 向 A/B/C，Y 向 D/E，跨层保持同名。

    参数：
        rows：含墙方向、IFC ID 和平面中心坐标的验算记录，原位增加 wall_label。
    """
    names = {}
    for direction, offset in (("X", 0), ("Y", 3)):
        walls = {int(row["ifc_id"]): (float(row["center_x_mm"]), float(row["center_y_mm"])) for row in rows if row["wall_direction"] == direction}
        for index, wall_id in enumerate(sorted(walls, key=lambda wall_id: walls[wall_id])):
            names[wall_id] = chr(ord("A") + offset + index)
    for row in rows:
        row["wall_label"] = names[int(row["ifc_id"])]


def _directional_wall_rows(rows: list[dict], direction: str) -> list[dict]:
    """只选择墙长方向与当前推覆方向一致的墙段。

    参数：
        rows：包含加载方向和墙方向的完整验算记录。
        direction：当前绘制的 X 或 Y 方向。
    """
    return sorted((row for row in rows if row["direction"] == direction and row["wall_direction"] == direction), key=lambda row: (row.get("wall_label", str(row["ifc_id"])), row["bottom_mm"]))


def plot_capacity_checks(rows: list[dict], figure_dir: Path) -> tuple[Path, ...]:
    """输出剪力、弯矩两张柱状图，X/Y 子图各仅显示同向墙，标签为墙字母/楼层序号。

    参数：
        rows：check_saved_capacity 返回的墙段验算记录。
        figure_dir：PDF 输出目录。
    """
    import matplotlib.pyplot as plt

    _name_capacity_walls(rows)
    figure_dir.mkdir(parents=True, exist_ok=True)
    paths = []
    with plt.rc_context({"font.family": "Calibri", "font.size": 10, "axes.linewidth": 0.8}):
        for name, demand_key, capacity_key, ylabel, capacity_label in (("shear", "shear_demand_kN", "shear_design_capacity_kN", "In-plane shear (kN)", "Design capacity"), ("moment", "moment_demand_kNm", "moment_design_capacity_P0_kNm", "In-plane moment (kN m)", "Design capacity (P = 0)")):
            directions = [direction for direction in ("X", "Y") if _directional_wall_rows(rows, direction)]
            figure, axes = plt.subplots(len(directions), 1, figsize=(22 / 2.54, 16 / 2.54), sharey=True, squeeze=False)
            # 先汇总两个方向的最大值，避免共享轴在首个子图定限后裁掉另一个方向的高柱。
            upper = 1.18 * max(max(row[demand_key], row[capacity_key]) for direction in directions for row in _directional_wall_rows(rows, direction))
            for panel, direction in enumerate(directions):
                axis = axes[panel, 0]
                selected = _directional_wall_rows(rows, direction)
                elevations = sorted({row["bottom_mm"] for row in selected})
                x = np.arange(len(selected))
                axis.bar(x - 0.19, [row[demand_key] for row in selected], width=0.38, color="#F1766D", label=f"{direction}-walls, {direction}-pushover demand")
                axis.bar(x + 0.19, [row[capacity_key] for row in selected], width=0.38, color="#81B3A9", label=capacity_label)
                axis.set_xticks(x, [f"{row['wall_label']}/{elevations.index(row['bottom_mm']) + 1}" for row in selected], rotation=55, ha="right")
                axis.set(xlabel="Wall / Story", ylabel=ylabel, ylim=(0, upper))
                axis.tick_params(direction="in", top=True, right=True)
                axis.set_axisbelow(True)
                axis.grid(axis="y", color="#D9D9D9", linewidth=0.5)
                axis.legend(frameon=False, loc="upper right", fontsize=9)
            figure.tight_layout()
            path = figure_dir / f"building_retrofit_{name}_demand_capacity.pdf"
            figure.savefig(path, bbox_inches="tight")
            plt.close(figure)
            paths.append(path)
    return tuple(paths)


def _write_capacity_table(rows: list[dict]) -> Path:
    """直接更新主 tex 标记内的设计承载力与 Demand/Capacity 表格，超过1时加粗。

    参数：
        rows：已接受推覆步的截面验算汇总；shear_DCR 和 moment_DCR_P0 为需求/承载力。
    """
    _name_capacity_walls(rows)
    lines = [r"\begin{tabular}{cccrrrr}", r"\toprule", r"Direction & Wall & Story & \multicolumn{2}{c}{Shear} & \multicolumn{2}{c}{Flexure (\(P=0\))} \\", r"\cmidrule(lr){4-5}\cmidrule(lr){6-7}", r" & & & \makecell{Capacity\\(kN)} & Demand/Capacity & \makecell{Capacity\\(kN\,m)} & Demand/Capacity \\", r"\midrule"]
    for direction in ("X", "Y"):
        selected = _directional_wall_rows(rows, direction)
        elevations = sorted({row["bottom_mm"] for row in selected})
        for row in selected:
            ratios = []
            for key in ("shear_DCR", "moment_DCR_P0"):
                value = float(row[key])
                text = f"{value:.2f}" if np.isfinite(value) else r"\(\infty\)"
                ratios.append(r"\textbf{" + text + "}" if value > 1 else text)
            story = elevations.index(row["bottom_mm"]) + 1
            shear_capacity = float(row["shear_design_capacity_kN"])
            moment_capacity = float(row["moment_design_capacity_P0_kNm"])
            lines.append(f"{direction} & {row['wall_label']} & {story} & {shear_capacity:.0f} & {ratios[0]} & {moment_capacity:.0f} & {ratios[1]}" + r" \\")
        if direction == "X":
            lines.append(r"\midrule")
    lines.extend([r"\bottomrule", r"\end{tabular}"])
    path = PAPER_FIGURE_DIR.parent / "manuscript.tex"
    source = path.read_text(encoding="utf-8")
    # 只替换主文件中本表的标记区间，不覆盖周围正文、图表、表题或表注。
    begin, end = "% BEGIN RETROFIT_CAPACITY_TABLE", "% END RETROFIT_CAPACITY_TABLE"
    start = source.index(begin) + len(begin)
    stop = source.index(end, start)
    table = "\n" + "\n".join("    " + line for line in lines) + "\n    "
    updated = source[:start] + table + source[stop:]
    if updated != source:
        path.write_text(updated, encoding="utf-8")
    return path


def _update_capacity_outputs(output_dir: Path, figure_dir: Path) -> None:
    """自动更新保存结果的承载力表和两张柱状图，不调用结构求解。

    参数：
        output_dir：已有推覆结果及原分析设置目录。
        figure_dir：PDF 输出目录。
    """
    rows = check_saved_capacity(output_dir)
    if not rows:
        print("尚无加固推覆结果，跳过承载力图")
        return
    print(f"论文承载力比值表：{_write_capacity_table(rows)}")
    for path in plot_capacity_checks(rows, figure_dir):
        print(f"承载力对比图：{path}")


def _analysis_signature_tree(source: str) -> ast.Module:
    """排除本次合并的后处理代码，保持此前数值模型的缓存签名不变。

    参数：
        source：被校验模块的完整 Python 源码。
    """
    tree = ast.parse(source)
    postprocessing = {"_pure_bending_capacity", "_wall_forces", "check_saved_capacity", "_directional_wall_rows", "plot_capacity_checks", "_update_capacity_outputs", "_analysis_signature_tree", "_copy_response_plot_to_paper", "_write_capacity_table", "_name_capacity_walls"}
    tree.body = [node for node in tree.body if not isinstance(node, ast.FunctionDef) or node.name not in postprocessing]

    class NormalizePostprocessing(ast.NodeTransformer):
        """仅剥离新增后处理调用，建模、求解及其余原有代码继续校验。"""

        def visit_Expr(self, node: ast.Expr):
            """移除不改变数值分析的承载力更新语句。

            参数：
                node：当前表达式语句。
            """
            if isinstance(node.value, ast.Call) and isinstance(node.value.func, ast.Name) and node.value.func.id in {"_update_capacity_outputs", "_copy_response_plot_to_paper"}:
                return None
            return self.generic_visit(node)

        def visit_FunctionDef(self, node: ast.FunctionDef):
            """还原线图字号和复制说明，仅用于兼容旧分析签名。

            参数：
                node：正在校验的函数定义。
            """
            if node.name in {"plot_retrofit_pushover", "plot_retrofit_storey_pushover"}:
                for child in ast.walk(node):
                    if isinstance(child, ast.BinOp) and isinstance(child.op, ast.Div) and isinstance(child.right, ast.Constant) and child.right.value == 1e6:
                        child.right = ast.Constant(value=1000)
                    if isinstance(child, ast.Constant) and isinstance(child.value, str):
                        child.value = child.value.replace("Base shear (10⁶ N)", "Base shear (kN)").replace("Story shear (10⁶ N)", "Story shear (kN)")
                    if isinstance(child, ast.Dict):
                        for index, key in enumerate(child.keys):
                            if isinstance(key, ast.Constant) and key.value == "font.size":
                                child.values[index] = ast.Constant(value=10 if node.name == "plot_retrofit_pushover" else 10.0)
                    if isinstance(child, ast.keyword) and child.arg == "fontsize":
                        child.value = ast.Constant(value=8)
                doc = node.body[0].value
                doc.value = doc.value.replace("，自动同步论文响应线图。", "，不改论文图片。").replace("，并自动同步论文响应线图。", "，不修改论文图片。")
            return self.generic_visit(node)

        def visit_Call(self, node: ast.Call):
            """将签名读取辅助函数还原为合并前的 ast.parse 调用。

            参数：
                node：当前函数调用表达式。
            """
            if isinstance(node.func, ast.Name) and node.func.id == "_analysis_signature_tree":
                node.func = ast.Attribute(value=ast.Name(id="ast", ctx=ast.Load()), attr="parse", ctx=ast.Load())
            return self.generic_visit(node)

    return NormalizePostprocessing().visit(tree)


def run_retrofit_analysis(config: base.IfcAnalysisConfig, *, run_x: bool = True, run_y: bool = True, force_recompute_x: bool = False, force_recompute_y: bool = False, prepare_only: bool = False) -> None:
    """提取、校核并分别运行两个方向的分阶段加固推覆；默认复用设置一致的已有结果。

    参数：
        config：路径、原砌体材料及静力分析设置；输出必须与原结构分析分开。
        run_x：是否执行 X 向推覆。
        run_y：是否执行 Y 向推覆。
        force_recompute_x：是否重算并覆盖本模块 X 向结果。
        force_recompute_y：是否重算并覆盖本模块 Y 向结果。
        prepare_only：是否只输出几何匹配与截面信息，不执行任何重力和推覆。
    """
    if config.output_dir.resolve() == base.OUTPUT_DIR.resolve():
        raise ValueError("加固分析必须使用独立输出目录，不能覆盖原结构结果")
    macro = build_ifc_all_walls_layouts(config.ifc_path)
    strips = extract_overlay_strips(config.ifc_path)
    segments = match_overlay_segments(strips, macro)
    config.output_dir.mkdir(parents=True, exist_ok=True)
    geometry_rows = [{"ifc_id": s.strip.ifc_id, "guid": s.strip.guid, "storey": s.storey, "width_mm": s.strip.width_mm, "thickness_mm": OVERLAY_THICKNESS_MM, "center_x_mm": s.strip.center_xy_mm[0], "center_y_mm": s.strip.center_xy_mm[1], "bottom_mm": s.bottom_mm, "top_mm": s.top_mm, "host_wall_axis": s.wall_axis, "host_pier": s.pier_id, "host_overlap_ratio": s.host_overlap_ratio} for s in segments]
    _write_rows(config.output_dir / "overlay_mapping.csv", geometry_rows)
    interactions = {s.guid: section_interaction(s.width_mm) for s in strips}
    (config.output_dir / "rc_section_interactions.json").write_text(json.dumps(interactions, indent=2, ensure_ascii=False), encoding="utf-8")
    print(f"识别到 {len(strips)} 条加固带、{len(segments)} 个楼层 RC 构件；统一厚度 {OVERLAY_THICKNESS_MM:g} mm")
    for row in geometry_rows:
        print(f"  #{row['ifc_id']} {row['storey']}: b={row['width_mm']:.1f} mm → {row['host_wall_axis']}/{row['host_pier']}, overlap={row['host_overlap_ratio']:.1%}")
    if prepare_only:
        print("只准备模型信息，未执行重力或推覆")
        return
    # 签名含全部本模块数值设置、原配置、源 IFC 与建模代码，避免参数改变后误用结果。
    settings = {key: value for key, value in globals().items() if key.isupper() and isinstance(value, (int, float, tuple)) and not key.startswith(("RUN_", "FORCE_", "PREPARE_", "PLOT_")) and key != "OUTPUT_PVD"}
    config_values = asdict(config)
    for key in ("run_monotonic_pushover_x", "run_monotonic_pushover_y", "run_cyclic_pushover_x", "run_cyclic_pushover_y", "write_opensees_log", "output_pvd", "output_dir", "figure_output_dir", "number_of_modes"):
        config_values.pop(key, None)
    # 只散列函数/类的语法树，顶部运行/重算开关的改变不会让已有结果失效。
    code_parts = []
    base_path = Path(base.__file__)
    for filename in (Path(__file__), base_path, base_path.with_name("ifc_auto_builder.py"), base_path.with_name("wall_auto_builder.py"), base_path.with_name("component_builder.py")):
        tree = _analysis_signature_tree(filename.read_text(encoding="utf-8-sig"))
        code_parts.append(ast.dump(ast.Module(body=[node for node in tree.body if isinstance(node, (ast.FunctionDef, ast.ClassDef))], type_ignores=[])))
    signature = hashlib.sha256(config.ifc_path.read_bytes() + json.dumps({"config": config_values, "settings": settings, "package": version("concretedesignpy"), "code": code_parts}, default=str, sort_keys=True).encode()).hexdigest()
    todo = []
    for direction, enabled, force in (("X", run_x, force_recompute_x), ("Y", run_y, force_recompute_y)):
        if not enabled:
            continue
        stem = direction.lower()
        metadata = config.output_dir / f"metadata_{stem}.json"
        csv_path = config.output_dir / f"pushover_{stem}.csv"
        if csv_path.exists() and not force:
            saved = json.loads(metadata.read_text(encoding="utf-8")) if metadata.exists() else {}
            if saved.get("signature") != signature or saved.get("status") != "finished":
                raise RuntimeError(f"{direction} 向已有加固结果与当前设置不一致，请备份后设置 FORCE_RECOMPUTE_{direction}=True")
            print(f"复用 {direction} 向已有结果")
            if not saved["converged_to_target"]:
                print("  上次未达到目标位移，仅复用已收敛段；这不是物理倒塌判定")
        else:
            todo.append(direction)
    axial_forces = None
    if todo and config.initialize_pier_capacity_from_gravity:
        initial_model = base.build_analysis_model(config, macro_model=macro)
        gravity = base.run_gravity_analysis(initial_model, config, pattern_tag=90)
        if gravity.return_code:
            raise RuntimeError("原结构初始轴力预分析失败，未激活加固层")
        axial_forces = base.distribute_pier_axial_forces_with_uniform_storey_stress(initial_model, base.extract_gravity_pier_axial_forces_N(initial_model))
        base.write_gravity_pier_axial_forces(config.output_dir / "original_initial_axial_forces.csv", initial_model, axial_forces)
    for direction in todo:
        stem = direction.lower()
        # 重算失败时也不能把旧 CSV 误认为本次新结果。
        (config.output_dir / f"metadata_{stem}.json").write_text(json.dumps({"signature": signature, "status": "running"}), encoding="utf-8")
        if config.write_opensees_log:
            ops.logFile((config.output_dir / f"opensees_{stem}.log").as_posix(), "-noEcho")
        model = base.build_analysis_model(config, axial_forces, macro_model=macro, fix_diaphragm_vertical_rotation=config.restrain_pushover_diaphragm_rotation)
        gravity = base.run_gravity_analysis(model, config, pattern_tag=100)
        base.write_gravity_result(config.output_dir / f"original_gravity_{stem}.csv", gravity)
        if gravity.return_code:
            raise RuntimeError(f"{direction} 向原建筑重力失败，停止加固分析")
        records = activate_rc_overlays(model, segments)
        # 保存单元与方向索引，后续绘图无需再打开 IFC，也不依赖单元编号的生成顺序。
        _write_rows(config.output_dir / f"rc_element_index_{stem}.csv", [{**row, "element": record["element"], "tangent_x": record["segment"].strip.tangent[0], "tangent_y": record["segment"].strip.tangent[1]} for row, record in zip(geometry_rows, records)])
        # 新基础节点必须纳入反力统计，否则会漏掉加固层的基底剪力和竖向反力。
        minimum_z = min(ops.nodeCoord(n)[2] for n in model.base_node_tags)
        rc_base_nodes = {node for r in records for node in r["bottom_nodes"] if abs(ops.nodeCoord(node)[2] - minimum_z) <= GEOMETRY_TOLERANCE_MM}
        model = replace(model, base_node_tags=tuple(sorted(set(model.base_node_tags) | rc_base_nodes)))
        weight_result = _apply_overlay_weight(model, config, records)
        weight_result["original_weight_N"] = gravity.applied_weight_N
        weight_result["total_weight_N"] = gravity.applied_weight_N + weight_result["added_weight_N"]
        weight_result["relative_balance_error"] = abs(weight_result["total_base_reaction_N"] - weight_result["total_weight_N"]) / weight_result["total_weight_N"]
        _write_rows(config.output_dir / f"retrofit_gravity_{stem}.csv", [weight_result])
        if weight_result["relative_balance_error"] > 0.01:
            raise RuntimeError("加固后竖向反力与总重力相差超过 1%，请检查约束与收敛")
        extra_mass = {s: sum(r["mass_tonne"] for r in records if r["segment"].storey == s) for s in config.floor_mass_by_storey_tonne}
        # 只为侧向荷载分布增加 RC 质量；此配置不能再用于施加原建筑重力。
        lateral_config = replace(config, floor_mass_by_storey_tonne={s: mass + extra_mass[s] for s, mass in config.floor_mass_by_storey_tonne.items()})
        # 保存实际施加的 m_i h_i 荷载分布，后续层剪力图直接复用，不依赖原模型或重新读取 IFC。
        storey_names = base._ordered_storeys(model)
        seismic_masses = base._seismic_mass_by_storey_tonne(model, lateral_config)
        elevations = {s: float(ops.nodeCoord(model.diaphragm_master_node_tags[s])[2]) for s in storey_names}
        weights = np.array([seismic_masses[s] * elevations[s] for s in storey_names])
        floor_factors = weights / weights.sum()
        story_factors = np.cumsum(floor_factors[::-1])[::-1]
        _write_rows(config.output_dir / f"lateral_load_pattern_{stem}.csv", [{"storey": s, "elevation_mm": elevations[s], "seismic_mass_tonne": seismic_masses[s], "floor_force_factor": floor_factors[i], "story_shear_factor": story_factors[i], "source": "analysis"} for i, s in enumerate(storey_names)])
        response_dir = config.output_dir / f"rc_response_{stem}"
        _start_rc_recorders(response_dir, records)
        pvd = config.output_dir / f"pushover_{stem}" if config.output_pvd else None
        result = base.run_pushover_analysis(model, lateral_config, direction, pattern_tag=200, pvd_stem=pvd)
        ops.remove("recorders")
        # 先保存数值结果与分析完成状态；可视化或需求汇总失败不能丢掉已收敛曲线。
        base.write_pushover_results(config.output_dir / f"pushover_{stem}.csv", result)
        (config.output_dir / f"metadata_{stem}.json").write_text(json.dumps({"signature": signature, "status": "finished", "postprocessing_status": "pending", "converged_to_target": result.converged_to_target, "config": asdict(config), "settings": settings}, default=str, indent=2, ensure_ascii=False), encoding="utf-8")
        demand_rows = _summarize_rc_demands(response_dir, records, interactions, np.asarray([point.load_factor for point in result.points]))
        _write_rows(config.output_dir / f"rc_demand_summary_{stem}.csv", demand_rows)
        if pvd is not None:
            try:
                _repair_sfi_pvd_geometry(pvd, records)
            except ET.ParseError as error:
                print(f"PVD 存在不完整 VTU，跳过几何修正；推覆 CSV 已保存：{error}")
        complete_rows = [row for row in demand_rows if row["response_complete"]]
        postprocessing_status = "finished" if len(complete_rows) == len(demand_rows) else "partial"
        (config.output_dir / f"metadata_{stem}.json").write_text(json.dumps({"signature": signature, "status": "finished", "postprocessing_status": postprocessing_status, "converged_to_target": result.converged_to_target, "config": asdict(config), "settings": settings}, default=str, indent=2, ensure_ascii=False), encoding="utf-8")
        print(f"{direction} 向：加固自重 {weight_result['added_weight_N'] / 1000:.1f} kN，竖向反力误差 {weight_result['relative_balance_error']:.2%}")
        if complete_rows:
            print(f"  有完整记录的墙段 {len(complete_rows)}/{len(demand_rows)}：最大 V/Vn={max(row['shear_over_nominal'] for row in complete_rows):.3f}；最大面板主压应变={max(row['max_panel_principal_compression_strain'] for row in complete_rows):.5f}")
        if any(row["shear_over_nominal"] > 1 or row["compression_strain_limit_exceeded"] for row in complete_rows):
            print("  存在 RC 名义抗剪或内部混凝土压应变筛查超限；这不是模型内部的失效开关")
        print("注意：面内剪弯耦合由 FSAM 计算；rc_demand_summary 的 P–M 与抗剪是独立设计筛查，不能据此声明满足完整 ACI 要求")
    plot_path = plot_retrofit_pushover(config.output_dir, config.figure_output_dir)
    storey_plot_paths = plot_retrofit_storey_pushover(config.output_dir, config.figure_output_dir)
    print(f"结果：{config.output_dir}\n屋顶曲线：{plot_path}\n分层曲线：" + ", ".join(str(path) for path in storey_plot_paths))
    _update_capacity_outputs(config.output_dir, config.figure_output_dir)
    ops.wipe()


def main() -> None:
    """从本文件顶部常量建立配置；直接运行时执行加固结构的独立双向推覆。"""
    if PLOT_ONLY:
        print(f"屋顶曲线：{plot_retrofit_pushover(OUTPUT_DIR, FIGURE_DIR)}")
        print("分层曲线：" + ", ".join(str(path) for path in plot_retrofit_storey_pushover(OUTPUT_DIR, FIGURE_DIR)))
        _update_capacity_outputs(OUTPUT_DIR, FIGURE_DIR)
        return
    areas = base.extract_ifc_floor_areas(IFC_PATH)
    floor_masses = {name: base.FLOOR_AREA_BY_STOREY_M2.get(name, areas[level]) * base.FLOOR_SURFACE_MASS_KG_PER_M2 / 1000 for name, level in base.FLOOR_LEVEL_BY_STOREY.items()}
    config = replace(base.default_analysis_config(), ifc_path=IFC_PATH, floor_mass_by_storey_tonne=floor_masses, output_dir=OUTPUT_DIR, figure_output_dir=FIGURE_DIR, output_pvd=OUTPUT_PVD, constraint_handler="Penalty", penalty_factor=PENALTY_FACTOR, pushover_target_displacement_mm=PUSHOVER_TARGET_DISPLACEMENT_MM, pushover_initial_step_mm=PUSHOVER_INITIAL_STEP_MM, pushover_minimum_step_mm=PUSHOVER_MINIMUM_STEP_MM, pushover_maximum_step_mm=PUSHOVER_MAXIMUM_STEP_MM, pushover_step_growth_factor=PUSHOVER_STEP_GROWTH_FACTOR, pushover_algorithms=PUSHOVER_ALGORITHMS, displacement_convergence_tolerance_mm=CONVERGENCE_TOLERANCE_MM, convergence_max_iterations=MAXIMUM_ITERATIONS, restrain_pushover_diaphragm_rotation=RESTRAIN_DIAPHRAGM_ROTATION)
    run_retrofit_analysis(config, run_x=RUN_PUSHOVER_X, run_y=RUN_PUSHOVER_Y, force_recompute_x=FORCE_RECOMPUTE_X, force_recompute_y=FORCE_RECOMPUTE_Y, prepare_only=PREPARE_ONLY)


if __name__ == "__main__":
    main()
