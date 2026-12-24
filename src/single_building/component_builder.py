"""在当前 OpenSeesPy 二维或三维模型中创建完整的 pier 或 spandrel 砌体宏单元。

功能：使用 masonryMacro 两节点单元及配套的 MasonryBendingMat、
      MasonryShearMat 和轴向材料建立砌体构件，pier 轴向材料不承受拉力。
使用流程：先建立二维三自由度或三维六自由度模型及两个端节点，再调用公开创建函数；三维模型需要提供墙面法向量。
输入：端节点、材料和几何参数，以及单元、材料和坐标变换 tag。
输出：返回新建 tag 的普通字典，供 recorder、荷载和结果查询使用。
单位：长度 mm、力 N、应力和弹性模量 MPa、弯矩 N*mm、转角 rad。
"""

from __future__ import annotations

import openseespy.opensees as ops

from . import rinaldin_spring_parameters as rsp


ComponentTags = dict[str, int | tuple[int, ...] | dict[str, int]]

# MasonryBendingMat 达到极限转角后采用很大的负刚度，使弯曲承载力迅速下降。
DEFAULT_FLEXURAL_POST_ULTIMATE_STIFFNESS_NMM_PER_RAD = 0 # -1.0e12


def _define_materials(
    axial_stiffness_N_per_mm: float,
    flexural_stiffness_Nmm_per_rad: float,
    flexural_capacity_Nmm: float,
    flexural_maximum_rotation_rad: float,
    flexural_ultimate_rotation_rad: float,
    shear_stiffness_N_per_mm: float,
    shear_capacity_N: float,
    shear_ultimate_deformation_mm: float,
    material_tag_start: int,
    *,
    flexural_gamma_2: float,
    flexural_alpha_1: float,
    flexural_gamma_1: float,
    flexural_cd: float,
    flexural_post_ultimate_stiffness_Nmm_per_rad: float,
    shear_gamma: float,
    shear_alpha: float,
    shear_beta: float,
    axial_compression_only: bool,
    bending_uses_shear_rule: bool,
) -> dict[str, int]:
    """建立弯曲、剪切和轴向材料。

    参数：
        axial_stiffness_N_per_mm：轴向弹簧刚度。
        flexural_stiffness_Nmm_per_rad：端部弯曲弹簧刚度。
        flexural_capacity_Nmm：弯曲弹簧承载力。
        flexural_maximum_rotation_rad：弯曲弹簧达到最大承载力的转角。
        flexural_ultimate_rotation_rad：弯曲弹簧极限转角。
        shear_stiffness_N_per_mm：剪切弹簧刚度。
        shear_capacity_N：剪切弹簧承载力。
        shear_ultimate_deformation_mm：剪切弹簧极限变形。
        material_tag_start：连续三个材料 tag 的起始值。
        flexural_gamma_2：弯曲材料第二卸载分支斜率系数。
        flexural_alpha_1：弯曲材料第一卸载转折点弯矩比例 CF。
        flexural_gamma_1：弯曲材料第一卸载分支刚度系数。
        flexural_cd：弯曲材料第二卸载转折点位置系数 CD。
        flexural_post_ultimate_stiffness_Nmm_per_rad：弯曲材料超过极限转角后的刚度，单位 N·mm/rad；负值表示承载力下降。
        shear_gamma：剪切材料卸载转折点剪力比例。
        shear_alpha：剪切材料极限点卸载刚度比例。
        shear_beta：剪切材料峰后循环强度退化系数。
        axial_compression_only：轴向材料是否只承受压力。
        bending_uses_shear_rule：端部弯曲弹簧是否采用剪切型滞回规则。
    """
    first_tag = int(material_tag_start)
    tags = {"bending": first_tag, "shear": first_tag + 1, "axial": first_tag + 2}

    # spandrel 弯曲弹簧保留弯矩—转角骨架，但循环路径采用 Tomaževič 剪切型规则。
    if bending_uses_shear_rule:
        ops.uniaxialMaterial("MasonryShearMat", tags["bending"], flexural_stiffness_Nmm_per_rad, flexural_capacity_Nmm, flexural_maximum_rotation_rad, rsp.TRILINEAR_YIELD_STRENGTH_RATIO, rsp.TRILINEAR_RESIDUAL_STRENGTH_RATIO, rsp.TRILINEAR_PEAK_DEFORMATION_RATIO, shear_alpha, shear_gamma, shear_beta)
    else:
        # masonryMacro 会在内部复制弯曲材料，两个端部共用一个输入材料 tag。
        ops.uniaxialMaterial("MasonryBendingMat", tags["bending"], flexural_stiffness_Nmm_per_rad, flexural_capacity_Nmm, flexural_maximum_rotation_rad, flexural_ultimate_rotation_rad, rsp.FLEXURAL_CRACKING_MOMENT_RATIO, flexural_alpha_1, flexural_cd, flexural_gamma_1, flexural_gamma_2, flexural_post_ultimate_stiffness_Nmm_per_rad)
    ops.uniaxialMaterial(
        "MasonryShearMat",
        tags["shear"],
        shear_stiffness_N_per_mm,
        shear_capacity_N,
        shear_ultimate_deformation_mm,
        rsp.TRILINEAR_YIELD_STRENGTH_RATIO,
        rsp.TRILINEAR_RESIDUAL_STRENGTH_RATIO,
        rsp.TRILINEAR_PEAK_DEFORMATION_RATIO,
        shear_alpha,
        shear_gamma,
        shear_beta,
    )
    # pier 用无拉力材料模拟张开，spandrel 保留弹性轴向约束。
    # ENT 受拉段切线为零会使仅有该弹簧支承的自由度产生零行奇异，
    # 因此并联一个受拉刚度仅为受压 1e-4 的弹性分支做数值正则化。
    if axial_compression_only:
        ent_material_tag = tags["axial"] + 2000000000
        regularization_material_tag = tags["axial"] + 1000000000
        ops.uniaxialMaterial("ENT", ent_material_tag, axial_stiffness_N_per_mm)
        ops.uniaxialMaterial("Elastic", regularization_material_tag, axial_stiffness_N_per_mm * 1.0e-4)
        ops.uniaxialMaterial("Parallel", tags["axial"], ent_material_tag, regularization_material_tag)
    else:
        ops.uniaxialMaterial("Elastic", tags["axial"], axial_stiffness_N_per_mm)
    return tags


def _create_coupled_element(
    i_node_tag: int,
    j_node_tag: int,
    axial_stiffness_N_per_mm: float,
    flexural_stiffness_Nmm_per_rad: float,
    flexural_capacity_Nmm: float,
    flexural_maximum_rotation_rad: float,
    flexural_ultimate_rotation_rad: float,
    shear_stiffness_N_per_mm: float,
    shear_capacity_N: float,
    shear_ultimate_deformation_mm: float,
    *,
    element_tag: int,
    material_tag_start: int,
    transformation_tag: int | None,
    flexural_gamma_2: float,
    flexural_alpha_1: float,
    flexural_gamma_1: float,
    flexural_cd: float,
    flexural_post_ultimate_stiffness_Nmm_per_rad: float,
    shear_gamma: float,
    shear_alpha: float,
    shear_beta: float,
    axial_compression_only: bool,
    bending_uses_shear_rule: bool,
    exclusive_failure_mode: bool,
    maximum_iterations: int,
    relative_tolerance: float,
    print_model_dimensions_mm: tuple[float, float] | None,
    wall_normal_vector: tuple[float, float, float] | None,
    width_mm: float | None = None,
    thickness_mm: float = 0.0,
    compressive_strength_MPa: float = 0.0,
    cohesion_MPa: float = 0.0,
    diagonal_tensile_strength_MPa: float = 0.0,
    stress_block_coefficient: float = 0.85,
    friction_coefficient: float = 0.4,
) -> ComponentTags:
    """使用已经分别计算的弹簧参数建立两节点宏单元。

    参数：
        print_model_dimensions_mm：仅用于模型 JSON 输出的构件宽度和厚度；None 表示不传入该选项。
        wall_normal_vector：三维模型中墙面的法向量，用于定义构件局部坐标系；二维模型为 None。
        flexural_post_ultimate_stiffness_Nmm_per_rad：弯曲材料超过极限转角后的刚度，单位 N·mm/rad。
    """
    element = int(element_tag)
    i_tag, j_tag = int(i_node_tag), int(j_node_tag)
    transform = element if transformation_tag is None else int(transformation_tag)

    material_tags = _define_materials(
        axial_stiffness_N_per_mm,
        flexural_stiffness_Nmm_per_rad,
        flexural_capacity_Nmm,
        flexural_maximum_rotation_rad,
        flexural_ultimate_rotation_rad,
        shear_stiffness_N_per_mm,
        shear_capacity_N,
        shear_ultimate_deformation_mm,
        material_tag_start,
        flexural_gamma_2=flexural_gamma_2,
        flexural_alpha_1=flexural_alpha_1,
        flexural_gamma_1=flexural_gamma_1,
        flexural_cd=flexural_cd,
        flexural_post_ultimate_stiffness_Nmm_per_rad=flexural_post_ultimate_stiffness_Nmm_per_rad,
        shear_gamma=shear_gamma,
        shear_alpha=shear_alpha,
        shear_beta=shear_beta,
        axial_compression_only=axial_compression_only,
        bending_uses_shear_rule=bending_uses_shear_rule,
    )
    model_dimension = int(ops.getNDM()[0])
    if model_dimension == 3:
        if wall_normal_vector is None:
            raise ValueError("三维 masonryMacro 单元必须提供 wall_normal_vector")
        # ops.geomTransf("PDelta", transform, *wall_normal_vector)
        ops.geomTransf("Corotational", transform, *wall_normal_vector)
    else:
        # ops.geomTransf("PDelta", transform)
        # ops.geomTransf("Linear", transform)
        ops.geomTransf("Corotational", transform)
    arguments: list[int | float | str] = ["masonryMacro", element, i_tag, j_tag, material_tags["bending"], material_tags["shear"], material_tags["axial"], transform]
    if exclusive_failure_mode:
        arguments.append("-ExclusiveFailureMode")
    if width_mm is not None:
        # C++ 接口使用 OPS_GetString 试读两个可选系数，因此以文本传入，避免 OpenSeesPy 把浮点参数报告为无效字符串。
        arguments.extend(["-AxialForceInteraction", width_mm, thickness_mm, compressive_strength_MPa, cohesion_MPa, diagonal_tensile_strength_MPa, str(stress_block_coefficient), str(friction_coefficient)])
    if print_model_dimensions_mm is not None:
        arguments.extend(["-ForPrintModelJson", *print_model_dimensions_mm])
    arguments.extend(["-LocalIterationDisplacement", int(maximum_iterations), relative_tolerance])
    # arguments.extend(["-LocalIteration", int(maximum_iterations), relative_tolerance])
    ops.element(*arguments)
    return {
        "external_node_tags": (i_tag, j_tag),
        "internal_node_tags": (),
        "element_tags": (element,),
        "material_tags": material_tags,
        "transformation_tag": transform,
    }


def create_spandrel_coupled_element(
    i_node_tag: int,
    j_node_tag: int,
    elastic_modulus_MPa: float,
    shear_modulus_MPa: float,
    cohesion_MPa: float,
    length_mm: float,
    depth_mm: float,
    thickness_mm: float,
    brick_course_height_mm: float,
    effective_interlocking_length_mm: float,
    adjacent_pier_vertical_stress_MPa: float,
    *,
    element_tag: int,
    material_tag_start: int,
    transformation_tag: int | None = None,
    shear_gamma: float = rsp.TRILINEAR_UNLOADING_FORCE_RATIO_GAMMA,
    shear_alpha: float = rsp.TRILINEAR_STIFFNESS_DEGRADATION_ALPHA,
    shear_beta: float = rsp.TRILINEAR_STRENGTH_DEGRADATION_BETA,
    maximum_iterations: int = 50,
    relative_tolerance: float = 1.0e-8,
    horizontal_compressive_stress_MPa: float = 0.0,
    diagonal_tensile_strength_MPa: float | None = None,
    interlocking_reduction_alpha: float = 0.65,
    exclusive_failure_mode: bool = False,
    for_print_model_json: bool = False,
    wall_normal_vector: tuple[float, float, float] | None = None,
) -> ComponentTags:
    """建立 spandrel 两节点宏单元，弯剪承载力采用输入参数计算值。

    参数：
        i_node_tag：单元 i 端节点 tag。
        j_node_tag：单元 j 端节点 tag。
        elastic_modulus_MPa：砌体弹性模量。
        shear_modulus_MPa：砌体剪切模量。
        cohesion_MPa：砌体黏聚力。
        length_mm：spandrel 变形长度。
        depth_mm：spandrel 截面高度。
        thickness_mm：spandrel 厚度。
        brick_course_height_mm：砖层高度。
        effective_interlocking_length_mm：有效咬合长度。
        adjacent_pier_vertical_stress_MPa：相邻 pier 竖向压应力。
        element_tag：新单元 tag。
        material_tag_start：连续三个材料 tag 的起始值。
        transformation_tag：坐标变换 tag，默认采用 element_tag。
        shear_gamma：剪切材料卸载转折点剪力比例。
        shear_alpha：剪切材料极限点卸载刚度比例。
        shear_beta：剪切材料峰后循环强度退化系数。
        maximum_iterations：单元内部平衡最大迭代次数。
        relative_tolerance：单元内部局部迭代的相对容限。
        horizontal_compressive_stress_MPa：spandrel 水平压应力。
        diagonal_tensile_strength_MPa：spandrel 对角抗拉强度；None 表示采用黏聚力。
        interlocking_reduction_alpha：砌块咬合作用折减系数。
        exclusive_failure_mode：是否启用宏单元弯剪互斥破坏模式；默认关闭。
        for_print_model_json：是否向单元传入用于模型 JSON 输出的截面高度和厚度。
        wall_normal_vector：三维模型的墙面单位法向量；二维模型不使用。
    """
    shear_capacity_N = rsp.spandrel_shear_capacity_N(cohesion_MPa, length_mm, depth_mm, thickness_mm, horizontal_compressive_stress_MPa, diagonal_tensile_strength_MPa)
    return _create_coupled_element(
        i_node_tag,
        j_node_tag,
        rsp.spandrel_axial_stiffness_N_per_mm(elastic_modulus_MPa, length_mm, depth_mm, thickness_mm),
        rsp.spandrel_flexural_stiffness_Nmm_per_rad(elastic_modulus_MPa, length_mm, depth_mm, thickness_mm),
        rsp.spandrel_moment_capacity_Nmm(cohesion_MPa, depth_mm, thickness_mm, brick_course_height_mm, effective_interlocking_length_mm, adjacent_pier_vertical_stress_MPa, interlocking_reduction_alpha),
        rsp.DEFAULT_FLEXURAL_MAXIMUM_ROTATION_RAD,
        rsp.DEFAULT_FLEXURAL_ULTIMATE_ROTATION_RAD,
        rsp.spandrel_shear_stiffness_N_per_mm(shear_modulus_MPa, length_mm, depth_mm, thickness_mm),
        shear_capacity_N,
        rsp.spandrel_shear_ultimate_deformation_mm(length_mm),
        element_tag=element_tag,
        material_tag_start=material_tag_start,
        transformation_tag=transformation_tag,
        flexural_gamma_2=rsp.DEFAULT_FLEXURAL_GAMMA_2,
        flexural_alpha_1=rsp.DEFAULT_FLEXURAL_ALPHA_1,
        flexural_gamma_1=rsp.DEFAULT_FLEXURAL_GAMMA_1,
        flexural_cd=rsp.DEFAULT_FLEXURAL_CD,
        flexural_post_ultimate_stiffness_Nmm_per_rad=DEFAULT_FLEXURAL_POST_ULTIMATE_STIFFNESS_NMM_PER_RAD,
        shear_gamma=shear_gamma,
        shear_alpha=shear_alpha,
        shear_beta=shear_beta,
        axial_compression_only=False,
        bending_uses_shear_rule=True,
        exclusive_failure_mode=exclusive_failure_mode,
        maximum_iterations=maximum_iterations,
        relative_tolerance=relative_tolerance,
        print_model_dimensions_mm=(depth_mm, thickness_mm) if for_print_model_json else None,
        wall_normal_vector=wall_normal_vector,
    )


def create_pier_coupled_element(
    i_node_tag: int,
    j_node_tag: int,
    elastic_modulus_MPa: float,
    shear_modulus_MPa: float,
    compressive_strength_MPa: float,
    cohesion_MPa: float,
    diagonal_tensile_strength_MPa: float,
    width_mm: float,
    thickness_mm: float,
    deformable_height_mm: float,
    axial_force_N: float,
    *,
    element_tag: int,
    material_tag_start: int,
    transformation_tag: int | None = None,
    flexural_gamma_2: float = rsp.DEFAULT_FLEXURAL_GAMMA_2,
    flexural_alpha_1: float = rsp.DEFAULT_FLEXURAL_ALPHA_1,
    flexural_gamma_1: float = rsp.DEFAULT_FLEXURAL_GAMMA_1,
    flexural_cd: float = rsp.DEFAULT_FLEXURAL_CD,
    flexural_post_ultimate_stiffness_Nmm_per_rad: float = DEFAULT_FLEXURAL_POST_ULTIMATE_STIFFNESS_NMM_PER_RAD,
    shear_gamma: float = rsp.TRILINEAR_UNLOADING_FORCE_RATIO_GAMMA,
    shear_alpha: float = rsp.TRILINEAR_STIFFNESS_DEGRADATION_ALPHA,
    shear_beta: float = rsp.TRILINEAR_STRENGTH_DEGRADATION_BETA,
    maximum_iterations: int = 200,
    relative_tolerance: float = 1.0e-8,
    stress_block_coefficient: float = 0.85,
    friction_coefficient: float = 0.4,
    axial_force_interaction: bool = True,
    for_print_model_json: bool = False,
    wall_normal_vector: tuple[float, float, float] | None = None,
) -> ComponentTags:
    """建立 pier 两节点宏单元，并按实时轴力更新弯曲及剪切承载力。

    参数：
        i_node_tag：单元 i 端节点 tag。
        j_node_tag：单元 j 端节点 tag。
        elastic_modulus_MPa：砌体弹性模量。
        shear_modulus_MPa：砌体剪切模量。
        compressive_strength_MPa：砌体抗压强度。
        cohesion_MPa：砌体黏聚力。
        diagonal_tensile_strength_MPa：砌体对角抗拉强度。
        width_mm：pier 墙面内宽度。
        thickness_mm：pier 厚度。
        deformable_height_mm：pier 有效变形高度。
        axial_force_N：用于初始化材料骨架的预估轴向压力。
        element_tag：新单元 tag。
        material_tag_start：连续三个材料 tag 的起始值。
        transformation_tag：坐标变换 tag，默认采用 element_tag。
        flexural_gamma_2：弯曲材料第二卸载分支斜率系数。
        flexural_alpha_1：弯曲材料第一卸载转折点弯矩比例 CF。
        flexural_gamma_1：弯曲材料第一卸载分支刚度系数。
        flexural_cd：弯曲材料第二卸载转折点位置系数 CD。
        flexural_post_ultimate_stiffness_Nmm_per_rad：弯曲材料超过极限转角后的刚度，默认用很大的负值模拟承载力快速下降。
        shear_gamma：剪切材料卸载转折点剪力比例。
        shear_alpha：剪切材料极限点卸载刚度比例。
        shear_beta：剪切材料峰后循环强度退化系数。
        maximum_iterations：单元内部平衡最大迭代次数。
        relative_tolerance：单元内部局部迭代的相对容限。
        stress_block_coefficient：矩形压应力块系数。
        friction_coefficient：灰缝摩擦系数。
        axial_force_interaction：是否在分析迭代中按实时轴力更新弯曲和剪切承载力。
        for_print_model_json：是否向单元传入用于模型 JSON 输出的 pier 宽度和厚度。
        wall_normal_vector：三维模型的墙面单位法向量；二维模型不使用。
    """
    # 初始材料骨架采用对称双曲率的 h/2；分析开始后由宏单元按已提交端弯矩自动更新反弯点。
    sliding_capacity_N = rsp.pier_sliding_capacity_N(axial_force_N, width_mm, thickness_mm, cohesion_MPa, deformable_height_mm / 2.0, friction_coefficient)
    diagonal_capacity_N = rsp.pier_diagonal_capacity_N(axial_force_N, width_mm, thickness_mm, deformable_height_mm, diagonal_tensile_strength_MPa)
    return _create_coupled_element(
        i_node_tag,
        j_node_tag,
        rsp.pier_axial_stiffness_N_per_mm(elastic_modulus_MPa, width_mm, thickness_mm, deformable_height_mm),
        rsp.pier_flexural_stiffness_Nmm_per_rad(elastic_modulus_MPa, width_mm, thickness_mm, deformable_height_mm),
        rsp.pier_moment_capacity_Nmm(axial_force_N, width_mm, thickness_mm, compressive_strength_MPa, stress_block_coefficient),
        rsp.DEFAULT_FLEXURAL_MAXIMUM_ROTATION_RAD,
        rsp.DEFAULT_FLEXURAL_ULTIMATE_ROTATION_RAD,
        rsp.pier_shear_stiffness_N_per_mm(shear_modulus_MPa, width_mm, thickness_mm, deformable_height_mm),
        min(sliding_capacity_N, diagonal_capacity_N),
        rsp.pier_shear_ultimate_deformation_mm(deformable_height_mm),
        element_tag=element_tag,
        material_tag_start=material_tag_start,
        transformation_tag=transformation_tag,
        flexural_gamma_2=flexural_gamma_2,
        flexural_alpha_1=flexural_alpha_1,
        flexural_gamma_1=flexural_gamma_1,
        flexural_cd=flexural_cd,
        flexural_post_ultimate_stiffness_Nmm_per_rad=flexural_post_ultimate_stiffness_Nmm_per_rad,
        shear_gamma=shear_gamma,
        shear_alpha=shear_alpha,
        shear_beta=shear_beta,
        axial_compression_only=False,
        bending_uses_shear_rule=False,
        exclusive_failure_mode=False,
        maximum_iterations=maximum_iterations,
        relative_tolerance=relative_tolerance,
        print_model_dimensions_mm=(width_mm, thickness_mm) if for_print_model_json else None,
        wall_normal_vector=wall_normal_vector,
        width_mm=width_mm if axial_force_interaction else None,
        thickness_mm=thickness_mm,
        compressive_strength_MPa=compressive_strength_MPa,
        cohesion_MPa=cohesion_MPa,
        diagonal_tensile_strength_MPa=diagonal_tensile_strength_MPa,
        stress_block_coefficient=stress_block_coefficient,
        friction_coefficient=friction_coefficient,
    )


__all__ = [
    "DEFAULT_FLEXURAL_POST_ULTIMATE_STIFFNESS_NMM_PER_RAD",
    "create_pier_coupled_element",
    "create_spandrel_coupled_element",
]
