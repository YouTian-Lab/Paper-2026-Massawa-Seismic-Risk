"""验证 pier/spandrel 构件模块会直接修改当前 OpenSeesPy 模型。

使用流程：测试先建立最小 2D 或 3D OpenSees 模型和两个外部节点，再调用 C++
宏单元创建函数，最后检查单元并执行一步静力分析。
输入：测试内定义的 N-mm-MPa 砌体材料和构件几何参数。
输出：无文件输出；通过 pytest 断言验证模型拓扑和可分析性。
"""

import openseespy.opensees as ops
import pytest

import single_building.component_builder as component_builder

from single_building.component_builder import (
    create_pier_coupled_element,
    create_spandrel_coupled_element,
)
from single_building import rinaldin_spring_parameters as rsp


def _run_one_load_step(
    node_tag: int,
    load: tuple[float, ...],
    *,
    pattern_tag: int = 1,
    time_series_tag: int = 1,
) -> int:
    """向指定节点施加一组单位制一致的荷载并执行一步静力分析。"""
    ops.wipeAnalysis()
    ops.timeSeries("Linear", time_series_tag)
    ops.pattern("Plain", pattern_tag, time_series_tag)
    ops.load(node_tag, *load)
    ops.constraints("Transformation")
    ops.numberer("RCM")
    ops.system("BandGeneral")
    ops.test("NormDispIncr", 1.0e-10, 30)
    ops.algorithm("Newton")
    ops.integrator("LoadControl", 1.0)
    ops.analysis("Static")
    return int(ops.analyze(1))


def test_new_macro_element_uses_new_masonry_materials(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """新宏单元应使用专用弯曲、剪切材料和轴向弹性材料。"""
    axial_stiffness = rsp.spandrel_axial_stiffness_N_per_mm(4820.0, 1000.0, 1000.0, 360.0)
    flexural_stiffness = rsp.spandrel_flexural_stiffness_Nmm_per_rad(4820.0, 1000.0, 1000.0, 360.0)
    flexural_capacity = rsp.spandrel_moment_capacity_Nmm(0.19, 1000.0, 360.0, 65.0, 250.0, 0.2)
    shear_stiffness = rsp.spandrel_shear_stiffness_N_per_mm(1870.0, 1000.0, 1000.0, 360.0)
    shear_capacity = rsp.spandrel_shear_capacity_N(0.19, 1000.0, 1000.0, 360.0)
    material_calls: list[tuple[object, ...]] = []
    monkeypatch.setattr(
        component_builder.ops,
        "uniaxialMaterial",
        lambda *arguments: material_calls.append(arguments),
    )

    component_builder._define_materials(
        axial_stiffness,
        flexural_stiffness,
        flexural_capacity,
        rsp.DEFAULT_FLEXURAL_MAXIMUM_ROTATION_RAD,
        rsp.DEFAULT_FLEXURAL_ULTIMATE_ROTATION_RAD,
        shear_stiffness,
        shear_capacity,
        rsp.spandrel_shear_ultimate_deformation_mm(1000.0),
        1,
        flexural_gamma_2=1.0,
        flexural_alpha_1=0.1,
        flexural_gamma_1=0.8,
        flexural_cd=0.1,
        flexural_post_ultimate_stiffness_Nmm_per_rad=component_builder.DEFAULT_FLEXURAL_POST_ULTIMATE_STIFFNESS_NMM_PER_RAD,
        shear_gamma=0.6,
        shear_alpha=0.8,
        shear_beta=0.06,
        axial_compression_only=False,
        bending_uses_shear_rule=True,
    )

    assert [call[0] for call in material_calls] == [
        "MasonryShearMat",
        "MasonryShearMat",
        "Elastic",
    ]


def test_masonry_bending_material_receives_post_ultimate_stiffness(monkeypatch: pytest.MonkeyPatch) -> None:
    """pier 弯曲材料命令的最后一项应为默认极限后负刚度。"""
    material_calls: list[tuple[object, ...]] = []
    monkeypatch.setattr(component_builder.ops, "uniaxialMaterial", lambda *arguments: material_calls.append(arguments))

    component_builder._define_materials(
        1.0e6,
        2.0e11,
        1.0e8,
        0.004,
        0.004,
        1.0e5,
        1.0e5,
        5.0,
        1,
        flexural_gamma_2=1.2,
        flexural_alpha_1=0.1,
        flexural_gamma_1=0.8,
        flexural_cd=0.1,
        flexural_post_ultimate_stiffness_Nmm_per_rad=component_builder.DEFAULT_FLEXURAL_POST_ULTIMATE_STIFFNESS_NMM_PER_RAD,
        shear_gamma=0.6,
        shear_alpha=0.8,
        shear_beta=0.06,
        axial_compression_only=False,
        bending_uses_shear_rule=False,
    )

    bending_call = next(call for call in material_calls if call[0] == "MasonryBendingMat")
    assert bending_call[-1] == component_builder.DEFAULT_FLEXURAL_POST_ULTIMATE_STIFFNESS_NMM_PER_RAD


def test_create_pier_coupled_element_builds_analyzable_2d_opensees_model() -> None:
    """pier C++ 宏单元应完成二维静力分析。"""
    ops.wipe()
    ops.model("basic", "-ndm", 2, "-ndf", 3)
    ops.node(1, 0.0, 0.0)
    ops.node(2, 0.0, 1900.0)
    ops.fix(1, 1, 1, 1)
    ops.fix(2, 0, 0, 1)
    tags = create_pier_coupled_element(
        1,
        2,
        1900.0,
        570.0,
        6.3,
        0.23,
        0.345,
        1150.0,
        250.0,
        1900.0,
        100_000.0,
        element_tag=201,
        material_tag_start=301,
    )

    assert isinstance(tags, dict)
    assert tags["internal_node_tags"] == ()
    assert tags["element_tags"] == (201,)
    assert tags["material_tags"] == {"bending": 301, "shear": 302, "axial": 303}
    assert tags["transformation_tag"] == 201
    assert ops.eleType(201) == "MasonryMacro2D"
    assert _run_one_load_step(2, (0.0, -100_000.0, 0.0)) == 0
    ops.loadConst("-time", 0.0)
    assert _run_one_load_step(
        2,
        (1000.0, 0.0, 0.0),
        pattern_tag=2,
        time_series_tag=2,
    ) == 0
    assert ops.nodeDisp(2, 1) > 0.0


@pytest.mark.parametrize(
    ("height_mm", "target_displacement_mm", "linear_material", "nonlinear_material"),
    (
        (1350.0, 1.5, "bendingI", "shear"),
        (2000.0, 1.5, "shear", "bendingI"),
    ),
)
def test_pier_initial_yield_governing_mode(height_mm: float, target_displacement_mm: float, linear_material: str, nonlinear_material: str) -> None:
    """验证 LW 剪切先屈服、HW 弯曲先屈服；当前互斥破坏关闭，仅检验初始屈服点处的控制模式。

    参数：
        height_mm：pier 高度。
        target_displacement_mm：位于首个屈服点之后、次生屈服点之前的顶部侧移。
        linear_material：预期在当前位移仍保持线性的材料响应名称。
        nonlinear_material：预期在当前位移已进入非线性的材料响应名称。
    """
    ops.wipe()
    ops.model("basic", "-ndm", 2, "-ndf", 3)
    ops.node(1, 0.0, 0.0)
    ops.node(2, 0.0, height_mm)
    ops.fix(1, 1, 1, 1)
    ops.fix(2, 0, 0, 1)
    create_pier_coupled_element(1, 2, 1900.0, 570.0, 6.3, 0.23, 0.345, 1000.0, 250.0, height_mm, 150_000.0, element_tag=201, material_tag_start=301)

    ops.timeSeries("Linear", 1)
    ops.pattern("Plain", 1, 1)
    ops.load(2, 0.0, -150_000.0, 0.0)
    assert _run_one_load_step(2, (0.0, 0.0, 0.0), pattern_tag=2, time_series_tag=2) == 0
    ops.loadConst("-time", 0.0)

    ops.timeSeries("Linear", 3)
    ops.pattern("Plain", 3, 3)
    ops.load(2, 1.0, 0.0, 0.0)
    ops.wipeAnalysis()
    ops.constraints("Transformation")
    ops.numberer("RCM")
    ops.system("BandGeneral")
    ops.test("NormDispIncr", 1.0e-8, 100)
    ops.algorithm("Newton")
    ops.integrator("DisplacementControl", 2, 1, target_displacement_mm / 100.0)
    ops.analysis("Static")
    assert ops.analyze(100) == 0

    linear_tangent = float(ops.eleResponse(201, "material", linear_material, "tangent")[0])
    nonlinear_tangent = float(ops.eleResponse(201, "material", nonlinear_material, "tangent")[0])
    bending_initial_tangent = rsp.pier_flexural_stiffness_Nmm_per_rad(1900.0, 1000.0, 250.0, height_mm)
    shear_initial_tangent = rsp.pier_shear_stiffness_N_per_mm(570.0, 1000.0, 250.0, height_mm)
    linear_initial_tangent = bending_initial_tangent if linear_material == "bendingI" else shear_initial_tangent
    nonlinear_initial_tangent = bending_initial_tangent if nonlinear_material == "bendingI" else shear_initial_tangent
    assert linear_tangent == pytest.approx(linear_initial_tangent)
    assert nonlinear_tangent != pytest.approx(nonlinear_initial_tangent)


def test_create_spandrel_coupled_element_builds_analyzable_2d_opensees_model() -> None:
    """spandrel 两节点宏单元应完成二维静力分析。"""
    ops.wipe()
    ops.model("basic", "-ndm", 2, "-ndf", 3)
    ops.node(1, 0.0, 3000.0)
    ops.node(2, 1000.0, 3000.0)
    ops.fix(1, 1, 1, 1)
    ops.fix(2, 0, 0, 1)
    tags = create_spandrel_coupled_element(
        1,
        2,
        4820.0,
        1870.0,
        0.19,
        1000.0,
        1000.0,
        360.0,
        75.0,
        250.0,
        0.2,
        element_tag=201,
        material_tag_start=301,
    )

    assert tags["internal_node_tags"] == ()
    assert tags["element_tags"] == (201,)
    assert ops.eleType(201) == "MasonryMacro2D"
    assert _run_one_load_step(2, (0.0, -1000.0, 0.0)) == 0
    assert ops.nodeDisp(2, 2) < 0.0


def test_create_pier_coupled_element_builds_analyzable_3d_opensees_model() -> None:
    """pier 创建函数应根据三维 Domain 和墙面法向量建立 MasonryMacro3D。"""
    ops.wipe()
    ops.model("basic", "-ndm", 3, "-ndf", 6)
    ops.node(1, 0.0, 0.0, 0.0)
    ops.node(2, 0.0, 0.0, 1900.0)
    ops.fix(1, 1, 1, 1, 1, 1, 1)
    # 墙面位于 X-Z 平面，约束墙外 Y 向和墙外转动自由度。
    ops.fix(2, 0, 1, 0, 1, 0, 1)
    tags = create_pier_coupled_element(1, 2, 1900.0, 570.0, 6.3, 0.23, 0.345, 1150.0, 250.0, 1900.0, 100_000.0, element_tag=201, material_tag_start=301, wall_normal_vector=(0.0, 1.0, 0.0))

    assert tags["element_tags"] == (201,)
    assert ops.eleType(201) == "MasonryMacro3D"
    assert _run_one_load_step(2, (0.0, 0.0, -100_000.0, 0.0, 0.0, 0.0)) == 0
    assert ops.nodeDisp(2, 3) < 0.0


def test_create_spandrel_coupled_element_builds_analyzable_3d_opensees_model() -> None:
    """spandrel 创建函数应根据三维 Domain 和墙面法向量建立 MasonryMacro3D。"""
    ops.wipe()
    ops.model("basic", "-ndm", 3, "-ndf", 6)
    ops.node(1, 0.0, 0.0, 3000.0)
    ops.node(2, 1000.0, 0.0, 3000.0)
    ops.fix(1, 1, 1, 1, 1, 1, 1)
    ops.fix(2, 0, 1, 1, 1, 1, 1)
    tags = create_spandrel_coupled_element(1, 2, 4820.0, 1870.0, 0.19, 1000.0, 1000.0, 360.0, 75.0, 250.0, 0.2, element_tag=201, material_tag_start=301, wall_normal_vector=(0.0, 1.0, 0.0))

    assert tags["element_tags"] == (201,)
    assert ops.eleType(201) == "MasonryMacro3D"
    assert _run_one_load_step(2, (1000.0, 0.0, 0.0, 0.0, 0.0, 0.0)) == 0
    assert ops.nodeDisp(2, 1) > 0.0
