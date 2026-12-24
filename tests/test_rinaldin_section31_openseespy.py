"""Validate the OpenSeesPy reconstruction of the Section 3.1 specimens.

功能：构造 Rinaldin 等（2016）第 3.1 节试件，验证当前定制 OpenSeesPy 材料
      MasonryBendingMat 与 MasonryShearMat 的骨架、极限后软化、卸载再加载连续性，
      以及初始刚度和输出文件生成。
使用流程：运行 pytest tests/test_rinaldin_section31_openseespy.py。
输入：固定的第 3.1 节试件参数。
输出：pytest 断言结果与临时验证目录中的 CSV/JSON/PDF 文件。
"""

from __future__ import annotations

import json

import numpy as np
import pytest

from single_building import rinaldin_spring_parameters as rsp
from single_building.test_rinaldin_section31_openseespy import (
    SECTION31_DRIFT_AMPLITUDES,
    SECTION31_PIER_LOADING_PROTOCOLS_MM,
    _governing_spring_role,
    build_displacement_protocol_targets_mm,
    create_section31_specimens,
    run_component_cyclic_analysis,
    run_section31_validation,
)


def test_default_flexural_cd_matches_calibrated_default() -> None:
    """确认当前标定后的默认弯曲卸载转折点系数 CD=1.2。"""
    assert rsp.DEFAULT_FLEXURAL_CD == 1.2


def test_invalid_masonry_bending_signature_is_rejected() -> None:
    """确认缺少必填参数的 MasonryBendingMat 调用会被 OpenSeesPy 拒绝。"""
    import openseespy.opensees as ops

    ops.wipe()
    # 传入非法非正值与缺失参数（仅 tag + 1 个参数）确认 OpenSeesPy 拒绝非法签名。
    with pytest.raises(ops.OpenSeesError):
        ops.uniaxialMaterial("MasonryBendingMat", 1, 1.6)
    with pytest.raises(ops.OpenSeesError):
        ops.uniaxialMaterial("MasonryShearMat", 1, 1.6, 25.0)


def test_section31_specimens_and_governing_springs() -> None:
    """Check specimen identities and the expected governing failure springs."""
    specimens = create_section31_specimens()
    assert [specimen["id"] for specimen in specimens] == ["pier_lw", "pier_hw", "spandrel"]
    assert [_governing_spring_role(specimen) for specimen in specimens] == ["central_shear", "end_flexural", "central_shear"]
    assert SECTION31_PIER_LOADING_PROTOCOLS_MM["pier_lw"][-1] == (8.0, 1)
    assert SECTION31_PIER_LOADING_PROTOCOLS_MM["pier_hw"][-1] == (12.5, 2)
    # H 形试件当前加载范围采用中央剪切弹簧的 0.004l 极限。
    assert SECTION31_DRIFT_AMPLITUDES["spandrel"][-1] * 1000.0 == 4.0


def test_section31_pier_loading_protocols_match_experiment() -> None:
    """确认 LW 和 HW 使用各自试验中的位移级别与重复次数。"""
    lw_targets = build_displacement_protocol_targets_mm(SECTION31_PIER_LOADING_PROTOCOLS_MM["pier_lw"])
    hw_targets = build_displacement_protocol_targets_mm(SECTION31_PIER_LOADING_PROTOCOLS_MM["pier_hw"])
    np.testing.assert_allclose(lw_targets, (0.0, 1.5, -1.5, 1.5, -1.5, 3.0, -3.0, 3.0, -3.0, 4.5, -4.5, 4.5, -4.5, 6.0, -6.0, 6.0, -6.0, 6.0, -6.0, 8.0, -8.0, 0.0))
    np.testing.assert_allclose(hw_targets, (0.0, 2.5, -2.5, 2.5, -2.5, 5.0, -5.0, 5.0, -5.0, 7.5, -7.5, 7.5, -7.5, 10.0, -10.0, 10.0, -10.0, 12.5, -12.5, 12.5, -12.5, 0.0))


def test_masonry_bending_backbone_platform_and_post_ultimate_slope() -> None:
    """验证 MasonryBendingMat 在峰值后保持平台，并在传入负刚度时沿极限后分支下降。"""
    import openseespy.opensees as ops

    specimen = create_section31_specimens()[0]
    params = specimen["parameters"]

    # 极限后刚度取 0 时，峰值到极限转角之间应保持水平平台。
    ops.wipe()
    ops.uniaxialMaterial("MasonryBendingMat", 1, params["flexural_stiffness_Nmm_per_rad"], params["flexural_capacity_Nmm"], params["flexural_maximum_rotation_rad"], params["flexural_ultimate_rotation_rad"], rsp.FLEXURAL_CRACKING_MOMENT_RATIO, specimen["flexural_alpha_1"], rsp.DEFAULT_FLEXURAL_CD, rsp.DEFAULT_FLEXURAL_GAMMA_1, specimen["flexural_gamma_2"], 0.0)
    ops.testUniaxialMaterial(1)
    ops.setStrain(params["flexural_maximum_rotation_rad"])
    peak_moment = float(ops.getStress())
    ops.setStrain(0.75 * params["flexural_ultimate_rotation_rad"])
    platform_moment = float(ops.getStress())
    assert params["flexural_maximum_rotation_rad"] == pytest.approx(0.004)
    assert peak_moment == pytest.approx(params["flexural_capacity_Nmm"])
    assert platform_moment == pytest.approx(params["flexural_capacity_Nmm"], rel=1.0e-6)

    # 传入极限后负刚度 -1.0 时，越过 uult=5.0 后弯矩与切线应按指定斜率下降。
    ops.wipe()
    ops.uniaxialMaterial("MasonryBendingMat", 1, 10.0, 30.0, 4.0, 5.0, 0.7, 0.1, 0.1, 0.8, 1.0, -1.0)
    ops.testUniaxialMaterial(1)
    ops.setStrain(6.0)
    np.testing.assert_allclose(float(ops.getStress()), 29.0, atol=1.0e-9)
    np.testing.assert_allclose(float(ops.getTangent()), -1.0, atol=1.0e-12)


def test_masonry_bending_secondary_reversal_is_continuous() -> None:
    """弯曲弹簧在卸载途中再次加载时应力增量应与切线刚度连续一致。"""
    import openseespy.opensees as ops

    specimen = create_section31_specimens()[0]
    params = specimen["parameters"]
    ops.wipe()
    ops.uniaxialMaterial("MasonryBendingMat", 1, params["flexural_stiffness_Nmm_per_rad"], params["flexural_capacity_Nmm"], params["flexural_maximum_rotation_rad"], params["flexural_ultimate_rotation_rad"], rsp.FLEXURAL_CRACKING_MOMENT_RATIO, specimen["flexural_alpha_1"], rsp.DEFAULT_FLEXURAL_CD, rsp.DEFAULT_FLEXURAL_GAMMA_1, specimen["flexural_gamma_2"], 0.0)
    ops.testUniaxialMaterial(1)
    ops.setStrain(0.002)
    ops.setStrain(0.0015)
    stress_before = float(ops.getStress())
    increment = 1.0e-9
    ops.setStrain(0.0015 + increment)
    stress_after = float(ops.getStress())
    np.testing.assert_allclose(stress_after - stress_before, float(ops.getTangent()) * increment, rtol=1.0e-6, atol=1.0e-6)


def test_masonry_shear_backbone_symmetry_and_secondary_reversal() -> None:
    """验证 MasonryShearMat 的三折线骨架、极限后软化对称性及卸载再加载连续性。"""
    import openseespy.opensees as ops

    params = create_section31_specimens()[0]["parameters"]
    shear_args = (params["shear_stiffness_N_per_mm"], params["shear_capacity_N"], params["shear_ultimate_deformation_mm"], rsp.TRILINEAR_YIELD_STRENGTH_RATIO, rsp.TRILINEAR_RESIDUAL_STRENGTH_RATIO, rsp.TRILINEAR_PEAK_DEFORMATION_RATIO, 0.8, 0.6, 0.06)
    u_peak = rsp.TRILINEAR_PEAK_DEFORMATION_RATIO * params["shear_ultimate_deformation_mm"]
    u_ult = params["shear_ultimate_deformation_mm"]
    v_res = rsp.TRILINEAR_RESIDUAL_STRENGTH_RATIO * params["shear_capacity_N"]

    ops.wipe()
    ops.uniaxialMaterial("MasonryShearMat", 1, *shear_args)
    ops.testUniaxialMaterial(1)
    ops.setStrain(u_peak)
    peak_force = float(ops.getStress())
    ops.setStrain(u_ult)
    ultimate_force = float(ops.getStress())
    ops.setStrain(1.2 * u_ult)
    positive_post_ult_force = float(ops.getStress())
    positive_post_ult_tangent = float(ops.getTangent())

    ops.wipe()
    ops.uniaxialMaterial("MasonryShearMat", 1, *shear_args)
    ops.testUniaxialMaterial(1)
    ops.setStrain(-1.2 * u_ult)
    negative_post_ult_force = float(ops.getStress())

    assert np.isclose(peak_force, params["shear_capacity_N"])
    assert np.isclose(ultimate_force, v_res)
    assert ultimate_force < peak_force
    assert positive_post_ult_force < ultimate_force
    assert positive_post_ult_tangent < 0.0
    assert np.isclose(negative_post_ult_force, -positive_post_ult_force)

    ops.wipe()
    ops.uniaxialMaterial("MasonryShearMat", 1, *shear_args)
    ops.testUniaxialMaterial(1)
    ops.setStrain(2.0)
    ops.setStrain(1.5)
    stress_before = float(ops.getStress())
    increment = 1.0e-6
    ops.setStrain(1.5 + increment)
    stress_after = float(ops.getStress())
    np.testing.assert_allclose(stress_after - stress_before, float(ops.getTangent()) * increment, rtol=1.0e-6, atol=1.0e-9)


def test_openSeespy_initial_component_stiffness() -> None:
    """确认 pier 刚度符合串联公式，H 形试件比孤立 spandrel 更柔。"""
    for specimen in create_section31_specimens():
        result = run_component_cyclic_analysis(
            specimen,
            drift_amplitudes=(0.00025,),
            cycles_per_amplitude=1,
            max_increment_mm=0.0005,
            min_increment_mm=0.0001,
        )
        if specimen["type"] == "spandrel":
            assert 0.0 < result["numerical_stiffness_N_per_mm"] < result["expected_stiffness_N_per_mm"]
        else:
            assert np.isclose(result["numerical_stiffness_N_per_mm"], result["expected_stiffness_N_per_mm"], rtol=2.5e-3)


def test_section31_artifacts_are_written(tmp_path) -> None:
    """Check that one OpenSeesPy run writes all documented result formats."""
    results = run_section31_validation(
        project_root=tmp_path,
        cycles_per_amplitude=2,
        max_increment_mm=0.02,
        min_increment_mm=0.001,
    )
    assert len(results) == 3
    assert all(np.isfinite(result["displacement_mm"]).all() for result in results)
    assert all(np.isfinite(result["force_N"]).all() for result in results)
    assert all(np.max(np.abs(result["displacement_mm"])) < 20.0 for result in results)
    assert all("completed" in result for result in results)
    csv_path = tmp_path / "results/single_building/validation/rinaldin_section31/rinaldin_section31_hysteresis.csv"
    json_path = tmp_path / "results/single_building/validation/rinaldin_section31/rinaldin_section31_summary.json"
    pdf_path = tmp_path / "figures/validation/rinaldin_section31_hysteresis.pdf"
    assert all(path.stat().st_size > 0 for path in (csv_path, json_path, pdf_path))
    payload = json.loads(json_path.read_text(encoding="utf-8"))
    assert all("completed" in item for item in payload["specimens"])
    assert [item["governing_spring"] for item in payload["specimens"]] == ["central_shear", "end_flexural", "central_shear"]
