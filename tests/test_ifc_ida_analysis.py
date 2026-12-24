"""验证单体建筑双向 IDA 的选波数据读取、记录转换和默认配置。

输入：测试临时目录中的简化主震记录，以及项目内 ``Record_Massawa_T05/Info.mat``。
输出：不执行完整动力分析，仅检查记录配对、时间列、SAy 强度级和包装器类型。
"""

from pathlib import Path
from dataclasses import replace
import hashlib

import numpy as np
import pytest
from scipy.io import savemat

from MDOFModel.models.GeneralModelWrapper import GeneralModelWrapper
import single_building.ifc_ida_analysis as ida_module
from single_building.ifc_ida_analysis import IfcBidirectionalGeneralModelWrapper, default_ida_config, load_ida_intensity_levels, load_reference_cms_sa_g, prepare_mainshock_record_pairs


def test_ida_signature_ignores_static_switches_but_checks_physics() -> None:
    """静力开关不影响复用，周期和 Penalty 变化仍必须拒绝。"""
    config = default_ida_config()
    metadata = ida_module._ida_signature_metadata(config)
    changed = replace(config, structural_config=replace(config.structural_config, output_pvd=not config.structural_config.output_pvd, run_cyclic_pushover_y=not config.structural_config.run_cyclic_pushover_y))
    assert ida_module._ida_signature_metadata(changed, metadata)["analysis_signature"] == metadata["analysis_signature"]
    for incompatible in (replace(config, conditioning_period_s=0.5), replace(config, structural_config=replace(config.structural_config, penalty_factor=1e13))):
        with pytest.raises(RuntimeError, match="FORCE_RECOMPUTE=True"):
            ida_module._ida_signature_metadata(incompatible, metadata)


def test_legacy_ida_signature_requires_exact_verified_match() -> None:
    """核实旧摘要只差无关开关；模型质量改变后禁止迁移。"""
    config = default_ida_config()
    previous = replace(config.structural_config, output_pvd=False, run_cyclic_pushover_x=True, run_cyclic_pushover_y=True)
    inputs = (ida_module.DEFAULT_MODEL_REVISION, hashlib.sha256(previous.ifc_path.read_bytes()).hexdigest(), repr(previous), ida_module.DEFAULT_MAXIMUM_WALL_WIDTH_MM, config.conditioning_period_s, config.damping_ratio, config.analysis_time_step_s, str(config.record_dir.resolve()), [(str(path), path.stat().st_mtime_ns) for path in sorted(config.record_dir.glob("MS_*.dat"))])
    legacy = {"analysis_signature": hashlib.sha256(repr(inputs).encode("utf-8")).hexdigest()}
    migrated = ida_module._ida_signature_metadata(config, legacy)
    assert migrated["verified_legacy_signature"] == legacy["analysis_signature"]
    incompatible = replace(config, structural_config=replace(config.structural_config, masonry_density_kg_per_m3=1900.0))
    with pytest.raises(RuntimeError, match="FORCE_RECOMPUTE=True"):
        ida_module._ida_signature_metadata(incompatible, legacy)


@pytest.mark.parametrize("force_recompute", [False, True])
def test_force_recompute_invalidates_response_cache(tmp_path: Path, monkeypatch: pytest.MonkeyPatch, force_recompute: bool) -> None:
    """强制重算应清除旧响应，续算应保留缓存，且不删除其他临时文件。

    参数：
        tmp_path：隔离测试结果的临时目录。
        monkeypatch：替代数据读取与建模，避免执行动力分析。
        force_recompute：是否强制重算。
    """
    config = replace(default_ida_config(), temp_dir=tmp_path / "tmp", output_csv=tmp_path / "ida.csv", metadata_json=tmp_path / "metadata.json")
    cache_dir = config.temp_dir / "opensees" / "bidirectional_cache"
    cache_dir.mkdir(parents=True)
    response = cache_dir / "old_response.json"
    response.write_text("{}", encoding="utf-8")
    other_file = cache_dir / "notes.txt"
    other_file.write_text("保留", encoding="utf-8")
    monkeypatch.setattr(ida_module, "prepare_mainshock_record_pairs", lambda *args: [])
    monkeypatch.setattr(ida_module, "load_reference_cms_sa_g", lambda *args: 0.2)

    def stop_before_model(*args):
        """在缓存处理完成后停止；args 为未使用的建模输入。"""
        raise RuntimeError("测试停止建模")

    monkeypatch.setattr(ida_module, "build_ifc_all_walls_layouts", stop_before_model)
    with pytest.raises(RuntimeError, match="测试停止建模"):
        ida_module.run_ifc_ida(config, force_recompute=force_recompute)
    assert response.exists() == (not force_recompute)
    assert other_file.exists()


def test_default_config_uses_massawa_mainshock_pairs() -> None:
    """默认使用 0.4 s 选波结果，按 0.4 s 缩放，并使用全部记录。"""
    config = default_ida_config()
    assert config.conditioning_period_s == ida_module.IDA_CONDITIONING_PERIOD_S
    assert config.record_limit is None
    assert config.record_dir.name == "Record_MassawaTA04"
    assert config.im_multipliers == ida_module.IDA_IM_MULTIPLIERS
    assert 3.0 in config.im_multipliers
    assert ida_module._record_information_path(config.record_dir).exists()
    assert config.converted_record_dir.name == config.record_dir.name
    assert issubclass(IfcBidirectionalGeneralModelWrapper, GeneralModelWrapper)


def test_existing_ida_without_matching_model_signature_is_rejected(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """模型不匹配时不读取旧 CSV，也不启动动力分析。

    参数：
        tmp_path：隔离输入输出的测试目录。
        monkeypatch：替代地震动读取，避免生成真实记录缓存。
    """
    config = replace(default_ida_config(), temp_dir=tmp_path / "tmp", output_csv=tmp_path / "ida.csv", metadata_json=tmp_path / "metadata.json")
    config.output_csv.write_text("旧模型结果", encoding="utf-8")
    config.metadata_json.write_text('{"analysis_signature": "old-model"}', encoding="utf-8")
    monkeypatch.setattr(ida_module, "prepare_mainshock_record_pairs", lambda *args: [])
    monkeypatch.setattr(ida_module, "load_reference_cms_sa_g", lambda *args: 0.2)
    with pytest.raises(RuntimeError, match="FORCE_RECOMPUTE=True"):
        ida_module.run_ifc_ida(config)
    assert config.output_csv.read_text(encoding="utf-8") == "旧模型结果"


def test_module_constants_control_ifc_and_ida_parameters(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """修改顶部常量后，配置构造函数应读取新值。

    参数：
        tmp_path：隔离测试输入的目录。
        monkeypatch：临时修改模块设置并在测试后恢复。
    """
    monkeypatch.setattr(ida_module, "IFC_PATH", tmp_path / "building.ifc")
    monkeypatch.setattr(ida_module, "IDA_IM_MULTIPLIERS", (0.1, 3.0))
    monkeypatch.setattr(ida_module, "IDA_ANALYSIS_TIME_STEP_S", 0.002)
    monkeypatch.setattr(ida_module, "IDA_NUM_PROCESSES", 2)
    config = default_ida_config()

    assert config.structural_config.ifc_path == tmp_path / "building.ifc"
    assert config.im_multipliers == (0.1, 3.0)
    assert config.analysis_time_step_s == 0.002
    assert config.num_processes == 2


def test_load_ida_intensity_levels_from_say() -> None:
    """IDA 强度级应等于结构 SAy 乘以配置倍率，而不是选波目标 CMS。"""
    config = default_ida_config()
    reference_cms_sa_g = load_reference_cms_sa_g(config.record_dir, 0.4)
    levels_g = load_ida_intensity_levels(config.yield_spectral_acceleration_g, (0.1, 1.0, 2.0))
    assert np.isclose(config.yield_spectral_acceleration_g, ida_module.SAY_DESIGN_ACCEL_G)
    assert np.isclose(reference_cms_sa_g, 0.30438819, rtol=1.0e-6)
    assert np.allclose(levels_g, np.array((0.1, 1.0, 2.0)) * ida_module.SAY_DESIGN_ACCEL_G)


@pytest.mark.parametrize("info_name", ("Info.mat", "recordsInfo.mat"))
def test_prepare_mainshock_record_pairs_converts_dat_to_timed_txt(tmp_path: Path, info_name: str) -> None:
    """新旧信息文件均应正确提供时间步长。

    参数：
        tmp_path：测试临时目录。
        info_name：当前测试使用的信息文件名。
    """
    record_dir = tmp_path / "records"
    converted_dir = tmp_path / "converted"
    record_dir.mkdir()
    acceleration_h1 = np.array([0.0, 0.1, -0.2])
    acceleration_h2 = np.array([0.0, -0.1, 0.2])
    np.savetxt(record_dir / "MS_H1_1.dat", acceleration_h1)
    np.savetxt(record_dir / "MS_H2_1.dat", acceleration_h2)
    record_information = np.zeros((4, 3), dtype=float)
    record_information[0, :2] = (0.02, 3)
    record_information[1, :2] = (0.02, 3)
    savemat(record_dir / info_name, {"NumRec": 1, "RecInfoOpenSees": record_information})

    pairs = prepare_mainshock_record_pairs(record_dir, converted_dir)

    assert len(pairs) == 1
    converted_h1 = np.loadtxt(Path(pairs[0][0] + ".txt"))
    converted_h2 = np.loadtxt(Path(pairs[0][1] + ".txt"))
    assert np.allclose(converted_h1[:, 0], (0.0, 0.02, 0.04))
    assert np.allclose(converted_h1[:, 1], acceleration_h1)
    assert np.allclose(converted_h2[:, 1], acceleration_h2)


def test_bidirectional_wrapper_adds_orthogonal_excitation_and_replaces_solver(tmp_path: Path, monkeypatch) -> None:
    """包装器应增加正交输入，并把父类固定配置替换为 Penalty 和 UmfPack。"""
    record_h1 = str((tmp_path / "MS_H1_1").resolve())
    record_h2 = str((tmp_path / "MS_H2_1").resolve())
    Path(record_h1 + ".txt").write_text("0.00 0.0\n0.02 0.1\n0.04 0.0\n", encoding="utf-8")
    Path(record_h2 + ".txt").write_text("0.00 0.0\n0.02 -0.1\n0.04 0.0\n", encoding="utf-8")
    wrapper = object.__new__(IfcBidirectionalGeneralModelWrapper)
    wrapper._analysis_config = default_ida_config().structural_config
    wrapper._paired_record_by_path = {record_h1: record_h2, record_h2: record_h1}
    wrapper._record_dof_by_path = {record_h1: 1, record_h2: 2}
    wrapper._g_factor = 9810.0
    wrapper._dof = 1
    wrapper._floor_nodes = [11]
    wrapper._base_nodes = [1]
    wrapper._story_heights = [3000.0]
    wrapper.TmpDir = tmp_path / "opensees"
    wrapper.TotalWeight = 1000.0
    wrapper.MaxDrift = [0.01]
    wrapper.MaxAbsAccel = [100.0, 200.0]
    wrapper.MaxRelativeAccel = [0.0, 100.0]
    wrapper.MaxAbsVel = [10.0, 20.0]
    wrapper.MaxRelativeVel = [0.0, 10.0]
    wrapper.ResDrift = 0.001
    wrapper.extra_recorder_setup = None
    wrapper.extra_post_process = None
    calls: list[tuple] = []

    def _read_record(record: str, output: str) -> tuple[float, int]:
        """为测试写入父类期望的单列临时记录。"""
        Path(output).write_text("0.0\n-0.1\n0.0\n", encoding="utf-8")
        return 0.02, 3

    monkeypatch.setattr(ida_module, "ReadRecord", _read_record)
    monkeypatch.setattr(ida_module.ops, "timeSeries", lambda *args: calls.append(("timeSeries", *args)))
    monkeypatch.setattr(ida_module.ops, "pattern", lambda *args: calls.append(("pattern", *args)))
    monkeypatch.setattr(ida_module.ops, "recorder", lambda *args: calls.append(("recorder", *args)))
    monkeypatch.setattr(ida_module.ops, "constraints", lambda *args: calls.append(("constraints", *args)))
    monkeypatch.setattr(ida_module.ops, "system", lambda *args: calls.append(("system", *args)))

    def _secondary_post_process(*args) -> None:
        """模拟父类读取正交方向 recorder 后设置 EDP。"""
        wrapper.MaxDrift = [0.02]
        wrapper.MaxAbsAccel = [120.0, 240.0]
        wrapper.MaxRelativeAccel = [0.0, 120.0]
        wrapper.MaxAbsVel = [12.0, 24.0]
        wrapper.MaxRelativeVel = [0.0, 12.0]
        wrapper.ResDrift = 0.002

    wrapper._post_process = _secondary_post_process

    def _parent_dynamic(self, *args, **kwargs):
        """模拟父类在注册 recorder 后建立求解器的调用顺序。"""
        self.extra_recorder_setup(tmp_path)
        (tmp_path / "disp.out").write_text("0.0 0.0\n1.0 0.03\n6.0 0.01\n", encoding="utf-8")
        (tmp_path / "secondary_disp.out").write_text("0.0 0.0\n1.0 -0.04\n6.0 -0.02\n", encoding="utf-8")
        (tmp_path / "floor_rotation_z.out").write_text("0.0 0.0\n1.0 0.01\n6.0 -0.02\n", encoding="utf-8")
        ida_module.ops.constraints("Transformation")
        ida_module.ops.system("BandGeneral")
        self.extra_post_process(self, tmp_path)
        return True, 0.06, 0.06

    monkeypatch.setattr(GeneralModelWrapper, "DynamicAnalysis", _parent_dynamic)
    result = wrapper.DynamicAnalysis(record_h1, 2.0)

    assert result == (True, 0.06, 0.06)
    assert ("pattern", "UniformExcitation", 211, 2, "-accel", 211) in calls
    assert ("constraints", "Penalty", wrapper._analysis_config.penalty_factor, wrapper._analysis_config.penalty_factor) in calls
    assert ("system", "UmfPack") in calls
    # recorder 中的位移为 mm；残余层间位移角应除以测试层高 3000 mm。
    assert wrapper.ResidualDrifts == pytest.approx([0.02 / 3000.0])
    assert wrapper.MaxRelativeFloorRotationZ == pytest.approx([0.02])
