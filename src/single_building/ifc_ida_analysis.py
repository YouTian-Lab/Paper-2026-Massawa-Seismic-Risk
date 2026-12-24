"""对 IFC 自动生成的三维砌体建筑执行双向增量动力分析（IDA）。

功能：复用 ``ifc_auto_builder`` 的全墙体模型和 ``ifc_pushover_analysis`` 的质量、重力方法，
通过 MDOFModel 的 ``GeneralModelWrapper`` 与 ``IDAAnalysis`` 对主震 H1/H2 分量同时输入。
使用流程：直接运行本模块，使用 Goda 提供的 0.4 s 选波结果；已有同批记录的 CSV
结果时自动断点续算；在文件顶部设置强度、周期及并行数，将 ``FORCE_RECOMPUTE`` 设为 True 可全部重算。
输入：Massawa IFC、``Record_MassawaTA04Info.mat``、成对的 ``MS_H1_*.dat`` 和 ``MS_H2_*.dat``。
输出：``results/single_building/bim/ifc_ida_analysis_ta04/ida_bidir.csv``、分析元数据 JSON，以及 ``tmp``
中的 MDOFModel 临时记录和转换后的带时间列地震动；CSV 包含逐层残余位移角和相对楼层转角。
单位：OpenSees 采用 N-mm-MPa-tonne-s；地震动文件采用 g；IDA 强度指标为配置谱周期下的 Sa，单位 g。
"""

from __future__ import annotations

import json
import hashlib
import math
from dataclasses import asdict, dataclass, replace
from itertools import product
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from matplotlib.patches import Patch
import numpy as np
import openseespy.opensees as ops
import pandas as pd
from scipy.io import loadmat

from MDOFModel.analysis import IDA_2D
from MDOFModel.analysis.ReadRecord import ReadRecord
from MDOFModel.models.GeneralModelWrapper import GeneralModelWrapper

from single_building.ifc_auto_builder import DEFAULT_IFC_PATH, DEFAULT_MAXIMUM_WALL_WIDTH_MM, DEFAULT_MODEL_REVISION, IfcAllWallsMacroModel, IfcAllWallsOpenSeesModel, build_ifc_all_walls_layouts, extract_ifc_storey_geometry
from single_building.ifc_pushover_analysis import IfcAnalysisConfig, default_analysis_config, build_analysis_model, distribute_pier_axial_forces_with_uniform_storey_stress, extract_gravity_pier_axial_forces_N, run_gravity_analysis

# 单独分析只输出原结构响应，避免覆盖论文中的加固前后对比图。
PROJECT_ROOT = Path(__file__).resolve().parents[2]

# IDA 参数统一在此修改；配置对象仅负责把这些设置传递给分析函数。
IFC_PATH = DEFAULT_IFC_PATH  # 与静力分析使用同一个新 BIM 模型。
RECORD_DIR = PROJECT_ROOT / "data" / "Record_MassawaTA04 - Goda" / "Record_MassawaTA04"  # 按 0.4 s、475 年重现期筛选的双向主震。
OUTPUT_CSV = PROJECT_ROOT / "results" / "single_building" / "bim" / "ifc_ida_analysis_ta04" / "ida_bidir.csv"  # 与原 0.3 s 选波结果分开保存。
METADATA_JSON = OUTPUT_CSV.parent / "ida_metadata.json"  # 分析参数记录
FIGURE_PATH_STEM = PROJECT_ROOT / "figures" / "single_building" / "building_original_ida"  # 原结构单独出图，论文对比图由加固模块生成
TEMP_DIR = PROJECT_ROOT / "tmp" / "single_building" / "bim" / "ifc_ida_analysis_ta04"  # 临时记录和响应缓存按选波批次隔离。
SAY_DESIGN_ACCEL_G = 0.0628  # 当前 Y 向推覆标定的屈服谱加速度，单位 g。
IDA_CONDITIONING_PERIOD_S = 0.40  # 原结构的选波锚定周期和 IDA 调幅周期均为 0.4 s。
DESIGN_SA_475_G = 0.30331202764550663  # 新选波 Info.mat 的 Combined 475 年 UHS 在 0.4 s 的谱值。
IDA_IM_MULTIPLIERS = (0.1, 0.3, 0.5, 1.0, 2.0, 2.5, 3.0, 3.5, 4.0, DESIGN_SA_475_G / SAY_DESIGN_ACCEL_G, 5.0, 8.0, 10.0, 15.0)  # SAy 倍率
IDA_DAMPING_RATIO = 0.05  # 动力阻尼比
IDA_ANALYSIS_TIME_STEP_S = 0.01  # 积分时间步长，单位 s
IDA_NUM_PROCESSES = 6  # 并行进程数
IDA_RECORD_LIMIT = None  # None 使用全部地震动对
FORCE_RECOMPUTE = False  # True 清除旧响应缓存并重算；False 断点续算


@dataclass(frozen=True)
class IfcIdaConfig:
    """传递本模块设置；各字段的作用和单位见行内注释。"""

    structural_config: IfcAnalysisConfig  # 建模与重力分析设置
    record_dir: Path  # 原始地震动目录
    output_csv: Path  # IDA 结果文件
    metadata_json: Path  # 参数记录文件
    figure_path_stem: Path  # 图片路径前缀
    temp_dir: Path  # 临时目录
    converted_record_dir: Path  # 转换后的地震动目录
    yield_spectral_acceleration_g: float  # 参考 SAy，单位 g
    conditioning_period_s: float  # 谱周期，单位 s
    im_multipliers: tuple[float, ...]  # 强度倍率
    damping_ratio: float  # 动力阻尼比
    analysis_time_step_s: float  # 积分步长，单位 s
    num_processes: int  # 并行进程数
    record_limit: int | None  # 地震动对数量上限


def default_ida_config() -> IfcIdaConfig:
    """读取文件顶部常量，建立本次 IDA 的配置对象。"""
    return IfcIdaConfig(
        structural_config=replace(default_analysis_config(), ifc_path=IFC_PATH),
        record_dir=RECORD_DIR, output_csv=OUTPUT_CSV, metadata_json=METADATA_JSON,
        figure_path_stem=FIGURE_PATH_STEM, temp_dir=TEMP_DIR, converted_record_dir=TEMP_DIR / "records" / RECORD_DIR.name,
        yield_spectral_acceleration_g=SAY_DESIGN_ACCEL_G, conditioning_period_s=IDA_CONDITIONING_PERIOD_S,
        im_multipliers=IDA_IM_MULTIPLIERS, damping_ratio=IDA_DAMPING_RATIO,
        analysis_time_step_s=IDA_ANALYSIS_TIME_STEP_S, num_processes=IDA_NUM_PROCESSES, record_limit=IDA_RECORD_LIMIT,
    )

@dataclass
class _IfcModelFactory:
    """保存预提取的 IFC 宏观模型，并为每次动力分析重建 OpenSees 模型。"""

    config: IfcAnalysisConfig
    macro_model: IfcAllWallsMacroModel
    axial_force_by_pier_N: dict[tuple[str, str], float] | None
    last_model: IfcAllWallsOpenSeesModel | None = None

    def __call__(self) -> None:
        """用缓存的墙轴几何重建模型，并保存本次模型索引供重力分析使用。"""
        self.last_model = build_analysis_model(self.config, self.axial_force_by_pier_N, macro_model=self.macro_model, for_print_model_json=False)


class IfcBidirectionalGeneralModelWrapper(GeneralModelWrapper):
    """适配三维 IFC 模型的 GeneralModelWrapper，并真正同时施加两个水平分量。

    MDOFModel 的双向结果接口会分别请求 X、Y 响应。本类在两次请求中都同时施加 H1→X、
    H2→Y，只让标准 recorder 分别提取对应方向，因此保留 MDOFModel 的双向 CSV 格式。
    """

    def __init__(self, analysis_config: IfcAnalysisConfig, record_pairs: list[tuple[str, str]], *args, **kwargs) -> None:
        """建立双向三维模型包装器。

        参数：
            analysis_config：重力、约束和求解参数。
            record_pairs：不带 ``.txt`` 后缀的 H1/H2 记录路径对。
            args：传递给 ``GeneralModelWrapper`` 的位置参数。
            kwargs：传递给 ``GeneralModelWrapper`` 的关键字参数。
        """
        self._analysis_config = analysis_config
        self._paired_record_by_path: dict[str, str] = {}
        self._record_dof_by_path: dict[str, int] = {}
        for record_h1, record_h2 in record_pairs:
            key_h1 = self._record_key(record_h1)
            key_h2 = self._record_key(record_h2)
            self._paired_record_by_path[key_h1] = key_h2
            self._paired_record_by_path[key_h2] = key_h1
            self._record_dof_by_path[key_h1] = 1
            self._record_dof_by_path[key_h2] = 2
        super().__init__(*args, **kwargs)
        self.ResidualDrifts = [0.0] * len(self._floor_nodes)
        self.MaxRelativeFloorRotationZ = [0.0] * len(self._floor_nodes)

    @staticmethod
    def _record_key(record_file: str | Path) -> str:
        """返回不带扩展名记录路径的规范化键。

        参数：
            record_file：MDOFModel 使用的不带扩展名记录路径。
        """
        return str(Path(record_file).resolve())

    def _auto_apply_gravity(self) -> None:
        """使用单体建筑模块既有的质量分配和 Penalty 约束完成重力平衡。"""
        model_factory = self.build_model_func
        if not isinstance(model_factory, _IfcModelFactory) or model_factory.last_model is None:
            raise RuntimeError("IDA 模型工厂没有提供当前 OpenSees 模型索引")
        gravity_result = run_gravity_analysis(model_factory.last_model, self._analysis_config, pattern_tag=100, verbose=False)
        if gravity_result.return_code != 0:
            raise RuntimeError("IDA 动力分析前的重力分析未收敛")
        self.TotalWeight = gravity_result.applied_weight_N

    def _response_cache_path(self, record_key: str, secondary_record: str, scale_factor: float) -> Path:
        """返回一组模型、记录和缩放系数对应的双向 EDP 缓存路径。

        参数：
            record_key：当前主分量记录路径。
            secondary_record：正交分量记录路径。
            scale_factor：两个分量共同采用的缩放系数。
        """
        record_h1, record_h2 = (record_key, secondary_record) if self._record_dof_by_path[record_key] == 1 else (secondary_record, record_key)
        source_times = (Path(record_h1 + ".txt").stat().st_mtime_ns, Path(record_h2 + ".txt").stat().st_mtime_ns)
        fingerprint = f"simultaneous-bidir-v2|{DEFAULT_MODEL_REVISION}|{record_h1}|{record_h2}|{source_times}|{scale_factor:.14g}|{self._analysis_config!r}"
        cache_name = hashlib.sha1(fingerprint.encode("utf-8")).hexdigest() + ".json"
        return self.TmpDir / "bidirectional_cache" / cache_name

    def _capture_response(self) -> dict[str, object]:
        """把父类规定的当前方向 EDP 属性转换为可写入 JSON 的字典。"""
        return {
            "MaxDrift": [float(value) for value in self.MaxDrift],
            "MaxAbsAccel": [float(value) for value in self.MaxAbsAccel],
            "MaxRelativeAccel": [float(value) for value in self.MaxRelativeAccel],
            "MaxAbsVel": [float(value) for value in self.MaxAbsVel],
            "MaxRelativeVel": [float(value) for value in self.MaxRelativeVel],
            "ResDrift": float(self.ResDrift),
            "ResidualDrifts": [float(value) for value in getattr(self, "ResidualDrifts", [])],
            "MaxRelativeFloorRotationZ": [float(value) for value in getattr(self, "MaxRelativeFloorRotationZ", [])],
        }

    def _restore_response(self, response: dict[str, object]) -> None:
        """把缓存中的某一方向 EDP 恢复到 GeneralModelWrapper 标准属性。

        参数：
            response：由 ``_capture_response`` 生成的响应字典。
        """
        self.MaxDrift = list(response["MaxDrift"])
        self.MaxAbsAccel = list(response["MaxAbsAccel"])
        self.MaxRelativeAccel = list(response["MaxRelativeAccel"])
        self.MaxAbsVel = list(response["MaxAbsVel"])
        self.MaxRelativeVel = list(response["MaxRelativeVel"])
        self.ResDrift = float(response["ResDrift"])
        self.ResidualDrifts = list(response["ResidualDrifts"])
        self.MaxRelativeFloorRotationZ = list(response["MaxRelativeFloorRotationZ"])

    def _relative_floor_response(self, history_file: Path, *, residual: bool) -> list[float]:
        """从楼层节点时程计算相对下层的逐层转角或残余层间位移角。

        参数：
            history_file：第一列为时间、后续列依楼层从低到高排列的节点响应文件。
            residual：True 时取末段均值的绝对值；False 时取完整时程最大绝对值。
        """
        try:
            response = np.loadtxt(history_file)
        except (OSError, ValueError):
            return [0.0] * len(self._floor_nodes)
        if np.asarray(response).size == 0:
            return [0.0] * len(self._floor_nodes)
        response = np.atleast_2d(response)
        times = response[:, 0]
        floor_values = response[:, 1:]
        relative_values = np.column_stack((floor_values[:, 0], np.diff(floor_values, axis=1)))
        if residual:
            last_seconds = max(5.0, 0.1 * float(times[-1] - times[0])) if len(times) > 1 else 0.0
            tail = relative_values[times >= float(times[-1]) - last_seconds]
            # 位移记录单位为 mm；逐层除以对应层高后才是无量纲残余层间位移角。
            return (np.abs(np.mean(tail, axis=0)) / np.asarray(self._story_heights, dtype=float)).tolist()
        return np.max(np.abs(relative_values), axis=0).tolist()

    def ModalAnalysis(self, num_modes: int = 5, ifprint: bool = True):
        """采用稀疏求解器和 Penalty 约束计算三维模型振型。

        参数：
            num_modes：需要计算的振型数。
            ifprint：是否输出前两阶周期。
        """
        ops.wipeAnalysis()
        ops.system("UmfPack")
        ops.numberer("RCM")
        ops.constraints("Penalty", self._analysis_config.penalty_factor, self._analysis_config.penalty_factor)
        eigenvalues = ops.eigen("-genBandArpack", int(num_modes))
        if isinstance(eigenvalues, (int, float)):
            eigenvalues = [eigenvalues]
        omegas = [math.sqrt(float(value)) for value in eigenvalues]
        periods = [2.0 * math.pi / omega for omega in omegas]
        ops.wipeAnalysis()
        if ifprint:
            period_text = "; ".join(f"T{index + 1} = {period:.3f} s" for index, period in enumerate(periods[:2]))
            print(f"Eigen Analysis: {period_text}")
        return omegas, periods

    def DynamicAnalysis(self, record_file: str, scale_factor: float, ifprint: bool = False, delta_t="AsInRecord", animate: bool = False, show_progress: bool = False, **kwargs):
        """同时施加当前记录及其正交分量，并由父类完成积分和 EDP 后处理。

        参数：
            record_file：当前需要提取响应方向的记录路径，不带 ``.txt`` 后缀。
            scale_factor：使两分量几何平均谱加速度达到目标 IM 的共同缩放系数。
            ifprint：是否输出模态和动力分析信息。
            delta_t：分析时间步长；``AsInRecord`` 表示采用记录自身步长。
            animate：是否生成变形动画；IDA 默认关闭。
            show_progress：是否输出单次时程积分进度。
            kwargs：传递给父类动力分析的其他参数。
        """
        record_key = self._record_key(record_file)
        if record_key not in self._paired_record_by_path:
            raise KeyError(f"找不到记录的正交分量：{record_file}")
        primary_dof = self._record_dof_by_path[record_key]
        secondary_record = self._paired_record_by_path[record_key]
        secondary_dof = 2 if primary_dof == 1 else 1
        self._dof = primary_dof
        response_cache_path = self._response_cache_path(record_key, secondary_record, scale_factor)
        if response_cache_path.exists():
            cached = json.loads(response_cache_path.read_text(encoding="utf-8"))
            self._restore_response(cached["X" if primary_dof == 1 else "Y"])
            self.TotalWeight = float(cached["TotalWeight"])
            return bool(cached["finished"]), float(cached["tCurrent"]), float(cached["totalTime"])

        previous_recorder_setup = self.extra_recorder_setup
        previous_post_process = self.extra_post_process
        secondary_files: dict[str, Path] = {}
        secondary_response: dict[str, object] = {}

        def _add_secondary_excitation(tmp_dir: Path) -> None:
            """在父类完成主方向输入后增加正交方向 UniformExcitation。"""
            secondary_data_file = tmp_dir / f"secondary_{Path(secondary_record).name}.dat"
            secondary_dt, secondary_npts = ReadRecord(secondary_record, secondary_data_file.as_posix())
            if secondary_dt is None or secondary_npts is None:
                raise FileNotFoundError(f"无法读取正交方向地震动：{secondary_record}")
            ops.timeSeries("Path", 211, "-dt", secondary_dt, "-filePath", secondary_data_file.as_posix(), "-factor", scale_factor * self._g_factor)
            secondary_acceleration_g = np.atleast_1d(np.loadtxt(secondary_data_file, dtype=float))
            secondary_velocity = np.cumsum(secondary_acceleration_g * scale_factor * self._g_factor) * secondary_dt
            secondary_velocity_file = tmp_dir / "secondary_ground_vel.dat"
            np.savetxt(secondary_velocity_file, secondary_velocity, fmt="%.9e")
            ops.timeSeries("Path", 212, "-dt", secondary_dt, "-filePath", secondary_velocity_file.as_posix(), "-factor", 1.0)
            ops.pattern("UniformExcitation", 211, secondary_dof, "-accel", 211)
            secondary_files.update({
                "disp": tmp_dir / "secondary_disp.out",
                "abs_accel": tmp_dir / "secondary_abs_accel_env.out",
                "rel_accel": tmp_dir / "secondary_rel_accel_env.out",
                "abs_vel": tmp_dir / "secondary_abs_vel_env.out",
                "rel_vel": tmp_dir / "secondary_rel_vel_env.out",
                "base_disp": tmp_dir / "secondary_basedisp.out",
                "floor_rotation_z": tmp_dir / "floor_rotation_z.out",
            })
            acceleration_nodes = [self._base_nodes[0], *self._floor_nodes]
            ops.recorder("Node", "-file", secondary_files["disp"].as_posix(), "-time", "-node", *self._floor_nodes, "-dof", secondary_dof, "disp")
            ops.recorder("EnvelopeNode", "-file", secondary_files["abs_accel"].as_posix(), "-timeSeries", 211, "-node", *acceleration_nodes, "-dof", secondary_dof, "accel")
            ops.recorder("EnvelopeNode", "-file", secondary_files["rel_accel"].as_posix(), "-node", *acceleration_nodes, "-dof", secondary_dof, "accel")
            ops.recorder("EnvelopeNode", "-file", secondary_files["abs_vel"].as_posix(), "-timeSeries", 212, "-node", *acceleration_nodes, "-dof", secondary_dof, "vel")
            ops.recorder("EnvelopeNode", "-file", secondary_files["rel_vel"].as_posix(), "-node", *acceleration_nodes, "-dof", secondary_dof, "vel")
            ops.recorder("Node", "-file", secondary_files["base_disp"].as_posix(), "-time", "-node", *self._base_nodes, "-dof", secondary_dof, "disp")
            ops.recorder("Node", "-file", secondary_files["floor_rotation_z"].as_posix(), "-time", "-node", *self._floor_nodes, "-dof", 6, "disp")
            if previous_recorder_setup is not None:
                previous_recorder_setup(tmp_dir)

        def _extract_secondary_response(model: GeneralModelWrapper, tmp_dir: Path) -> None:
            """从同一次分析的正交方向 recorder 提取 EDP，并恢复主方向属性。"""
            if previous_post_process is not None:
                previous_post_process(model, tmp_dir)
            max_relative_floor_rotation_z = self._relative_floor_response(secondary_files["floor_rotation_z"], residual=False)
            self.ResidualDrifts = self._relative_floor_response(tmp_dir / "disp.out", residual=True)
            self.MaxRelativeFloorRotationZ = max_relative_floor_rotation_z
            primary_response = self._capture_response()
            self._post_process(secondary_files["disp"], secondary_files["abs_accel"], secondary_files["rel_accel"], secondary_files["abs_vel"], secondary_files["rel_vel"], secondary_files["base_disp"])
            self.ResidualDrifts = self._relative_floor_response(secondary_files["disp"], residual=True)
            self.MaxRelativeFloorRotationZ = max_relative_floor_rotation_z
            secondary_response.update(self._capture_response())
            self._restore_response(primary_response)

        # 父类固定使用 Transformation 和 BandGeneral；三维模型统一替换为已验证的 Penalty 与 UmfPack。
        original_constraints = ops.constraints
        original_system = ops.system

        def _ida_constraints(handler: str, *args):
            if handler == "Transformation":
                return original_constraints("Penalty", self._analysis_config.penalty_factor, self._analysis_config.penalty_factor)
            return original_constraints(handler, *args)

        def _ida_system(system_name: str, *args):
            if system_name == "BandGeneral":
                return original_system("UmfPack")
            return original_system(system_name, *args)

        self.extra_recorder_setup = _add_secondary_excitation
        self.extra_post_process = _extract_secondary_response
        ops.constraints = _ida_constraints
        ops.system = _ida_system
        try:
            finished, current_time, total_time = super().DynamicAnalysis(record_file, scale_factor, ifprint, delta_t, animate, show_progress, **kwargs)
            primary_response = self._capture_response()
            responses = {"X": primary_response, "Y": secondary_response} if primary_dof == 1 else {"X": secondary_response, "Y": primary_response}
            response_cache_path.parent.mkdir(parents=True, exist_ok=True)
            response_cache_path.write_text(json.dumps({**responses, "finished": bool(finished), "tCurrent": float(current_time), "totalTime": float(total_time), "TotalWeight": float(self.TotalWeight)}), encoding="utf-8")
            return finished, current_time, total_time
        finally:
            self.extra_recorder_setup = previous_recorder_setup
            self.extra_post_process = previous_post_process
            ops.constraints = original_constraints
            ops.system = original_system

def _record_information_path(record_dir: Path) -> Path:
    """兼容新旧选波信息文件名；record_dir 为选波结果目录。"""
    standard_path = record_dir / "Info.mat"
    return standard_path if standard_path.exists() else record_dir / f"{record_dir.name}Info.mat"


def _load_record_information(record_dir: Path) -> tuple[int, np.ndarray, dict[str, object]]:
    """读取 MATLAB 选波结果中的记录数量、时间步长和 CMS 数据。

    参数：
        record_dir：包含 ``Info.mat`` 或旧式目录名加 ``Info.mat`` 的选波结果目录。
    """
    information = loadmat(_record_information_path(record_dir), squeeze_me=True)
    number_of_records = int(np.asarray(information["NumRec"]).item())
    record_information = np.asarray(information["RecInfoOpenSees"], dtype=float)
    return number_of_records, record_information, information


def _write_mdof_text_record(source_path: Path, target_path: Path, time_step_s: float, expected_point_count: int, info_path: Path) -> None:
    """把 MATLAB 单列主震记录转换为 MDOFModel 支持的时间—加速度文本格式。

    参数：
        source_path：原始单列 ``.dat`` 地震动文件。
        target_path：转换后的两列 ``.txt`` 文件。
        time_step_s：记录时间步长，单位 s。
        expected_point_count：``Info.mat`` 中记录的数据点数。
        info_path：提供时间步长的 ``Info.mat`` 路径，用于判断缓存是否过期。
    """
    newest_source_time = max(source_path.stat().st_mtime, info_path.stat().st_mtime)
    if target_path.exists() and target_path.stat().st_mtime >= newest_source_time:
        return
    acceleration_g = np.atleast_1d(np.loadtxt(source_path, dtype=float))
    if acceleration_g.size != expected_point_count:
        raise ValueError(f"{source_path.name} 数据点数为 {acceleration_g.size}，Info.mat 中为 {expected_point_count}")
    target_path.parent.mkdir(parents=True, exist_ok=True)
    time_s = np.arange(acceleration_g.size, dtype=float) * time_step_s
    np.savetxt(target_path, np.column_stack((time_s, acceleration_g)), fmt=("%.9e", "%.12e"))


def prepare_mainshock_record_pairs(record_dir: Path, converted_record_dir: Path, record_limit: int | None = None) -> list[tuple[str, str]]:
    """准备 MDOFModel 可读取的 H1/H2 主震记录对。

    参数：
        record_dir：包含 ``MS_H1_*.dat``、``MS_H2_*.dat`` 和 ``Info.mat`` 的目录。
        converted_record_dir：转换后的两列 ``.txt`` 文件目录。
        record_limit：需要使用的记录对数量；None 表示使用全部记录。
    """
    total_number_of_records, record_information, _ = _load_record_information(record_dir)
    number_of_records = total_number_of_records
    if record_limit is not None:
        number_of_records = min(number_of_records, int(record_limit))
    info_path = _record_information_path(record_dir)
    pairs: list[tuple[str, str]] = []
    for record_index in range(number_of_records):
        output_number = record_index + 1
        source_h1 = record_dir / f"MS_H1_{output_number}.dat"
        source_h2 = record_dir / f"MS_H2_{output_number}.dat"
        dt_h1 = float(record_information[record_index, 0])
        dt_h2 = float(record_information[record_index + total_number_of_records, 0])
        npts_h1 = int(round(record_information[record_index, 1]))
        npts_h2 = int(round(record_information[record_index + total_number_of_records, 1]))
        if not math.isclose(dt_h1, dt_h2, rel_tol=0.0, abs_tol=1.0e-12) or npts_h1 != npts_h2:
            raise ValueError(f"第 {output_number} 对 H1/H2 主震记录的时间步长或点数不一致")
        target_h1 = converted_record_dir / f"MS_H1_{output_number}.txt"
        target_h2 = converted_record_dir / f"MS_H2_{output_number}.txt"
        _write_mdof_text_record(source_h1, target_h1, dt_h1, npts_h1, info_path)
        _write_mdof_text_record(source_h2, target_h2, dt_h2, npts_h2, info_path)
        pairs.append((str(target_h1.with_suffix("").resolve()), str(target_h2.with_suffix("").resolve())))
    return pairs


def load_reference_cms_sa_g(record_dir: Path, conditioning_period_s: float) -> float:
    """从 ``Info.mat`` 读取选波目标 CMS 在指定周期的谱加速度。

    参数：
        record_dir：包含 MATLAB ``Info.mat`` 的选波结果目录。
        conditioning_period_s：锚定周期，单位 s。
    """
    _, _, information = _load_record_information(record_dir)
    periods = np.asarray(information["Tn_RS2"], dtype=float).reshape(-1)
    cms = np.asarray(information["CMSave"], dtype=float)
    matching_indices = np.flatnonzero(np.isclose(periods, conditioning_period_s, rtol=0.0, atol=1.0e-9))
    if matching_indices.size != 1:
        raise ValueError(f"Info.mat 中找不到唯一的 {conditioning_period_s:g} s 周期")
    return float(cms[0, matching_indices[0]])


def load_ida_intensity_levels(yield_spectral_acceleration_g: float, im_multipliers: tuple[float, ...]) -> tuple[float, ...]:
    """按结构屈服谱加速度 SAy 的倍率生成 IDA 强度级。

    参数：
        yield_spectral_acceleration_g：结构屈服谱加速度 SAy，单位 g。
        im_multipliers：相对于 SAy 的强度倍率。
    """
    if yield_spectral_acceleration_g <= 0.0:
        raise ValueError("yield_spectral_acceleration_g 必须大于 0")
    return tuple(yield_spectral_acceleration_g * multiplier for multiplier in im_multipliers)


def _build_ida_wrapper(config: IfcIdaConfig, macro_model: IfcAllWallsMacroModel, record_pairs: list[tuple[str, str]], axial_force_by_pier_N: dict[tuple[str, str], float] | None) -> IfcBidirectionalGeneralModelWrapper:
    """建立可由 MDOFModel 重复调用的三维建筑包装器。

    参数：
        config：IDA 与结构分析配置。
        macro_model：只解析一次的 IFC 全墙体宏观模型。
        record_pairs：H1/H2 主震记录路径对。
        axial_force_by_pier_N：可选的重力初始 pier 轴压力。
    """
    model_factory = _IfcModelFactory(config.structural_config, macro_model, axial_force_by_pier_N)
    model_factory()
    if model_factory.last_model is None:
        raise RuntimeError("无法建立 IDA 初始模型")
    model = model_factory.last_model
    storey_names = tuple(sorted(model.diaphragm_master_node_tags, key=lambda name: ops.nodeCoord(model.diaphragm_master_node_tags[name])[2]))
    floor_nodes = [model.diaphragm_master_node_tags[name] for name in storey_names]
    floor_elevations_mm = [float(ops.nodeCoord(node_tag)[2]) for node_tag in floor_nodes]
    base_elevation_mm = min(float(ops.nodeCoord(node_tag)[2]) for node_tag in model.base_node_tags)
    story_heights_mm = [floor_elevations_mm[0] - base_elevation_mm] + [upper - lower for lower, upper in zip(floor_elevations_mm[:-1], floor_elevations_mm[1:])]
    wrapper = IfcBidirectionalGeneralModelWrapper(
        config.structural_config,
        record_pairs,
        build_model_func=model_factory,
        floor_nodes=floor_nodes,
        story_heights=story_heights_mm,
        dof=1,
        base_nodes=[model.base_node_tags[0]],
        g_factor=config.structural_config.gravity_mm_s2,
    )
    wrapper.DampingRatio = config.damping_ratio
    wrapper.TmpDir = config.temp_dir / "opensees"
    model_factory.last_model = None
    return wrapper


def _compare_ida_intensity_levels(result: pd.DataFrame, intensity_levels_g: tuple[float, ...], record_count: int) -> tuple[tuple[float, ...], tuple[float, ...]]:
    """比较已有 CSV 与当前配置，返回缺失和多余的 IM 级。

    参数：
        result：已有 IDA 结果表。
        intensity_levels_g：当前目标谱加速度列表，单位 g。
        record_count：当前应分析的地震动对数量。

    返回：
        第一个元组为需要补算的 IM 级；第二个元组为已有结果中不属于当前配置的 IM 级。
    """
    if result.empty or "IM" not in result:
        return tuple(intensity_levels_g), ()
    observed_series = pd.to_numeric(result["IM"], errors="coerce").dropna()
    observed = tuple(sorted(float(value) for value in observed_series.unique()))
    expected = tuple(sorted(float(value) for value in intensity_levels_g))
    matches = lambda first, second: math.isclose(float(first), float(second), rel_tol=1.0e-9, abs_tol=1.0e-12)
    missing = tuple(level for level in expected if int(np.count_nonzero(np.isclose(observed_series.to_numpy(dtype=float), level, rtol=1.0e-9, atol=1.0e-12))) < record_count)
    unexpected = tuple(level for level in observed if not any(matches(level, expected_level) for expected_level in expected))
    return missing, unexpected


_IDA_NON_DYNAMIC_SWITCHES = ("run_monotonic_pushover_x", "run_monotonic_pushover_y", "run_cyclic_pushover_x", "run_cyclic_pushover_y", "output_pvd", "write_opensees_log")


def _ida_signature_inputs(config: IfcIdaConfig) -> dict:
    """生成可追溯的 IDA 输入快照，不包含静力执行和输出开关。

    参数：
        config：当前结构、地震动和动力分析配置。
    """
    structural = asdict(config.structural_config)
    for name in (*_IDA_NON_DYNAMIC_SWITCHES, "output_dir", "figure_output_dir", "number_of_modes"):
        structural.pop(name)
    return {"model_revision": DEFAULT_MODEL_REVISION, "ifc_sha256": hashlib.sha256(config.structural_config.ifc_path.read_bytes()).hexdigest(), "structural": structural, "maximum_wall_width_mm": DEFAULT_MAXIMUM_WALL_WIDTH_MM, "period_s": config.conditioning_period_s, "damping_ratio": config.damping_ratio, "time_step_s": config.analysis_time_step_s, "record_dir": str(config.record_dir.resolve()), "records": [(str(path), path.stat().st_mtime_ns) for path in sorted(config.record_dir.glob("MS_*.dat"))]}


def _ida_signature_metadata(config: IfcIdaConfig, old_metadata: dict | None = None) -> dict:
    """校验结果兼容性；旧指纹仅允许经过穷举核实的无关开关差异。

    参数：
        config：当前 IDA 配置。
        old_metadata：需复用的旧结果元数据；None 表示新计算。
    """
    inputs = _ida_signature_inputs(config)
    signature = hashlib.sha256(json.dumps(inputs, sort_keys=True, default=str).encode("utf-8")).hexdigest()
    metadata = {"analysis_signature": signature, "signature_version": 2, "signature_inputs": inputs}
    if old_metadata is None or old_metadata.get("analysis_signature") == signature:
        return metadata
    if old_metadata.get("signature_version") is None:
        # 保持旧算法的 repr 顺序，只有原始摘要完全匹配才认可历史结果。
        tail = (inputs["maximum_wall_width_mm"], inputs["period_s"], inputs["damping_ratio"], inputs["time_step_s"], inputs["record_dir"], inputs["records"])
        for values in product((False, True), repeat=len(_IDA_NON_DYNAMIC_SWITCHES)):
            switches = dict(zip(_IDA_NON_DYNAMIC_SWITCHES, values))
            previous = replace(config.structural_config, **switches)
            legacy_inputs = (inputs["model_revision"], inputs["ifc_sha256"], repr(previous), *tail)
            legacy_signature = hashlib.sha256(repr(legacy_inputs).encode("utf-8")).hexdigest()
            if legacy_signature == old_metadata.get("analysis_signature"):
                metadata["verified_legacy_signature"] = legacy_signature
                metadata["legacy_switch_differences"] = {name: value for name, value in switches.items() if value != getattr(config.structural_config, name)}
                return metadata
    raise RuntimeError("已有 IDA 结果与当前 IFC 或分析设置不一致。请保留旧结果后设置 FORCE_RECOMPUTE=True，或使用新的输出及临时目录。")


def _incremental_ida_csv_path(config: IfcIdaConfig, missing_levels_g: tuple[float, ...]) -> Path:
    """为一组待补算强度级生成稳定的临时断点文件路径。

    参数：
        config：当前 IDA 配置。
        missing_levels_g：本次需要补算的谱加速度级。
    """
    fingerprint = repr((missing_levels_g, _ida_signature_metadata(config)["analysis_signature"])).encode("utf-8")
    return config.temp_dir / f"ida_incremental_{hashlib.sha256(fingerprint).hexdigest()[:12]}.csv"


def _merge_incremental_ida_results(existing: pd.DataFrame, incremental: pd.DataFrame, output_csv: Path) -> pd.DataFrame:
    """按地震动对和 IM 合并新增结果，并覆盖写回主 IDA CSV。

    参数：
        existing：主 CSV 中已有结果。
        incremental：本次缺失强度级的计算结果。
        output_csv：合并后的主 IDA CSV 路径。
    """
    merged = pd.concat((existing, incremental), ignore_index=True)
    key_columns = [column for column in ("EQRecord_X", "EQRecord_Y", "EQRecord", "IM") if column in merged.columns]
    merged = merged.drop_duplicates(subset=key_columns, keep="last").sort_values(key_columns).reset_index(drop=True)
    merged.to_csv(output_csv, index=False, encoding="utf-8-sig")
    return merged


def _maximum_drift_percent(value: object) -> float:
    """把 MDOFModel 的楼层漂移数组转换为最大层间位移角百分数。

    参数：
        value：数组、列表或 CSV 中的字符串数组。
    """
    if isinstance(value, str):
        drift = np.fromstring(value.strip("[]").replace(",", " "), sep=" ")
    else:
        drift = np.asarray(value, dtype=float).reshape(-1)
    return 100.0 * float(np.max(np.abs(drift))) if drift.size else float("nan")


def plot_ifc_ida_results(result: pd.DataFrame | str | Path, path_stem: Path, *, period_s: float = IDA_CONDITIONING_PERIOD_S) -> tuple[Path, Path]:
    """分别绘制 X、Y 两向 IDA 曲线、跨记录中位数及 16%–84% 分位带。

    参数：
        result：MDOFModel 双向 IDA DataFrame 或 CSV 文件路径。
        path_stem：两个方向 PDF 共用的不带扩展名输出路径。
        period_s：谱加速度对应的周期，单位为秒。
    """
    ida_result = IDA_2D.read_IDA_csv(result) if isinstance(result, (str, Path)) else result.copy()
    # 合并 CSV 往返读写产生的浮点尾差，使同一强度级的全部记录共同参与分位数统计。
    ida_result["IM"] = pd.to_numeric(ida_result["IM"]).round(10)
    path_stem.parent.mkdir(parents=True, exist_ok=True)
    plt.rcParams.update({"font.family": "sans-serif", "font.sans-serif": ["Calibri", "Arial", "DejaVu Sans"], "font.size": 10, "axes.labelsize": 10, "xtick.labelsize": 10, "ytick.labelsize": 10, "axes.linewidth": 0.8})
    direction_settings = (("X", "MaxDrift_X", "Iffinish_X", "#839dd1"), ("Y", "MaxDrift_Y", "Iffinish_Y", "#7a70b5"))
    common_x_max = 0.0
    common_y_max = 0.0
    for _, drift_column, finish_column, _ in direction_settings:
        finish_mask = ida_result[finish_column].astype(str).str.lower().isin(("true", "1"))
        successful = ida_result.loc[finish_mask].copy()
        successful["maximum_drift_percent"] = successful[drift_column].map(_maximum_drift_percent)
        successful = successful[np.isfinite(successful["maximum_drift_percent"])]
        if not successful.empty:
            common_x_max = max(common_x_max, float(successful["maximum_drift_percent"].max()))
            common_y_max = max(common_y_max, float(successful["IM"].max()))
    output_paths: list[Path] = []
    for direction, drift_column, finish_column, color in direction_settings:
        figure, axis = plt.subplots(figsize=(7.5 / 2.54, 6.0 / 2.54))
        finish_mask = ida_result[finish_column].astype(str).str.lower().isin(("true", "1"))
        successful = ida_result.loc[finish_mask].copy()
        successful["maximum_drift_percent"] = successful[drift_column].map(_maximum_drift_percent)
        successful = successful[np.isfinite(successful["maximum_drift_percent"])]
        for _, record_rows in successful.groupby(["EQRecord_X", "EQRecord_Y"], sort=False):
            record_rows = record_rows.sort_values("IM")
            axis.plot(record_rows["maximum_drift_percent"], record_rows["IM"], color="#B8B8B8", linewidth=0.7, alpha=0.75, zorder=1)

        statistics = successful.groupby("IM")["maximum_drift_percent"].agg(median="median", lower=lambda values: values.quantile(0.16), upper=lambda values: values.quantile(0.84)).reset_index().sort_values("IM")
        axis.fill_betweenx(statistics["IM"], statistics["lower"], statistics["upper"], color=color, alpha=0.22, linewidth=0.0, label="16th–84th percentile", zorder=2)
        axis.plot(statistics["median"], statistics["IM"], color=color, linewidth=2.0, marker="o", markersize=3.5, label="Median", zorder=3)
        axis.set_xlabel("Maximum interstory drift ratio (%)")
        axis.set_ylabel(fr"$S_a({period_s:.3g}\,\mathrm{{s}})$ (g)")
        axis.set_xlim(0.0, common_x_max * 1.05)
        axis.set_ylim(0.0, common_y_max * 1.05)
        axis.grid(color="#D9D9D9", linewidth=0.5, alpha=0.7)
        for spine in axis.spines.values():
            spine.set_visible(True)
        axis.tick_params(direction="in", top=True, right=True)
        axis.legend(frameon=False, fontsize=10, loc="lower right")
        figure.tight_layout()
        direction_stem = path_stem.parent / f"{path_stem.name}_{direction.lower()}"
        pdf_path = direction_stem.with_suffix(".pdf")
        figure.savefig(pdf_path, bbox_inches="tight")
        plt.close(figure)
        output_paths.append(pdf_path)
    return tuple(output_paths)


def _parse_ida_array(value: object) -> np.ndarray:
    """把 IDA CSV 中字符串形式的数组转换为一维浮点数组。

    参数：
        value：列表、数组或字符串形式的列表。
    """
    if isinstance(value, str):
        return np.fromstring(value.strip("[]").replace(",", " "), sep=" ")
    return np.asarray(value, dtype=float).reshape(-1)


def _residual_drift_array(row: pd.Series, direction: str) -> np.ndarray:
    """读取逐层残余位移角，并兼容旧结果中以 mm 保存的数组。

    参数：
        row：设计强度下一条 IDA 工况。
        direction：响应方向，取 ``X`` 或 ``Y``。
    """
    values = _parse_ida_array(row[f"ResidualDrift_{direction}"])
    scalar_ratio = abs(float(row[f"ResDrift_{direction}"]))
    if scalar_ratio > 0.0 and float(np.max(np.abs(values))) / scalar_ratio > 10.0:
        geometry = extract_ifc_storey_geometry(IFC_PATH)
        values = values / np.asarray([top - bottom for bottom, top in geometry.values()])
    return np.abs(values)


def _step_coordinates(values: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """把逐层离散值转换为层高范围内保持常值的阶梯线。

    参数：
        values：按一层至顶层排列的逐层响应值。

    返回：
        阶梯线的横坐标和纵坐标；纵坐标在整数楼层边界处发生突变。
    """
    story_values = np.asarray(values, dtype=float).reshape(-1)
    return np.repeat(story_values, 2), np.repeat(np.arange(story_values.size + 1, dtype=float), 2)[1:-1]


def plot_design_level_edp(ida_csv: Path | None = None, design_im_g: float | None = None, path_stem: Path | None = None) -> tuple[Path, ...]:
    """分别绘制设计强度下双向逐层 PIDR、PFA 和 RIDR 阶梯分布子图，并复制到论文图片目录。

    参数：
        ida_csv：双向 IDA 结果 CSV；None 时使用 IDA 配置的 output_csv。
        design_im_g：目标谱加速度；None 时采用 Combined UHS 的 475 年谱值。
        path_stem：六张 PDF 共用的不带扩展名路径前缀；None 时使用 figures/single_building 下默认名。

    返回：
        按 Y 向 PIDR、PFA、RIDR 和 X 向 PIDR、PFA、RIDR 排列的六张 PDF 路径。
    """
    config = default_ida_config()
    ida_csv = config.output_csv if ida_csv is None else ida_csv
    design_im_g = DESIGN_SA_475_G if design_im_g is None else design_im_g
    if path_stem is None:
        path_stem = PROJECT_ROOT / "figures" / "single_building" / "building_original_design_level_engineering_demand_profiles"
    ida = pd.read_csv(ida_csv)
    available_im = ida["IM"].dropna().unique()
    selected_im = float(available_im[np.argmin(np.abs(available_im - design_im_g))])
    selected = ida.loc[np.isclose(ida["IM"], selected_im) & ida["Iffinish"].astype(str).str.lower().isin(("true", "1"))].copy()
    if selected.empty:
        raise ValueError(f"IDA 结果中没有 Sa={selected_im:g} g 的完整分析工况")

    plt.rcParams.update({"font.family": "Calibri", "font.size": 10.0, "axes.labelsize": 10.0, "xtick.labelsize": 10.0, "ytick.labelsize": 10.0, "legend.fontsize": 10.0, "axes.linewidth": 0.8})
    directions = (("Y", "#7A70B5"), ("X", "#4C78A8"))
    panels: list[tuple[str, str, str, str, np.ndarray]] = []
    for direction, color in directions:
        pidr = np.vstack(selected[f"MaxDrift_{direction}"].map(_parse_ida_array).to_list()) * 100.0
        pfa = np.vstack(selected[f"MaxAbsAccel_{direction}"].map(_parse_ida_array).to_list())[:, 1:4] / 9810.0
        ridr = np.vstack([_residual_drift_array(row, direction) for _, row in selected.iterrows()]) * 100.0
        panels.extend(((direction, "pidr", "PIDR (%)", color, pidr), (direction, "pfa", "PFA (g)", color, pfa), (direction, "ridr", "RIDR (%)", color, ridr)))

    valid_panels: list[tuple[str, str, str, str, np.ndarray]] = []
    for direction, metric, xlabel, color, values in panels:
        valid = values[np.all(np.isfinite(values), axis=1)]
        if valid.size == 0:
            raise ValueError(f"{direction} 向 {xlabel} 没有完整的逐层结果")
        valid_panels.append((direction, metric, xlabel, color, valid))

    # 同一响应指标的 X/Y 两方向采用完全相同的横坐标范围，便于子图间直接比较。
    common_upper_by_metric = {metric: max(1.0e-12, 1.05 * max(float(np.max(valid)) for _, panel_metric, _, _, valid in valid_panels if panel_metric == metric)) for metric in ("pidr", "pfa", "ridr")}
    legend_handles = (Line2D([0], [0], color="#B8B8B8", linewidth=0.7, label="Individual records"), Line2D([0], [0], color="#555555", linewidth=2.0, label="Median"), Patch(facecolor="#B8B8B8", alpha=0.35, edgecolor="none", label=r"16th--84th percentiles ($\pm1\sigma$)"))
    path_stem.parent.mkdir(parents=True, exist_ok=True)
    pdf_paths: list[Path] = []
    for direction, metric, xlabel, color, valid in valid_panels:
        figure, axis = plt.subplots(figsize=(5.4 / 2.54, 5.4 / 2.54))
        for record_values in valid:
            record_x, record_y = _step_coordinates(record_values)
            axis.plot(record_x, record_y, color="#B8B8B8", linewidth=0.45, alpha=0.70, zorder=1)
        median = np.median(valid, axis=0)
        lower = np.quantile(valid, 0.158655, axis=0)
        upper = np.quantile(valid, 0.841345, axis=0)
        median_x, step_y = _step_coordinates(median)
        lower_x, _ = _step_coordinates(lower)
        upper_x, _ = _step_coordinates(upper)
        axis.fill_betweenx(step_y, lower_x, upper_x, color=color, alpha=0.22, linewidth=0.0, zorder=2)
        axis.plot(median_x, step_y, color=color, linewidth=2.0, zorder=3)
        axis.set_xlabel(xlabel)
        axis.set_ylabel("Story")
        axis.set_xlim(0.0, common_upper_by_metric[metric])
        axis.set_ylim(0.0, 3.0)
        axis.set_yticks((0.0, 1.0, 2.0, 3.0))
        axis.grid(axis="x", color="#D9D9D9", linewidth=0.5, alpha=0.7)
        for spine in axis.spines.values():
            spine.set_visible(True)
            spine.set_linewidth(0.8)
        axis.tick_params(axis="both", which="both", direction="in", top=True, right=True)
        figure.tight_layout()
        pdf_path = path_stem.with_name(f"{path_stem.name}_{metric}_{direction.lower()}").with_suffix(".pdf")
        figure.savefig(pdf_path, bbox_inches="tight", pad_inches=0.03)
        plt.close(figure)
        pdf_paths.append(pdf_path)
    # 原结构图例单独输出，与论文的共用图例分开保存。
    legend_figure = plt.figure(figsize=(14.0 / 2.54, 0.9 / 2.54))
    legend_figure.legend(handles=legend_handles, loc="center", ncol=3, frameon=False)
    legend_path = path_stem.with_name(f"{path_stem.name}_legend").with_suffix(".pdf")
    legend_figure.savefig(legend_path, bbox_inches="tight", pad_inches=0.01, transparent=True)
    plt.close(legend_figure)
    print(f"设计强度 EDP 图目标 Sa={design_im_g:.4f} g，采用最近的 IDA 强度级 Sa={selected_im:.4f} g，共 {len(selected)} 条完整双向记录。")
    return tuple(pdf_paths)


def run_ifc_ida(config: IfcIdaConfig, force_recompute: bool = False) -> pd.DataFrame:
    """运行三维单体建筑双向 IDA，并保存可断点续算的 CSV。

    参数：
        config：IDA、结构、地震动和输出配置。
        force_recompute：是否忽略已有 CSV、清除旧双向时程结果缓存并从头重算。
    """
    config.output_csv.parent.mkdir(parents=True, exist_ok=True)
    config.temp_dir.mkdir(parents=True, exist_ok=True)
    record_pairs = prepare_mainshock_record_pairs(config.record_dir, config.converted_record_dir, config.record_limit)
    reference_cms_sa_g = load_reference_cms_sa_g(config.record_dir, config.conditioning_period_s)
    intensity_levels_g = load_ida_intensity_levels(config.yield_spectral_acceleration_g, config.im_multipliers)

    # 强制重算只在本次运行开始时清除旧响应；本次新缓存仍供 X、Y 两方向共享。
    if force_recompute:
        response_cache_dir = config.temp_dir / "opensees" / "bidirectional_cache"
        cached_responses = tuple(response_cache_dir.glob("*.json"))
        for cache_path in cached_responses:
            cache_path.unlink()
        print(f"强制重算：已清除 {len(cached_responses)} 个旧双向时程结果缓存")

    structural = config.structural_config
    # 指纹不包含强度级列表，新增倍率仍可增量续算；更换模型或动力设置则禁止混用旧结果。
    old_metadata = None
    if config.output_csv.exists() and not force_recompute:
        old_metadata = json.loads(config.metadata_json.read_text(encoding="utf-8")) if config.metadata_json.exists() else {}
    signature_metadata = _ida_signature_metadata(config, old_metadata)
    if "verified_legacy_signature" in signature_metadata:
        print(f"旧 IDA 指纹验证通过，仅静力/输出开关不同：{signature_metadata['legacy_switch_differences']}；保留已有结果")
    existing_result = pd.DataFrame()
    levels_to_analyze_g = intensity_levels_g
    analysis_output_csv = config.output_csv
    restart = force_recompute
    merge_incremental_result = False
    if config.output_csv.exists() and not force_recompute:
        existing_result = pd.read_csv(config.output_csv)
        missing_levels_g, unexpected_levels_g = _compare_ida_intensity_levels(existing_result, intensity_levels_g, len(record_pairs))
        if unexpected_levels_g:
            restart = True
            print(f"已有 IDA 结果包含当前配置之外的强度级 {unexpected_levels_g}，将从头重算")
        elif missing_levels_g:
            levels_to_analyze_g = missing_levels_g
            analysis_output_csv = _incremental_ida_csv_path(config, missing_levels_g)
            merge_incremental_result = True
            print(f"已有 IDA 结果保留不变；本次只补算 {len(missing_levels_g)} 个缺失强度级：{', '.join(f'{value:.7g} g' for value in missing_levels_g)}")
        else:
            levels_to_analyze_g = ()
            print("当前全部地震动对和强度级均已有结果，跳过 IDA 时程计算")

    if levels_to_analyze_g:
        # 计算前保存指纹，意外中断后仍可校验并续算已经落盘的工况。
        config.metadata_json.write_text(json.dumps({**(old_metadata or {}), **signature_metadata}, ensure_ascii=False, indent=2, default=str), encoding="utf-8")
        print("提取 IFC 墙轴和洞口；后续每个待计算 IDA 工况复用该宏观几何")
        macro_model = build_ifc_all_walls_layouts(structural.ifc_path)
        axial_force_by_pier_N: dict[tuple[str, str], float] | None = None
        if structural.initialize_pier_capacity_from_gravity:
            initial_model = build_analysis_model(structural, macro_model=macro_model, for_print_model_json=False)
            gravity_result = run_gravity_analysis(initial_model, structural, pattern_tag=90, verbose=False)
            if gravity_result.return_code != 0:
                raise RuntimeError("用于确定 pier 初始轴力的重力预分析未收敛")
            gravity_axial_forces_N = extract_gravity_pier_axial_forces_N(initial_model)
            axial_force_by_pier_N = distribute_pier_axial_forces_with_uniform_storey_stress(initial_model, gravity_axial_forces_N)

        wrapper = _build_ida_wrapper(config, macro_model, record_pairs, axial_force_by_pier_N)
        ida = IDA_2D.IDAAnalysis(wrapper)
        print(f"开始双向 IDA：{len(record_pairs)} 对主震 × {len(levels_to_analyze_g)} 个待计算强度级；Sa = {', '.join(f'{value:.7g} g' for value in levels_to_analyze_g)}")
        analyzed_result = ida.Analyze(
            IM_list=list(levels_to_analyze_g),
            period=config.conditioning_period_s,
            records=record_pairs,
            DeltaT=config.analysis_time_step_s,
            NumPool=config.num_processes,
            ExtraEDP={"ResidualDrift": "ResidualDrifts", "MaxRelativeFloorRotationZ": "MaxRelativeFloorRotationZ"},
            output_csv=analysis_output_csv,
            restart=restart,
        )
        result = _merge_incremental_ida_results(existing_result, analyzed_result, config.output_csv) if merge_incremental_result else analyzed_result
    else:
        result = existing_result

    metadata = {
        **signature_metadata,
        "ifc_path": str(structural.ifc_path),
        "record_dir": str(config.record_dir),
        "record_pair_count": len(record_pairs),
        "conditioning_period_s": config.conditioning_period_s,
        "yield_spectral_acceleration_g": config.yield_spectral_acceleration_g,
        "reference_cms_sa_g": reference_cms_sa_g,
        "design_sa_475_g": DESIGN_SA_475_G,
        "im_multipliers": list(config.im_multipliers),
        "im_levels_g": list(intensity_levels_g),
        "incremental_levels_computed_g": list(levels_to_analyze_g),
        "damping_ratio": config.damping_ratio,
        "analysis_time_step_s": config.analysis_time_step_s,
        "pier_initial_axial_force_distribution": "各层总轴压力按 pier 截面面积分配，同层平均压应力相同",
        "residual_drift_definition": "各层末段时程平均残余层间位移角的绝对值",
        "relative_floor_rotation_definition": "各楼层 RZ 相对下层 RZ 的时程最大绝对值，单位 rad",
        "simultaneous_bidirectional_input": True,
        "component_assignment": "MS_H1 -> X, MS_H2 -> Y",
    }
    config.metadata_json.write_text(json.dumps(metadata, ensure_ascii=False, indent=2, default=str), encoding="utf-8")
    ida_figure_paths = plot_ifc_ida_results(result, config.figure_path_stem)
    edp_pdf_paths = plot_design_level_edp(config.output_csv)
    print(f"IDA 结果：{config.output_csv}")
    print(f"分析元数据：{config.metadata_json}")
    print(f"IDA 曲线：{', '.join(str(path) for path in ida_figure_paths)}")
    print(f"设计强度 EDP 子图：{', '.join(str(path) for path in edp_pdf_paths)}")
    return result


def main() -> None:
    """使用全部 30 对 Massawa 主震记录执行可断点续算的双向 IDA。"""
    run_ifc_ida(default_ida_config(), force_recompute=FORCE_RECOMPUTE)


if __name__ == "__main__":
    main()


__all__ = ["IfcBidirectionalGeneralModelWrapper", "IfcIdaConfig", "default_ida_config", "load_ida_intensity_levels", "load_reference_cms_sa_g", "plot_design_level_edp", "plot_ifc_ida_results", "prepare_mainshock_record_pairs", "run_ifc_ida"]
