"""在475年地震水准下分析当前 RC 加固模型，比较加固前后的楼层需求分布。

流程：修改顶部设置 → 原砌体初始轴力 → 激活RC → 新周期处UHS调幅 → 原wrapper/IDAAnalysis并行双向时程 → 六张需求图和共用图例。
输入：与 ifc_retrofit_analysis 相同的 IFC、配筋和材料；原30组主震；Combined UHS；已有原结构0.3g双向IDA结果。
输出：独立 results/single_building/bim/ifc_retrofit_dynamic_analysis 下的双向IDA断点CSV、模态/调幅元数据及需求汇总；临时时程在tmp同名目录。
绘图：按 Y、X 方向分别比较 PIDR、PFA、RIDR 的单条响应、中值和分位带，按正文引用同步 PDF。
假定：楼板绕Z轴自由；H1→X、H2→Y，共同调幅；5%阻尼；沿用原IDA末段均值的RIDR定义，默认不追加自由振动段。
输入实现：当前质量全部集中在节点，采用Plain/Path施加-m·ag等价惯性荷载，避免UniformExcitation访问SFI的1自由度内部节点。
缓存：按模型/分析签名隔离，IDAAnalysis逐记录保存CSV；跳过成功记录、重试失败记录，不修改原IDA或静力结果。
单位：N、mm、tonne、s；输入加速度为g，输出PFA为g、PIDR/RIDR为无量纲，绘图位移角为百分数。
"""

from __future__ import annotations

import ast
import hashlib
import json
from single_building.paper_figures import sync_paper_pdf
from matplotlib.lines import Line2D
from matplotlib.patches import Patch
import sys
import time
from dataclasses import asdict, dataclass, replace
from pathlib import Path

import eqsig
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import openseespy.opensees as ops
import pandas as pd
from scipy.io import loadmat
from MDOFModel.analysis import IDA_2D
from MDOFModel.models.GeneralModelWrapper import GeneralModelWrapper

from single_building import ifc_ida_analysis as ida
from single_building import ifc_pushover_analysis as base
from single_building.ifc_auto_builder import build_ifc_all_walls_layouts
from retrofit import ifc_retrofit_analysis as retrofit


# ============================== 用户设置区 ==============================
PROJECT_ROOT = base.PROJECT_ROOT
IFC_PATH = retrofit.IFC_PATH  # 加固几何、厚度、配筋和材料沿用 ifc_retrofit_analysis 顶部设置。
RECORD_DIR = PROJECT_ROOT / "data" / "Record Selection for Massawa - period adjusted" / "Record_Massawa"  # 加固分析使用按 0.3 s 筛选的记录。
PSHA_MAT = PROJECT_ROOT / "data/Record Selection for Massawa - period adjusted/Massawa_CY14_BSSA_Akkar_Normal_Vs300.mat"
ORIGINAL_IDA_CSV = ida.OUTPUT_CSV  # 原结构采用按 0.4 s 筛选的 IDA 结果。
ORIGINAL_IM_G = ida.DESIGN_SA_475_G  # 精确定位新 IDA 的 475 年强度级。
RETURN_PERIOD_YEARS = 475
OUTPUT_DIR = PROJECT_ROOT / "results/single_building/bim/ifc_retrofit_dynamic_analysis"
TEMP_DIR = PROJECT_ROOT / "tmp/single_building/bim/ifc_retrofit_dynamic_analysis"
FIGURE_DIR = PROJECT_ROOT / "figures/single_building"
PAPER_FIGURE_DIR = PROJECT_ROOT / "论文/latex source files/figures"
FORCE_RECOMPUTE = False  # True：重新计算当前签名下全部选中记录；原IDA不受影响。
PLOT_ONLY = False  # True：只读取本脚本已有汇总结果绘图，不建立结构模型。
RECORD_LIMIT = None  # None：全部30组；可改为1先试算，但不能把1组统计当成30组结果。
DAMPING_RATIO = 0.05  # 结构Rayleigh阻尼。
SPECTRAL_DAMPING_RATIO = 0.05  # 调幅弹性谱与已有5%阻尼UHS一致，不随结构阻尼设置改变。
ANALYSIS_TIME_STEP_S = ida.IDA_ANALYSIS_TIME_STEP_S  # 动力积分、分步及算法切换直接复用原wrapper。
NUM_PROCESSES = ida.IDA_NUM_PROCESSES  # 默认8进程；1为串行排错，求解方法不变。
MAXIMUM_ITERATIONS = retrofit.MAXIMUM_ITERATIONS  # 仅用于两阶段重力。
DISPLACEMENT_TOLERANCE_MM = retrofit.CONVERGENCE_TOLERANCE_MM  # 仅重力阶段；动力准则沿用原wrapper。
PENALTY_FACTOR = retrofit.PENALTY_FACTOR


def _write_json(path: Path, data: dict) -> None:
    """以临时文件替换方式保存结果，避免中断留下半个JSON。

    参数：path：目标文件；data：可序列化的分析或需求数据。
    """
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(".tmp")
    temporary.write_text(json.dumps(data, ensure_ascii=False, indent=2, allow_nan=False), encoding="utf-8")
    temporary.replace(path)


def _file_hash(path: Path) -> str:
    """分块计算文件指纹，不把大型IFC一次读入内存。

    参数：path：需要核对内容的输入文件。
    """
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def target_sa_g(period_s: float, mat_path: Path = PSHA_MAT) -> float:
    """读取Combined 475年UHS，在加固后一阶周期处进行log-log谱插值，不外推。

    参数：period_s：加固后一阶周期，秒；mat_path：已有PSHA结果MAT文件。
    """
    data = loadmat(mat_path, variable_names=["T", "prob_level", "PSA_fractile_CDF_combined"], simplify_cells=True)
    periods = np.asarray(data["T"], dtype=float)
    row = np.flatnonzero(np.isclose(data["prob_level"], RETURN_PERIOD_YEARS)).item()
    spectrum = np.asarray(data["PSA_fractile_CDF_combined"], dtype=float)[row]
    selected = periods > 0
    if not periods[selected].min() <= period_s <= periods.max():
        raise ValueError("加固后周期超出已有UHS谱周期范围，不能直接外推")
    return float(np.exp(np.interp(np.log(period_s), np.log(periods[selected]), np.log(spectrum[selected]))))


def pair_scale_factor(pair: tuple[str, str], period_s: float, target_g: float) -> tuple[float, tuple[float, float]]:
    """按新周期处两分量Sa的几何均值计算共同调幅系数，保留H1/H2比例。

    参数：pair：两份带时间列记录的不带扩展名路径；period_s：新的一阶周期；target_g：该周期475年目标Sa，g。
    """
    spectral = []
    for stem in pair:
        values = np.loadtxt(stem + ".txt", ndmin=2)
        dt = float(values[1, 0] - values[0, 0])
        signal = eqsig.AccSignal(values[:, 1], dt)
        signal.generate_response_spectrum(response_times=np.array([period_s]), xi=SPECTRAL_DAMPING_RATIO)
        spectral.append(float(signal.s_a[0]))  # 输入为g，线性谱计算的输出也为g。
    if min(spectral) <= 0:
        raise ValueError("输入记录在目标周期处的谱加速度必须为正")
    return float(target_g / np.sqrt(np.prod(spectral))), tuple(spectral)


def _make_config(output_dir: Path | None = None) -> base.IfcAnalysisConfig:
    """沿用原砌体质量及加固静力参数，关闭 PVD 和静力方向转动约束。

    output_dir：本次分析的结果目录，None 使用单烈度分析目录。
    """
    config = base.default_analysis_config()
    if IFC_PATH != config.ifc_path:
        raise ValueError("请先统一原建筑和加固模块的IFC_PATH，再进行动力分析")
    return replace(config, output_dir=output_dir or OUTPUT_DIR, output_pvd=False, constraint_handler="Penalty", penalty_factor=PENALTY_FACTOR, displacement_convergence_tolerance_mm=DISPLACEMENT_TOLERANCE_MM, convergence_max_iterations=MAXIMUM_ITERATIONS, restrain_pushover_diaphragm_rotation=False)


def _build_gravity_model(config, macro, segments, axial):
    """先加载原建筑重力，再零应力激活加固墙并施加新增自重；楼板RZ自由。

    参数：config：建筑配置；macro：原砌体几何；segments：加固墙段；axial：原砌体初始轴力映射。
    """
    model = base.build_analysis_model(config, axial, macro_model=macro, for_print_model_json=False, fix_diaphragm_vertical_rotation=False)
    gravity = base.run_gravity_analysis(model, config, pattern_tag=100, verbose=False)
    if gravity.return_code != 0:
        raise RuntimeError("原建筑重力失败，停止动力分析")
    records = retrofit.activate_rc_overlays(model, segments)
    minimum_z = min(ops.nodeCoord(n)[2] for n in model.base_node_tags)
    rc_base = {n for record in records for n in record["bottom_nodes"] if abs(ops.nodeCoord(n)[2] - minimum_z) <= retrofit.GEOMETRY_TOLERANCE_MM}
    model = replace(model, base_node_tags=tuple(sorted(set(model.base_node_tags) | rc_base)))
    weight = retrofit._apply_overlay_weight(model, config, records)
    total = gravity.applied_weight_N + weight["added_weight_N"]
    if abs(weight["total_base_reaction_N"] - total) / total > 0.01:
        raise RuntimeError("加固后重力反力不平衡超过1%，停止动力分析")
    return model


def _modal_periods() -> np.ndarray:
    """计算重力平衡状态前三阶周期；不固定楼板绕Z轴转动。"""
    ops.wipeAnalysis()
    ops.constraints("Penalty", PENALTY_FACTOR, PENALTY_FACTOR)
    ops.numberer("RCM")
    ops.system("UmfPack")
    eigenvalues = np.asarray(ops.eigen("-genBandArpack", 3), dtype=float)
    if not np.all(np.isfinite(eigenvalues) & (eigenvalues > 0)):
        raise RuntimeError("加固模型出现非正或非有限特征值，请先检查模型")
    return 2 * np.pi / np.sqrt(eigenvalues)


def _analysis_signature(config) -> str:
    """生成数值模型签名；字号、绘图开关和选取记录数不使其他已完成记录失效。

    参数：config：完整的建筑物理和重力配置。
    """
    # 排除纯后处理；其余本模块数值代码和被调用的建模模块均纳入校验。
    tree = ast.parse(Path(__file__).read_text(encoding="utf-8"))
    excluded = {"plot_comparison", "comparison_medians", "main", "_analysis_signature"}
    ignored = {"FORCE_RECOMPUTE", "PLOT_ONLY", "RECORD_LIMIT", "FIGURE_DIR", "PAPER_FIGURE_DIR", "ORIGINAL_IDA_CSV", "ORIGINAL_IM_G", "NUM_PROCESSES"}
    tree.body = [n for n in tree.body if not (isinstance(n, ast.FunctionDef) and n.name in excluded) and not (isinstance(n, ast.Assign) and any(isinstance(t, ast.Name) and (t.id in ignored or t.id.startswith("PLOT_")) for t in n.targets))]
    source_names = ("ifc_auto_builder.py", "ifc_pushover_analysis.py", "wall_auto_builder.py", "component_builder.py", "rinaldin_spring_parameters.py", "ifc_ida_analysis.py")
    sources = [Path(retrofit.__file__), *(Path(base.__file__).with_name(name) for name in source_names)]
    settings = asdict(config)
    for key in ("output_dir", "figure_output_dir", "output_pvd", "write_opensees_log"):
        settings.pop(key, None)
    solver_binary = Path(sys.modules[ops.analyze.__module__].__file__)
    # 与原IDA的记录转换使用同一定位规则，兼容Info.mat和Record_MassawaInfo.mat。
    info_path = ida._record_information_path(RECORD_DIR)
    inputs = {"config": settings, "ifc": _file_hash(IFC_PATH), "psha": _file_hash(PSHA_MAT), "record_info": _file_hash(info_path), "solver": ops.version(), "solver_binary": _file_hash(solver_binary), "sources": {path.name: _file_hash(path) for path in sources}, "dynamic_source": ast.dump(tree)}
    inputs["mdof_sources"] = {"wrapper": _file_hash(Path(sys.modules[GeneralModelWrapper.__module__].__file__)), "ida": _file_hash(Path(IDA_2D.__file__))}
    return hashlib.sha256(json.dumps(inputs, sort_keys=True, default=str).encode()).hexdigest()




def _apply_nodal_ground_excitation(tag: int, dof: int, series_tag: int | None = None) -> float:
    """对当前集中节点质量模型施加等价地震惯性荷载，不向SFI内部节点写全局方向。

    参数：
        tag：已定义的正号地面加速度Path编号，同时作为Plain荷载模式编号。
        dof：全局水平输入方向，1为X、2为Y。
        series_tag：地面加速度Path编号；None表示与模式tag一致。
    返回：该方向已加载的集中质量，tonne。
    限制：当前砌体/RC质量均通过ops.mass赋值、SFI未指定Density；不适用于另加单元分布质量的模型。
    """
    ops.pattern("Plain", tag, tag if series_tag is None else series_tag)
    loaded_mass = 0.0
    for node in ops.getNodeTags():
        mass = ops.nodeMass(node)
        # SFI的单自由度内部节点表示面板横向变形，不是全局X位移，也没有集中质量。
        if len(mass) != 6 or mass[dof - 1] == 0:
            continue
        loads = [0.0] * 6
        loads[dof - 1] = -float(mass[dof - 1])
        ops.load(node, *loads)
        loaded_mass += float(mass[dof - 1])
    if loaded_mass <= 0:
        raise ValueError(f"方向{dof}未找到正的集中质量，不能施加地震惯性荷载")
    return loaded_mass


@dataclass
class _RetrofitModelFactory:
    """可由Windows子进程序列化的工厂，每次重建时完成两阶段重力。

    参数：config：建筑配置；macro：砌体几何；segments：加固墙段；axial：砌体初始轴力；last_model：当前模型索引；total_weight_N：当前总重量。
    """

    config: base.IfcAnalysisConfig
    macro: object
    segments: tuple
    axial: dict | None
    last_model: object = None
    total_weight_N: float = 0.0

    def __call__(self) -> None:
        """原砌体重力→零应力激活RC→新增自重；楼板RZ自由。"""
        self.last_model = _build_gravity_model(self.config, self.macro, self.segments, self.axial)
        self.total_weight_N = float(sum(ops.nodeReaction(n, 3) for n in self.last_model.base_node_tags))


class RetrofitBidirectionalGeneralModelWrapper(ida.IfcBidirectionalGeneralModelWrapper):
    """继承原三维双向wrapper，只适配分阶段重力和SFI惯性荷载，不另写积分循环。"""

    def _auto_apply_gravity(self) -> None:
        """工厂已完成重力，不重复施加；向父类提供总重量，清理静力分析器。"""
        self.TotalWeight = self.build_model_func.total_weight_N
        ops.wipeAnalysis()

    def DynamicAnalysis(self, record_file: str, scale_factor: float, ifprint: bool = False, delta_t="AsInRecord", animate: bool = False, show_progress: bool = False, **kwargs):
        """调用原wrapper的完整双向分析，仅临时替换地震输入并保证退出时恢复API。

        参数：
            record_file：当前方向不带扩展名的记录路径。
            scale_factor：IDAAnalysis按新周期几何平均Sa计算的共同调幅系数。
            ifprint：是否显示模态信息。
            delta_t：原IDA的积分步长。
            animate：父类动画开关，批量时保持False。
            show_progress：单次时程进度，并行时通常关闭。
            kwargs：传给原wrapper的其余参数。
        """
        key = self._record_key(record_file)
        cache = self._response_cache_path(key, self._paired_record_by_path[key], scale_factor)
        # 新一轮X请求允许重试失败记录；同次Y请求仍复用双向缓存，避免重复求解。
        if self._record_dof_by_path[key] == 1 and cache.exists() and not json.loads(cache.read_text(encoding="utf-8"))["finished"]:
            cache.unlink()
        original_pattern = ops.pattern

        def compatible_pattern(pattern_type, tag, *args):
            """转换父类的一致激励，其余模式原样传递。

            参数：pattern_type：模式类型；tag：模式编号；args：父类命令的方向、时程编号。
            """
            if pattern_type == "UniformExcitation":
                return _apply_nodal_ground_excitation(tag, int(args[0]), int(args[args.index("-accel") + 1]))
            return original_pattern(pattern_type, tag, *args)

        ops.pattern = compatible_pattern
        try:
            return super().DynamicAnalysis(record_file, scale_factor, ifprint, delta_t, animate, show_progress, **kwargs)
        finally:
            ops.pattern = original_pattern


def _build_retrofit_wrapper(config, factory, model, pairs, temp_dir: Path):
    """按原IDA接口建立加固wrapper；工厂和配置可传给子进程。

    参数：config：建筑配置；factory：分阶段重力工厂；model：已建立模型；pairs：双向记录对；temp_dir：独立临时目录。
    """
    floors = sorted(model.diaphragm_master_node_tags.values(), key=lambda n: ops.nodeCoord(n)[2])
    base_z = min(ops.nodeCoord(n)[2] for n in model.base_node_tags)
    heights = np.diff([base_z] + [ops.nodeCoord(n)[2] for n in floors]).tolist()
    wrapper = RetrofitBidirectionalGeneralModelWrapper(config, pairs, build_model_func=factory, floor_nodes=floors, story_heights=heights, dof=1, base_nodes=[model.base_node_tags[0]], g_factor=config.gravity_mm_s2)
    wrapper.DampingRatio = DAMPING_RATIO
    wrapper.TmpDir = temp_dir / "opensees"
    factory.last_model = None
    return wrapper


def _filter_checkpoint(checkpoint: Path, pairs: list[tuple[str, str]], fingerprints: dict | None, intensity_levels: tuple[float, ...] = (), *, retry_failed: bool = True) -> None:
    """校验记录内容和烈度级，避免库按行数误把一对记录判定为已完成。

    checkpoint：IDA 断点结果路径。
    pairs：本次选中的双向记录对。
    fingerprints：各记录对的当前内容指纹；None 时按记录名和烈度校验，兼容不同系统路径。
    intensity_levels：本次要求的烈度级，传空时只检查记录和成功状态。
    retry_failed：是否把已记录的未收敛工况移出断点以便重试。
    """
    manifest = checkpoint.with_suffix(".records.json")
    previous = json.loads(manifest.read_text(encoding="utf-8")) if fingerprints is not None and manifest.exists() else {}
    if checkpoint.exists():
        data = pd.read_csv(checkpoint, float_precision="round_trip") if fingerprints is None else IDA_2D.read_IDA_csv(checkpoint)
        if fingerprints is None:
            # CSV 从另一台机器取回时，将记录名对应到本次转换后的本地路径。
            def record_name(path: str) -> str:
                """path：CSV 中的 Windows 或 Linux 记录路径，返回末段记录名。"""
                return str(path).replace("\\", "/").rsplit("/", 1)[-1]

            local_paths = {record_name(path): path for pair in pairs for path in pair}
            for column in ("EQRecord_X", "EQRecord_Y"):
                data[column] = data[column].map(record_name).map(local_paths)
            data = data[data["Iffinish"].astype(str).str.lower().isin(("true", "false"))]
        valid = set(pairs)
        mask = [(not retry_failed or str(row.Iffinish).lower() == "true") and (row.EQRecord_X, row.EQRecord_Y) in valid and (fingerprints is None or previous.get(row.EQRecord_X) == fingerprints.get(row.EQRecord_X)) for _, row in data.iterrows()]
        data = data.loc[mask]
        if intensity_levels:
            keys = ["EQRecord_X", "EQRecord_Y"]
            levels = np.round(intensity_levels, 10)
            if fingerprints is None:
                # 库按 IM 精确匹配。用当前目标值作键，实际计算烈度单独保存。
                actual_sa = data["ActualSa_g"].fillna(data["IM"]) if "ActualSa_g" in data else data["IM"]
                matches = np.isclose(actual_sa.to_numpy()[:, None], intensity_levels, rtol=1e-5, atol=0.0)
                data = data.assign(_im_key=np.where(matches.sum(axis=1) == 1, matches.argmax(axis=1), -1))
                data = data.loc[data["_im_key"] >= 0].copy()
                data["ActualSa_g"] = actual_sa.loc[data.index]
                data["IM"] = np.asarray(intensity_levels)[data["_im_key"].to_numpy()]
            else:
                data = data.assign(_im_key=data["IM"].round(10))
                data = data[data["_im_key"].isin(levels)]
            data = data.drop_duplicates(keys + ["_im_key"], keep="last")
            if fingerprints is not None:
                data = data[data.groupby(keys)["_im_key"].transform("size").eq(len(levels))]
            data = data.drop(columns="_im_key")
        temporary = checkpoint.with_suffix(".tmp")
        data.to_csv(temporary, index=False)
        temporary.replace(checkpoint)
    if fingerprints is not None:
        _write_json(manifest, fingerprints)


def _demand_rows(result: pd.DataFrame, period_s: float) -> list[dict]:
    """将原IDA双向结果转为现有需求对比图接口；失败工况RIDR留空。

    参数：result：IDAAnalysis结果表；period_s：本次调幅周期。
    """
    rows = []
    for _, source in result.iterrows():
        finished = str(source.Iffinish).lower() == "true"
        row = {"record_id": int(Path(source.EQRecord_X).stem.rsplit("_", 1)[-1]), "finished": finished, "time_s": float(min(source.tCurrent_X, source.tCurrent_Y)), "duration_s": float(source.TotalTime), "target_Sa_g": float(source.IM), "period_s": period_s}
        for direction in ("X", "Y"):
            row[f"PIDR_{direction}"] = ida._parse_ida_array(source[f"MaxDrift_{direction}"]).tolist()
            row[f"PFA_{direction}"] = (ida._parse_ida_array(source[f"MaxAbsAccel_{direction}"])[1:] / base.GRAVITY_MM_S2).tolist()
            row[f"RIDR_{direction}"] = np.abs(ida._parse_ida_array(source[f"ResidualDrift_{direction}"])).tolist() if finished else None
        rows.append(row)
    return rows


def _comparison_samples(rows: list[dict], original_csv: Path) -> tuple[dict, dict]:
    """统一筛选绘图和中值汇总所使用的逐层响应，保持位移角无量纲、加速度为 g。

    rows：加固结构 475 年动力需求记录。
    original_csv：原结构双向 IDA 结果。
    """
    original = pd.read_csv(original_csv)
    original = original[np.isclose(original.IM, ORIGINAL_IM_G, rtol=0, atol=1.0e-8)].copy()
    if original.empty:
        raise ValueError(f"原IDA中没有{ORIGINAL_IM_G}g工况，请先补算，不能自动使用邻近强度")
    original = original[original.Iffinish.astype(str).str.lower().isin(("true", "1"))]
    if original.empty:
        raise ValueError("原结构的 475 年参考强度级没有完成工况")
    if original.EQRecord_X.duplicated().any():
        raise ValueError("原IDA同一强度含重复记录，请先确认结果来源")
    completed_retrofit = [row for row in rows if row["finished"]]
    if not completed_retrofit:
        raise ValueError("没有完成的加固工况，无法计算加固结构的残余需求中值")
    # 两批记录独立统计。加固中断工况提供截至中断时的峰值，残余需求仅取完成工况。
    samples = {}
    for direction in ("X", "Y"):
        pidr = original[f"MaxDrift_{direction}"].map(ida._parse_ida_array).to_list()
        pfa = np.vstack(original[f"MaxAbsAccel_{direction}"].map(ida._parse_ida_array))[:, 1:] / base.GRAVITY_MM_S2
        ridr = [ida._residual_drift_array(row, direction) for _, row in original.iterrows()]
        for metric, original_values, retrofit_rows in (("PIDR", pidr, rows), ("PFA", pfa, rows), ("RIDR", ridr, completed_retrofit)):
            samples[f"Original_{metric}_{direction}"] = np.asarray(original_values)
            samples[f"Retrofitted_{metric}_{direction}"] = np.asarray([row[f"{metric}_{direction}"] for row in retrofit_rows])
    counts = {"original": dict.fromkeys(("PIDR", "PFA", "RIDR"), len(original)), "retrofitted": {"PIDR": len(rows), "PFA": len(rows), "RIDR": len(completed_retrofit)}}
    return samples, counts


def comparison_medians(rows: list[dict], original_csv: Path = ORIGINAL_IDA_CSV) -> tuple[dict, dict]:
    """分别统计原结构与加固结构在 475 年水准下的楼层需求中值。

    rows：加固结构的逐记录楼层需求。
    original_csv：按 0.4 s 选波的原结构双向 IDA 汇总。
    """
    samples, counts = _comparison_samples(rows, original_csv)
    return {key: np.median(values, axis=0) for key, values in samples.items()}, counts


def plot_comparison(rows: list[dict], figure_dir: Path = FIGURE_DIR, paper_dir: Path = PAPER_FIGURE_DIR, original_csv: Path = ORIGINAL_IDA_CSV) -> tuple[Path, ...]:
    """输出两个方向的六张分层需求对比图和共用图例。

    参数：rows：新结构需求；figure_dir：项目出图目录；paper_dir：论文图目录；original_csv：原IDA数据。
    """
    samples, counts = _comparison_samples(rows, original_csv)
    medians = {key: np.median(values, axis=0) for key, values in samples.items()}
    path_stem = figure_dir / "design_level_engineering_demand_profiles"
    # 位移角仅在绘图时换算成百分数。两方向共用同一指标的横坐标范围。
    panel_data = []
    for direction in ("Y", "X"):
        for metric, xlabel, scale in (("pidr", "PIDR (%)", 100), ("pfa", "PFA (g)", 1), ("ridr", "RIDR (%)", 100)):
            values = []
            for state in ("Original", "Retrofitted"):
                data = samples[f"{state}_{metric.upper()}_{direction}"] * scale
                values.append(data[np.all(np.isfinite(data), axis=1)])
            panel_data.append((direction, metric, xlabel, *values))
    # 同一指标的 X/Y 两向共用合并最大值乘 1.05 作为横坐标上限，确保无任何曲线裁切
    common_upper = {metric: max(1.0e-12, 1.05 * max(max(float(np.max(o_v)), float(np.max(r_v))) for _, m, _, o_v, r_v in panel_data if m == metric)) for metric in ("pidr", "pfa", "ridr")}
    # PDF 保留在分析图目录，其他导出格式单独存放。
    exports = path_stem.parent / "exports"
    exports.mkdir(parents=True, exist_ok=True)
    outputs: list[Path] = []
    # 遵循低饱和度-yt 配色规范：原结构绿色系实线中值，加固结构玫瑰色系虚线中值
    series_style = (("#B3D1CB", "#81B3A9", "#61867F", "-", 0.55, 0.22, 1, 2, 4), ("#F7ADA7", "#F1766D", "#B55952", "--", 0.50, 0.20, 1.5, 2.5, 5))
    with plt.rc_context({"font.family": "Calibri", "font.size": 10.0, "axes.labelsize": 10.0, "xtick.labelsize": 10.0, "ytick.labelsize": 10.0, "legend.fontsize": 9.5, "axes.linewidth": 0.8, "pdf.fonttype": 42, "svg.fonttype": "path", "text.color": "#000000", "axes.labelcolor": "#000000", "xtick.color": "#000000", "ytick.color": "#000000"}):
        for direction, metric, xlabel, o_valid, r_valid in panel_data:
            fig, ax = plt.subplots(figsize=(5.4 / 2.54, 5.4 / 2.54))
            for valid, (line_color, band_color, med_color, med_ls, line_alpha, band_alpha, z_line, z_band, z_med) in zip((o_valid, r_valid), series_style):
                # 绘制每条地震动的阶梯响应线
                for record_values in valid:
                    rx, ry = ida._step_coordinates(record_values)
                    ax.plot(rx, ry, color=line_color, linewidth=0.45, alpha=line_alpha, zorder=z_line)
                # 计算中值与 16%–84%（±1σ）分位阶梯带
                med = np.median(valid, axis=0)
                low = np.quantile(valid, 0.158655, axis=0)
                high = np.quantile(valid, 0.841345, axis=0)
                mx, sy = ida._step_coordinates(med)
                lx, _ = ida._step_coordinates(low)
                hx, _ = ida._step_coordinates(high)
                ax.fill_betweenx(sy, lx, hx, color=band_color, alpha=band_alpha, linewidth=0.0, zorder=z_band)
                ax.plot(mx, sy, color=med_color, linestyle=med_ls, linewidth=1.9, zorder=z_med)
            ax.set(xlabel=xlabel, ylabel="Story", xlim=(0.0, common_upper[metric]), ylim=(0.0, 3.0), yticks=(0.0, 1.0, 2.0, 3.0))
            ax.grid(axis="x", color="#D9D9D9", linewidth=0.5, alpha=0.7)
            for spine in ax.spines.values():
                spine.set_visible(True)
                spine.set_linewidth(0.8)
            ax.tick_params(axis="both", which="both", direction="in", top=True, right=True)
            fig.tight_layout()
            sub_stem = path_stem.with_name(f"{path_stem.name}_{metric}_{direction.lower()}")
            pdf_path = sub_stem.with_suffix(".pdf")
            fig.savefig(pdf_path, bbox_inches="tight", pad_inches=0.03)
            fig.savefig(exports / sub_stem.with_suffix(".svg").name, bbox_inches="tight", pad_inches=0.03)
            fig.savefig(exports / sub_stem.with_suffix(".png").name, dpi=600, bbox_inches="tight", pad_inches=0.03)
            plt.close(fig)
            sync_paper_pdf(pdf_path, paper_dir)
            outputs.append(pdf_path)
        # 2×3 共享底图例：按列序传入使第 1 行为 Original、第 2 行为 Retrofitted
        legend_handles = (
            Line2D([0], [0], color="#B3D1CB", linewidth=0.9, label="Original individual"),
            Line2D([0], [0], color="#F7ADA7", linewidth=0.9, label="Retrofitted individual"),
            Line2D([0], [0], color="#61867F", linestyle="-", linewidth=1.9, label="Original median"),
            Line2D([0], [0], color="#B55952", linestyle="--", linewidth=1.9, label="Retrofitted median"),
            Patch(facecolor="#81B3A9", alpha=0.28, edgecolor="none", label=r"Original 16th–84th pct. ($\pm1\sigma$)"),
            Patch(facecolor="#F1766D", alpha=0.28, edgecolor="none", label=r"Retrofitted 16th–84th pct. ($\pm1\sigma$)"),
        )
        legend_fig = plt.figure(figsize=(15.5 / 2.54, 1.35 / 2.54))
        legend_fig.legend(handles=legend_handles, loc="center", ncol=3, frameon=False, handlelength=2.0, columnspacing=1.5, labelspacing=0.45)
        legend_stem = path_stem.with_name(f"{path_stem.name}_legend")
        legend_pdf = legend_stem.with_suffix(".pdf")
        legend_fig.savefig(legend_pdf, bbox_inches="tight", pad_inches=0.02, transparent=True)
        legend_fig.savefig(exports / legend_stem.with_suffix(".svg").name, bbox_inches="tight", pad_inches=0.02, transparent=True)
        legend_fig.savefig(exports / legend_stem.with_suffix(".png").name, dpi=600, bbox_inches="tight", pad_inches=0.02, facecolor="white")
        plt.close(legend_fig)
        sync_paper_pdf(legend_pdf, paper_dir)
        outputs.append(legend_pdf)
    # 按指标保存实际比较样本，明确不完整时程的峰值只是截至中断时的下限；仓库内路径保存相对 POSIX 路径。
    resolved_csv = original_csv.resolve()
    resolved_root = PROJECT_ROOT.resolve()
    original_csv_label = resolved_csv.relative_to(resolved_root).as_posix() if resolved_csv.is_relative_to(resolved_root) else original_csv.as_posix()
    _write_json(figure_dir / "building_retrofit_design_level_medians.json", {"original_ida_csv": original_csv_label, "original_im_g": ORIGINAL_IM_G, "sample_counts": counts, "unfinished_retrofit_record_ids": sorted(int(row["record_id"]) for row in rows if not row["finished"]), "peak_demand_scope": "Retrofit peaks for unfinished records extend to numerical termination and are lower bounds on full-duration peaks", "medians": {k: v.tolist() for k, v in medians.items()}})
    return tuple(outputs)


def run_retrofit_ida_cases(*, output_dir: Path, temp_dir: Path, im_multipliers: tuple[float, ...], num_processes: int, record_limit: int | None, force_recompute: bool = False, retry_failed: bool = False, resume_from_csv: bool = False) -> tuple[pd.DataFrame, dict]:
    """建立加固模型并调用 IDAAnalysis 并行计算指定烈度级。

    output_dir：本次工作流的结果目录。
    temp_dir：转换记录和计算响应缓存的目录。
    im_multipliers：相对于本模型 475 年目标谱加速度的倍率。
    num_processes：并行进程数，1 表示串行。
    record_limit：最多使用的记录对数量，None 表示使用全部记录。
    force_recompute：True 时启用独立运行子目录。
    retry_failed：是否重试已记录的未收敛工况，单烈度流程默认启用。
    resume_from_csv：直接在输出目录的汇总 CSV 中按记录对和烈度续算。
    """
    if not np.isclose(SPECTRAL_DAMPING_RATIO, 0.05):
        raise ValueError("原IDAAnalysis固定按5%阻尼谱调幅，SPECTRAL_DAMPING_RATIO应保持0.05")
    if not im_multipliers or any(not np.isfinite(multiplier) or multiplier <= 0 for multiplier in im_multipliers):
        raise ValueError("IDA 烈度倍率必须是非空的正有限数值序列")
    config = _make_config(output_dir)
    signature = None if resume_from_csv else _analysis_signature(config)
    # 多烈度 IDA 只在临时目录管理时程缓存，结果和运行信息直接写入汇总目录。
    session_key = "ida_cache" if resume_from_csv else signature[:16]
    session = (temp_dir if resume_from_csv else output_dir) / session_key
    session.mkdir(parents=True, exist_ok=True)
    active = session / "active_run.json"
    run_name = f"rerun_{time.time_ns()}" if force_recompute else (json.loads(active.read_text(encoding="utf-8"))["name"] if active.exists() else "run")
    run_dir = output_dir if resume_from_csv else session / run_name
    run_dir.mkdir(parents=True, exist_ok=True)
    _write_json(active, {"name": run_name})
    pairs = ida.prepare_mainshock_record_pairs(RECORD_DIR, temp_dir / "records", record_limit=record_limit)
    print("提取砌体与加固墙；使用原wrapper进行分阶段重力、模态及双向时程")
    macro = build_ifc_all_walls_layouts(IFC_PATH)
    segments = retrofit.match_overlay_segments(retrofit.extract_overlay_strips(IFC_PATH), macro)
    axial = None
    if config.initialize_pier_capacity_from_gravity:
        initial = base.build_analysis_model(config, macro_model=macro, for_print_model_json=False)
        gravity = base.run_gravity_analysis(initial, config, pattern_tag=90, verbose=False)
        if gravity.return_code:
            raise RuntimeError("原砌体初始轴力预分析失败")
        axial = base.distribute_pier_axial_forces_with_uniform_storey_stress(initial, base.extract_gravity_pier_axial_forces_N(initial))
    factory = _RetrofitModelFactory(config, macro, segments, axial)
    factory()
    periods = _modal_periods()
    period = float(periods[0])
    target = target_sa_g(period)
    levels = tuple(sorted({target * multiplier for multiplier in im_multipliers}))
    print(f"加固后周期 {periods} s；Sa(T1={period:.5f}s, 475年)={target:.5f}g")
    print(f"双向时程：{len(pairs)} 对记录 × {len(levels)} 个烈度级，并行进程={num_processes}")
    wrapper = _build_retrofit_wrapper(config, factory, factory.last_model, pairs, temp_dir / session_key / run_name)
    # 多烈度 IDA 每完成一个工况就更新最终 CSV；单烈度分析仍使用独立运行目录。
    checkpoint = run_dir / "ida_bidir.csv"
    fingerprints = None if resume_from_csv else {rx: hashlib.sha256((_file_hash(Path(rx + ".txt")) + _file_hash(Path(ry + ".txt"))).encode()).hexdigest() for rx, ry in pairs}
    restart_csv = resume_from_csv and force_recompute
    if not restart_csv:
        _filter_checkpoint(checkpoint, pairs, fingerprints, levels, retry_failed=retry_failed)
    metadata = {"signature": signature, "periods_s": periods.tolist(), "conditioning_period_s": period, "target_Sa_g": target, "im_multipliers_475": im_multipliers, "intensity_levels_g": levels, "return_period_years": RETURN_PERIOD_YEARS, "hazard": "Combined UHS, log-log spectral interpolation", "original_reference_period_s": ida.IDA_CONDITIONING_PERIOD_S, "original_reference_Sa_g": ORIGINAL_IM_G, "record_dir": str(RECORD_DIR), "records_selected": len(pairs), "damping_ratio": DAMPING_RATIO, "spectral_damping_ratio": SPECTRAL_DAMPING_RATIO, "floor_RZ_restrained": False, "num_processes": num_processes, "analysis_time_step_s": ANALYSIS_TIME_STEP_S, "solver": "Inherited IfcBidirectionalGeneralModelWrapper / GeneralModelWrapper", "ground_excitation": "Equivalent nodal -M*ag, Plain/Path", "RIDR_definition": "Original wrapper trailing-window mean, max(5 s, 10% duration); no free vibration tail", "result_directory": str(run_dir), "config": json.loads(json.dumps(asdict(config), default=str))}
    _write_json(output_dir / "run_metadata.json", metadata)
    if not resume_from_csv:
        _write_json(run_dir / "metadata.json", metadata)
    try:
        result = IDA_2D.IDAAnalysis(wrapper).Analyze(IM_list=list(levels), period=period, records=pairs, DeltaT=ANALYSIS_TIME_STEP_S, NumPool=num_processes, ExtraEDP={"ResidualDrift": "ResidualDrifts", "MaxRelativeFloorRotationZ": "MaxRelativeFloorRotationZ"}, output_csv=checkpoint, restart=restart_csv)
    finally:
        ops.wipe()
    if resume_from_csv:
        result["ActualSa_g"] = result["ActualSa_g"].fillna(result["IM"]) if "ActualSa_g" in result else result["IM"]
        temporary = checkpoint.with_suffix(".tmp")
        result.to_csv(temporary, index=False, encoding="utf-8-sig")
        temporary.replace(checkpoint)
    metadata["completed_cases"] = int(result["Iffinish"].astype(str).str.lower().eq("true").sum())
    _write_json(output_dir / "run_metadata.json", metadata)
    if not resume_from_csv:
        _write_json(run_dir / "metadata.json", metadata)
    return result, metadata


def run_retrofit_dynamic_analysis(*, force_recompute: bool = False) -> list[dict]:
    """执行 475 年单烈度分析并保存需求对比用数据。

    force_recompute：True 时启用独立运行子目录。
    """
    result, metadata = run_retrofit_ida_cases(output_dir=OUTPUT_DIR, temp_dir=TEMP_DIR, im_multipliers=(1.0,), num_processes=NUM_PROCESSES, record_limit=RECORD_LIMIT, force_recompute=force_recompute, retry_failed=True)
    rows = _demand_rows(result, metadata["conditioning_period_s"])
    _write_json(OUTPUT_DIR / "dynamic_demands.json", {"signature": metadata["signature"], "records": rows})
    pd.DataFrame([{k: json.dumps(v) if isinstance(v, list) else v for k, v in row.items()} for row in rows]).to_csv(OUTPUT_DIR / "dynamic_demands.csv", index=False)
    # 库每完成一条记录就写checkpoint；即使此汇总未执行，重跑也不重复成功记录。
    metadata["completed_records"] = sum(row["finished"] for row in rows)
    _write_json(OUTPUT_DIR / "run_metadata.json", metadata)
    _write_json(Path(metadata["result_directory"]) / "metadata.json", metadata)
    return rows


def main() -> None:
    """先执行或复用动力分析，再更新六张需求图和共用图例；PLOT_ONLY时完全跳过结构分析。"""
    if PLOT_ONLY:
        rows = json.loads((OUTPUT_DIR / "dynamic_demands.json").read_text(encoding="utf-8"))["records"]
    else:
        rows = run_retrofit_dynamic_analysis(force_recompute=FORCE_RECOMPUTE)
    for path in plot_comparison(rows):
        print(f"楼层需求对比图：{path}")


if __name__ == "__main__":
    main()
