# Massawa 单体砌体建筑抗震性能与加固评估

[English](README.md) · 简体中文

项目以一栋 Massawa 历史砌体建筑为研究对象。从 IFC 提取墙体、洞口和楼板，建立 OpenSees 三维宏单元模型，比较原结构和加固结构的地震响应、易损性与损伤状态年均超越率。

## 环境

在仓库根目录使用 uv 和 Python 3.12。项目通过 `uv.lock` 选择 `vendor/` 中对应平台的定制 OpenSeesPy，支持 Windows AMD64 和 Linux x86_64。

```powershell
uv sync --locked
```

## 分析输入

仓库已包含标注加固墙位置的 IFC 模型。地震动、选波元数据和危险性数据需从获授权的来源获取并保存在本地。

| 输入 | 所需文件 | 路径设置 |
| --- | --- | --- |
| 建筑几何（已包含） | `Massawa Brick Masonry Building.ifc` | `ifc_auto_builder.py` 中的 `DEFAULT_IFC_PATH` |
| 原结构 0.4 s 选波 | 30 对主震记录及 `Record_MassawaTA04Info.mat` | `ifc_ida_analysis.py` 中的 `RECORD_DIR` |
| 加固结构 0.3 s 选波 | 30 对主震记录及 `Record_MassawaInfo.mat` | `ifc_retrofit_dynamic_analysis.py` 中的 `RECORD_DIR` |
| 危险性曲线及一致危险谱 | `Massawa_CY14_BSSA_Akkar_Normal_Vs300.mat` | `seismic_risk_analysis.py` 中的 `ORIGINAL_PSHA_MAT` 和 `ifc_retrofit_dynamic_analysis.py` 中的 `PSHA_MAT` |

每套记录的 `MS_H1_*.dat`、`MS_H2_*.dat` 与对应元数据放在同一目录。两个选波目录均支持将元数据命名为 `Info.mat`。两个危险性数据路径可以指向同一文件。

## 分析入口

在项目根目录运行。无参数时只列出步骤，`--dry-run` 可预览选定流程。

```powershell
uv run --locked python main.py
uv run --locked python main.py all --dry-run
uv run --locked python main.py original
uv run --locked python main.py retrofit
uv run --locked python main.py fragility risk rc-risk
```

- [原结构](src/single_building/README.zh-CN.md) 用 `original`，加固评估用 [`retrofit`](src/retrofit/README.zh-CN.md)，依次执行两者用 `all`。
- 指定多个步骤时按流程顺序执行，重复步骤只运行一次。请确保跳过的前置步骤已有结果。任一步骤报错即停止。
- 入口沿用各脚本的方向、重算和绘图设置。首次计算前请检查双向推覆开关，复用已有结果前请检查强制重算开关。

## 数据与输出

- `data/` 中仅案例 IFC 模型由 Git 追踪，其他输入仅保存在本地。
- `results/single_building/bim/` 保存原结构和加固结构的分析结果及续算文件。加固分析目录以 `ifc_retrofit_` 开头。
- `results/single_building/manual_opensees/` 和 `validation/` 分别保存手动模型和验证算例结果。
- `figures/single_building/` 保存分析 PDF，`exports/` 子目录保存 SVG 和 PNG。分析脚本只同步 `manuscript.tex` 实际引用的 PDF。
- `figures/validation/` 保存验证曲线，`maps/` 和 `illustrations/` 分别保存地图及示意图。Illustrator 源文件和链接素材保留原位。
- `docs/` 保存材料参数依据、验证记录及分析说明。

模型采用 N、mm、t、s 单位制，应力单位为 MPa，重力加速度取 9810 mm/s²。

## 测试

```powershell
uv run --locked --extra dev python -m pytest tests -q
```

## 引用与许可

软件引用信息见 [CITATION.cff](CITATION.cff)。已发布的版本请引用实际使用版本的 DOI。

本项目自编代码采用 [GNU 通用公共许可证第 3 版](LICENSE)，仅限该版本（`GPL-3.0-only`）。第三方软件、输入数据、图件和论文材料不在该授权范围内。随仓库分发的软件包遵循各自的许可证。
