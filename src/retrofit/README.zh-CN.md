# 加固结构分析

[English](README.md) · 简体中文 · [项目概览](../../README.zh-CN.md)

在仓库根目录运行 `uv run python main.py retrofit`。已有两套 IDA 结果时，可单独运行 `uv run python main.py rc-risk`。

| 步骤 | 脚本 | 用途 |
| --- | --- | --- |
| `rc-pushover` | `ifc_retrofit_analysis.py` | 识别 IFC 加固墙，建立 SFI-MVLEM-3D 模型，推覆并验算承载力 |
| `rc-dynamic` | `ifc_retrofit_dynamic_analysis.py` | 生成论文 475 年楼层响应对比图（6 张子图和图例） |
| `rc-ida` | `ifc_retrofit_ida_analysis.py` | 使用 0.3 s 选波做 IDA，生成论文 X、Y 向 IDA 对比图和图例 |
| `rc-risk` | `ifc_retrofit_risk_analysis.py` | 对比易损性参数和 Combined 危险性下的年均超越次数 |

对比分析需要[原结构结果](../single_building/README.zh-CN.md)。推覆前检查 `FORCE_RECOMPUTE_X/Y`，IDA 续算设 `FORCE_RECOMPUTE=False`。前三个脚本可设 `PLOT_ONLY=True` 复用已有结果出图。

结果保存在 `results/single_building/bim/ifc_retrofit_*/`，图件保存在 `figures/single_building/`。只同步正文引用的 PDF。仅更新论文两组动力图时，在对应脚本设好只绘图模式，再运行 `uv run python main.py rc-dynamic rc-ida`。
