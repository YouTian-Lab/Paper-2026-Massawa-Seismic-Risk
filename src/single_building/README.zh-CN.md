# 原结构分析

[English](README.md) · 简体中文 · [项目概览](../../README.zh-CN.md)

在仓库根目录运行 `uv run python main.py original`，也可只运行指定步骤，例如 `uv run python main.py fragility risk`。

| 步骤 | 脚本 | 用途 |
| --- | --- | --- |
| `wall` | `wall_response_analysis.py` | 检查南、西墙响应，可独立运行 |
| `pushover` | `ifc_pushover_analysis.py` | 重力、模态、双向单调和往复推覆 |
| `calibrate` | `hysteretic_calibration.py` | 标定双向骨架及滞回参数，提取 DS1–DS4 阈值 |
| `ida` | `ifc_ida_analysis.py` | 使用 0.4 s 选波做双向 IDA，单独出图用 `building_original_` 前缀 |
| `collapse` | `ifc_collapse_analysis.py` | 拟合倒塌易损性 |
| `fragility` | `damage_fragility_analysis.py` | 拟合各损伤状态易损性 |
| `risk` | `seismic_risk_analysis.py` | 计算各损伤状态年均超越次数 |

首次标定需要 X、Y 向单调和往复结果。请先在推覆脚本中启用对应的 `RUN_MONOTONIC_PUSHOVER_*` 和 `RUN_CYCLIC_PUSHOVER_*`。IDA 续算设 `FORCE_RECOMPUTE=False`。

结果保存在 `results/single_building/bim/`，图件保存在 `figures/single_building/`。论文中的 IDA 和楼层响应对比图由[加固模块](../retrofit/README.zh-CN.md)生成。
