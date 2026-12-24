"""按流程运行 Massawa 单体建筑的原结构分析和加固评估。

用法：uv run python main.py 查看步骤，指定步骤名或 original、retrofit、all 运行。
输入：各分析模块设定的 IFC、地震动、危险性数据和已有计算结果。
输出：各模块原有的结果表、图件和论文更新，入口本身不另存计算结果。
"""

import argparse
import subprocess
import sys
from pathlib import Path


# 按分析依赖排列，单墙用于独立检查，加固对比需要原结构结果。
ORIGINAL = {
    "wall": ("single_building.wall_response_analysis", "南墙和西墙响应检查"),
    "pushover": ("single_building.ifc_pushover_analysis", "原结构重力、模态及所选方向推覆"),
    "calibrate": ("single_building.hysteretic_calibration", "双向材料标定和损伤阈值"),
    "ida": ("single_building.ifc_ida_analysis", "原结构双向 IDA"),
    "collapse": ("single_building.ifc_collapse_analysis", "倒塌易损性"),
    "fragility": ("single_building.damage_fragility_analysis", "损伤状态易损性"),
    "risk": ("single_building.seismic_risk_analysis", "原结构风险积分"),
}
RETROFIT = {
    "rc-pushover": ("retrofit.ifc_retrofit_analysis", "加固推覆及承载力验算"),
    "rc-dynamic": ("retrofit.ifc_retrofit_dynamic_analysis", "475 年水准动力响应对比"),
    "rc-ida": ("retrofit.ifc_retrofit_ida_analysis", "加固结构双向 IDA"),
    "rc-risk": ("retrofit.ifc_retrofit_risk_analysis", "加固前后易损性及风险对比"),
}


def main() -> int:
    """解析步骤，按既定顺序执行，失败时返回该模块的退出码。"""
    steps = ORIGINAL | RETROFIT
    groups = {"original": ORIGINAL, "retrofit": RETROFIT, "all": steps}
    parser = argparse.ArgumentParser(description="可指定多个步骤，或使用 original、retrofit、all。无参数时只显示流程。")
    parser.add_argument("steps", nargs="*", help="要运行的步骤或流程名称")
    parser.add_argument("--dry-run", action="store_true", help="只显示选中的步骤和命令")
    args = parser.parse_args()

    # 展开分组并去重，允许直接从已有结果继续，不自动补跑前置分析。
    selected = set()
    for name in args.steps:
        if name not in steps and name not in groups:
            parser.error(f"未知步骤 {name}，请不带参数运行以查看流程")
        selected.update(groups.get(name, [name]))
    if not selected:
        print(parser.description)
        selected.update(steps)

    # 每步独立启动，隔离 OpenSees 模型状态，沿用当前 Python 环境和模块重算开关。
    index = 0
    for name, (module, title) in steps.items():
        if name not in selected:
            continue
        index += 1
        print(f"[{index}/{len(selected)}] {name}  {title}  (python -m {module})", flush=True)
        if args.steps and not args.dry_run:
            result = subprocess.run([sys.executable, "-u", "-m", module], cwd=Path(__file__).resolve().parent)
            if result.returncode:
                print(f"{name} 执行失败，已停止后续步骤。", file=sys.stderr)
                return result.returncode
    return 0


if __name__ == "__main__":
    sys.exit(main())
