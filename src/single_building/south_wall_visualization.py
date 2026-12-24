"""为 FEMvisual 建立当前南立面墙模型，不执行静力分析。

流程：在 FEMvisual 中导入本文件；main 仅提取南墙、建立单元并施加参考水平荷载。
输入：ifc_pushover_analysis 中的当前 IFC 路径和砌体参数。
输出：供 FEMvisual 导入的二维 OpenSees 模型，包含截面尺寸、连接和参考荷载。
单位：N、mm、MPa；FEMvisual 的模型单位到 cm 比例应为 0.1。
"""

from single_building.ifc_auto_builder import build_ifc_building_layouts
from single_building.ifc_pushover_analysis import default_analysis_config
from single_building.wall_auto_builder import build_wall_opensees_model
from single_building.wall_response_analysis import RIGID_FLOOR_IN_PLANE, _apply_lateral_pattern, _configure_analysis, _roof_control_node


def main() -> None:
    """建立与当前单墙分析一致的南墙，仅启用 JSON 尺寸输出，不计算响应。"""
    config = default_analysis_config()
    macro_model = build_ifc_building_layouts(config.ifc_path, facades=("south",))
    model = build_wall_opensees_model(macro_model.layouts["south"], config.masonry_parameters, for_print_model_json=True, local_maximum_iterations=50, local_relative_tolerance=1.0e-6, rigid_floor_in_plane=RIGID_FLOOR_IN_PLANE)
    # 与单墙分析一致：不额外施加竖向压力，保留倒三角水平参考荷载和约束设置。
    _apply_lateral_pattern(model)
    _configure_analysis(_roof_control_node(model), 0.01, "Newton")


if __name__ == "__main__":
    main()
