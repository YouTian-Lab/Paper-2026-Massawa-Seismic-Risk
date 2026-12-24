# SFI-MVLEM-3D 使用核对

核对日期：2026-10-29。对象：`src/retrofit/ifc_retrofit_analysis.py`。本次不执行整栋推覆、不修改既有结果，不修改或编译 OpenSees C++。

## 依据与版本

- [OpenSees 官方单元文档](https://opensees.github.io/OpenSeesDocumentation/user/manual/model/elements/SFI_MVLEM_3D.html)。
- [作者仓库及 TUC 示例](https://github.com/kkolozvari/SFI-MVLEM-3D)。示例已下载到项目 `tmp/sfi_documentation_audit/example` 供核对。归档示例的 Model.tcl 使用旧版 Concrete02＋FSAM 组合，不能直接套入当前要求 ConcreteCM 的版本；本次没有运行这个旧版整体验证算例。
- [FSAM 文档](https://openseespydoc.readthedocs.io/en/latest/src/FSAM.html)、[ConcreteCM 文档](https://openseespydoc.readthedocs.io/en/latest/src/ConcreteCM.html)。
- [SFI 源码](https://github.com/OpenSees/OpenSees/blob/master/SRC/element/mvlem/SFI_MVLEM_3D.cpp)、[FSAM 源码](https://github.com/OpenSees/OpenSees/blob/master/SRC/material/nD/FSAM.cpp)。同时只读核对了用户本地 OpenSees 源码的对应类。当前环境包版本为 OpenSeesPy/openseespywin 3.8.0.0；没有把网上更新的可选参数直接追加到本地不支持的接口。

## 已核对的用法

| 项目 | 当前实现与结论 |
| --- | --- |
| 建模维度 | 三维、每个外部节点 6 自由度；每个墙单元有四个角节点，另由 SFI 自动创建每个面板一个内部自由度节点，不能把内部节点当普通结构节点约束或施加载荷。 |
| 输入节点 | 左下、右下、右上、左上，沿墙面逆时针；局部 x 沿墙宽、y 竖直、z 为面外。 |
| 输出节点 | 源码内部交换顶部两个节点；globalForce 的四组端力对应左下、右下、左上、右上。汇总与角节点记录采用该内部顺序。 |
| 宏纤维 | 默认 8 个，厚度均为 200 mm，宽度之和为 IFC 实际墙宽。双面水平筋换算为总水平配筋率，双面竖筋按实际位置和面积分配至各面板。 |
| 材料组合 | FSAM＋ConcreteCM＋双向 Steel02。ConcreteCM 的受压强度、峰值压应变为负，抗拉强度、峰值拉应变为正；Steel02 用作普通单轴钢筋材料，FSAM 对钢筋使用通用单轴材料接口，没有必须使用 SteelMPF 的硬编码要求。 |
| 参数含义 | FSAM 的 nu 是裂缝摩擦系数，不是泊松比；alfadow 为销栓刚度系数。0.30、0.01 在文档范围内，但并非由当地试验确定。ConcreteCM 形状、强度与拉伸刚化参数也是初始研究假定。 |
| 面外与剪切 | CoR=0.4；面外厚度修正 0.63、泊松比 0.2；面外弹性与面内非线性不耦合。未另外添加 GA 剪切弹簧，避免重复计算。 |
| 自重和质量 | 单元/FSAM 密度默认零，按几何另施加节点自重和水平集中质量，没有重复使用单元自带质量。 |
| 连续墙 | 相邻层共用左右边缘节点，竖向不绑到砌体，允许边缘形成拉压变形及跨层弯矩传递；墙基两角固定。 |
| 分阶段激活 | 原砌体先承担原重力；新增墙自身位移从零开始，通过水平连接材料的初始位移偏置抵消宿主已提交水平位移，再施加新增墙自重。不是假设 SFI 会自动扣除激活前位移。 |
| 端力汇总 | 层剪力合计同层各墙底部两个角节点端力，并扣除加固自重状态的初始值，保留正负号；弯矩包含节点力矩及角节点竖向力产生的力偶。 |

## 本次修正

原 RCPanel 的通用 `strain`、`stress` 接口不刷新输出：FSAM 在 setResponse 中回退到基类，但在自己的 getResponse 中不处理基类对应编号。因此这些文件保留初始数值。已改用专用接口；为避免 Windows C 运行库默认 512 个文件流上限，同一响应的所有墙现在合写一个文件：

- `walls_panel_<i>_panel_strain.txt`：每面墙提交的 eps_x、eps_y、gamma_xy，第三项为工程剪应变。
- `walls_panel_<i>_panel_stress.txt`：每面墙提交的 sigma_x、sigma_y、tau_xy，单位 MPa。
- `..._strain_stress_steelX.txt`、`..._strain_stress_steelY.txt`：水平/竖向钢筋的应变及材料应力。
- `..._strain_stress_concrete1.txt`、`..._strain_stress_concrete2.txt`：两主混凝土方向的应变及材料应力。
- `element_<tag>_corner_disp.txt`：四角按内部顺序排列的 6 自由度位移/转角。
- `walls_globalForce.txt`、`walls_Curvature.txt`、`walls_ShearDef.txt`：各墙端力、曲率、剪切变形；ShearDef 为长度，不是剪应变，gamma=ShearDef/H。
- `recorder_index.json`：墙编号顺序、文件名及每墙列数，`_rc_history` 据此切列。所有文件首列均为伪时间；同一组内每墙占固定列数（globalForce 24、面板应力应变 3、钢筋/混凝土应变应力 2、Curvature/ShearDef 1）。

之前每墙单独记录会同时打开约 780 个文件，触及 [Windows CRT 默认 512 个文件流上限](https://learn.microsoft.com/en-us/cpp/c-runtime-library/reference/setmaxstdio)。15 个墙段合并后为 51 个单元响应文件＋15 个角节点文件，共 66 个。创建后先检查文件是否存在，再开始耗时推覆。旧独立文件仍可读取，但必须匹配本次 CSV 接受状态；有新合并索引时优先使用合并文件，不能退回到目录中的旧独立文件。

缺失或过期记录的墙在需求表中标为 `response_complete=False`，指标为 NaN，原因写入 `recording_error`，metadata 标记 `postprocessing_status=partial`。局部输出缺失不会阻止后续方向；缺少本次端力时分层图跳过更新，并明确提示，不能把不完整墙剪力合计当作完整结果。已经保存的整体推覆 CSV 保留，但缺失材料历史无法事后补回。

需求汇总现在使用内部混凝土的压应变做独立阈值筛查，同时单独保留面板主压应变。二者不能混为一谈。0.0035 只是筛查阈值，不是 ConcreteCM 自动失效点。

旧面板应变文件及旧需求表中的应变结论不可用于损伤判断；不能从恒定记录恢复丢失的真实历史。既有 globalForce、推覆 CSV 不因这个 recorder 错误自动失效，本次没有覆盖旧结果。以后需要内部材料历史时由用户重新分析生成新记录；绘图旧剪力曲线不需要因此重算。

## 必须明确的限制

1. 楼层的两个水平向连接是项目假定，不是 SFI 官方墙—砌体连接模型。当前采用高刚度平动弹簧近似，释放竖向和节点转角，不能据此宣称模拟了 overlay 界面黏结、锚栓及偏心力矩传递。该假定适用于目前楼板竖轴转动被约束的方向推覆研究；未来用于扭转或动力分析时需要重新审查。
2. 单层一个单元、墙宽八个面板是初始离散。官方例子沿高度有多个单元，不能把现有粗网格当作已完成离散收敛研究，尤其是墙底局部曲率和损伤。
3. 单元运动学直接使用小变形节点位移，未包含墙自身几何 P–Delta；材料轴剪弯耦合并不等于几何二阶效应。
4. 本地 FSAM Stage1 的切线公式在 ex=ey、gamma 非零时仍含 ex-ey 的分母。完全零正应变纯剪切能稳定复现非有限值。该实现边界未在本次修复；带实际轴压的测试通过，也不能保证所有复杂循环路径都避开它。没有给实际模型增加人为预压来绕过问题。
5. 不能根据混凝土层剪力过零就认定剪切破坏；连续墙在受楼层变形约束时可能出现反向剪力。当前绘图纵坐标从零开始，会隐藏负值；图中正向曲线终点不代表该墙失效。

## 检查方法

运行 `python -m pytest tests/test_ifc_retrofit_analysis.py -q`。检查包含：

- X/Y 朝向的分阶段激活零应力、加固自重平衡、水平铰接和边缘竖向自由度。
- 任意平面转角 0°/45°/90° 下刚体平移零应变。
- 带轴压的纯剪切：gamma=Delta/H，积分面板剪应力得到的剪力与底部两角端力一致，合力及合矩平衡。
- 专用面板应力应变随加载更新，避免再出现“文件存在就算接口正确”的遗漏。
- 真实 IFC 墙的组装、上下层共节点、端力提取、PVD 几何修正及既有记录恢复。

零正应变纯剪切三种方向是明确的 strict xfail，用于保存当前材料实现缺陷的复现；它们不是通过项。以后修复 C++ 并更新运行库后，需要重新检查并取消这些预期失败标记。小模型检查并不等于整栋结构收敛性或试验精度验证。
