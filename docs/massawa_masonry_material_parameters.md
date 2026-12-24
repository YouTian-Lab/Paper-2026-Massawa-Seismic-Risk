# Massawa 单体建筑砌体材料参数取值依据

## 1. 文档目的

本文档说明 Massawa 单体建筑 OpenSees 宏模型中 `MasonryModelParameters` 的材料类型判断、参数来源、建议取值和不确定性处理方法。

当前项目没有砖、砂浆或砌体试件的材料试验结果，因此本文参数不是建筑的实测材料性能，而是用于初步分析的工程估计。后续若获得回弹、贯入、双剪、平板千斤顶、墙片对角压缩或其他现场试验结果，应优先用试验结果更新本文参数。

## 2. 建筑材料类型判断

根据项目现场照片，研究对象的承重墙判断为实心黏土砖砌体，而不是珊瑚石砌体。照片保存在项目数据目录 `data/Ar. Tesfai - Revit File 21-4-2025/Data from Ar. Tesfai/Building photos` 中。

Massawa 的历史建筑材料具有明显的时期差异。当地传统永久性建筑大量使用珊瑚石；意大利时期建筑也使用砖、石和钢筋混凝土。因此，Massawa 的一般建筑史只能用于说明当地材料背景，不能代替对本建筑墙体材料的识别。本文以现场照片所确认的实心砖砌体作为建模前提。

由于缺少砂浆成分和强度资料，进一步假定墙体采用石灰砂浆或强度较低的水泥—石灰混合砂浆。考虑到建筑年代、海洋盐雾环境、历史地震、战争破坏和长期维护不足，不采用现代高强砖砌体参数。

## 3. 参考证据

### 3.1 Massawa 建筑材料背景

Eritrea Ministry of Information 对 Massawa 建筑史的介绍指出，珊瑚石长期是当地永久性建筑的重要材料，而意大利时期建筑还引入和使用了石材、砖及钢筋混凝土。这一资料支持“Massawa 建筑材料并非单一类型”的判断，但没有提供本建筑砖砌体的力学试验数据。

2024 年有关 Massawa 历史建筑信息模型的研究将该城市描述为以低层、平屋顶砌体建筑为主，并指出建筑存量跨越 Ottoman、Egyptian 和 Italian colonial 等多个时期，同时长期受到地震、战争及缺少维护的影响。这些情况意味着既有砌体材料离散性可能较大。

### 3.2 既有实心砖—石灰砂浆砌体参考范围

在没有本地试验的条件下，本文借用意大利 Circolare 21 gennaio 2019, n. 7 中“实心砖与石灰砂浆砌体”的既有建筑参考范围。该资料适用于砂浆质量较低、墙体未加固、连接条件一般的既有砌体，可作为本建筑初步分析的类比依据，而不是 Eritrea 的法定设计参数。

结合该表及既有砖砌体常用取值，本文采用以下宽范围：

| 参数 | 建议范围 | 单位 | 用途 |
|---|---:|---|---|
| 砌体弹性模量 \(E\) | 1000–1800 | MPa | 控制墙肢和过梁的初始轴向、弯曲刚度 |
| 砌体剪切模量 \(G\) | 330–600 | MPa | 控制墙肢和过梁的初始剪切刚度 |
| 砌体抗压强度 \(f_m\) | 2.4–4.3 | MPa | 控制受压区和摇摆压碎承载力 |
| 灰缝等效黏聚力 \(c\) | 0.04–0.10 | MPa | 控制沿灰缝滑移承载力 |
| 等效对角抗拉强度 \(f_t\) | 0.06–0.15 | MPa | 控制对角开裂剪切承载力 |

这里的 \(f_m\) 是砖与砂浆共同组成的砌体抗压强度，不是单块砖的抗压强度。规范表中的剪切指标与 Rinaldin 宏模型的 \(c\) 和 \(f_t\) 定义并不完全相同，因此本文对 \(c\) 和 \(f_t\) 采用保守的等效区间，并要求通过敏感性分析反映这种参数映射的不确定性。

## 4. 建议的基准参数

建议在当前 Massawa 单体建筑分析中采用：

```python
MasonryModelParameters(
    elastic_modulus_MPa=1400.0,
    shear_modulus_MPa=470.0,
    compressive_strength_MPa=3.2,
    cohesion_MPa=0.07,
    diagonal_tensile_strength_MPa=0.10,
    brick_course_height_mm=65.0,
    effective_interlocking_length_mm=250.0,
    initial_vertical_stress_MPa=0.20,
    axial_force_interaction=False,
)
```

各参数的具体解释如下。

### 4.1 弹性模量与剪切模量

基准值取 \(E=1400\ \mathrm{MPa}\) 和 \(G=470\ \mathrm{MPa}\)，近似满足 \(G\approx E/3\)。这组数值位于既有实心砖—石灰砂浆砌体参考范围中部，同时考虑了一定老化和砌筑质量影响。

模态周期对 \(E\) 和 \(G\) 最敏感。仅把 \(E\) 从当前代码中的 \(1900\ \mathrm{MPa}\) 降至 \(1400\ \mathrm{MPa}\)，在其他条件不变且侧向刚度近似与 \(E\) 成正比时，周期约放大为原来的

\[
\sqrt{1900/1400}\approx 1.16.
\]

因此，材料模量调整只能解释有限幅度的周期变化；若周期发生数倍变化，应优先检查参与建模的墙体数量、墙体连接、楼板约束、边界条件和质量分配。

### 4.2 抗压强度

基准值取 \(f_m=3.2\ \mathrm{MPa}\)。当前代码使用的 \(6.3\ \mathrm{MPa}\) 对没有试验支持的老旧实心砖—弱砂浆砌体偏强，可能高估墙肢摇摆和压碎承载力。

### 4.3 黏聚力与对角抗拉强度

基准值取 \(c=0.07\ \mathrm{MPa}\) 和 \(f_t=0.10\ \mathrm{MPa}\)。当前代码使用的 \(c=0.23\ \mathrm{MPa}\) 和 \(f_t=0.345\ \mathrm{MPa}\) 会显著提高灰缝滑移及对角开裂承载力，不宜在没有试验时直接作为 Massawa 老旧砖砌体的代表值。

基准值保持近似关系 \(f_t\approx1.5c\)，与当前模型原参数之间的比例关系一致。该关系只是为了在缺少独立试验时保持参数协调，不表示两种强度在物理上必然满足固定比例。

### 4.4 砖层高度和有效咬合长度

`brick_course_height_mm=65.0` 暂按当前模型采用的砖层特征尺寸保留。它应最终由现场砖高与灰缝厚度核对；如果该参数在所用 Rinaldin 公式中代表完整皮数高度，则应使用“砖高加水平灰缝厚度”。

`effective_interlocking_length_mm=250.0` 暂按一块完整实心砖的特征长度取值。若墙体采用短砖、断砖较多、咬槎较差或过梁区域砌筑不规则，应将其降低至约 180–220 mm。

### 4.5 固定参考竖向应力

当前模型关闭实时轴力—骨架相互作用，因此 `initial_vertical_stress_MPa=0.20` 用于建立固定的墙肢和过梁骨架曲线。重力轴力仍参与结构平衡，但推覆过程中不再按实时轴力改变材料骨架。

这一简化能够改善数值收敛性，但会忽略倾覆引起的轴力重分配对墙肢承载力的影响。建议至少对 \(0.10\)、\(0.20\) 和 \(0.30\ \mathrm{MPa}\) 三种固定参考竖向应力进行敏感性分析。

## 5. 建议的三组材料情景

没有试验时，不建议只报告一组确定性结果。可采用以下三组情景：

| 情景 | \(E\) | \(G\) | \(f_m\) | \(c\) | \(f_t\) | 适用解释 |
|---|---:|---:|---:|---:|---:|---|
| 较弱 | 1000 | 330 | 2.4 | 0.04 | 0.06 | 老化明显、砂浆较弱或砌筑质量较差 |
| 基准 | 1400 | 470 | 3.2 | 0.07 | 0.10 | 当前分析建议采用 |
| 较强 | 1800 | 600 | 4.3 | 0.10 | 0.15 | 砖和砂浆保存较好、砌筑较规则 |

表中应力与模量单位均为 MPa。三种情景均采用 `brick_course_height_mm=65.0`、`effective_interlocking_length_mm=250.0` 和 `axial_force_interaction=False`。`initial_vertical_stress_MPa=0.20` 仅作为重力预分析模型及缺失 pier 轴力时的参考值；正式分析默认先完成一次重力预分析，再按各 pier 的实际初始轴压力重建其弯曲和剪切承载力骨架。推覆过程中承载力不再随瞬时轴力更新。

## 6. 当前代码采用的参数

`ifc_pushover_analysis.py` 和 `ifc_auto_builder.py` 的 Massawa 默认入口现已统一采用本文的基准参数：

```python
MasonryModelParameters(
    elastic_modulus_MPa=1400.0,
    shear_modulus_MPa=470.0,
    compressive_strength_MPa=3.2,
    cohesion_MPa=0.07,
    diagonal_tensile_strength_MPa=0.10,
    brick_course_height_mm=65.0,
    effective_interlocking_length_mm=250.0,
    initial_vertical_stress_MPa=0.20,
    axial_force_interaction=False,
)
```

`ifc_pushover_analysis.py` 中的 `initialize_pier_capacity_from_gravity=True` 控制上述两阶段初始化，并把采用的逐 pier 轴力和平均压应力输出到 `gravity_initial_pier_axial_forces.csv`。

此前使用的 \(E=1900\ \mathrm{MPa}\)、\(G=570\ \mathrm{MPa}\)、\(f_m=6.3\ \mathrm{MPa}\)、\(c=0.23\ \mathrm{MPa}\) 和 \(f_t=0.345\ \mathrm{MPa}\) 可作为偏强对照，但不再作为默认值。参数调整后应重新执行模态、重力和双向推覆分析，并比较周期、屈服点、峰值基底剪力和极限位移。

## 7. 使用限制与后续工作

1. 现场照片只能识别砌体类型和大致砌筑形式，不能可靠确定 \(E\)、\(G\)、\(f_m\)、\(c\) 或 \(f_t\)。
2. 意大利既有砌体资料是材料与年代相近条件下的类比参考，不是 Massawa 实测数据库。
3. 如果建筑不同楼层、外墙和内墙使用了不同砖或砂浆，应分别设置材料组，而不是全部墙体共用一组参数。
4. 若能进行低干扰现场调查，优先测量砖尺寸、灰缝厚度、墙体厚度、砌筑方式、砂浆劣化和墙体连接；这些信息可首先改善砖层高度、咬合长度和材料情景选择。
5. 若后续只能增加少量力学试验，优先考虑双平板千斤顶获得砌体变形模量与受压响应，以及灰缝或墙片剪切试验校准剪切强度。模态实测也可用于反演整体有效刚度，但不能单独识别全部强度参数。

## 8. 参考资料

1. Eritrea Ministry of Information. *Massawa: “Pearl of the Red Sea”*. 2017. https://shabait.com/2017/08/23/massawa-pearl-of-the-r-ed-sea/
2. Eritrea Ministry of Information. *Massawa’s Stunning Edifice*. 2018. https://shabait.com/2018/06/25/massawas-stunning-edifice/
3. Sewasew, Y. T., Teklemariam, M., Teame, B., and Tesfamariam, S. *Extension of HBIM to 3D city modeling: Application for the port city of Massawa, Eritrea*. Digital Applications in Archaeology and Cultural Heritage, 34 (2024), e00367. https://doi.org/10.1016/j.daach.2024.e00367
4. Ministero delle Infrastrutture e dei Trasporti. *Circolare 21 gennaio 2019, n. 7 C.S.LL.PP.: Istruzioni per l’applicazione dell’aggiornamento delle Norme tecniche per le costruzioni*. Gazzetta Ufficiale, 2019. https://www.gazzettaufficiale.it/eli/id/2019/02/11/19A00855/sg
5. Circolare 7/2019 表 C8.5.I 的在线整理页： https://www.edificiinmuratura.it/Pagina/397/tabella-c8-5-i

以上网页资料检索日期为 2026 年 9 月 2 日。
