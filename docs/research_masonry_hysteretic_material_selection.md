# 砌体整体代理模型滞回材料选择检索记录

检索日期：2026-09-07

## OpenSees 模型能力

- OpenSees `Hysteretic`：双线性或三线性包络线，使用 `pinchX`、`pinchY` 表示捏拢，并通过延性、耗能和 `beta` 描述有限的损伤及卸载刚度退化。参数自由度较少。
  - https://opensees.github.io/OpenSeesDocumentation/user/manual/material/uniaxialMaterials/Hysteretic.html
- OpenSees `Pinching4`：正负向各四点包络线，可分别控制卸载刚度、再加载刚度和强度退化，并可按位移或耗能累积损伤。
  - https://opensees.berkeley.edu/wiki/index.php/Pinching4_Material
- OpenSees `IMKPinching`：带捏拢的改进 Ibarra–Medina–Krawinkler 模型，显式包含屈服、峰值、峰后、残余强度、极限位移以及四类循环退化参数。
  - https://opensees.github.io/OpenSeesDocumentation/user/manual/material/uniaxialMaterials/IMKPinching.html
- OpenSees `BoucWenInfill`：面向填充墙和砌体墙的平滑 Bouc–Wen 模型，可描述捏拢、刚度退化和强度退化；原始应用重点是砌体填充框架，且其对正负不对称包络的直接控制弱于 `Pinching4`。
  - https://opensees.github.io/OpenSeesDocumentation/user/manual/material/uniaxialMaterials/BoucWenInfill.html
- OpenSees `HystereticSM`：允许多点正负包络线，适合改善单调骨架拟合，但其退化与捏拢规则仍与 `Hysteretic` 同类。
  - https://opensees.github.io/OpenSeesDocumentation/user/manual/material/uniaxialMaterials/HystereticSM.html

## 砌体相关研究

- Di Trapani 等关于砌体填充墙的综述与 OpenSees 建模研究指出，`Pinching4` 可用于再现砌体填充墙循环响应。
  - DOI: 10.1016/j.engstruct.2017.07.002
  - https://www.sciencedirect.com/science/article/pii/S0141029617303796
- Rinaldin 与 Amadio 的砌体宏单元研究采用针对弯曲和剪切的不同循环规律，并考虑刚度、强度退化及轴压影响；说明单一低参数滞回规则难以完整替代详细宏单元响应。
  - https://arts.units.it/handle/11368/2942972
- Addessi 等的等效框架研究采用带损伤变量的平滑滞回模型，以再现砌体循环加载中的刚度和强度退化。
  - https://iris.uniroma1.it/handle/11573/1341517
- 一项等效 SDOF 倒塌评估研究强调，代理模型应同时标定峰后刚度、捏拢、刚度退化和强度退化，而不仅是单调骨架。
  - DOI: 10.1016/j.engstruct.2023.117213
  - https://www.sciencedirect.com/science/article/abs/pii/S0141029623016280

## 针对当前项目的判断

当前三维宏模型曲线表现出包络线非对称、卸载/再加载刚度变化及循环路径退化。`Hysteretic` 仅标定一个 κ 无法同时拟合这些特征。首选 `Pinching4` 作为整体 SDOF/MDOF 层间弹簧代理；若优先追求平滑滞回和动力分析数值稳定性，可把 `BoucWenInfill` 作为第二候选；若研究重点是倒塌和显著峰后退化，可把 `IMKPinching` 作为对照模型。
