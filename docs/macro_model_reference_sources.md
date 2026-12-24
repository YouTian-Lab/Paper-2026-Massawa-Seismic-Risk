# 宏单元建模方法的引用来源核对

核对依据：Rinaldin、Amadio 和 Macorini（2016），10.1002/eqe.2759，原文第 2.1–2.4 节及参考文献表。这里只补充方法出处，不改分析代码、参数或结果。

| 正文内容 | 原文出处链 | 本文处理 |
|---|---|---|
| pier–spandrel–刚域等效框架 | Rinaldin 引言及 [7] Magenes（2000）、[16] Penna et al.（2014） | 在建模开头直接引用 Magenes、Penna；弹簧实现仍引用 Rinaldin |
| 30°开洞角点投影及 pier 有效高度修正 | 第 2.1 节，明确引用 [7] Magenes（2000） | 引用两者；相邻层洞口匹配分组明确属于本文自动化实现 |
| 弹簧初始刚度 | 第 2.2 节式（4）–（6） | 明确引用 Rinaldin，不将实现细节错误归于其他宏单元 |
| 滑移抗剪能力 | 第 2.3.1 节式（9）–（13），引用 [38] Magenes and Calvi（1997） | 公式后增加该原始来源 |
| 对角开裂抗剪能力 | 第 2.3.1 节式（14），引用 [40] Turnsek and Sheppard（1980）；形状系数另见原文 [41] | 引用早期准则，同时明确公式按 Rinaldin 的表达采用；未声称原始会议论文已取得 |
| 剪切滞回刚度、强度退化 | 第 2.4.1 节，引用 [42] Tomaževič and Lutman（1996） | 退化规则引用原始来源；0.7、0.8 及位移参数按 Rinaldin 实现引用，不全部归为 1996 原文参数 |
| spandrel 交错咬合及抗剪强度 | 第 2.3.2 节式（15）–（17），引用 [37] FEMA 306（1998） | 增加 FEMA 306，保留 Rinaldin 作为采用和实现来源 |
| pier/spandrel 试验依据 | 第 3.1 节，[38] Magenes and Calvi（1997）及 [33] Gattesco et al. | 明确是 Rinaldin 使用的试验，不误写为 Massawa 建筑试验 |

## Zotero 与书目

- 已有 Massawa 条目复用：LVBAI4SZ（Magenes 2000）、IJTFBXNY（Magenes and Calvi 1997）、I87FGNGX（Tomaževič and Lutman 1996）、J2TIFC4Z（Gattesco et al. 2016）、7DNAIM85（Penna et al. 2014）。
- 新增：JH3YQIUL（FEMA 306）、I7JVHJYK（Turnsek and Sheppard 1980），均位于 Massawa；所有引文键和新增 BibTeX 来自 Better BibTeX。
- Gattesco 论文于 2015 年在线发表、2016 年卷期出版，沿用 Zotero 的 2016 年，不机械照抄 Rinaldin 参考文献的 2015 年。
- Turnsek 1980 会议论文目前仅由 Rinaldin 的参考文献核实，未取得原文，未填未经核实的页码或全名。
- Magenes 2000 的 Zotero 现有 volume=42 无法从 WCEE 原文确认，导出同步时省略该字段；未修改 Zotero 原条目。其会议文章标识为 1866。
- 原文 FEMA 273（1997）也用于极限剪切变形的取值；本次该参数仍直接引用 Rinaldin 的实现，没有声称 0.004 适用于所有砖砌体。

## 来源链接

- Magenes 2000 原文：https://www.iitk.ac.in/nicee/wcee/article/1866.pdf
- FEMA 306 机构目录：https://mitigation.eeri.org/resource-library/building-professionals/evaluation-of-earthquake-damaged-concrete-and-masonry-wall-buildings-basic-procedures-manual-fema-306
- Gattesco et al.：https://doi.org/10.1061/(ASCE)ST.1943-541X.0001418
