# 单体建筑危险性曲线和损伤年均超越次数

## 实现前提与正文组织

- 3.2 节之后增加 Seismic hazard curve：交代三组震源模型、475/975/2475 年三个点、Bradley 双曲线、拟合方式、三张图及外推限制。
- 5.6 节之后增加 Risk assessment：交代 0.4 s 强度指标、现有双向易损性、危险性卷积、三模型风险表及外推贡献，不重新运行结构分析。
- 仅增加用户指定的数据曲线，不替换既有手绘模型图，也不另加无关示意图。

## 原文与数据来源

Bradley et al.（2007），Improved seismic hazard model with application to probabilistic seismic demand analysis，Earthquake Engineering & Structural Dynamics，36(14):2211–2225，DOI：https://doi.org/10.1002/eqe.727 。

已核对 Zotero 原文第 2214–2215 页式（3）、（4a）及（5）：模型为 ln(lambda)=ln(lambda_asy)+alpha/ln(Sa/Sa_asy)，用对数年超越率残差拟合。三个点刚好确定三个参数，没有残差自由度，不能由零残差推出外推可靠。原文也明确提醒外推局限。

已有文献 BFNSYJYL 位于“地震危险性分析”。根据用户此前允许在无法追加集合时重复导入的授权，本次通过 Connector 导入条目 87MPIWUM 至 Massawa，用 Better BibTeX 的实际键 bradleyImprovedSeismicHazard2007a。Crossref 刊名的 HTML &amp; 仅在导出书目中作显示转义清理。

原始 PSHA：data/Record Selection for Massawa - period adjusted/Massawa_CY14_BSSA_Akkar_Normal_Vs300.mat，与 Record_MassawaInfo.mat 中记录的原始文件名一致。

- 使用 PSA_fractile_CDF_smooth、PSA_fractile_CDF_sz、PSA_fractile_CDF_combined，而不是 CMS。
- 原始回归周期为 475、975、2475 年；年超越率为 1/R。
- 原始周期包含 PGA、0.05、0.1、0.2、0.3、0.5、1、2、3 s；图中选取 PGA、0.3、1、3 s。
- 风险指标与现有 IDA 一致，为 0.4 s；在每一条 UHS 的 0.3/0.5 s 点之间进行 log(T)-log(Sa) 插值后，独立拟合该周期的三点危险性。
- Combined 的 0.4 s 三点为 0.298604、0.425116、0.639388 g。旧正文中的 0.276138 g 实际来自选波目标 CMS，不是 UHS；现有 IDA 元数据也明确名为 reference_cms_sa_g。本次仅修正文稿的来源说明，不改 IDA 或地震波。
- 风险使用 results/single_building/bim/damage_fragility_analysis/damage_state_fragility_parameters.json 中的 DS1--DS4 参数，不重复拟合，也不把 0.3 s 图直接与 0.4 s 易损性相乘。
- 三种震源模型复用同一组现有双向易损性，以比较危险性模型差异；未重新选择各模型的地震波，因此这一比较不是对各分支地震动特征的完整重分析。

## 计算与限制

在 ln(Sa) 空间数值积分 P(DS>=s|Sa)|d lambda|，并以分部积分形式 E[lambda(C)] 独立核验；C 为给定 DS 的对数正态极限强度。

结果包含 below_calibration_fraction、within_calibration_fraction、above_calibration_fraction，分别表示风险密度在最低标定强度以下、标定区间内、最高标定强度以上的积分贡献。Combined 的 DS1 低强度外推贡献约为 94.2%，DS4 高强度外推贡献约为 29.6%。这些是参数模型条件下的风险估计，不是由三点数据单独验证过的全区间预测。后续可从已保存 PSHA 样本提取更多危险性点进行敏感性分析。

## 使用与输出

运行 `python src/single_building/seismic_risk_analysis.py`。参数均在文件顶部，包括输入路径、0.4 s 风险周期、绘图范围、图幅和字号。不运行 PSHA 或 OpenSees。

- results/single_building/bim/seismic_risk_analysis：hazard_points.csv、hazard_curves.csv、damage_state_annual_exceedance.csv/json、analysis_metadata.json。
- figures/single_building：seismic_hazard_curve_smoothed_seismicity.pdf、seismic_hazard_curve_seismic_zone.pdf、seismic_hazard_curve_combined.pdf；同名 PDF 自动复制到论文 figures。
- 论文 tables/damage_state_annual_exceedance.tex：由脚本生成，通过正文 input 引入，重运行会更新表值，不会自动改写正文中的解释性数字。

5 项轻量测试检查已知参数恢复、单调性、非法数据拒绝、周期插值、阶跃易损性极限，以及两种风险积分的一致性。全部不依赖 OpenSees。
