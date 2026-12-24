# Rinaldin 等（2016）第 3.1 节 OpenSeesPy 验证记录

## 1. 模型与运行条件

- 单位制：N-mm-MPa。
- 试件：Pier LW、Pier HW 和孤立 Spandrel。
- 构件模型：`RinaldinMasonryPierElement` 和 `RinaldinMasonrySpandrelElement` C++ 宏单元；四节点显式内部转角，不再做内部静力凝聚。
- 自定义材料：`RinaldinMasonryShear` 和 `RinaldinMasonryFlexural`。
- 弯曲弹簧初始刚度按论文式（5）取 $8EI/h$。
- Pier 弯曲弹簧按博士论文 M1 验证中的峰值位置，在 $0.5\varphi_u=0.004\ \mathrm{rad}$ 达到 $M_{max}$，之后采用近似零刚度的平台段。
- Spandrel 端部弯曲按论文第 2.4.1 节采用三折线 $M$-$\theta$ 骨架和 `RinaldinMasonryShear` 退化规则，在 $0.008\ \mathrm{rad}$ 下降至 $0.8M_{max}$。
- Pier 形状系数自动取 $\xi=\min(\max(h/b,1.0),1.5)$，LW 和 HW 分别为 `1.35` 和 `1.5`。
- LW 按试验加载制度采用 `±1.5 mm×2、±3 mm×2、±4.5 mm×2、±6 mm×3、±8 mm×1`。
- HW 按试验加载制度采用 `±2.5、±5、±7.5、±10、±12.5 mm`，每级两个循环。
- 循环分析采用自适应位移增量：最大增量为 `0.02 mm`，不收敛时逐次减半，最小允许增量为 `0.001 mm`；孤立 Spandrel 仍采用统一漂移制度，最大位移为 `4 mm`。
- Pier 弯曲滞回参数采用 `DEFAULT_FLEXURAL_CD = 0.1`；该参数不用于 Spandrel 端部弯曲。
- 剪切弹簧反向目标取反向历史极值；若反向一侧尚未加载过，则以反向屈服点作为目标，之后沿包络继续发展。
- 求解器采用 `KrylovNewton` 和 `DisplacementControl`；减小到最小增量后仍不收敛才终止当前构件分析。

## 2. 关键结果

结果读取自 `results/single_building/validation/rinaldin_section31/rinaldin_section31_summary.json`。

| 试件 | 名义控制弹簧 | 预测承载力（kN） | 负向峰值（kN） | 正向峰值（kN） | 耗能（kN·m） | 理论初始刚度（N/mm） | 数值初始刚度（N/mm） |
|---|---|---:|---:|---:|---:|---:|---:|
| Pier LW | 中央剪切弹簧 | 82.336 | -79.332 | 82.336 | 0.847 | 65559.912 | 65559.912 |
| Pier HW | 端部弯曲弹簧 | 66.597 | -66.597 | 66.597 | 1.674 | 33928.571 | 33928.571 |
| Spandrel | 中央剪切弹簧 | 68.400 | -68.328 | 68.328 | 1.252 | 451516.594 | 316496.934 |

专用小增量测试采用 `0.0005 mm` 首步，三个构件的数值初始刚度均与串联理论值一致。上表正式循环中的 Spandrel 首个记录点为 `0.02 mm`，已经不能用于估计严格的初始切线刚度。

## 3. 弹簧承载力

单个端部弯曲弹簧的弯矩按 $V=2M/h$ 折算为构件侧向力。

| 试件 | $M_{cr}$（kN·m） | $M_{max}$（kN·m） | 开裂折算侧向力（kN） | 极限折算侧向力（kN） | 剪切弹簧采用值（kN） |
|---|---:|---:|---:|---:|---:|
| Pier LW | 46.618 | 66.597 | 69.063 | 98.662 | 82.336 |
| Pier HW | 46.618 | 66.597 | 46.618 | 66.597 | 68.023 |
| Spandrel | 149.333 | 213.333 | 298.667 | 426.667 | 68.400 |

Pier LW 的剪切计算值为：

$$
V_{sliding}=82.336\ \mathrm{kN},\qquad
V_{diagonal}=105.738\ \mathrm{kN}.
$$

程序按论文取两者较小值建立剪切骨架。该取值只决定现象学剪切弹簧的峰值，并不能区分实际裂缝属于滑移还是对角开裂。

## 4. 结论与局限

- 四节点显式宏单元下 HW 和孤立 Spandrel 完成规定循环；LW 在约 `5.27 mm` 处真实不收敛，不再输出内部弹簧爆炸结果。
- 3.2 节 Wall D 已切换到四节点显式宏单元，可到达 `+2.667 mm` 峰值，但在反向加载时仍收敛失败；该结果不作为完整复现结果。
- LW 的剪切弹簧第三骨架段斜率为负，材料下降段实现正确。
- 固定半循环等分对 LW 的峰值与反转分支十分敏感；采用最大 `0.02 mm` 的自适应增量后可以完成全部加载历史。
- 当前 Spandrel 是孤立构件近似。论文试验采用由两段 pier 和一段 spandrel 组成的 H 形试件，因此不能直接将论文装配体约 `10 mm` 的加载位移施加到孤立 spandrel；定量复现仍需建立完整 H 形边界条件。
- 当前结果用于验证材料实现、构件组装和输出流程，不视为对论文试验曲线的完整定量复现。

## 5. 输出与重跑

- 位移-力历史：`results/single_building/validation/rinaldin_section31/rinaldin_section31_hysteresis.csv`
- 结果汇总：`results/single_building/validation/rinaldin_section31/rinaldin_section31_summary.json`
- 矢量图：`figures/validation/rinaldin_section31_hysteresis.pdf`

在项目根目录运行：

```powershell
.venv\python.exe src\single_building\test_rinaldin_section31_openseespy.py
```
