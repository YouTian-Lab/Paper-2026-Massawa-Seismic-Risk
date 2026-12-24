# Rinaldin 模型是否显式切换破坏模式的核对

核对日期：2026-08-27。

## 结论

未在 Rinaldin 博士论文、2016 年小论文或同期会议论文的公开说明中找到“先判定剪切/弯曲控制，再关闭另一类弹簧非线性”的算法。相反，博士论文第 2.3.4 节明确说明：同一墙板中同时设置剪切和弯曲弹簧，模型依靠各弹簧形成的刚度与承载力比例自动捕捉剪切或压弯破坏。

博士论文第 2.3.4 节原文要点：

> Il modello sviluppato consente di cogliere automaticamente il tipo di collasso ... grazie alla presenza dei due tipi di molle nello stesso pannello murario e ai rapporti di resistenza e rigidezza che si vengono a sviluppare.

其含义是：模型通过同一墙板内两种弹簧以及它们的承载力、刚度比例自动捕捉破坏类型。紧接着原文指出，串联弹簧之间的刚度比例控制内力分配，并由此决定单个弹簧的破坏类型。

博士论文第 2.3.5.2 节所说的“attivando il diverso tipo di molla”，结合上述建模说明，应理解为不同试件自然激活不同弹簧的非线性响应，而不是程序通过条件判断停用另一种弹簧。

2016 年小论文的模型描述同样是在构件两端设置非线性弯曲弹簧、中部设置非线性剪切弹簧；第 3.1 节仅分别给出 HW 的弯曲循环校准参数和 LW 的剪切循环校准参数，没有给出破坏模式切换条件。

同期会议论文摘要说明，两端弯曲弹簧与中部剪切弹簧共同组成宏单元，最终循环响应会根据墙体高宽比和轴压力自行适应；同样未提到关闭非控制弹簧。

## 来源

1. Giovanni Rinaldin, *Modellazione e analisi non lineare di strutture in muratura e in legno*, 博士论文，第 2.3.1、2.3.4、2.3.5.2 节：[University of Trieste repository](https://www.openstarts.units.it/bitstream/10077/8643/1/RINALDIN_PhD_thesis.pdf)
2. Giovanni Rinaldin, Claudio Amadio, Lorenzo Macorini, “A macro-model with nonlinear springs for seismic analysis of URM buildings,” *Earthquake Engineering & Structural Dynamics*, 45(14), 2261–2281, 2016, DOI: [10.1002/eqe.2759](https://doi.org/10.1002/eqe.2759); [accepted manuscript repository record](http://hdl.handle.net/10044/1/33099)
3. Giovanni Rinaldin, Claudio Amadio, “Static and dynamic analysis of masonry buildings using a new macroelement within the equivalent frame method,” 16th International Brick and Block Masonry Conference, 2016: [University of Trieste record](https://hdl.handle.net/11368/2922510)
