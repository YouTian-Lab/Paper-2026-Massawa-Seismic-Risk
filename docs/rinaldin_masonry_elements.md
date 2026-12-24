# Rinaldin 砌体宏单元

## 1. 功能

项目现在提供两个自定义 OpenSees 单元：

- `RinaldinMasonryPierElement`
- `RinaldinMasonrySpandrelElement`

它们把轴向弹簧、中央剪切弹簧和两端弯曲弹簧组装成一个四节点宏单元：两个外部
节点和两个内部转角节点。内部转角保留为全局自由度，不再做单元内部静力凝聚；
宏单元仍会在每个提交步读取轴向材料力，并更新 pier 的剪切和弯曲承载力。

当前实现支持二维 `ndm=2`、`ndf=3` 和三维 `ndm=3`、`ndf=6`。三维宏单元只
模拟墙平面内行为：构件轴向、墙面内横向和绕墙法向的转动有刚度；墙法向平移、
面外转动和扭转刚度均为零。因此，三维模型中没有刚度贡献的自由度必须由整体
结构的边界条件、楼板约束或其他构件约束，否则会形成机构。

## 2. 编译与部署

自定义单元源码位于：

`D:\C++ Programs\OpenSees\SRC\element\masonry\RinaldinMasonryElement.{h,cpp}`

编译 `OpenSeesPy` 后，将生成的 `OpenSeesPy.dll` 复制为项目环境中的：

`\.venv\Lib\site-packages\openseespywin\opensees.pyd`

完成后可用下面的命令确认命令已经注册：

```python
import openseespy.opensees as ops

ops.model("basic", "-ndm", 2, "-ndf", 3)
```

## 3. 直接使用单元命令

先创建四个节点和五个材料。节点顺序为外端、内端转角节点、另一端转角节点、另一端
外节点；材料 tag 的顺序是轴向、剪切、弯曲、刚性平动、刚性转动：

```python
ops.node(1, 0.0, 0.0)      # 外端
ops.node(2, 0.0, 0.0)      # 内端转角节点
ops.node(3, 0.0, 1900.0)   # 另一端转角节点
ops.node(4, 0.0, 1900.0)   # 另一端外节点
ops.uniaxialMaterial("Elastic", 1, 10000.0)
ops.uniaxialMaterial(
    "RinaldinMasonryShear", 2,
    Kel, Fy, K1pl, Fmax, K2pl, CF, alpha, beta, Uult,
)
ops.uniaxialMaterial(
    "RinaldinMasonryFlexural", 3,
    Kel, Fy, K1pl, Fmax, CC, CF, alpha, CD, Uult, K2pl,
)
ops.uniaxialMaterial("Elastic", 4, 1.0e12)
ops.uniaxialMaterial("Elastic", 5, 1.0e12)
```

### 3.1 Pier

```python
ops.element(
    "RinaldinMasonryPierElement", tag, iNode, iInnerNode, jInnerNode, jNode,
    axialMat, shearMat, flexMat, rigidTransMat, rigidRotMat,
    width, thickness, height, h0, fcm, cohesion, ft, kd, mu,
)
```

三维调用在几何参数末尾增加墙面内参考向量：

```python
ops.element(
    "RinaldinMasonryPierElement", tag, iNode, iInnerNode, jInnerNode, jNode,
    axialMat, shearMat, flexMat, rigidTransMat, rigidRotMat,
    width, thickness, height, h0, fcm, cohesion, ft, kd, mu,
    inPlaneX, inPlaneY, inPlaneZ,
)
```

该向量不能与构件轴线平行，用于确定墙面内横向。例如竖直墙段沿全局 Z 轴、
墙面内横向沿全局 X 轴时，参考向量为 `(1.0, 0.0, 0.0)`。

其中 `width`、`thickness`、`height`、`h0` 使用长度单位，`fcm`、`cohesion`、`ft` 使用应力单位。压力在单元内部按正值参与轴力相互作用，材料应力的正负号由 OpenSees 材料本身保留。

### 3.2 Spandrel

```python
ops.element(
    "RinaldinMasonrySpandrelElement", tag, iNode, iInnerNode, jInnerNode, jNode,
    axialMat, shearMat, flexMat, rigidTransMat, rigidRotMat,
    depth, thickness, length, cohesion, ft, interlock, course,
    alpha, adjacentStress, horizontalStress, beta,
)
```

三维 spandrel 同样在末尾增加 `inPlaneX inPlaneY inPlaneZ`。该向量只定义墙面
内方向，不会给墙法向增加额外刚度。

## 4. 推荐的项目接口

项目中的 `component_builder.py` 提供两个直接创建函数：

```python
from single_building.component_builder import (
    create_pier_coupled_element,
    create_spandrel_coupled_element,
)

create_pier_coupled_element(
    1, 2, pier_inputs,
    element_tag=201,
    node_tag_start=301,
    material_tag_start=301,
)

create_spandrel_coupled_element(
    3, 4, spandrel_inputs,
    element_tag=202,
    node_tag_start=401,
    material_tag_start=311,
)
```

函数会根据论文参数计算弹簧骨架、创建材料并写入自定义单元。三维模型会自动
把 `in_plane_reference` 转换为墙面内方向并传给单元；未给出时 pier 默认使用
全局 X，spandrel 默认使用全局 Z。返回值是普通字典，包含外部节点 tag、单元
tag 和材料 tag。

当前 `component_builder.py` 只保留上述 C++ 宏单元接口，并自动创建两个内部转角节点。

## 5. 单元响应

可以记录：

```python
ops.eleResponse(tag, "localForce")
ops.eleResponse(tag, "deformation")
ops.eleResponse(tag, "stiffness")
```

二维 `localForce` 的 12 个分量按四个节点的局部自由度排列：

`[外端3分量, 内端转角节点3分量, 另一端转角节点3分量, 另一端外节点3分量]`

`deformation` 的 4 个分量依次是：

`[轴向变形, 中央剪切变形, I 端弯曲转角, J 端弯曲转角]`

三维 `localForce` 有 24 个分量，排列为四个节点各自的
`[Fx, Fy, Fz, Mx, My, Mz]`。其中局部 `x` 为构件轴向，局部 `y` 为墙面内横向，
局部 `z` 为墙法向；实际只有 `Fx`、`Fy` 和 `Mz` 参与墙平面内刚度。

## 6. 当前限制

1. 三维单元只提供墙平面内刚度，所有无刚度的墙法向自由度需要由模型约束。
2. pier 的剪切和弯曲承载力会根据当前轴向材料力更新；spandrel 当前使用输入的相邻 pier 应力和水平压应力计算承载力。
3. 单元暂未实现并行分析所需的 `sendSelf/recvSelf`，当前用于 OpenSeesPy 单进程分析。
4. `RinaldinMasonryElement` 的材料参数仍由已有的 `RinaldinMasonryShear` 和 `RinaldinMasonryFlexural` 提供，材料骨架和滞回规则没有在单元中重复实现。
