# Massawa 单体砌体建筑手动 OpenSeesPy 建模

## 输入

当前单体建筑流程不再自动读取 IFC，也不再自动识别墙线、洞口和轴线。请手动打开：

`src/single_building/manual_massawa_opensees.py`

在文件顶部的“用户输入区”填写：

- `STOREYS`：三层标高，字段用 `z_bottom_mm`、`z_top_mm`。
- `NODES`：墙体两个方向中心线交点，字段用 `x_mm`、`y_mm`、`z_mm`。
- `RIGID_DIAPHRAGMS`：每层刚性楼板主从节点。
- `NODE_MASSES_TONNE`：楼层质量分配；N-mm-s 单位下质量单位为 tonne。
- `ELEMENTS`：手动识别的 `pier`、`spandrel` 和 `rigid_link`，截面字段用 `width_mm`、`depth_mm`。竖向 `pier` 还必须填写 `wall_axis`、`wall_axis_vector` 或 `wall_axis_angle_deg`，用于说明墙片在平面内的方向。

单位约定：

- 几何：mm。
- 力：N。
- 应力/弹性模量：MPa，也就是 N/mm²。
- 质量：tonne，适配 N-mm-s 动力单位。


## 推荐编号规则

节点编号采用“层顺序 + 层内节点编号”：

```python
node_tag(floor_index, node_index)
```

例如：

```python
{"tag": node_tag(1, 1), ...}
{"tag": node_tag(2, 1), ...}
{"tag": element_tag(), "i": node_tag(1, 1), "j": node_tag(2, 1), ...}
```

其中 `floor_index` 可按标高顺序取 `0, 1, 2, ...`，`node_index` 是该层内的节点编号。这样后面定义构件时，可以用同样的 `node_tag(floor_index, node_index)` 找到对应节点。


坐标查询 helper：

```python
x, y = node_xy(1, 34)
x, y, z = node_xyz(1, 34)
x2, y2 = offset_xy(1, 34, dx_mm=500, dy_mm=0)
```

`offset_xy()` 会基于已有节点返回偏移后的坐标，适合填写相对坐标。注意：如果你想在 `NODES` 列表内部引用前面节点的坐标，建议用 `make_node(...)` 定义节点，因为它会在生成节点时同步登记坐标。
单元编号仍然用递增函数：

```python
element_tag()
```

## 运行

在项目根目录运行：

```powershell
uv run --locked python -m single_building.manual_massawa_opensees
```

首次运行前，在仓库根目录安装项目指定的定制 OpenSeesPy 和其他依赖。

```powershell
uv sync --locked
```

## 建模约定

- `pier`：竖向墙肢，节点建议放在两个方向墙体中心线交点；`wall_axis="X"` 表示墙沿全局 X 方向，`wall_axis="Y"` 表示墙沿全局 Y 方向，斜墙可用 `wall_axis_angle_deg` 或 `wall_axis_vector`。
- `spandrel`：门窗洞口上方的可变形窗间墙。
- pier/spandrel 默认使用 masonry 材料，不需要在构件里写 material。
- rigid_link 默认使用 rigid 材料，也不需要写 material。
- 完整无洞墙可按相邻墙交点半跨分配等效宽度，然后在对应交点处填入 pier。

## 后续扩展

模板默认使用 `elasticBeamColumn`。如果需要非线性，可在同一文件中把 `pier/spandrel` 替换为零长度弹簧、集中塑性铰或自定义材料模型。

## 双向材料标定

整栋 IFC 模型的标定使用双向单调和往复推覆结果，运行顺序见[单体建筑分析说明](../src/single_building/README.md)。

```powershell
uv run --locked python -m single_building.hysteretic_calibration
```

X、Y 向均采用 `MasonryBendingMat`。单调标定从推覆曲线直接提取初始刚度和峰值力，再用最小二乘法拟合屈服力与峰值位移。固定单调骨架后，分别标定两个方向的循环参数。标定结果与损伤状态阈值保存在 `results/single_building/bim/hysteretic_calibration/`。
