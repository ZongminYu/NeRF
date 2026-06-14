# 汇报建议提纲

## 0. 配套材料

- 理论学习材料：`docs/report_theory_notes.md`
- 标准化表格与失败案例：`docs/report_tables_and_failures.md`

## 1. 选题动机

- 单目视频容易获取
- 传统 2D 拼接对遮挡和视差处理有限
- NeRF 能学习连续 3D 表示，更适合做视角外推和场景补全展示

## 2. NeRF 核心思想

你可以用一句话解释：

> NeRF 用神经网络表示场景中每个 3D 点在不同视角下的颜色与密度，再通过体渲染合成图像。

## 3. 运行流程

1. 从单目视频抽帧
2. 估计每帧相机位姿
3. 为像素发射射线
4. 沿射线采样 3D 点
5. 用位置编码 + MLP 预测颜色和密度
6. 用体渲染积分得到像素颜色
7. 与真实图像做重建损失训练

## 4. 建议展示的图

### 方法理解图

- `method_overview.png`
- `feature_field_construction.png`
- `positional_encoding.png`
- `ray_sampling.png`

### 训练过程图

- `loss_curve.png`
- `camera_poses.png`

### 结果图

- `render_summary.png`：GT / Render / Depth / Opacity
- `ray_weights.png`：展示某条射线在哪些深度段贡献最大
- `orbit.gif`：环绕视角视频
- `nerf_story.mp4`：把输入帧、相机运动、射线采样与最终结果串起来的视频

## 5. 可以讲的优点

- 能做新视角合成
- 结果连续、细节自然
- 比传统纯图像拼接更接近 3D 建模思路

## 6. 可以主动承认的局限

- 训练慢
- 对位姿质量敏感
- 对动态物体和模糊较敏感
- 真正“补全”依赖已有视角覆盖，不是凭空幻想完整场景
