# Monocular Video NeRF Course Project

这是一个**自研的、面向课程汇报的最小 NeRF 项目骨架**。目标不是直接复现某个开源仓库，而是借鉴经典 NeRF 的思路，自己实现一套适合大作业展示的训练、渲染和可视化流程。

## 这个选题适不适合做大作业？

**适合，但要收敛题目表述。**

推荐把题目表述为：

> 基于单目视频多帧观测的静态场景 NeRF 重建与新视角/全景补全

这样比“单张图像补全全景”更严谨，因为 NeRF 本质上依赖：

1. **同一静态场景的多帧观测**
2. **每一帧对应的相机位姿**
3. **体渲染得到新视角图像**

所以它更准确地说是：

- 从单目视频中恢复一个隐式 3D 场景表示
- 再从未观测过的视角进行渲染
- 在视觉上表现出“视野扩展”“场景补全”“环绕观察”的效果

## 课程汇报建议

你可以把汇报逻辑组织成四段：

1. **NeRF 是什么**：用 MLP 学习场景的密度和颜色场
2. **NeRF 怎么运行**：射线采样、位置编码、体渲染、重建损失
3. **效果如何**：输入视角 / 新视角 RGB / 深度 / 透明度 / 相机轨迹
4. **我们的实现与改进**：面向单目视频数据、输出汇报中间产物、保留可解释可视化

## 仓库结构

```text
configs\                 预留配置目录
docs\                    汇报说明和数据准备文档
outputs\                 训练结果、可视化图、渲染视频
references\              仅供学习的参考仓库，不作为作业主体提交
scripts\                 训练、渲染、生成汇报图的脚本
src\course_nerf\         自己实现的 NeRF 核心代码
```

## 已拉取的参考仓库

这些仓库只用于**读思路、看接口设计、比对实现差异**：

- `references\nerf-pytorch`
- `references\PanoGRF`
- `references\Papers-in-100-Lines-of-Code`

## 我们自己的实现包含什么

- Blender / `transforms.json` 风格数据读取
- 基础 pinhole 相机射线生成
- 位置编码
- NeRF MLP
- 体渲染
- 训练脚本
- 汇报图生成脚本
- 单目视频抽帧脚本
- 相机轨迹图、损失曲线、RGB/Depth/Opacity 对比图、射线权重图、方法原理图

## 安装

```powershell
pip install -r requirements.txt
```

## 数据格式

当前训练代码直接支持类似 Blender / NeRF synthetic 的目录格式：

```text
your_scene\
  transforms_train.json
  transforms_test.json    # 可选
  images...
```

或者：

```text
your_scene\
  transforms.json
  images...
```

如果只有 `transforms.json`，代码会自动按 `--hold-every` 划分训练/测试帧。

## 典型流程

### 1. 从单目视频抽帧

```powershell
python scripts\extract_video_frames.py --video path\to\scene.mp4 --output data\scene_frames
```

### 2. 外部估计相机位姿

推荐使用：

- COLMAP
- nerfstudio 的数据处理工具

详情见 `docs\dataset_prep.md`。

### 3. 训练

```powershell
python scripts\train_nerf.py --dataset-dir data\lego --output-dir outputs\lego_demo --iterations 3000
```

### 4. 生成汇报图和演示结果

```powershell
python scripts\make_method_figures.py --output-dir outputs\method_figures
python scripts\render_report_assets.py --dataset-dir data\lego --checkpoint outputs\lego_demo\checkpoints\latest.pt --output-dir outputs\lego_report
python scripts\make_story_video.py --frames-dir data\tum_office\frames --trajectory-file data\tum_office\freiburg3_long_office_household-groundtruth.txt --output-dir outputs\tum_office_story
python scripts\make_process_animation.py --frames-dir data\tum_office\frames --trajectory-file data\tum_office\freiburg3_long_office_household-groundtruth.txt --output-dir outputs\process_animation
```

### 5. 量化评估

训练完成后，可以对训练集 / 测试集视角统一渲染并计算定量指标：

```powershell
python scripts\evaluate_nerf.py --checkpoint outputs\lego_demo\checkpoints\latest.pt --dataset-dir data\lego --output-dir outputs\lego_eval --split test
```

评估脚本会输出：

- `metrics.json`：均值 / 方差 / 每张图像的 MSE、PSNR、SSIM
- `per_image_metrics.csv`：便于直接整理进实验表格
- `figures\render_summary_*.png`：定量结果对应的可视化样例

如果你当前还没有准备好 `transforms.json` 风格数据，可以先生成一个最小合成场景跑通训练和评估流程：

```powershell
python scripts\create_toy_scene.py --output-dir tmp\toy_scene
python scripts\train_nerf.py --dataset-dir tmp\toy_scene --output-dir outputs\toy_scene_demo --iterations 300
python scripts\evaluate_nerf.py --checkpoint outputs\toy_scene_demo\checkpoints\latest.pt --dataset-dir tmp\toy_scene --output-dir outputs\toy_scene_eval --split test
```

## 适合放进 PPT 的图

- `method_overview.png`
- `feature_field_construction.png`
- `positional_encoding.png`
- `ray_sampling.png`
- `camera_poses.png`
- `loss_curve.png`
- `render_summary.png`
- `ray_weights.png`
- `orbit.gif`
- `nerf_story.mp4`
- `nerf_story.gif`
- `nerf_process_animation.mp4`
- `nerf_process_animation.gif`

## 说明

这份代码是为了课程项目做的**清晰版、可讲解版**实现，不追求工业级速度，也不追求完全复现论文全部细节。重点是：

- 结构清晰
- 容易汇报
- 方便插入中间结果图
- 便于后续按你的数据继续扩展
