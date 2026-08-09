# VoxDet 在线多帧融合

统一入口是 `model.temporal_fusion`。默认输入当前帧及三帧历史，历史顺序为
`t-1, t-2, t-3`，只使用过去帧。图像、相机参数、每帧 stereo depth 和
LiDAR-to-world pose 都按同一时间顺序进入模型。

## 实现路径

- 2D：冻结 GMFlow 计算双向光流；越界、forward-backward consistency、离线
  flow validity 以及 optical-flow/pose-depth rigid-flow 残差共同产生可靠性掩码。
  历史 neck feature warp 到当前帧后，仅在时间维做 masked attention。
- Depth：默认 `decouple_depth=True`，时序特征只进入 context，当前帧 depth
  预测继续使用未融合特征。
- 3D：每一历史帧使用自己的 stereo depth 独立 lifting，通过 SemanticKITTI
  pose 对齐到当前坐标。融合只发生在同一对齐体素的时间维；当前可见体素会
  降低历史权重，当前隐藏而历史可见体素保留完整历史权重。
- 2D 和 3D 融合都有零初始化 residual gate。没有历史或 gate 为零时，输出与
  单帧输入逐元素一致。

## 主消融

`configs/temporal_ablation/` 包含 S0--S7。运行示例：

```bash
bash tools/run_temporal_ablation.sh S6
```

脚本固定 `seed=42`，每个配置只执行一次。`all` 会顺序执行八个实验，不会添加
额外随机种子。所有配置继承单帧 baseline 的初始化 checkpoint、优化器、训练
步数和学习率策略。

## 后续消融

`configs/voxdet-semantickitti-cam-temporal-sweep.py` 用环境变量覆盖最佳主实验：

| 变量 | 示例 |
|---|---|
| `TEMPORAL_HISTORY` | `1`, `2`, `3` |
| `TEMPORAL_ALIGNMENT` | `none`, `flow`, `pose`, `flow_pose` |
| `TEMPORAL_BIDIRECTIONAL` / `TEMPORAL_DYNAMIC_MASK` | `0` 或 `1` |
| `TEMPORAL_FUSION_2D` | `mean`, `cosine`, `masked_attention` |
| `TEMPORAL_FUSION_3D` | `mean`, `masked_attention` |
| `TEMPORAL_DECOUPLE_DEPTH` | `0` 同时融合，`1` 仅 context |
| `TEMPORAL_INJECTION` | `classification`, `regression`, `both` |
| `TEMPORAL_HIDDEN_CE_WEIGHT` | `0.5` |
| `TEMPORAL_KL_WEIGHT` | `0.1` |
| `TEMPORAL_PROFILE_EFFICIENCY` | `1` 记录延迟、显存和缓存 |
| `TEMPORAL_COMPUTE_REGION_METRICS` | 延迟实验设为 `0` |

有效性过滤对应：仅越界=`BIDIRECTIONAL=0,DYNAMIC_MASK=0`；加入双向一致性=
`1,0`；再加入动态过滤=`1,1`。

## 指标与效率

验证/测试除常规 IoU/mIoU/各类 IoU 外，还记录 current-visible、history-visible-
current-hidden、current-unobserved、静态类和动态类的 IoU/mIoU，以及连续预测
变化率。`compute_region_metrics=True` 会在纯 2D/S0 评估时额外 lifting 历史帧来
构造区域掩码；做延迟/显存基准时必须关闭它，以免把指标构造开销计入模型。
连续变化率应使用单卡、按 frame id 顺序评估；多卡 sampler 不保证相邻帧落在
同一 worker，因此非连续帧会被有意跳过。

可选辅助损失为 `hidden_ce_weight=0.5` 和 `kl_weight=0.1`。后者约束动态过滤后
静态有效体素上的当前/历史对齐 3D feature distribution。
