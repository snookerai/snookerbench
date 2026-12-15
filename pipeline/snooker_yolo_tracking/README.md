# 标准俯瞰：YOLO 找白球 → TAPNext++ 逐帧追踪 → 分杆

完整入口 `run_all.py`，串联推理、顺序取证据帧和复核标记。独立输出目录，不更改镜头标注，不修改旧跟踪框架。

1. 读取 `--annotation-state` 指定的镜头标注 `annotation_state.json`（只读）和项目目录中的 `manifest.labels.json`。
2. 当前人工标签优先，继承标签次之；只取 normal 且标签名称精确为“标准俯瞰”的视频，不包括放大、回放。
3. 冻结完整标注快照、候选清单（数量依运行时标签而变）、本轮输入哈希和代码/模型哈希。
4. YOLO 球台模型确定台面及裁剪区；球模型在台面内找到唯一 `cue_ball`，置信度至少0.35、框半径3–30像素。多候选不随意选最高分。
5. YOLO 仅用于初始化/重新初始化；每个后续帧沿用已有 TAPNext++ 连续模式，保留不可见时的估计并显式标记。模型每个进程加载一次。
6. 复用既有 `snooker_result_pack/keypoints.py`：5帧中值平滑、速度阈值、0.6秒运动间隔合并、0.35秒静止证据、RDP轨迹折点。一次视频可以产生多杆。
7. P1只有在前方存在静止证据时才叫静止起点；P2不是固定“击球/碰撞点”，转向点只标为碰球/吃库候选。直线轨迹额外中点仅叫采样点。缺前/后静止证据的保留为不完整候选。

本流程用于检查实际跟踪和分杆效果，不能把自动覆盖率称为正确率。镜头切换不跨段连线，未知坐标不填0。
目前尚不做球体接触验证、遮挡物理重建或白球入袋/重新摆球的自动判定；这些属于后续corner case。

运行方式（建议使用独立依赖环境，不改变现有 torch 环境）：

```bash
CUDA_VISIBLE_DEVICES=0 $RUN_PYTHON run_all.py \
  --project $PROJECT \
  --annotation-state $ANNOTATION_STATE \
  --tools $TOOLS \
  --segments segment-000003 segment-000009 \
  --output $OUTPUT
```

`$PROJECT` 为含 `manifest.labels.json` 的分镜目录，`$TOOLS` 为含 `snooker_ball_tracking`、`snooker_result_pack` 的目录，`$OUTPUT` 必须是新目录。

输出：`status.json`、`cohort.json`、`seed_detections.jsonl`、`postprocess_v2.json`，以及 `tracking/review_notes.json`。
每片段包含 `overlay.mp4`、`tracks.csv/json`、`shots_v2/keypoints.csv/json`、每杆轨迹PNG和每个P点的证据帧。
请以 `shots_v2` 为准：原框架的 OpenCV 随机跳帧在 GPU 编码视频中可能取错图，已改为顺序解码。
`shots/` 保留原版后处理用于溯源，其证据图不应用于判断坐标正确率。
临近的几何折点会合并显示，同时保留原始点及帧号；图顶增加80像素标题区，JSON坐标仍为原视频坐标。
`tracking/review_notes.json` 把缺起止静止证据、低可见度和疑似遮挡往返漂移单列为复核候选。
其余也只是未人工确认的击球候选，不能称为确定击球或真值。所有逐帧轨迹及原候选保留。
JSON中的source_frame_index是整场原片帧号；frame_index是当前切片帧号。轨迹为原图像素坐标。

只使用一张GPU，PyTorch分配上限为该卡总显存28%；启动时不足5GiB空闲则退出。不会终止或改动其他作业。
输出目录存在即拒绝启动；需要更改配置时使用新版本目录。
