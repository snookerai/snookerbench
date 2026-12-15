# 标准俯瞰筛选（DINOv3，不训练分类器）

只判断“标准俯瞰／非标准俯瞰／待复核”。不调用 VLM，不修改标注平台数据库。
这是原 DINO 特征流程的后处理工具；代码可独立迁移，不依赖本比赛的 scene 编号规则来猜答案。

## 方法与标签

- 使用人工选定的 context（通过 `--scope` 的 `context` 数组传入，同时包含标准与非标准示例）。
- 每帧与所有标准示例、非标准示例比较归一化余弦相似度；两侧各取最大值。
  差值 `delta = max_positive - max_negative`，大于0表示该帧更像标准俯瞰。
- 不平均20%、50%、80%三帧特征。至少2/3帧命中，scene标为 `standard_overhead`。
- 只有1/3命中仍收集为 `needs_review` 候选。正负帧并存时保留 `mixed=true`。
- 固定0.02相似度差以内留待复核，不以它冒充概率或校准置信度。
- `--geometry-audit` 用正示例的绿色台面边界交叉核对；差异只触发复核，不改人工标签、不删候选。
- `--dense-interval 0.5` 顺序解码全部scene，每0.5秒抽帧，模型只加载一次。
  加密证据用于发现混合镜头/额外候选，不改变“三帧2/3”主标签。

## 准确率口径

GT只取 `last_source=human` 且人工复核状态成立的记录；context、回放、AI自生成标签、无人复核样本不能当测试真值。
`evaluation.json` 给出两个评分范围的严格正确率、标准俯瞰命中、误收、漏检和待确认数。
待确认也留在正确率分母中，不能删难例刷分。召回率分母包括缺失/待确认的人工正例。
开发对照不是盲测，不证明未标注样本全部正确；换比赛需要重新验证示例和摄像机布局。
主标签准确率不等于 `sampled_pure` 可直接tracking的比例；复核标记单独保留。

## 运行

需要 snooker_view_classifier 已提取的 DINOv3 特征与帧清单（见该目录说明）。

```bash
DINO_ROOT=/path/to/view_classification/dinov3
FILTER_PY=python

# 快速三帧筛选，通常数秒；output必须是新的目录。
"$FILTER_PY" pipeline/snooker_overhead_filter/filter.py \
  --state "$DINO_ROOT/manual_annotation/annotation_state.json" \
  --scope /path/to/scope.json \
  --features "$DINO_ROOT/features" \
  --frame-manifest "$DINO_ROOT/preprocess/frame_manifest.csv" \
  --geometry-audit \
  --output "$DINO_ROOT/overhead_filter/NEW_RUN_NAME"

# 加密检查：以上命令再加下面参数（需要模型、transformers、OpenCV、ffprobe）。
export PYTHONPATH=pipeline/snooker_view_classifier
# --dense-interval 0.5 \
# --model /path/to/models/facebook--dinov3-vits16-pretrain-lvd1689m
```

`scope.json`只读取`context`数组，答案重新从当前人工记录冻结；不导入旧模型答案。
迁移时准备自己的state、frame_manifest、frame_embeddings和context数组，路径都由参数传入。
此版明确要求state覆盖范围内每scene有三帧；缺帧、重复ID、坏向量、坏视频会报错，不默默跳过。
类别id `category-3` 为标准俯瞰、`category-8` 为回放；换标签体系应修改映射并重新测试。

## 结果在哪里 / 后续tracking

每次运行的output目录中：

- `labels.csv`：每个scene的主标签、混合/回放/复核标记、原视频路径。
- `predictions.json`：逐帧差值、帧路径/时间、几何核对，以及加密抽帧证据。
- `evaluation.json`：两个评分范围、误判/待确认/缺失列表。
- `references.json`、`state_snapshot.json`、`config.json`：冻结示例、真值和输入哈希。
- `run.json`：运行状态、完成数量与汇总。
- `dense_cache/`：逐视频加密特征，原子保存，可断点续跑。
- `collection/sampled_pure/`：抽样全部为俯瞰且没有已知复核问题的视频快捷链接。
- `collection/mixed/`：2/3达标，但已观察到其他镜头的视频快捷链接。
- `collection/needs_review/`：回放、少数命中、低间隔、人工分歧或几何异常的候选链接。

链接不复制素材，也不修改源文件。少数命中与回放会保留，不能拿去直接算准确率。
`sampled_pure`只表示**在所检查的帧中纯俯瞰**；0.5秒采样仍可能漏掉更短的切镜头。
当前不输出“精确俯瞰起止帧”，dense时间是相对视频的近似采样时间。
tracking应在每次切镜头时重置轨迹；mixed/review要先定位切点再使用，不能跨镜头拼接白球轨迹。

## 断点与核验

相同命令加 `--resume` 可读取已完成的视频特征缓存。
输入state/scope/features/manifest、脚本、模型权重、encoder、模型配置或预处理配置改变时拒绝续跑，
要求新output；不允许拿旧缓存掩盖新模型/新标签。输出不会覆盖别的运行目录。
容器的估计帧数和解码数量不一致时，独立调用ffprobe逐帧计数确认；真正少解码一帧也报错。

```bash
"$FILTER_PY" -m unittest discover \
  -s pipeline/snooker_overhead_filter -p 'test_*.py'
```

本工具不自动开启定时任务，也不使用VLM结果作为真值。
