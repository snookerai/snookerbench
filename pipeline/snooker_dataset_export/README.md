# Snooker 完整轨迹数据：导出与加载

本目录只负责数据，不包含 reward、训练启动或单点任务适配。

## 样本约定

- 一杆一条 JSONL；输入为原始的击球前 `input.jpg`，不使用画线结果图。
- `conversations` 只有 system / human 两个回合；human 包含 `<image>`。
- Prompt 从现有 `target_colour` 给出红球或具体的彩球；若具体目标身份未确认，但原数据已有 `ball_class` 红/彩标签，就据此明确红球或彩球，不猜具体彩球。标签来源也保留。
- `ground_truth.points` 为 `[[x1,y1],[x2,y2],...]`，长度可变、至少 3 点，无填充和截断。答案不放入输入回合，实际点数也不放入 Prompt。
- P1 是击球前母球中心，P2 是母球首次接触目标球时的母球中心（不是目标球球心或球体表面接触点）。之后按事件顺序保留吃库、再碰球/转向及终点。
- 坐标为 0–1000 整数：`floor(pixel_x / 1920 * 1000 + 0.5)`，y 对应 1080。只接受原管线 1920×1080 图片；没有无依据地缩放未知画布。
- 原始像素、时间、事件类型、定位状态和源训练标志保存在 `extra_info`。自动标注不等于人工验收；本工具不把源 `training_mask=false` 改为 true。
- **存疑不等于不导出**：只要事件点都已定位，`blockers`、观测缺口、待复核转向、K 球、低置信候选等标记均保留，不因这些标记排除。源 blockers/gaps 写入 `extra_info.source_event_blockers/source_observation_gaps`。
- 任何轨迹点缺失都排除，不删掉缺失点来凑完整序列，不用末次观测点代替停点。
- **每段连续得分（visit）的最后一杆一律排除，即使坐标完整。** 在任何质量筛选之前，从原始 `config.json/score_events` 的事件编号和时间确定末杆，并核对逐杆编号和得分时间。不是只排除整局最后一杆，也不是删除筛选后列表的最后一条。
- 无法核实某段末杆身份时，整段暂不导出，审计原因是 `visit_end_unresolved`。`next_shot_id=null` 也可能表示关联未知，不作为末杆依据。

示意标签（点数仅为示例，不是固定长度）：

```json
{"points": [[500, 500], [625, 556], [885, 741], [729, 648]]}
```

## 导出

需要 Python ≥3.10 和 Pillow。`--root` 是含 `inventory.json`、`_work/` 的现有标注目录；输出必须为新的相邻目录。

```bash
python export_dataset.py \
  --root /path/to/annotation_root \
  --output /path/to/snooker_trajectory_export \
  --test-fraction 0.1 --seed 42
```

只提供 `complete` 选择策略：排除任意点缺失的杆和每段连续得分的末杆，保留点完整但存疑的杆。不提供会额外排除所有存疑杆的 strict 模式。完全没有事件点的记录没有可导出的轨迹标签，单独计为 `no_event_points`；它与已有点序列但缺端点的杆分开统计。基础格式校验（至少三点、合法坐标、P1/P2 顺序、原图可读、红/彩标签可用）仍须通过。

`audit/shots.jsonl` 包含全部已完成事件结果的逐杆入选/排除原因。未完成 visit 不作为训练数据，计入 manifest。程序不修复、填补或修改源标注。

按“球员对阵 + 赛事年份/轮次 + 局号”划分，移除 Session 标记并合并 A/B 片段、逆序球员标题。约 10% **有合格样本的整局**进入 test，因此测试集杆数比例不必正好 10%。按固定 seed 的 SHA256 排序，保存 `splits.json`；不按 Python 随机 hash。重导出相同范围可用 `--split-manifest old/splits.json` 冻结划分；范围变化会明确报错，以免悄悄移动测试集。

导出会检查训练/测试的 frame_key 和图片 SHA256 不重叠。相同图片跨 split 时直接报错，不带泄漏继续导出。比赛内不同局仍可能出现在两侧，这是有意采用的整局划分，不是整场比赛隔离。

## 训练时加载

整个导出目录可搬移或作为 ModelScope 数据仓库上传；图片路径相对 JSONL 所在目录，不依赖生成机器上的绝对路径。不要只下载 JSONL 而遗漏 images。

新加载检查要求 `selection_policy_version=3` 和已核实的非末杆身份；目录版本与 schema/policy 版本分别记录。

```python
from load_dataset import iter_samples

for sample in iter_samples('/absolute/path/to/bundle/train.jsonl'):
    prompt = sample['conversations']
    image_path = sample['images'][0]  # 已解析的绝对路径
    reference_points = sample['ground_truth']['points']  # 保持变长 list
```

`data_config.yaml` 是一个加载配置示例：`custom_cls` 指向训练框架中的 ShareGPT/RLVR 数据集类，它可直接读取这些 JSONL；不要改用单点任务的分发数据集，否则会套用单点任务约束。`snooker_trajectory` 是数据标识；任务注册和 reward 不在本目录范围内，此配置仅解决加载。

```bash
python load_dataset.py /absolute/path/to/bundle/train.jsonl
python load_dataset.py /absolute/path/to/bundle/test.jsonl
# 可选：再用训练框架自身的 ShareGPT 解析器校验一次
python load_dataset.py /absolute/path/to/bundle/train.jsonl \
  --framework /path/to/training_framework
```

测试集保持留出，不直接用来调 reward。此工具不训练模型、不修改 reward。

## 整理为 ModelScope 数据仓库

```bash
python prepare_release.py \
  --root /path/to/annotation_root \
  --output /path/to/2026-wst-annotation_data \
  --split-manifest /path/to/existing_export/splits.json
```

输出包含 `qualifying/images/`、`qualifying/train.jsonl`、`qualifying/test.jsonl`、加载配置、审计与校验清单，以及 `tools/` 中的导出代码。输出目录必须不存在；不改源数据。首次划分时可省略 `--split-manifest`。

可用 ModelScope 客户端上传整个输出目录；token 通过环境变量提供，不要写入数据包。
