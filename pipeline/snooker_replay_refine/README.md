# 回放引导补切（单个片段，不重切整场）

独立于原 PySceneDetect、DINO 和标注结果。顺序逐帧匹配现有两个动画模板，
把连续命中合并为转场，再用局部红色图形变化扩展动画范围。无法确定边界则待确认。
模板动画的匹配不等于自动理解完整回放；进出方向不清楚时不猜。

规则：首尾各1秒内的命中不触发补切；两个内部事件默认生成a/b/c；
只有一个内部事件时默认 `needs_confirmation`。人工明确方向后，
`--single-role enter` 可产生a/b，`--single-role exit`可产生b/c。
超过两个事件、重叠事件和不可靠图形边界均保留待确认。
本版依据已确认的“一个回放段前后各有转场”场景生成abc；批量前必须审核多事件与不完整配对。

```bash
python pipeline/snooker_replay_refine/refine.py \
  --clip /absolute/path/clips/scene-0001.mkv --parent scene-0001 \
  --template pipeline/snooker_replay_detector/assets/replay-template-01.png \
  --template pipeline/snooker_replay_detector/assets/replay-template-02.png \
  --output /absolute/path/replay_refinement/NEW_RUN/scene-0001
```

新输出目录包含 `scan.json`、`plan.json`；ready时另有`refinement.json`、
三个（或两个）H264/AAC MP4及缩略图。原视频不修改，输出目录不覆盖。
按半开源帧区间精确重编码并核对帧数，支持原音轨；不用关键帧直接copy，以免切点漂移。
新ID采用 `scene-NNNN-a/b/c`，而不是重编号整场。

渲染本身不写标签；导入标注数据时应另行备份，并遵守：
子片主标签、旧模型预测、context角色全部清空；b只保留并行回放标记。
父片与父标签必须归档；其他场景不得改变。
补切后的子片需要新抽帧/特征，不能拿父片旧DINO结果直接套用。

源视频先预处理也是可用入口：可以把同一事件扫描器用于原始整场时间轴，
再结合普通镜头检测（见 `snooker_replay_first`）。但这不保证零漏检/零误切。

测试：`python -m unittest discover -s pipeline/snooker_replay_refine -p 'test_*.py'`。
