# 回放优先的整场切分实验

独立实验入口，先使用模板MSE逐帧扫描，将命中的连续帧合为转场事件；按1–2、3–4顺序配对回放，再仅对剩余原片区间使用PySceneDetect。
不把正常部分拼成新长视频，因此所有片段都保留原视频帧号与时间。默认只处理指定的一个视频，不遍历比赛库。

`core/`冻结自已验证的`snooker_replay_first` v2，不跟随原目录之后的变化。
参数：匹配160×90、MSE0.001；转场峰值前0.5秒/后1秒余量；回放整段2–45秒。
普通区域AdaptiveDetector：adaptive_threshold2.0、min_content_val10.0、min_scene2s、downscale2。
输出原分辨率H264/AAC MP4，显式libx264，2workers，保留20GiB空间。

## 使用

```bash
python pipeline/snooker_replay_scene_experiment/run.py \
  --source '/absolute/path/original_match.mkv' \
  --output '/absolute/path/NEW_EXPERIMENT_FOLDER' \
  --template pipeline/snooker_replay_detector/assets/replay-template-01.png \
  --template pipeline/snooker_replay_detector/assets/replay-template-02.png \
  --legacy-root '/absolute/path/old/scenedetect/full_video' \
  --parent-scan '/absolute/path/previous_complete_replay_first_run' \
  --workers 2 --reserve-gb 20
```

`--parent-scan`可省略，省略会重新逐帧扫描；提供时严格核对原片/模板哈希、扫描参数、完成状态、全部块帧覆盖和由命中重新计算的事件列表。
导入的扫描检查点明确记录父run与哈希，不冒充重新解码。不能使用仅导出了回放、没有全量扫描检查点的目录作为父扫描。
`--legacy-root`可省略，省略不做标签映射。
完全相同的代码、源文件和参数支持断点续跑；改变输入/代码后请换新目录，不修改历史config。
成品需文件/哈希回执匹配才跳过。编码中断的partial文件不算完成；孤立无回执成品不会自动覆盖，须停任务后检查、移入recovery目录保留再续跑。

## 输出及标签映射

- `clips/replay/`：锁定、唯一的算法回放标签。
- `clips/normal/`：去除回放区域后的普通scene。
- `clips/uncertain/`：事件奇数、配对过长/过短/边界重叠等异常，不能自动配对。
- `manifest.json/csv`：片段、原片0-based帧范围、秒数、时码、路径、哈希。范围左闭右开；播放器内部时间从0开始，原片时间在清单中。
- `source_timestamps.csv`：原片逐帧PTS；`pairing.json`、`events.json/csv`：回放证据；`normal_detection/`：普通区域分镜检查点。
- `manifest.labels.json/csv`：原清单加旧标签映射与所有时间重叠来源。
- `label_mapping_summary.json`：继承/待复核及类别统计。
- `inputs/`：本次旧标注JSON、CSV、细分证据快照及绝对帧范围；`code/`：执行代码快照；`parent_scan.json`：复用扫描来源。
- `status.json`：核心阶段、数量；`experiment_summary.json`：切片与映射均完成时才产生。

仅用旧记录的human_label、人工来源及人工复核状态，不采用旧VLM自动标签。
旧CSV的1-based Start Frame转换为0-based；旧子片偏移来自refinement.json，不从备注或名称猜测。
整个新片段都有同一人工主标签覆盖时，标为`inherited_human_label`。跨旧边界但标签相同也可以继承。
有缺口、标签冲突或旧区间带回放标志则保持空白、留待复核，保留候选来源。
**时间映射不证明新片段视觉标签正确**，尤其旧scene可能含混合镜头；所有继承记录`human_reviewed=false`，不冒充新的人工复核。旧数据库与原视频不改。

偶数事件不保证没有成对漏检；本规则假设视频以现场画面开始且模板事件无漏检/多检。保守动画余量可能含少量现场画面。

测试（在工具目录下）：

```bash
python -m unittest discover -s tests
python -m unittest discover -s core/tests
```
