# 资格赛单局试验管线

## 批量入口

使用 `batch_run.py`：支持多 GPU、每卡多个独立检测任务、独立 CPU 后处理队列、阶段续跑、失败隔离和重试日志。配置与完整命令见 [批量运行说明](BATCH_RUNBOOK.md)，清单模板见 [batch_jobs.json](examples/batch_jobs.json)。批量入口最终运行语义事件导出及局部源帧 P2 恢复，不止于 `export_routes.py` 中间结果。

## 事件点规范

`routes.py` 的 RDP 编号输出只是采样点，**不满足** P1=击球前静止母球、P2=唯一首次接触、P3+=后续碰球/吃库/显著转向/最终落点的事件规范。缺口端点和普通采样点不可占用事件编号；密集轨迹与事件列表须分开。P2 存碰撞时母球球心，球面接触坐标另存；未确定时保留未知，不挪用其他节点。疑似跳杆或部分遮挡偏心须记录存疑证据。

连续正常得分的红球阶段校验红→彩→红，保存红球后的实际下一彩球；最后一红后的彩球结束后，单独进入黄→绿→棕→蓝→粉→黑清彩阶段。比分球色和实际接触对象仍分开，异常不可强行套交替规则。

`event_routes.py` / `export_events.py` 实现上述事件层，未知事件占位但不伪造坐标；`export_routes.py` 的旧导出保留作对照。

新入口直接复用旧 `routes.json`、原 `shots.json`、压缩的检测缓存和输入图，不运行 OCR、DINO 或 GPU 检测。`source_observations` 保留原始坐标；`accepted_observations` 和 `suspect_observations` 记录测量质量判定；`points` 只保存事件，`gaps` 单独保存缺测。P2 的位置是带半径/检测误差的几何候选，`observed=false`、`training_mask=false`；球面接触位置另存。旧 `export_routes.py` 是历史采样点导出，不能作为新事件规范的入口。

```bash
python3 export_events.py \
  --manifest manifest.json \
  --output new_run
```

Manifest 每项含 `alias/title/routes/shots/cache`。缓存为 gzip JSON，包含原 `config` 和检测 `rows`。输出目录必须是新目录，旧模型结果不覆盖。库边标定是外沿参考；事件分类结合反射方向与库边距离带，尚不是精确库鼻标定。

后续版本 `snooker.semantic_events/v2` 将 P2 与后续吃库的提取解耦：P2 未解时仍保留有局部多帧支持的吃库，普通转向不冒充首碰；跨机位的支持区间不可用于确认吃库。P1/P2 均定位时，二者间的缺测部分绘为白虚线，标记为几何推断，原 `gaps`、边的未解状态和训练屏蔽均保留。其他缺口继续断开。

Manifest 可附加 `comparison_routes` 指向上一事件版本的 `routes.json`，以其 `after.jpg` 作逐杆对照（复制为 `before.jpg`）；`review_shot_ids` 列出的杆在输出中标记 `user_feedback_case=true`。

## 顺序

1. `collection_scan.py`：顺序解码分局片段，保存比分条裁剪与源 PTS，并抽样估计主视角台面标定。
2. `scan_scores.py`：常驻 PP-OCRv6 tiny，读取双方比分和击球方箭头；PP-OCRv5 对稳定状态代表图复核。保存原始读数、异常与来源。模型一致仍需边界和比分变化视觉复核。
3. 视角审计：DINO 在候选区间每 5 秒采样做机位分类；稀疏采样不能证明短于 5 秒的转场不存在。`camera_gate.py` 再逐帧过滤非主视角。
4. `detect.py` + `discover.py`：候选区间 5 fps 侦察，定位母球静止→运动；只在每杆局部窗口做 25 fps 检测。模型仅加载一次，批量推理，保留 PTS。宽窗口保留未匹配事件，不因一次漏检丢弃整个高分杆。
5. `detect.py --field 0`：本源片有隔行运动重影，检测使用真实 top-field 扫描线与纵向重采样，输出仍为原坐标。`pre.jpg` 保留完整原始帧。不是 50 fps 时间插值，也不生成球路。
6. `assemble.py`：实测母球/各目标候选的轨迹片段、接触候选、真实击球前图。比分增量的球色和实际首次接触对象分别保存。
7. `timing.py`：以击球前球位为锚，保存最后静止至首次移动的时间区间，避免漏检造成起点推迟。
8. `clean_frames.py`：从更早、同样球位的真实帧中，选台面非台布遮挡更少的帧。保留原 `pre.jpg` 和候选 `clean_pre.jpg`；经视觉复核后才能称为干净样本。**不修补、不合成**。

## 单步运行

依赖 PyAV、OpenCV、PyTorch、Ultralytics、SciPy；OCR 使用单独的 Python 环境。`$VISION_PY` 为检测环境的 Python，`$BASE` 为一个 visit 的工作目录（含 `config.json`）。输出目录必须是新的，不覆盖既有结果。

```bash
# 在记录比分/边界审核之后，才运行以下模型。
"$VISION_PY" detect.py --config "$BASE/config.json" --out "$BASE/scout_new" --stride 5 --imgsz 1280 --device 0
# discover.py 当前使用 BASE/scout；新试验应使用新的 BASE，而不是改动旧产物。
"$VISION_PY" discover.py --base "$BASE"
"$VISION_PY" detect.py --config "$BASE/fine_config.json" --out "$BASE/fine_fields_new" --stride 1 --imgsz 1600 --field 0 --device 0
"$VISION_PY" assemble.py --base "$BASE" --detections fine_fields_new --output delivery_new
```

## 标签约定

| 字段 | 含义 |
|---|---|
| `ball_class` | 本杆实际接触球类别：`red` / `colour`；状态和证据另存 |
| `scoring_colour` | 比分增量得到的得分球色，不能单独当作接触对象真值 |
| `target_colour` | 实际目标球色；两杆红球堆身份不明时仍可确定 `red` |
| `target_id`, `target_uid` | 本杆初始球位中的对象身份；**不跨杆复用红球编号** |
| `target_initial_pixel` | 原 1920×1080 图上的初始球心 |
| `next_shot_id`, `next_colour_after_red` | 同一 visit 紧邻下一杆实际击打的彩球；未证实连续性则为 null |
| `strike_timing_evidence` | 静止/运动观测区间；时间估值不表示精确接触时刻 |
| `cue_track`, `target_track` | 实测球心、PTS、原帧索引、置信度、source_field、断点；不插值补缺 |
| `training_eligible` | 当前均为 false：本试验未经独立人工真值验收 |
| `clean_pre_review_status` | 真实候选图的视觉复核状态，和轨迹质量分开 |

下一彩球是监督标签，不应放进预测该彩球的模型输入；`overlay.jpg` 和接触序列包含未来信息，只用于标签/检查，模型输入使用真实击球前图。按比赛/视频划分训练测试，避免同一比赛的相邻帧泄漏。

## 验证

```bash
python3 -m unittest discover -s . -p 'test_*.py' -v
```

测试覆盖跨 visit/缺杆禁止链接、未观测目标禁止充当真值、未来输入检查、运动漏检的起点区间、静止抖动和单帧异常；事件回归覆盖首碰时间、缺口分离、跳变、浅角度/连续吃库、截图回归样例以及跨机位保护。虚线测试在空白图上检查实际像素中同时存在白线与间隔，不仅检查输出字段。这些结构验证不能代替独立人工真值验收。

## p1–pn 与多视频优化

- `routes.py`：将观测球心压缩成时间有序的 p1–pn，保留首碰附近、转折和补线区间端点。每条边分别标记 `observed_fit`、`inferred`、`unresolved`。这是事后观测拟合的监督标签，不是已经训练的击球前预测器。
- `recover_pixels.py`：在检测缺失时，从源场图白色椭圆中补充球心测量。要求两侧观测和唯一轮廓；不跨机位变化。记录每一项恢复的原帧、PTS 和方法。
- `bound_shot_track`：在本杆持续静止或下一杆之前截断，避免把下一杆轨迹并入当前杆。
- `target_routes.py`：只有首碰身份已确定为候选时，才关联沿袋口方向的实测目标球心。多条路径竞争则保留不确定。q1 为目标初始球心，q2 为标定袋口位置；q2 不是观测到的进袋球心。
- 遮挡推测：只有短缺口、两侧足够观测、无接触/库边/其他球冲突且两种曲线拟合一致时才补线。推测坐标 `observed=false`、`training_mask=false`，长遮挡、镜头切换、身份不确定保持断开。
- `camera_gate.py`：依据当前视频的台面标定，逐帧过滤非主视角。DINO 对候选区间作稀疏视角审计；两个过滤器的一致性不等于独立准确率。
- 高分候选须经 1 Hz OCR、第二模型复核和比分图片复核后，配置才置为可处理；不能直接拿未审核的配置批量开跑。
- `offline_run.py` 给每个推理子进程安装 Python 网络连接拒绝钩子；实际批处理子进程均由它启动。项目推理代码无远程模型服务调用。此钩子不是操作系统沙盒，也不宣称限制任意外部程序。

导出示例：

```bash
"$VISION_PY" offline_run.py recover_pixels.py --base "$BASE" --input fine
"$VISION_PY" offline_run.py export_routes.py --base "$BASE" --shots delivery_fields --output routes_new
```

`routes.json` 保存每杆 p 点、边状态、q 点、遮挡候选、实测球心、目标身份与下一彩球标签；`cue_points.csv` 便于训练读取。输入图来自源视频；叠线图只作标签检查。自动目标身份仍待人工验收，全部 `training_eligible=false`，不能将待定身份或几何候选直接视为人工真值。

`audit_timebase.py` 从原片视频流头读取 PTS 起点；保存 `source_time_origin_s`，时间约定为 `time_s = pts * time_base - source_time_origin_s`。`retain_departure_anchor` 保留通过静止时序检查的低置信度源图起点，不提高其检测置信度，也不把它伪装成插值。

### Recover unresolved P2 from source frames

`contact_recovery.py` evaluates local object seeds even when `target_id` is
missing. It jointly checks the incoming cue flight and measured outgoing object
motion. Initial detector seeds, local source silhouettes, and existing measured
pocket tracks remain separate evidence. A pocket location alone cannot fill P2.
Red clusters use the measured target track rather than merged HSV contours.
Warm cue silhouettes and long colour streaks are proposals gated by temporal
shoulders and geometry. Camera cuts bound all source evidence.

P2 is the **cue-ball centre at first contact**. Reverse object motion by the sum
of projected ball radii, not one radius; the surface contact coordinate is stored
separately in `contact_surface_pixel`. The source silhouette supplies a directional
radius prior; uncertainty accounts for projection and detector extents. This is
an estimated geometry label, not independently annotated ground truth.

The batch exporter (`batch_contact.recover_missing`, called from
`export_events.py`) preserves all located P2 nodes, P1 nodes, subsequent banks/rest,
and original source observations exactly. It fills only unresolved P2 slots and
saves candidate target IDs, rejected alternatives, motion fits, frame evidence,
time ranges, and spatial error estimates. Existing verified red→colour links
are completed when their adjacent colour is recovered; uncertain adjacency stays
unresolved. New IDs are local to the shot and never fabricated cross-shot UIDs.
All training masks stay false.

### Terminal event recovery

`rest_repair.repair_terminal` is called by `export_events.py` for every record.
It preserves known events and raw source observations, checks unresolved rest slots against contiguous reliable
support, and extends the tail only from existing same-view cached detections
before the next stroke. Camera changes, identity jumps and gaps remain explicit.
`terminal_audit` records each outcome; `terminal_supplementary_observations`
preserves cache additions separately. A visible orange `T` is a last observation,
not a numbered rest point. Regression fixtures cover Hallworth 014 and Fu
004/008/036.

For a confirmed final stroke of a completed frame only, an unresolved rest slot
may use the last valid observation. The manifest must carry `frame_end_evidence`
matching the frame and shot, with completion/no-further-strokes confirmation and
a source reference; being last in a clip/list is insufficient. A subsequent shot
in the same frame vetoes this fallback. Exports retain `kind=rest` for the terminal
slot, `status=last_observation_fallback`, `rest_confirmed=false`, and the original
measurement timestamp. This convention is displayed explicitly and does not
certify physical rest or enable a training truth mask.
