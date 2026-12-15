# 斯诺克长视频处理管线（10分钟休息策略）

本说明将原视频按局切分、多卡运行、保守休息剔除和结果清单整理在一起。它不包含下载账号、API密钥或白球追踪；输入是已有的完整比赛录像。下文 `$TOOLS` 指本仓库的 `pipeline/` 目录，`$ROOT` 指数据工作区。

## 最终规则

只自动剔除**实际安全核心至少600秒**的休息。较短、存疑或人工否定的区间保留。休息开头向内缩15秒，结尾提前30秒，优先保护返场与第一杆。原始休息恰好10分钟，扣去余量后不足10分钟，因此保留。

每5秒检查现有图像证据，不跨未知镜头、遮挡、球位移动或缺失观测拼接删除。DINO辅助识别场馆远景；固定球桌要额外确认新摆球、白球可见、球位稳定和0–0积分。单凭红球成团不能判定尚未开球。没有人工支持时还要确认局分递增和返场。

人工“休息”仅提供定位和边界约束，不能越过视觉保护范围；“不是休息”和“待定”均否决删除。参考图在运行时冻结，不在运行中增加原型或调参。

最终从**原始单局区间**重新计算，恢复旧版本删掉的短休息。原视频、旧切片、人工数据库及修改历史保留。新结果仅切分发生变化的片段，同源同区间视频直接复用。局中休息被剔除后输出独立A/B段，不跨休息拼接。

这是保守的自动处理结果，不能代替逐帧人工真值；可能保留短休息或较长但不确定的休息，也保留安全余量。源视频中断、缺局、换台或特殊比分仍需人工处理。

## 一套代码的结构

| 目录 | 职责 |
|---|---|
| `snooker_frame_splitter` | 视频探测、记分牌OCR、连续局分、开局细化、按局导出 |
| `snooker_frame_batch` | 每GPU一场视频、SQLite领取、GPU锁、空间预留、版本固定与恢复 |
| `snooker_intermission` | 旧版休息候选及兼容中间结果；不是最终交付策略 |
| `snooker_pause_refine` | 最终10分钟规则、DINO/静止球位证据、选择性导出、全量区间核验 |
| `snooker_view_classifier` | DINOv3常驻特征后端；本流程只需后端，不需聚类额外依赖 |
| `snooker_processing` | 本文、配置新批次、参考图迁移、结果归集与训练清单导出 |

主要休息代码：`policy.py`固定策略；`conservative.py`做决策；`stationary.py`检查球位；`media_output.py`复用/编码；`batch.py`调度；`services.py`生成控制脚本；`verify_run.py`和`finish.py`收尾核验。结束后进程退出，收尾不是定时任务。

## 输入与输出

输入完整MP4/MKV，有英文音轨的音轨会保留。文件名包含年份及 ` vs ` 可由清单工具自动发现；其他命名可以自行提供符合清单字段的JSON。不是按固定第4/5局强行删除休息。

每场原始输出保存 `run.json`、`plan.json`、`coarse_reads.json`、`score_history.json`、`exports.json` 和原单局视频。不要只保留成品而删掉这些缓存，后处理需要源时间和图像证据。

最终每场 `runs/<job>/`：

- `analysis.json`：人工版本、候选原因、删除及保留区间、原时间戳、策略。
- `scores.json` / `embeddings.npz`：5秒观测、特征和模型身份。
- `segments.json` / `manifest.csv`：**训练应读取的最终片段清单**，`clip_path`给出真实视频路径。
- `clips/`：仅本次运行新编码的视频；复用视频留在原目录。因此不能把clips目录的文件数当总片段数。
- `export_progress.json`：完成凭据。

批次汇总 `dataset_manifest.csv`、`removed_pauses.csv`、`retained_candidates.csv` 和 `human_feedback.csv` 可由本目录的 `export_dataset.py` 生成。时间均为原视频秒数；A/B继承原局号。

安全边界优先复制封装，不能安全复制时CUDA解码+NVENC编码。休息修订中的新边界用NVENC精确编码；旧copy视频仍可能保留回执中注明的少量包尾padding。音频填充的容器总时长不当作画面时长。

## 环境与迁移

运行代码要求Linux、Python3.10+、FFmpeg/ffprobe、NVENC/CUDA、Tesseract5英文数据。

`requirements.runtime.txt`列出运行依赖组合；`provenance/environment.json`（发行包中）记录实测环境。OpenCV迁移基线使用4.12与NumPy2兼容版本；它与原运行环境不是逐包完全相同的副本，迁移后运行测试。PyTorch GPU包按目的机器驱动安装，不修改现有训练环境。

DINO权重不放入源码包。把已有本地权重放到：
`$TOOLS/snooker_view_classifier/models/facebook--dinov3-vits16-pretrain-lvd1689m/`，至少保留 `model.safetensors`、`config.json`、`preprocessor_config.json`。设置 `HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1`，不会触发下载。模型常驻到每个分析进程结束，每批图像不重新加载。

源码包另含可迁移的 `reference_bundle/`，包含现有远景/正常参考图、摆球参考及固定特征，保留人工/自动正常对照的来源区别。它不包含整场视频、标注数据库或账号配置。批次目录保持 `工作区/frame_batches/批次名` 的层级。

例如新工作区：

```bash
ROOT=/absolute/new-workspace
TOOLS=/absolute/snookerbench/pipeline
PY="$ROOT/.venv/bin/python"
OCR=/absolute/tesseract
export PYTHONPATH="$TOOLS/snooker_view_classifier"
export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1
mkdir -p "$ROOT/frame_batches"
"$PY" "$TOOLS/snooker_processing/reference_bundle.py" resolve \
  --source "$TOOLS/reference_bundle" --output "$ROOT/references-resolved"
```

## 新数据完整运行顺序

### 1. 建清单并按局切分

```bash
"$PY" "$TOOLS/snooker_frame_batch/inventory.py" /absolute/source-videos \
  --year 2026 --min-seconds 3600 --output "$ROOT/frame_batches/new-inventory.json"
"$PY" "$TOOLS/snooker_frame_batch/verify_devices.py" --source /absolute/source-videos/one.mkv
"$PY" "$TOOLS/snooker_processing/configure_batch.py" \
  --workspace "$ROOT" --name new-batch --inventory "$ROOT/frame_batches/new-inventory.json" \
  --gpus 0,1,2,3 --runtime "$PY" --tesseract "$OCR"
BATCH="$ROOT/frame_batches/new-batch"
bash "$BATCH/resume.sh"
bash "$BATCH/status.sh"
```

配置命令只安装独立命名的服务，不启动、不设开机自启；`resume.sh`才开始。每张卡领取一整个视频，CPU默认每视频4个OCR线程。跨批次共享GPU文件锁与至少100GiB磁盘余量。

等待主队列和旧休息后处理均完成；失败的视频先查看 `logs/<job>.log`。旧休息阶段用于提供候选和兼容数据，不把其不足10分钟的删除当最终结果。

### 2. 应用最终10分钟规则

```bash
"$PY" "$TOOLS/snooker_pause_refine/audit.py" \
  --root "$BATCH" --output "$BATCH/diagnostics/final-input"
RUN="$BATCH/pause_refinements/final-10min"
"$PY" "$TOOLS/snooker_pause_refine/batch.py" prepare \
  --root "$BATCH" --snapshot "$BATCH/diagnostics/final-input/human_snapshot.json" \
  --pilot "$ROOT/references-resolved" \
  --reference-snapshot "$ROOT/references-resolved/fresh_snapshot.json" \
  --output "$RUN" --policy final_10min --shards 4
"$PY" "$TOOLS/snooker_pause_refine/services.py" install \
  --run "$RUN" --runtime "$PY" --prefix snooker-new-pause --gpus 0,1,2,3 \
  --pythonpath "$TOOLS/snooker_view_classifier"
bash "$RUN/resume.sh"
bash "$RUN/status.sh"
```

待所有视频完成后看 `final_report.json` 与 `verification.json`，再导出汇总。新数据的机位/记分牌不同应先小规模检查；模板并不保证适配所有赛事。不修改冻结代码来绕过身份检查。阈值/代码变化创建新目录，`--reuse-run /旧休息运行目录`可复用相同区间媒体与目标图特征。

### 3. 生成训练索引

```bash
"$PY" "$TOOLS/snooker_processing/export_dataset.py" --run "$RUN"
```

新工作区使用自己的批次JSON和数据路径，不能照搬旧SQLite中的绝对路径。

`workspace_cli.py collect --run "$RUN"`（即 `organize_workspace.py`）把已核验的运行按原下载目录名归集到 `$ROOT/output/`：硬链接媒体、保留源时间戳，并写出 `dataset_manifest.csv`、`matches.csv`、`download_catalog.csv` 和 `summary.json`。

## 检查与维护

```bash
"$PY" -m unittest discover -s "$TOOLS/snooker_pause_refine" -p 'test*.py' -q
"$PY" -m unittest discover -s "$TOOLS/snooker_processing" -p 'test*.py' -q
"$PY" -m unittest discover -s "$TOOLS/snooker_frame_splitter/tests" -q
"$PY" -m unittest discover -s "$TOOLS/snooker_frame_batch/tests" -q
"$PY" "$RUN/code/verify_run.py" --run "$RUN"
```

核验包括全量时间守恒、无重叠、禁止区间未删除、每个删除核心≥600秒、连续视觉证据、所有成品路径与回执，并抽查少量媒体时长/音轨（传 `--web <静态文件服务地址>` 时另查HTTP Range）。不是对全部画面的人工准确率。

未设置定时任务或开机自启；重启前停止对应批次，挂载磁盘后主动恢复。失败任务保留日志，不自动重试（本管线完全本地，也不调用VLM）。
