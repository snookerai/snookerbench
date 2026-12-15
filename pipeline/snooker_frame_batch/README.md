# 多GPU按局切分

一张卡同一时刻领取一个完整源视频，处理完再领取下一个。SQLite持久化队列、GPU UUID及跨队列文件锁防止重复处理。原切分算法仍使用记分牌连续性、开局检测和边界细化；安全边界优先复制封装，不能安全复制时使用该任务GPU上的CUDA解码/NVENC编码。OCR使用CPU，默认每视频4线程。此工具不调用付费模型。

## 停止与恢复

`manage.py prepare` 为一个批次写入固定版本、生成 systemd 用户服务（每GPU一个 worker，加一个中场休息 worker）以及 `stop.sh` / `resume.sh` / `status.sh`，不启动任何服务，也不启用开机自启。

```bash
BATCH=/path/to/frame_batches/<batch>
bash "$BATCH/status.sh"   # 查看主队列和中场休息队列
bash "$BATCH/stop.sh"     # 暂停、停止并禁用本批次服务，备份并保存断点
bash "$BATCH/resume.sh"   # 校验代码、运行环境和物理 GPU UUID 后补启动服务并解除暂停
```

普通中断恢复会校验并复用完成的抽帧、OCR 和片段凭据；无凭据的半成品先归档再重新导出。已完成视频不重复推理。已知失败可用修复版重试，写入 `runs/<job>/retries/<分配版本>/`，旧失败证据不覆盖；若新版本仍失败，保留错误供人工确认，不无限重试。

## 切分后的中场休息检查

第二阶段通过独立持久队列处理完成的视频；不重新运行整场切分。主队列进度同时显示 `post_counts`。

自动处理需要长时间场馆画面、相邻局比分递增和图像证据共同成立；第4/5局是辅助位置条件，不能单凭局数删除视频。符合条件的休息只记录在 `intermissions/<代码哈希>/<job>/intermissions.csv`，默认不导出休息视频；调整后的比赛在 `games/clips/`，未变比赛引用原切片。原切片、源视频、人工起止及历史记录均保留。固定机位或不明确的休息标为待复核，不宣称未检出即不存在。

每个输出保留 `run.json`、`segments.json`、`games.csv`、`intermissions.csv`、`plan.json` 和证据图。时间戳来自原视频；复制切片记录输出首帧 PTS、源时间映射和包尾余量。自动边界留5秒结束余量和20秒返场前余量。

主切分与休息导出共用 SQLite 原子磁盘预留，另保留100GiB安全余量。后处理失败只影响该第二阶段，不改变主切分的完成状态；中断后从第二阶段凭据恢复。

## 输出

`batch_status.json` 汇总队列、worker 和后处理进度，`published.json` 列出已完成的结果目录。`config.json`记录固定代码哈希、GPU UUID、资源限额和处理参数。`queue.sqlite`保存领取、错误和恢复记录；`logs/<job>.log`是逐视频完整日志，`runs/<job>/run.json`记录阶段与进度。`runs/<job>/manifest.csv`提供原始与实际切点，`clips/`保存视频、缩略图及校验凭据。

`batch.py status|pause|resume --root <batch>` 只读取队列或控制领取，不启动/停止服务。

## 创建新批次

先生成清单（默认2026比赛、至少1小时，排除集锦/采访与生成结果目录），再初始化新目录。不要对正在下载或修改的文件建队列。

```bash
# ROOT 为数据工作区，TOOLS 为本仓库的 pipeline/ 目录
python "$TOOLS/snooker_frame_batch/inventory.py" \
  "$ROOT/videos" \
  --output "$ROOT/frame_batches/new-inventory.json"
python "$TOOLS/snooker_frame_batch/verify_devices.py" --source /absolute/source.mp4
python "$TOOLS/snooker_frame_batch/batch.py" init \
  --root "$ROOT/frame_batches/new-batch" --inventory "$ROOT/frame_batches/new-inventory.json" \
  --pipeline-dir "$TOOLS/snooker_frame_splitter" --gpus 0,1,2,3 \
  --lease-dir "$ROOT/.locks/snooker_gpu" \
  --tesseract "$(command -v tesseract)" \
  --reserve-gib 100 --min-gpu-free-mib 3072 --ocr-workers 4
```

可传 `--completed-report /absolute/delivery_verification.json`，只跳过报告明确列出且源文件未变化、结果凭据完整的已完成视频。`init`会复制并固定整套切分/调度代码到新目录`code/`。worker应使用该快照：

```bash
python "$ROOT/frame_batches/new-batch/code/snooker_frame_batch/worker.py" \
  --root "$ROOT/frame_batches/new-batch" --gpu GPU-实际UUID
```

每GPU各一个持久服务。`systemd-user.example`展示服务配置；服务名、目录、UUID按本批次填写。使用`KillMode=control-group`保证重启时旧FFmpeg子进程也退出。应通过`systemctl --user restart/stop 服务名`管理任务，不要单独kill Python后手工拉起worker；脱离systemd直接运行时也必须先清理同组子进程。跨队列必须共用同一`lease-dir`。

显存不足3GiB、外部编解码器繁忙或磁盘不足时等待。磁盘为每个运行任务预留`max(5GiB,2×源大小)+1GiB`，另保留100GiB。单视频失败会保留日志并继续其他视频，不自动重复失败任务；进程中断则在重新取得GPU锁后恢复未完成视频，校验源/参数/代码身份及已有导出。源文件变化、身份不一致或无凭据成品会拒绝复用，需人工检查。不要手工修改正在使用的SQLite和固定代码。
