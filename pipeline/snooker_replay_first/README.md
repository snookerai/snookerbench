# 完整原视频：先回放、再普通镜头

这是独立的切分方式，不修改现有标注平台、队列、旧切片或人工标签。
不调用DINO/VLM，无付费请求。依赖现有FFmpeg/ffprobe、NumPy、PySceneDetect/OpenCV。

## 输入与流程

1. 检查数据盘空间并保留20GiB；核对源/模板/参数/程序SHA256，不同配置不能复用旧目录。
2. 读原视频PTS，确认本版支持的零起点CFR与每包一帧条件。MP4编辑列表在显示时间轴尾部标为discard的参考包不算显示帧，单独记录数量；内部discard包仍拒绝处理。扫描块定位直接使用对应源PTS，帧率从已验证PTS推导，不按可能被舍入的容器平均帧率累积定位。非均匀/重复PTS会明确报错，不偷偷平移时间轴。
3. 每一帧先转BGR，再以一致的nearest采样为160×90，与现有两个模板比较，MSE阈值仍为0.001。
   FFmpeg先缩放YUV再转RGB会改变采样并导致漏检，因此不能改变滤镜顺序。
4. 连续命中合并为事件，跨600秒扫描块边界也会合并；动画保留峰值前0.5秒/后1.0秒的保守余量。
   余量可能包括少量正常画面，**不宣称精确语义边界或100%正确**，目的是避免小三角尾部残留。
5. v2默认按整片时间顺序固定配对：第1–2个、第3–4个……，不因周围还有其他转场而拒绝。
   完整输出区间（含动画余量）默认要求2–45秒，可用`--min-replay-seconds`、`--max-replay-seconds`调整。
   异常时长的那一对留`uncertain`，但不滑动编号去拿下一次转场补配；余量互相重叠也留待确认。
   总数为奇数时不假设漏检位置，整片保留待确认，不自动确认前面的配对。
   **偶数不是检测无漏检/误检的证明**：顺序法假设原片从现场画面开始，检测事件没有漏掉或多出。两次漏检仍可能保留偶数，结果仍不是人工真值。
   旧版局部保守规则可用`--pairing-strategy isolated`保留对照，但必须用新输出目录，不能覆盖历史run。
6. 仅对`normal`区域调用全新的AdaptiveDetector：threshold2.0、min-content10.0、min-scene2s、downscale2；显式把已验证PTS帧率传入PySceneDetect，避免容器平均帧率的微小偏差导致时码运算失败。
   回放内部即使换摄像机仍是一个完整B区间，不再按普通镜头拆碎。
7. 所有区间重编码为原分辨率H264/AAC MP4，验证帧数和音轨。最终片段保留原视频后的音频尾巴。

## 运行

```bash
python pipeline/snooker_replay_first/pipeline.py \
  --source '/absolute/path/full_match.mkv' \
  --output "$SNOOKER_PROCESSING_ROOT/NEW_REPLAY_FIRST_RUN" \
  --template pipeline/snooker_replay_detector/assets/replay-template-01.png \
  --template pipeline/snooker_replay_detector/assets/replay-template-02.png \
  --workers 2 --chunk-seconds 600 --encoder h264_nvenc --reserve-gb 20 \
  --pairing-strategy sequential --max-replay-seconds 45
```

通常完全相同命令可断点续跑。每块扫描、每个普通区域和每段已完成视频都有独立检查点。
已完成媒体需通过哈希/配置校验才跳过；改过的成品会拒绝复用，不静默覆盖。
编码中的`.partial.mp4`不算完成，保留供诊断。后台实例用文件锁防止重复运行。
NVENC失败会明确报错，不自动变更编码器/配置；软件编码可在新目录显式用`--encoder libx264`。
`h264_nvenc`需要与驱动匹配的NVENC用户态库；PySceneDetect仍在CPU上运行。
存储预算按原片12倍预检，是预算估计而非严格编码体积上限。编码过程中每0.5秒检查剩余空间，并在20GiB余量上增加512MiB并发写入缓冲；触发即停止编码，留下未完成文件，不出具成品回执。它不能保证外部程序突然大量写盘时绝不越过阈值。

### 少见的崩溃恢复

如果进程恰在缩略图发布后、或视频发布但回执落盘前崩溃，同命令会拒绝覆盖孤立成品，此时需要人工处理：
先确认后台任务已停止，针对报错的**同一个segment**，将其无回执视频和缩略图移入本次运行下单独的`recovery/`目录保留，再执行原命令重建该段。不要移动其他有有效回执的媒体，不删除源视频或旧目录。
程序不把“文件存在”当作已完成，也不静默覆盖这些文件。一般编码中的`.partial.mp4`不影响同命令续跑。

## 输出

- `config.json`：源、模板、参数、程序哈希；`space_preflight.json`：磁盘预算。
- `source_metadata.json`、`source_timestamps.csv`：全部原始PTS及0-based源帧索引。
- `scan/chunk-*.json`：逐块扫描证据；`events.csv/json`：全部匹配事件和动画余量。
- `pairing.json`：v2的固定配对、总数奇偶、长度检查、拒绝原因和顺序法前提；不把检查通过当作语义100%准确。
- `intervals.json`：回放/正常/待确认区域，范围左闭右开；`normal_detection/`：仅正常区域的分镜结果。
- `manifest.planned.json`：全部拟输出源帧范围；`receipts/`：每段生成与哈希回执。
- `clips/replay/`：自动“回放”；`clips/normal/`：镜头主标签留空；`clips/uncertain/`：待确认，不猜标签。
- `thumbnails/`：每个输出片段的中间帧；`manifest.csv/json`：输出片段、原始帧/秒/时码、类别和路径。
- `status.json`、`logs/`：实际进度与运行日志；`summary.json`只在全部完成且源未变时生成。

`manifest`中的`回放`只有算法来源，`label_locked=true`。
主标签仍需后续人工/DINO处理，本工具不自动导入标注平台。

检查：`python -m unittest discover -s pipeline/snooker_replay_first/tests`。
PySceneDetect那项测试在缺依赖的本机可跳过，但正式运行前应在真实环境中全部通过。
