# 长视频 → 斯诺克单局视频

本地CPU运行Tesseract，仅识别记分牌小区域，不调用付费API、不训练模型、不进行白球追踪、不修改旧标注。

## 方法

1. 提取原视频的关键帧（当前录像约每5秒一张），保留源时间戳。
2. 自动匹配已支持的WST红/黄记分牌布局；识别两人赢得的局数与单局得分。
3. 用连续读数和单调比分时序过滤短暂误读、旧回放。连续出现同一比分不重复开局；重摆球而局数未变也不另计一局。
4. 在局数变化附近以1秒间隔细扫，优先定位新局单局得分重置为0–0的准备画面；摆球作辅助，避免紧凑红球团在开球后仍存在而导致晚切。
5. 核验局分历史：相邻变化只允许一方加1。跳变局部高分辨率重读，恢复后仍不能确认开局的留待复核，不编造中间胜者。
6. 相邻开局之间导出一个文件；局间休息保留在上一局末尾。终场比分达到获胜局数后不创建不存在的下一局。

紧凑红球团本身不足以确认开局，开局后仍可能保持球团。因此同时使用比分和时间证据。没有摆球证据的边界明确列为待确认；缺失局数不会凭空补视频。

## 运行环境

Python3.10+、`numpy`、`opencv-python-headless`、`Pillow`；FFmpeg/ffprobe；Tesseract英文数据。推荐独立venv，避免修改训练环境。

运行入口示例（`PY`、`OCR`按本机环境设置）：

```bash
PY=python3
OCR=tesseract
"$OCR" --version
```

在Ubuntu24.04上可无需sudo把Tesseract部署到用户目录：

```bash
bash pipeline/snooker_frame_splitter/install_ocr_ubuntu.sh "$PWD/.runtime/ocr-local"
```

安装脚本只下载apt源中的软件包并解包到指定用户目录，不修改系统安装。其他发行版推荐在独立conda环境安装Tesseract或使用系统包管理器。

## 单个视频 / 批量目录

```bash
"$PY" pipeline/snooker_frame_splitter/cli.py \
  /absolute/input.mp4 \
  --output /absolute/new-output \
  --tesseract "$OCR" --workers 8 --encoder copy

# 递归扫描输入目录；排除位于其中的本次输出目录。
"$PY" pipeline/snooker_frame_splitter/cli.py \
  /absolute/source-directory \
  --output /absolute/batch-output --tesseract "$OCR"
```

也可输入JSON文件，内容为视频路径数组；相对路径以JSON所在目录为基准。每个输入独立子目录，某个视频失败后继续其他视频，最终非零退出并记录`partial_failure`。

```json
["/absolute/match-1.mp4", "/absolute/match-2.mkv"]
```

## 断点续跑

原命令增加`--resume`。源路径、大小、mtime、代码与参数必须保持一致；否则使用新输出目录。完成的图片和视频会校验哈希。损坏或无完成凭证的正式输出会拒绝覆盖；失败的`.partial`媒体保留用于排错。不要修改处理中源文件。

## 导出方式

- 默认`--encoder copy`：复制原视频/音频码流，速度快、画质不重编码。优先选择目标附近、且不晚于最早开局摆球证据的关键帧；如向前回退，必须有上一局非零比分结束的证据。相邻片段共用同一实际边界。开局前默认预留5秒，记录请求/实际时间及偏移。没有安全关键帧的局默认单独使用GPU精确编码（`--copy-fallback h264_nvenc`），其余局继续复制。无GPU的机器可选`--copy-fallback libx264`；选`error`则明确报错。H264/AAC输入输出MP4，其他码流输出MKV。
- `--encoder h264_nvenc`：H264输入默认使用GPU解码和GPU编码（h264_cuvid，32个surface）；`--cpu-decode`可切回CPU解码、GPU编码，按选定时间导出H264/AAC MP4；需要可用NVENC。
- `--encoder libx264`：CPU重新编码。

`copy`输出可能有容器/B帧的少量时间戳padding。`actual_start_seconds`和`output_video_first_pts`提供源时间映射，不把播放器容器起点直接当原视频时刻。检测边界本身为秒级，不宣称逐帧人工真值。

可调参数：`--workers 8`、`--width 1280`、`--preroll 5`、`--reserve-gib 20`、`--cpu-decode`、`--copy-fallback h264_nvenc|libx264|error`、`--profile auto|wst_red|wst_yellow|/absolute/profile.json`。

自定义profile与`profiles.json`同结构，ROI用归一化坐标`[x0,y0,x1,y1]`，包括`counter`（左右赢局数及中间best-of）、`points_left`、`points_right`。不同平台记分牌不能保证通用；校准失败会明确报错。

## 输出

每个视频子目录：

- `clips/frame-0010.mp4`等：按比赛局序编号；从第二阶段开始可能不是第1局。
- `manifest.csv`：每局比分、请求/实际原视频起止秒、切分依据、待确认原因及媒体路径。
- `plan.json`：完整比分时序与切分计划；明确源文件前后未纳入的时长。
- `score_history.json`：稳定局分、出现时刻、允许的下一比分与连续性审计；`score_history_coarse.json`/`score_history_final.json`保留分阶段检查。异常补扫在`continuity/`，未解决的问题在`continuity_review.json`。
- `calibration.json`、`coarse_reads.json`、`all_reads.json`：布局校准、OCR原文、球形证据、源时间戳。
- `clips/frame-NNNN.json`：源/视频哈希、时长和音频验证、源时间映射、断点凭证。
- `run.json`：当前阶段、扫描/导出进度、成功或具体错误；批次根目录`batch.json`汇总。

`needs_review`是证据不足提示，不是人工结论。首局可能从中途开始；未显示终场比分时最后一局明确`source_end_unconfirmed`。多人交替摄像或比分隐藏、广告、剪辑/缺失整局、非标准摆球、换台/换赛、重新开始的局数等应人工检查。常见的绝对值不超过0.1秒封装起点偏移可处理，seek按原视频绝对时间解释；更大起点默认拒绝，需另行接入。

## 测试

```bash
TEST_TESSERACT="$OCR" "$PY" -m unittest discover -s pipeline/snooker_frame_splitter/tests -v
```

包含真实比分裁图OCR、旧回放和错误比分抑制、终场不多切、重摆球不重复计局、局部seek源时间戳、音频/时长、关键帧对齐、完成媒体防覆盖与批次失败隔离。

## 边界细节

正赛开球时大幅标题条可能遮住比分小条。因此程序会在第一条新比分前回找持续的球阵，同时确认之后的零分状态；若球阵之后仍出现上一局稳定的非零比分，拒绝把该球阵当新开局。该类边界保留`opening_score_hidden`待确认提示。第一局保留源文件开头，避免把首次开球遗漏在未导出的片头中。

复制导出还会核对每段首帧与原视频选定关键帧的像素MD5，防止MKV索引导致混入前一GOP；源文件开头与中途seek分开处理。尾部覆盖按实际最大packet PTS+duration记录，而非仅用容器时长估算。`run.json`中的`stage_timings_this_attempt`记录本次各阶段耗时；复用扫描的重导出时间不能等同首次完整处理时间。

局分连续性是算法检查，不是人工GT。视频若包含旧比赛集锦、缺失整局、换场或比分重置，会生成待复核证据；不能据此编造缺失视频或宣称所有边界100%正确。

严格局分检查还会审计被全局路径选择略过的稳定前驱。发生跳局时，从前一个比分状态开始处回查，避免只找回缺失局的尾部；若恢复的中间局仍没有可靠开局证据，则写待复核报告并阻止该视频导出。正常比赛没有异常时不会额外重扫。

日常CLI的`--resume`只针对相同代码/参数；更改参数或代码后请新建输出目录，不应手工改旧`run.json`来绕过身份核验。`score_history.json`的通过表示逻辑一致，不等于逐局人工GT。训练所需的MP4和缩略图都在各自`clips/`里。
