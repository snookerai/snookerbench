# 结果整理与 p1…pn 提取

此工具读取现有比赛资料，不调用 VLM，也不重跑跟踪模型。

## 数据包

1. 在保存比赛目录的机器上运行 `package.py snapshot --source MATCH --output SNAPSHOT`。
   它保存所有文件的 SHA-256、人工标签副本和 SQLite 一致性快照。
2. 使用 `rsync -a --partial` 将比赛目录复制至包内 `00_source_archive/`，
   将快照复制至 `90_provenance/source_snapshot/`。
   排除 `.env*`、`*cookies*`、`*.sqlite3-wal`、`*.sqlite3-shm`。
3. 运行 `python package.py build --package PACKAGE --filter-run FILTER_RUN --tracking-run TRACKING_RUN`。
   `FILTER_RUN` 是 `<DINO>/overhead_filter/` 下要打包的俯瞰筛选运行目录名，
   `TRACKING_RUN` 是 `<FULL>/ball_tracking/` 下要打包的跟踪运行目录名。
   先核对源文件哈希，再生成总标签表、相对路径入口、俯瞰合并视频、
   p1…pn 图表及坐标表。最后运行完成校验。
4. `python package.py verify --package PACKAGE` 可以复查副本。

代码中的 `FULL`、`DINO` 是比赛目录内分镜结果与 DINO 视角分类的相对路径约定，
目录结构不同时相应调整，不用修改场景编号。其他历史切片和运行仍保存在源归档。
便捷入口都是包内相对符号链接，不额外复制几千段视频。整体移动文件夹即可，
若通过不支持符号链接的工具分发，应保留完整源归档和CSV中的路径映射。

依赖 Python 3.10+、numpy、opencv-python、ffmpeg、ffprobe。

## 关键点

```bash
python keypoints.py --tracks /path/scene-0008/tracks.csv \
  --video /path/scene-0008.mkv --output /path/result/scene-0008
```

- 输入是连续跟踪的 `track_x/track_y` 及真实源时间戳。
- 在每个有效、连续的 segment 内分析；不跨缺失帧或切镜头连线。
- 5帧中位数仅用于识别运动与折点；输出坐标仍取被选中帧的原跟踪值。
- 运动速度阈值为 `max(10, 画面对角线×0.005)` 像素/秒；
  0.60秒以内的低速段可以保持同一运动路径。
- 至少观察0.35秒稳定位置才把起点叫静止起点。视频已在运动时开始，
  仅标“片段/可见运动起点”。不同击球由中间持续静止分开。
- RDP折线简化误差为 `max(4, 对角线×0.003)` 像素。折角至少25度时，
  在绿色桌面边界附近给吃库候选，其他位置给碰球/转向候选。
- 直线且存在运动时补一个实测中间点，以满足至少3点；它明确标为
  `path_sample`，不声称该点发生撞击。纯静止轨迹不给伪造关键点。
- 事件仅为候选，没有检测所有目标球，也没有人工碰撞真值。
  它输出的是母球球心，而不是母球与目标球表面的接触坐标。
- 每个点保留是否为模型不可见估计、帧号、时间和像素/归一化坐标。
  图像以原始切片帧作为背景；证据截图可人工逐点检查。

输出 `keypoints.json/csv`、每段运动的 `shot-NN.png`、逐点证据帧。
包级总表还把相对秒数映射回原比赛 `match_time_sec`。

## 校验

```bash
python -m unittest discover -s . -p 'test_*.py' -v
```

测试检查静止不造假、静止前后状态、直线采样、转向候选以及缺帧/切镜头断开。
测试不能证明未经人工确认的球心或事件具有真实物理精度。
