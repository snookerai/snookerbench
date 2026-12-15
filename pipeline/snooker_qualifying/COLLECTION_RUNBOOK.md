# 从分局视频批量生成资格赛标注

`collection_run.py` 在现有 `batch_run.py` 前增加自动准备环节。它只读取输入目录的 `dataset_manifest.csv` 中标题明确含 `Qualifying` 的条目，从 `match_name/relative_clip_path` 找到真实分局视频，不使用清单中记录的绝对路径，也不递归扫描自己的输出。

1. 原始 PTS 解码，每秒一张比分裁剪；局部时间和原长视频时间同时保留。
2. PPOCR v6 tiny 扫描，英文 v5 独立复核每个稳定比分状态；若更新首帧置信度略低，必须有第二模型高置信度和至少三张后续高置信度同比分帧支持。
3. 按得分方箭头、比分增量、红彩交替及清彩顺序筛选至少 50 分的连续候选。换人、缺测、识别冲突、疑似漏记或罚分会切断候选。可能仅保留单杆的一部分；没有筛出不等于没有高分。
4. 从本片段的主视角台面几何簇独立标定，支持不足则记录待审查。这里是几何视角检查，不声称经过 DINO 分类或人工复核。
5. 对通过上述门控的候选执行现有十阶段轨迹管线，生成事件点、球色标签、缺测证据及质量文件。

默认四卡、每卡最多两个检测进程、CPU 四任务、每进程检测 batch=4。优先推进已开始任务，减少 GPU 等待。OCR 使用单独 Python 环境；视觉模型使用已有包装器。阶段超时默认四小时，单片段失败不会停止其他任务，默认不自动重复失败任务。

输出结构：

```text
$OUTPUT/
  input_manifest.csv            输入清单快照
  inventory.json                全部输入及名称映射
  run_config.json                本次参数、阶段表
  <原长视频目录名>/<frame-xxxx>/  指向本目录 _work 中对应任务
    source_scan/                原始比分裁剪、PTS、主视角标定
    ocr/                        双模型结果和冲突
    prepared_visits.json        筛选结果，含未通过原因
    job_status.json / logs/     当前阶段及错误
    visits/<visit-编号-球员-break分数>/
      config.json
      events/visit/routes.json  当前最终事件输出
      events/labels.csv
      events/batch_quality.json
  _work/batch_status.json        总任务状态，completed 表示流程结束
```

保持源视频、源分局清单不变。续跑必须使用同一代码版本、参数和输出，加 `--resume`；程序检查输入属性、配置、代码摘要及完成产物。不要启动第二个进程写相同结果目录，互斥锁会拒绝它。

已完成分局有三类业务结果：`ready_candidates`、`no_verified_50plus_candidate`、`needs_calibration_or_name_review`。实际错误另记 failed。它们不能混作“全部标注正确”。全部结果仍 `training_eligible=false`，需要按质量文件复核后筛选训练数据。

自动准备不会因片段到结尾就声明“整局最后一杆”。末次观测替代停点仍要求明确的 `frame_end_evidence`，因此部分末杆停点会保留未定位，避免把片段截断误当停球。

运维：检查 `run_config.json` 中 `pid` 对应进程和 `_work/batch_status.json`；停止时向调度器发 SIGTERM，会连同其工作进程停止并保存状态。使用相同参数追加 `--resume` 可续跑。不要把记录的进程号当作仍在运行的证据。
