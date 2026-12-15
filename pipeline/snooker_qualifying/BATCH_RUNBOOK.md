# 资格赛批量运行

入口是 `batch_run.py`。一个任务是一段已经复核比分、确定球员和局号的连续高分 visit；每张 GPU 可同时执行多个独立进程。任务之间隔离目录，任务内部按顺序执行。程序不自动把未审核 OCR 结果视为正确区间。

## 配置任务

复制 `examples/batch_jobs.json`，把每项 `config` 改成实际的已审核配置路径。相对路径相对于任务清单所在目录；配置内部的 `source`、`ball_model` 相对配置所在目录解析。`id` 必须唯一，只用字母、数字、下划线、连字符。

配置沿用现有 `config.json`：`source`、`ball_model`、`table_corners`、`view_min_iou`、`visit_id`、`player`、`frame`、`windows`、`score_events`、`score_audit.approved_for_window_processing=true`。要求 1920×1080、原生 25 fps 和已经标定的固定主视角。当前原管线的窗口发现模块只支持一个连续 visit；不相连的区间应拆成多个任务。

`score_events` 每项保留 `score_time_s`、`previous_score_time_s`、`points`、`score_after`、`scoring_colour` 及审核来源。不要直接复制别场比赛的审核声明或标定。检查不会代替视觉审核。

若已证实本局最后一杆，配置或清单任务项可带 `frame_end_evidence`，包含 `shot_id`、`frame`、`frame_completed:true`、`no_further_strokes:true`、非空 `evidence`。只有匹配该杆且没有后续杆记录时，才允许将最后有效观测作为停点替代；仍保存 `rest_confirmed:false`。片段最后一杆不自动等于一局最后一杆。

## 运行

以下命令在本目录执行。`jobs.json` 是你准备好的清单；输出目录使用新的实验目录。

```bash
# 仅检查清单、输入文件和基本配置，打印计划，不启动模型、不创建输出。
python3 batch_run.py \
  --manifest /absolute/path/jobs.json \
  --output /absolute/path/batch-run \
  --gpus 0,1,2,3 --jobs-per-gpu 2 --cpu-workers 4 --dry-run

# 四卡，每卡最多两个检测进程；整个批次最多四个 CPU 后处理进程。
python3 batch_run.py \
  --manifest /absolute/path/jobs.json \
  --output /absolute/path/batch-run \
  --gpus 0,1,2,3 --jobs-per-gpu 2 --cpu-workers 4 \
  --batch-size 4 --python /absolute/path/inference-python

# 同一清单、代码与配置续跑。成功阶段复用；失败阶段重新执行。
python3 batch_run.py \
  --manifest /absolute/path/jobs.json \
  --output /absolute/path/batch-run \
  --gpus 0,1,2,3 --jobs-per-gpu 2 --cpu-workers 4 \
  --batch-size 4 --python /absolute/path/inference-python --resume
```

需要各卡不同并发时用 `--gpu-slots 0:2,1:3,2:1,3:2` 覆盖默认值。`--gpus` 是启动环境中的逻辑编号：例如外层 `CUDA_VISIBLE_DEVICES=2,3` 时用 `--gpus 0,1`。每个 GPU 子进程只看见分配给自己的那一张卡，并在内部使用 `cuda:0`。CPU 阶段不看见 GPU。

`--jobs-per-gpu` 是同一卡的并发进程数，`--batch-size` 是每个进程的一次检测图片数，二者不同。并发会增加显存、内存与读盘压力，不保证数量翻倍就提速；显存容量需用实际视频验证。默认每卡一个进程、检测 batch=4、CPU 并发=2。程序不自动探测空闲 GPU、不抢占现有进程、不启动 MPS。

可选 `--retries 1`：本次调度内失败阶段最多重试一次，默认不自动重试；`--stage-timeout 1800`：单阶段最多 1800 秒，默认不限。显存不足应降低并发；改变检测 batch、配置或代码时使用新输出目录，避免混合版本。

## 执行路径

| 阶段 | 资源 | 使用已有模块 |
|---|---|---|
| scout | GPU 名额 | `detect.py`，stride=5 |
| discover | CPU 名额 | `discover.py`，确定每杆局部窗口 |
| fine | GPU 名额 | `detect.py`，stride=1、真实 top-field |
| assemble / labels / clean | CPU 名额 | 轨迹、目标候选、红后彩球标签、真实输入图 |
| recover_pixels / routes / timebase | CPU 名额 | 缺测源图测量、旧轨迹中间结果、PTS 来源 |
| events | CPU 名额 | 当前事件点、缺失 P2 的局部源帧与双方运动复核、停点恢复、缺口虚线与全量验证 |

GPU 阶段结束即释放名额，后续 CPU 工作不会占住 GPU。一个任务失败不终止其他任务；最终退出码非零表示至少一个任务失败或取消。

`events` 使用通用算法，不包含针对个别视频的人工指定裁剪、跨机位配准或源帧补丁。因此，不能把经过特例复核的样例准确率当成新视频的自动准确率。缺少击球时刻、主视角轨迹或同视角运动证据时保留待复核记录，不凭比分或袋口方向强填坐标。

## 结果与续跑

```text
batch-run/
  batch_status.json          批次状态及各任务错误
  batch_manifest.json        固化后的配置与调度参数
  <job-id>/
    config.json              路径已解析的本任务配置
    job_status.json          每阶段状态、GPU、进程号、命令、耗时、尝试次数
    logs/<stage>.<attempt>.log
    partial/                 失败阶段独占产物归档，不删除旧证据
    scout/ fine/ delivery_fields/ recovered_v2/ routes/
    event_cache.json.gz
    events/
      visit/routes.json      当前事件结果；不要取 routes/ 下的旧采样点作为最终结果
      event_points.csv       事件坐标与证据状态
      labels.csv             球色、红后下一彩球与状态
      validation.json        结构检查
      batch_quality.json     记录数、P2 数量、待复核列表
```

同一输出目录有互斥锁，避免两个调度器同时写。中断会停止本调度器的子进程组，保留已完成阶段；`--resume` 检查代码摘要、输入文件大小/修改时间、配置、检测 batch 和完成产物是否存在。输入文件并未做全视频内容哈希。上次被强制杀死后如仍有工作进程存活，会拒绝直接复用其目录。

标签和图形保持候选属性，`training_eligible=false`；成功状态表示流程运行及结构检查通过，不表示全部定位已人工验收。正式训练前按 `batch_quality.json` 审查缺失或存疑项。

## 验证

```bash
python3 -m unittest discover -s . -p 'test*.py'
```

调度测试启动真实短子进程，检查多卡分配、同卡并发上限、独立 CPU 队列、GPU 可见性、失败隔离、重试归档、阶段续跑与超时。另保留 P2、吃库、停球、末杆替代的回归数据。
