# 交付元数据核对

只读核对已完成主切分且后处理完成的视频；不领取任务，不改人工标签，不重复推理。

```bash
python audit.py --root /absolute/batch/root
python audit.py --root /absolute/batch/root --require-arena-cores
python -m unittest discover -s pipeline/snooker_delivery_audit -q
```

默认输出`<batch>/diagnostics/delivery-audit/report.json`。检查源大小/mtime、比分连续性记录、全部比分CSV与冻结读数逐行一致、每局和休息CSV、区间不重叠、切片/缩略图存在及凭据对应、音轨属性、复制首帧凭据匹配，以及休息仅存时间戳。不重新读取全部视频SHA或完整解码；不能替代人工语义复核或已有媒体导出时的校验。

含不确定休息候选或开局证据不足的结果明确标为待复核，不等于干净训练样本。原视频和旧切片保留。`all_videos_processed`只表示所有视频已处理并通过此元数据核对，不代表结果已达到最终质量要求；仍需完整审计和实际抽样。

对按场馆核心分离休息的结果，应加`--require-arena-cores`：核对粗扫与原切分计划哈希、每局身份/开始局分及对应CSV、休息与通过候选一一对应、实际剔除区间在确认核心和计划边界内，核心至少60秒，观察数/首尾时间一致、相邻采样间隔不超过20秒。只检查记录和时间约束，不重新判读所有图像，不能替代语义抽样或人工确认。旧版结果缺少核心元数据，可在不加此开关时做基础完整性检查；基础模式不能替代这一更严格的检查。
