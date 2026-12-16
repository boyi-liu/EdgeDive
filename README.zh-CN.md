<h1 align="center"><img src="docs/assets/edgedive.svg" alt="EdgeDive" width="100%"></h1>

<p align="center">
  <strong>GUI 智能体与机器人的流式视觉推理评测</strong>
</p>

<p align="center">
  <a href="https://github.com/boyi-liu/EdgeDive/releases/latest"><img alt="GitHub release" src="https://img.shields.io/github/v/release/boyi-liu/EdgeDive?color=0d8979"></a>
  <a href="pyproject.toml"><img alt="Python 3.10+" src="https://img.shields.io/badge/python-3.10%2B-326891"></a>
  <a href="https://github.com/boyi-liu/EdgeDive/actions/workflows/test.yml"><img alt="Core tests" src="https://github.com/boyi-liu/EdgeDive/actions/workflows/test.yml/badge.svg"></a>
  <a href="https://github.com/boyi-liu/EdgeDive/actions/workflows/vision.yml"><img alt="Vision tests" src="https://github.com/boyi-liu/EdgeDive/actions/workflows/vision.yml/badge.svg"></a>
  <a href="LICENSE"><img alt="MIT License" src="https://img.shields.io/badge/license-MIT-416181"></a>
</p>

<p align="center">
  <a href="README.md">English</a> · <strong>简体中文</strong><br>
  <a href="#快速开始">快速开始</a> · <a href="#实测结果">实测结果</a> · <a href="#实验示例">实验示例</a> · <a href="#文档与贡献">文档与贡献</a>
</p>

假设视频每秒传来 30 帧，模型每次推理耗时 200 毫秒。等模型给出结果，已经有了 6 帧新画面。**下一次推理，该把哪一帧交给模型？**

EdgeDive 是面向内存带宽受限设备的 Python 流式推理工具。用不同的带宽预算和选帧策略回放同一段视频，就能看出模型返回结果时画面已经过去了多久、哪些短暂事件被跳过，以及复用视觉特征后动作有没有变化。

![从 RGB 视频中选择画面，按需复用视觉特征，记录文本、点击坐标或动作序列。](docs/assets/pipeline.zh-CN.svg)

## 快速开始

建议在 Python 3.10+ 虚拟环境中运行。核心包只依赖 NumPy。下面的示例回放 16 帧合成桌面画面，无需下载模型，也无需摄像头或 GPU。

```bash
git clone https://github.com/boyi-liu/EdgeDive.git
cd EdgeDive
python -m pip install -e .
edgedive bench --scenario gui --backend marker-gui --frames 16 --out runs/points
```

`runs/points/frames.jsonl` 第一行的 `output` 字段记录了红色方块的中心位置。`xy` 是归一化坐标，`pixel` 是 224 × 224 画面中的像素坐标。

```json
{
  "kind": "point",
  "xy": [0.1875, 0.5625],
  "pixel": [42, 126]
}
```

每次运行请指定新的输出目录。模型适配器只返回预测结果，不会点击桌面或驱动机器人。

| 文件 | 可以查看的内容 |
| --- | --- |
| `config.json` | 输入来源、模型、时钟和调度配置 |
| `frames.jsonl` | 逐帧时间戳、选帧原因、缓存行为和预测结果 |
| `summary.json` | 画面年龄 `p95_age_ms`、处理帧数 `processed`、丢帧数 `dropped` 和最大采样间隔 `max_capture_gap_ms` |

**画面年龄**指从采集画面到预测结果可用的时间。年龄越低，看到的画面越新，但也可能错过短暂变化。在[单帧通知实验](docs/results/README.md#what-latency-alone-hides)中，把事件帧保留 250 毫秒后，通知帧送达模型的次数从 0/3 提升到 3/3，三轮实验的 P95 画面年龄中位数也从 281 毫秒升至 527 毫秒。

## 实测结果

### StarVLA · 复用特征会改变动作吗？

在共享 A100 上，我们回放了三组合成运动序列和三段 LIBERO 仿真演示。v1.1 的两种缓存模式均有 **577/577** 组动作与完整推理完全一致。每组动作包含 8 个时间步，每步 7 个归一化数值，56 个值必须逐项相同。v1.0 的窗口算法在同一批输入中有 13/577 组完全一致。

![每种模式分别执行 368 次局部更新、203 次完整刷新和 6 次初始校准。在三段 LIBERO 演示中，逐帧核对均比完整推理更耗时。](docs/assets/starvla-v1.1.zh-CN.svg)

逐帧核对模式每次局部更新都要额外做一次完整视觉编码。仅校准模式省去这一步后，演示 1000 的单帧推理耗时中位数从 **246.24 毫秒降至 217.98 毫秒**，另两段演示的耗时接近完整推理。每种模式只回放了一轮，共享 GPU 负载也在变化，因此无法据此推断普遍加速比。离线对比只验证动作数值的一致性，机器人任务成功率仍需单独评估。

[查看大图](docs/assets/starvla-v1.1.zh-CN.svg) · [实验报告与复现命令](docs/results/v1.1/README.md) · [分组数据](docs/results/v1.1/actions.csv) · [演示视频清单](docs/results/v1.1/episodes.csv)

### Qwen2.5-VL · 哪些画面更适合复用？

| 合成视频 | 完整推理 | 窗口复用 | 短文本回答完全一致 |
| --- | ---: | ---: | ---: |
| 界面局部变化 | 271.82 毫秒 | **153.73 毫秒** | 48/48 |
| 物体持续运动 | 282.26 毫秒 | **252.07 毫秒** | 48/48 |

界面场景中有许多重复帧，可以直接复用整帧视觉特征。[v1.0 测试](docs/results/README.md#local-window-reuse)使用共享 A100、Qwen2.5-VL-3B-Instruct、320 × 320 输入和 FIFO 调度。每轮处理 16 帧并计算单帧耗时的 P50，表中展示三轮 P50 的中位数。即使短文本回答一致，仍需另行检查下游动作。

## 实验示例

<details>
<summary><strong>在给定的字节预算下调度实时视频流</strong></summary>

```bash
edgedive bench --scenario robot --live --policy budget --frames 60 \
  --pass-bytes 300000000 --bandwidth-gbps 5 \
  --event-threshold 0.01 --event-hold-ms 250 --out runs/live
```

此示例使用轻量参考后端。调度器按 5 GB/s 的软预算选帧。每送入一帧，就把 300 MB 和解码后的 RGB 字节数计入预算。实际访存量需要单独测量。

离线回放使用虚拟时钟，支持 `fifo`、`stride`、`latest` 和 `budget`。实时模式支持 `latest` 和 `budget`，只保留一张待处理画面，还可以额外保留一张事件帧。如需摄像头，安装 `video` 可选依赖后，把 `--scenario robot` 换成 `--camera 0`。

</details>

<details>
<summary><strong>在 CPU、Apple MPS 或 NVIDIA CUDA 上对比视觉缓存</strong></summary>

```bash
python -m pip install -e '.[qwen,video]'
edgedive bench --backend mini --scenario gui --frames 16 \
  --window-cache --out runs/mini
```

`mini` 是随机初始化的小型视觉编码器，适合验证功能。默认使用 CPU。Apple 芯片可加 `--device mps`，NVIDIA GPU 可加 `--device cuda`。目前在 Apple GPU 上只验证了功能。

如需使用训练好的模型，把 `QWEN` 指向本地 Qwen2.5-VL-3B-Instruct 权重目录，并准备一段录像。每次请求输入一张画面。

```bash
edgedive bench --video sample.mp4 --backend qwen --model "$QWEN" \
  --device cuda --frames 30 --tokens 8 --out runs/dense
edgedive bench --video sample.mp4 --backend qwen --model "$QWEN" \
  --device cuda --frames 30 --tokens 8 --identical-cache --out runs/reuse
```

</details>

<details>
<summary><strong>核对 GUI-Actor 点击坐标和 StarVLA 动作序列</strong></summary>

根据[模型接入指南](docs/agents.md)，为 GUI-Actor 和 StarVLA 分别准备上游运行环境。每次运行只选一种缓存模式。

| 选项 | 行为 |
| --- | --- |
| `--identical-cache` | 仅当预处理后的输入完全相同时复用整帧视觉特征。 |
| `--window-cache` | 更新发生变化的窗口。StarVLA 逐次对照完整视觉输出，发现差异立即回退。其他后端不执行这项检查。 |
| `--calibrated-cache` | 仅适用于 StarVLA。按输入布局校准，随后省去逐帧核对。请在目标输入上重新检查误差。 |

使用 `python -m edgedive.action_suite` 可以对 StarVLA 做配对测试。如果已有两次全帧回放结果，且输入、模型和提示词都相同，可直接对比保存的结果。命令会逐帧输出误差，出现差异时返回非零退出码。

```bash
python -m edgedive.compare runs/robot-dense runs/robot-calibrated
```

</details>

<details>
<summary><strong>测量有效带宽与读取显存硬件计数器</strong></summary>

```bash
python -m pip install -e '.[torch]'
python -m edgedive.bandwidth --out runs/bw --mib 256 --passes 2 --repeats 3
```

[CUDA 带宽探针](docs/bandwidth.md)对一个独立的 FP32 连续读写内核计时。探针单独运行时的有效带宽中位数为 **1,733 GB/s**，与 StarVLA 并发时为 **1,725 GB/s**。据此无法推算模型实际读写了多少 HBM 字节。

安装 `qwen` 可选依赖并获得 Nsight Compute 计数器访问权限后，可采集指定帧的显存读写量。本次共享 A100 限制了计数器访问，[公开报告](docs/results/v1.1/counters.json)中的硬件测量值保留为空。

```bash
python -m edgedive.counters profile --out runs/counters --frame 1 -- \
  --backend mini --size 320 --scenario robot --window-cache
```

</details>

## 文档与贡献

[测量方法](docs/measurement.md) · [视觉缓存](docs/cache.md) · [模型接入](docs/agents.md) · [带宽测量](docs/bandwidth.md) · [更新日志](CHANGELOG.md)

参与开发前请阅读[贡献指南](CONTRIBUTING.md)，并运行 `python -m unittest discover -v`。[反馈问题](https://github.com/boyi-liu/EdgeDive/issues)时请附上后端、设备、版本和最小复现步骤。原始轨迹、私人画面和提示词请保留在本地。

EdgeDive 使用 [MIT 许可证](LICENSE)。外部模型和数据集遵循各自的许可条款。
