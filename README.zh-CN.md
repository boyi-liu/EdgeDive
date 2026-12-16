# EdgeDive

[English](README.md) · [v1.1 实验记录与 CSV](docs/results/v1.1/README.md) · [版本下载](https://github.com/boyi-liu/EdgeDive/releases)

**当模型给出动作时，它看到的画面已经过去了多久？** EdgeDive 面向内存带宽受限的设备，把流式视频的选帧、视觉特征复用和推理结果校验放在同一套框架里。GUI Agent 和 VLA 共用 RGB 输入与调度逻辑，分别输出点击坐标和归一化动作序列。程序不会操作桌面或驱动机器人。

## 不下载模型，先跑起来

请在 Python 3.10 或更高版本的虚拟环境里运行。核心功能只依赖 NumPy。

```bash
git clone https://github.com/boyi-liu/EdgeDive.git
cd EdgeDive
python -m pip install -e .
edgedive bench --scenario gui --backend marker-gui --frames 16 --out runs/points
edgedive bench --scenario robot --live --policy budget --pass-bytes 300000000 \
  --bandwidth-gbps 5 --frames 60 --out runs/live
```

第一条实验命令定位合成画面中的红色方块。第二条按 30 FPS 实时送帧，用轻量后端模拟每次推理消耗 300 MB 加上 RGB 输入的逻辑预算。`--bandwidth-gbps` 的单位是十进制 GB/s，只影响选帧。硬件实际访存量需要单独测量。

每次运行请指定新的输出目录。`config.json` 保存参数，`frames.jsonl` 保存逐帧决策和模型输出，`summary.json` 汇总推理耗时、丢帧数和画面年龄。`p95_age_ms` 衡量从采集到返回结果的时间，建议一起看处理帧数、最大采样间隔和短事件覆盖率。

## v1.3 · GUI-Actor 与 StarVLA 共用视觉推理接口

两个适配器现在都支持 `--fast-vision`、`--verify-vision` 和同一套 7 种优化模式。在 ScreenSpot-v2 中 109 张不同的 960 × 540 Windows 截图上，GUI-Actor 的原生和优化模式均命中 **96/109** 个目标，所有归一化坐标和点击像素都一致，包括 13 次未命中。

在共享 A100 上，`graph` 首帧后的平均耗时为 **373.69 ms**，相对指定版本的原生掩码注意力实现为 9.63 倍，相对只把窗口边界移到 CPU 的对照为 **1.18 倍**。计入首帧后，两个加速比分别为 8.52 和 1.04。实际收益取决于 SDK 和设备负载，计时未开启额外的逐帧原生校验。

[共用接口](docs/performance.md) · [点击精度、时延、内存开销与复现步骤](docs/results/v1.3/README.md)

```bash
python -m edgedive.grounding report docs/results/v1.3/desktop.csv
```

## StarVLA v1.2 · 实际推理能快多少？

在共享 A100 上，`--fast-vision graph` 将稳态平均推理耗时从 **258.7 ms 降到 129.2 ms**，相对原生为 2.00 倍，相对 v1.1 校准模式为 1.82 倍。把首次初始化算进 19 帧短序列后，`--fast-vision layout` 最快，相对原生为 1.67 倍。7 种模式各自的 577 组动作均与原生推理逐值一致。上述计时未开启额外的原生视觉校验，换用新输入时建议先加上 `--verify-vision`。

[选择推理模式](docs/performance.md) · [A100 实验和逐帧数据](docs/results/v1.2/README.md)

```bash
python -m edgedive.latency docs/results/v1.2/latency.csv
```

## 在 Apple GPU 上试用

```bash
python -m pip install -e '.[qwen,video]'
edgedive bench --backend mini --device mps --scenario gui --size 224 \
  --frames 16 --window-cache --out runs/mini
```

`mini` 使用随机初始化的小型视觉编码器，适合功能验证。切换到真实模型时，先准备本地权重和视频文件。以下命令使用 CUDA，模型每次接收单张图片。

```bash
edgedive bench --video sample.mp4 --backend qwen --model "$QWEN" \
  --device cuda --frames 30 --tokens 8 --identical-cache --out runs/qwen
```

| 选项 | 行为 |
| --- | --- |
| `--live` | 按采集节奏处理输入，默认只保留一张待处理画面。只有显式指定 `--camera 0` 才打开摄像头。 |
| `--policy` | 离线回放支持 fifo、stride、latest、budget。实时模式支持 latest 和 budget。 |
| `--event-hold-ms 250` | 在 budget 模式下，给短暂变化额外保留一个帧位，可能增加延迟。 |
| `--identical-cache` | 预处理输入完全相同才复用视觉结果，变化帧走原模型。 |
| `--window-cache` | 首次全局注意力之前更新变化窗口。StarVLA 会校准计算规模，并逐次对照完整视觉输出。其他模型仍使用未逐帧校验的实验路径。 |
| `--calibrated-cache` | 仅适用于 StarVLA。按输入布局校准，随后省去逐帧对照。换设备或场景后需重新验证。 |

## v1.1 如何测带宽

```bash
python -m pip install -e '.[torch]'
python -m edgedive.bandwidth --out runs/bw --mib 256 --passes 2 --repeats 3
```

该命令用 CUDA 事件为连续读写显存的计算计时，按已知读写量计算有效带宽。加入 `--starvla` 和 `--base-vlm` 参数，可以观察推理期间探针的有效带宽。

安装 Qwen 依赖且有硬件计数器权限时，可以用 Nsight Compute 采集指定帧的显存读写字节数和内核耗时。

```bash
python -m edgedive.counters profile --out runs/counters --frame 1 -- \
  --backend mini --size 320 --scenario robot --window-cache
```

本次共享 A100 限制了硬件计数器访问。工具记录 `permission_denied`，硬件读写量保留为空值。探针速率不能直接换算成模型的实际 HBM 流量。[测量方法](docs/bandwidth.md)解释了这两项测量与调度器逻辑预算的差别。

## v1.1 如何核对 StarVLA 动作

在 v1.0 的 8 帧运动测试里，旧窗口算法产生了 7 组有偏差的动作。新版两种模式均在 7 次局部更新后与原始 8 组预测完全一致。逐帧校验模式会额外执行一次视觉编码，对照失败时立即使用原模型的视觉输出。

[扩展测试](docs/results/v1.1/README.md)覆盖三组合成运动序列和三段 LIBERO 仿真演示。旧算法有 13/577 组动作与完整推理逐项一致，新版两种模式均为 **577/577**。每种模式包含 368 次局部更新、203 次完整刷新和 6 次初始化，没有触发误差回退。每帧核对 8 个时间步、每步 7 个归一化动作值。

这项测试验证了与完整推理的一致性，不能据此推断机器人任务成功率。逐帧校验会增加耗时，当前数据也不足以证明普遍加速。

## v1.0 的 VLM 测试

在共享 A100 上，Qwen2.5-VL-3B-Instruct 对两组合成视频分别跑了三轮，每轮 16 帧。下表取三轮推理耗时 P50 的中位数，单位为毫秒。

| 输入 | 完整推理 | 窗口缓存 | 短文本回答一致 |
| --- | ---: | ---: | ---: |
| GUI 局部变化 | 271.82 | 153.73 | 48/48 |
| 物体持续移动 | 282.26 | 252.07 | 48/48 |

[v1.0 实验](docs/results/README.md)还包含 GUI-Actor 点击像素、短事件采样和视频预处理对推理的影响。

这些实验使用合成视频，只验证了指定输入下的行为。共享 GPU 的负载波动大，暂时无法确认带宽瓶颈。M1 Pro 上完成了 MPS 功能校验，端侧实际加速比和能耗仍待测量。

[测量口径](docs/measurement.md) · [视觉缓存](docs/cache.md) · [接入 GUI-Actor 和 StarVLA](docs/agents.md) · [参与贡献](CONTRIBUTING.md) · [MIT 许可证](LICENSE)
