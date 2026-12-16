# EdgeDive

[English](README.md) · [实验记录与 CSV](docs/results/README.md) · [版本下载](https://github.com/boyi-liu/EdgeDive/releases)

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
| `--window-cache` | 实验功能。在首次全局注意力之前只更新变化窗口，后续完整计算。数值误差可能传到动作输出。 |

## 目前验证到了哪一步

在共享 A100 上，Qwen2.5-VL-3B-Instruct 对两组合成视频分别跑了三轮，每轮 16 帧。下表取三轮推理耗时 P50 的中位数，单位为毫秒。

| 输入 | 完整推理 | 窗口缓存 | 短文本回答一致 |
| --- | ---: | ---: | ---: |
| GUI 局部变化 | 271.82 | 153.73 | 48/48 |
| 物体持续移动 | 282.26 | 252.07 | 48/48 |

在另一组模型检查里，窗口模式保留了 GUI-Actor 的 8 个点击像素，但 StarVLA 的 8 组动作中有 7 组出现数值差异。仅复用相同输入时，两套模型都与完整推理逐帧一致。持续运动的 8 帧没有一次完整缓存命中。

这些实验使用合成视频，只验证了指定输入下的行为。共享 GPU 的负载波动大，暂时无法确认带宽瓶颈。M1 Pro 上完成了 MPS 功能校验，端侧实际加速比和能耗仍待测量。

[测量口径](docs/measurement.md) · [视觉缓存](docs/cache.md) · [接入 GUI-Actor 和 StarVLA](docs/agents.md) · [参与贡献](CONTRIBUTING.md) · [MIT 许可证](LICENSE)
