# Wan2.2 本地音效、高清增强与插帧（Linux AMD HIP）

[视频控制台](wan22-video.md#音效与插帧)按需启动独立进程，默认空闲 120 秒后回收。音效条件取自原片，MMAudio 完成推理并卸载后，才按需执行高清增强和 RIFE 4.25 插帧。`tools/wan22/postprocess.py` 使用同一条推理路径，默认测试音效和 2 倍插帧。

## 独立环境

以下命令在仓库根目录执行。示例使用 Python 3.12、RX 9070 XT 和 AMD 的 ROCm 10.0 wheel。其他设备需要匹配自己的 PyTorch 和 GPU 架构。`work` 指向本地依赖和权重目录。

只用 Wan 生成不超过 121 帧的 WebM 可以跳过本节。若只需要自动衔接两段 WebM，创建下方虚拟环境并激活后，运行 `python -m pip install av==19.1.0 Pillow==13.0.0` 即可跳到「在控制台使用」。完整安装已通过 PyAV 和 torchvision 等依赖提供这些功能。

```bash
work="${XDG_DATA_HOME:-$HOME/.local/share}/kvmem/wan22-post"
mkdir -p "$work/rife425" "$work/models"
python3.12 -m venv "$work/venv"
source "$work/venv/bin/activate"
export ROCR_VISIBLE_DEVICES=0
export ROCM_SDK_TARGET_FAMILY=gfx1201
python -m pip install --extra-index-url https://stable.repo.amd.com/rocm/whl-next/ \
  'torch[device-gfx1201]==2.13.0+rocm10.0.0' 'torchvision[device-gfx1201]==0.28.0+rocm10.0.0'
python -m pip install -r tools/wan22/requirements.txt

git clone https://github.com/hkchengrex/MMAudio.git "$work/MMAudio"
git -C "$work/MMAudio" checkout --detach 974010a026c731054592d8f777218bd9d85a6c24
rife=https://raw.githubusercontent.com/HolyWu/vs-rife/3488617283db7c428a83ba4a19382285da698b6a/vsrife
wget -P "$work/rife425" "$rife/IFNet_HDv3_v4_25.py" "$rife/warplayer.py"
```

使用 [MMAudio 源码](https://github.com/hkchengrex/MMAudio/tree/974010a026c731054592d8f777218bd9d85a6c24) 中的推理模块和 [vs-rife 的网络定义](https://github.com/HolyWu/vs-rife/tree/3488617283db7c428a83ba4a19382285da698b6a/vsrife)。MMAudio 检查点采用 [CC BY-NC 4.0](https://huggingface.co/hkchengrex/MMAudio)，[Practical-RIFE](https://github.com/hzwer/Practical-RIFE) 的作者将链接的模型标为 MIT。

```bash
mma=https://huggingface.co/hkchengrex/MMAudio/resolve/eb13a1a98fdbec91753775c57b074ccdfc60587c
clip=https://huggingface.co/apple/DFN5B-CLIP-ViT-H-14-378/resolve/01b771ed0d1395ca5ffdd279897d665ebe00dfd2
vocoder=https://huggingface.co/nvidia/bigvgan_v2_44khz_128band_512x/resolve/95a9d1dcb12906c03edd938d77b9333d6ded7dfb
wget -c -P "$work/models" "$mma/weights/mmaudio_large_44k_v2.pth" \
  "$mma/ext_weights/v1-44.pth" "$mma/ext_weights/synchformer_state_dict.pth" \
  "$clip/open_clip_config.json" "$clip/open_clip_pytorch_model.bin" \
  "$vocoder/config.json" "$vocoder/bigvgan_generator.pt" \
  https://github.com/HolyWu/vs-rife/releases/download/model/flownet_v4.25.pkl
```

在 `$work` 目录下核对文件，下面的子 Shell 结束后返回仓库根目录。

```bash
(
  cd "$work" || exit 1
  sha256sum --check <<'SUMS'
faf8e6ef4579b1049011a8e4139fb4e790ec220bd6ecab75f5acb8d01d1456b2  rife425/IFNet_HDv3_v4_25.py
f17b5aea73676c059b4c155852217c954d5b4eb19cc08eff40b43edd6055ab73  rife425/warplayer.py
a6bf693424fbd4ce0244fff8c412347714d5ac586e28dbeffadfa0f2b647af74  models/mmaudio_large_44k_v2.pth
ab6cc15dc31947675f75c950c41f4dcfd0d6d1817555ac871f809ec388e4651a  models/v1-44.pth
8aff082f2df5c3bc52759db0c865c7ee772ae6400b860d1b7e90413f2defb67c  models/synchformer_state_dict.pth
e043bd1129b97d3afc77eef2e8bfda940af588dabf2cbaacc21e956345402f67  models/open_clip_config.json
c07a17b547d461c60a3cce5062b26bf8545b13de602c4c59d8490361eb716033  models/open_clip_pytorch_model.bin
65b7f487bfaf15256056a75f6667ef5f640214c981922a111927873705ea4ddb  models/config.json
d9fe7ec6bd0b44ed9d66973d5012d8181c1570b01e5c72df51973e241dccd357  models/bigvgan_generator.pt
6615790efd627772917205db291f51cd392528a157ecbb2ecaeec3bff8eb6de2  models/flownet_v4.25.pkl
SUMS
)
```

### 可选高清增强

已安装音效和插帧环境的用户只需补充两个小权重。[Real-ESRGAN 上游推理脚本](https://github.com/xinntao/Real-ESRGAN/blob/master/inference_realesrgan.py)列出了通用版和弱降噪版的下载地址。

```bash
esr=https://github.com/xinntao/Real-ESRGAN/releases/download/v0.2.5.0
wget -c -P "$work/models" "$esr/realesr-general-x4v3.pth" "$esr/realesr-general-wdn-x4v3.pth"
(
  cd "$work" || exit 1
  sha256sum --check <<'SUMS'
8dc7edb9ac80ccdc30c3a5dca6616509367f05fbc184ad95b731f05bece96292  models/realesr-general-x4v3.pth
1641f8c4464b9f097c9fdda5589273713f67cf59f3d909e0bd688f0cee269dca  models/realesr-general-wdn-x4v3.pth
SUMS
)
```

控制台用 30% 通用版和 70% 弱降噪版权重混合推理，在 GPU 上缩至目标尺寸，再与双三次缩放结果混合，增强占 63%。每个原始帧只增强一次，随后按需插帧。此步骤逐帧处理，可能产生纹理闪烁。可从同一份 WebM 单独导出对照版本。

## 在控制台使用

完成上述步骤后，在仓库根目录使用控制台的 Python 启动。后处理环境单独由控制台调用，运行时沿用 Wan 的 `ROCmN` 逻辑序号。下例中 `.venv` 为[控制台环境](wan22-video.md#从源码启动)。

```bash
deactivate
export ROCR_VISIBLE_DEVICES=0
KVMEM_PYTHON="$PWD/.venv/bin/python" scripts/linux/start-ui.sh --video-post-dir "$work"
```

打开「视频」页，按需选择「生成音效」「高清增强」和「插帧」。插帧支持 2、3、4 倍。选择历史任务后可直接处理原片。操作和缓存管理详见[视频控制台说明](wan22-video.md#音效与插帧)。

## 独立运行和计时

```bash
export PYTHONPATH="$work:$work/MMAudio"
export HF_HUB_OFFLINE=1
export ROCR_VISIBLE_DEVICES=0
"$work/venv/bin/python" tools/wan22/postprocess.py input.webm output.mp4 --models "$work/models" \
  --prompt 'Small waves lapping against a sailboat, distant seagulls and a light breeze' \
  --steps 25 --seed 42
```

- 支持从零开始、固定整数帧率、最多 241 帧、0.64 至 16 秒的控制台原片。同步网络至少需要 16 个 25 Hz 样本。原始帧在 CPU 缓存，音效输入每批最多缩放 16 帧。
- 使用原始视频的 8 Hz CLIP 与 25 Hz Synchformer 输入，按 `帧数 / FPS` 确定音频长度。超过 8 秒时分成多个不超过 8 秒的窗口，相邻窗口重叠约 0.4 秒，种子逐窗递增。按绝对时间换算 44.1 kHz 采样点，重叠区域等功率交叉淡化。音效可能随窗口变化。
- RIFE 复用相邻帧特征，按目标时间点直接预测中间帧，遇到大幅跳切则保持前一帧。末帧显示一个完整的原始帧间隔。输出帧数和 FPS 同比例增加。MP4 使用 BT.709，索引写在文件头，方便网页起播。
- `--cycles 6` 连续处理六轮，保留最后一份输出。每轮重新预处理画面、提取特征、生成音频、插帧和编码，复用解码后的源视频和 CPU 权重。`--reference` 开启对照路径，音频阶段同时加载全部音频组件，正负条件分开推理，RIFE 使用参考 FP32 前向。两条路径共用权重准备、输入、编码和计时逻辑。
- 每个阶段前后同步 GPU。输出 JSON 行中的 `seconds` 为耗时，`end` 为单调时钟秒数，`allocated`、`reserved` 分别为 PyTorch 当阶段分配与保留的峰值字节。可加 `--vram-file /sys/bus/pci/devices/0000:03:00.0/mem_info_vram_used` 每 20 ms 采样一次整卡显存，按实际 PCI 地址替换。`vram_final` 在 Python 退出前读取，仍包含 HIP 上下文。

## RX 9070 XT 长视频实测

小熊猫图生视频，512 × 288 原片，16 FPS，种子 123，Wan 4 步，MMAudio 10 步，启用高清增强。均为独立后处理进程冷启动，约每 30 ms 从外部采样整卡显存。总耗时包含两次 Wan 推理、衔接、后处理和封装。

| 原片 | VAE 分块 | 1920 × 1080 成片 | 总耗时 | 其中后处理 | 整卡采样峰值 |
| --- | --- | --- | ---: | ---: | ---: |
| 161 帧 | 默认 | 483 帧，48 FPS | 124.28 s | 22.33 s | 12.09 GiB |
| 161 帧 | 快速 | 483 帧，48 FPS | 75.47 s | 18.08 s | 11.63 GiB |
| 241 帧 | 快速 | 964 帧，64 FPS | 112.70 s | 29.83 s | 11.19 GiB |

逐帧检查后，10.0625 秒与 15.0625 秒成片分别含 443756 和 664256 个音频采样点，音视频轨时长差均约 6 微秒。另从原片分别验证了只插帧、只增强和只生成音效。第二段取消后保留的 61 帧原片在重启后成功导出 122 帧、32 FPS 的 MP4。241 帧任务结束后，缓存三个后处理模型时整卡显存为 699.59 MiB，空闲 120 秒后进程退出，回落至 57.14 MiB。

以上均为流程验证，各测一次。后处理冷启动耗时有波动，不能把总耗时差全部归因于 VAE。高步数对照见[显存预算与分块对照](wan22-video.md#显存预算与分块对照)。

## RX 9070 XT 初版控制台实测

Linux，RX 9070 XT 16,304 MiB，PyTorch 2.13.0 + ROCm 10.0。使用控制台的视频队列和独立后处理进程。下表中每个请求都重新读取原片、解码并导出 MP4。冷启动计入 Python 启动和权重加载，操作系统文件缓存和驱动缓存已预热。热运行复用同一进程。整卡显存由外部每约 20 ms 采样，短时峰值可能高于采样值。

| 历史原片 | 后处理 | 进程 | 耗时 | 整卡峰值 |
| --- | --- | --- | ---: | ---: |
| 1280 × 704，121 帧，24 FPS | 音效与插帧 | 冷启动，两次 | 10.92、11.41 s | 2.77 GiB |
| 同上 | 音效与插帧 | 热运行，两次 | 3.54、3.58 s | 2.91 GiB |
| 832 × 480，33 帧，16 FPS | 音效 | 热运行 | 1.52 s | 2.87 GiB |
| 同上 | 插帧 | 热运行 | 0.26 s | 0.91 GiB |
| 同上 | 音效与插帧 | 热运行 | 1.52 s | 2.87 GiB |

下表包含 Wan 推理、后处理和写入。两组 832 × 480 帆船任务使用相同的提示词、种子 42、33 帧、16 FPS、20 步、自动放置和热缓存。改变预留量后，逐帧解码两份 WebM 的 RGB 平均绝对差为 0。各配置只测一次，耗时差包含运行波动。

| 任务 | 总耗时 | 其中后处理 | 整卡峰值 |
| --- | ---: | ---: | ---: |
| 帆船文生视频，预留 1 GiB 的对照 | 66.50 s | 1.74 s | 15.61 GiB |
| 帆船文生视频，缓存期间自动预留 3 GiB | 66.27 s | 1.45 s | 13.16 GiB |
| 小熊猫图生视频，同分辨率和步数，CPU 权重，8 GiB 显存预算，后处理冷启动 | 75.78 s | 8.72 s | 6.38 GiB |

预留 3 GiB 的任务中，音频解码完成到 RIFE 就绪为 22 ms，包含音频解码器卸载和 RIFE 上卡。小熊猫成片为 66 帧、32 FPS，时长 2.0625 秒。121 帧原片导出 242 帧、48 FPS，时长 5.0417 秒。逐帧核对时间戳和音频波形，两段成片的音视频轨时长差分别约 6 和 11 微秒。

两组模型都加载后，空闲整卡显存约 721 MiB，默认约 120 秒后回到 57 MiB。另验证了空闲 0 秒立即退出、5 秒计时被新任务重置、运行时取消和恢复、手动释放、180 秒配置跨重启保留，以及 Chrome 中的历史播放、原片复用和下载。缓存由控制台计时，验证默认释放期间没有网页轮询。

## RX 9070 XT 初版独立工具实测

Linux，RX 9070 XT（gfx1201，16,304 MiB），Ryzen 7 9700X，约 60 GiB 主机内存。PyTorch 2.13.0 + ROCm 10.0，使用一张独显。MMAudio Large 44K V2 采用 BF16、Euler 25 步、CFG 4.5、种子 42。RIFE 4.25 采用原分辨率、时间点 0.5。音画统一以 H.264 CRF 16、veryfast 和 44.1 kHz AAC 导出。

主样片为 1280 × 704、121 帧、24 FPS 的单镜头，输出 242 帧、48 FPS、约 5.042 秒。两条路径各启动一个新进程运行六轮，热运行取后五轮中位数。另启动进程单次处理，外部计时包括导入、读片、权重准备、首次推理、编码和进程退出。文件页缓存及驱动编译缓存均已预热。每约 20 ms 从进程外读取 AMD 驱动整卡显存和进程 RSS，短暂峰值可能落在采样间隔内。

| 指标 | 对照 | 优化 |
| --- | ---: | ---: |
| 六轮整卡显存采样峰值 | 6.92 GiB | 2.91 GiB |
| 六轮进程 RSS 采样峰值 | 9.09 GiB | 8.90 GiB |
| 音频阶段 PyTorch 分配峰值 | 6033 MiB | 2160 MiB |
| 插帧阶段 PyTorch 分配峰值 | 824 MiB | 372 MiB |
| 音频阶段，含组件加载与释放 | 2.229 s | 1.952 s |
| 音频组件累计上卡时间 | 151 ms | 192 ms |
| 音频完成至 RIFE 就绪 | 106 ms | 24 ms |
| RIFE 编码完成至下一轮首个音频组件就绪 | 164 ms | 68 ms |
| 插帧和 MP4 编码 | 1.358 s | 0.989 s |
| 热运行完整一轮 | 3.669 s | 2.960 s |
| 独立进程一次处理 | 11.75 s | 11.51 s |

两项切换时间以相邻阶段的 `end` 相减，包含前一阶段释放和下一阶段加载。优化版先加载 CLIP，随后按需加载 Synchformer、MMAudio 主网络和解码器。分段传输使累计上卡时间增加约 41 ms，换来约 58% 的整卡峰值降幅。切换与上卡时长和各阶段有重叠，不能再加到总耗时上。进程退出前优化版仍占约 721 MiB 整卡显存，退出后回到约 57 MiB。后五轮 PyTorch 的分配峰值稳定。

优化版单次启动另两次复测为 11.49 和 11.56 秒。六轮中首轮在完成权重准备后用时 6.11 秒，后五轮为 2.958–2.964 秒。复用同一进程的收益主要来自主机权重、运行时和 GPU 算子预热。每次单独调用命令行需计入约 11.5 秒的完整成本。

### 优化取舍与校验

- 权重从本地文件映射到 CPU，跳过大模型参数的随机初始化。推理后重新绑定主机上的原始权重，省去将整套权重从 GPU 写回 CPU 的开销。MMAudio 正负条件在同一批次执行，步数和引导强度固定。对同一短片测试 CLIP 批量 4、5、8、10、20、40，批量 4 的热运行约 0.48 秒，批量 8 约 0.51 秒。Synchformer 批量 4、7、14 的热运行在 0.13–0.14 秒之间，选择显存较低的 4。
- RIFE 复用相邻帧的编码特征，将双向 RGB 与特征采样合并，卷积使用 FP16，坐标计算和光流重采样保留 FP32。CPU 同时编码，队列上限为两帧。单独测量主样片 120 对相邻帧的插帧吞吐，含图像传输与取回，对照为 92 对/秒，优化为 131 对/秒。编码前原始帧逐帧一致，插入帧与 FP32 的平均绝对差为 0.050/255，99% 分位为 1/255，最大为 20/255。
- 逐帧解码 MP4 并核验时间戳。主样片输出 222338 个音频采样点，两条轨道起始时间均为零，时长差约 11 微秒。另一段 832 × 480、33 帧、16 FPS 的短片输出 66 帧、32 FPS，时长差约 6 微秒，三轮热运行中位数 1.37 秒，整卡峰值 2.87 GiB。音频均非静音，解码采样绝对峰值低于 1。时间戳校验只反映封装对齐，拟音与具体动作的匹配需要回听。
- 同种子复测，主样片的视频流一致。多次音频输出中有一次的解码波形与其余结果相关系数约 0.993，平均绝对差约 0.0011（满幅为 1）。需要逐样本复用时请保存成片。
- 另用控制台 API 从头生成 832 × 480、33 帧、16 FPS、20 步的帆船视频，再启动独立进程做后处理。Wan 用时 64.91 秒，API 报告完成约 24 ms 后采样到显存回落至 57 MiB，约 4.08 秒后首次观测到新进程显存增长。后处理进程用时 9.67 秒，从提交到验证脚本退出共 74.88 秒，整卡峰值 14.97 GiB 出现在 Wan 阶段。该次联调使用 CLIP 批量 8，最终批量 4 在同一原片上单独复测为 9.57 秒。
