# Wan2.2 TI2V-5B 视频生成（Linux AMD HIP）

在 KVMem 本地控制台打开「视频」，选择文生视频或图生视频。默认导出无声 WebM。安装[本地后处理环境](wan22-postprocess.md)后，可以自动分段续拍，独立启用 MMAudio Large 44K V2 音效、RIFE 4.25 插帧和 Real-ESRGAN 高清增强，导出 MP4 并保留原片。控制台每次运行一个视频任务。stable-diffusion.cpp 管理视频权重、采样和 VAE 计算，语言模型的 KV 缓存配置只用于语言服务。

## 从源码启动

需要 Git、Python 3.10+、CMake、Ninja、可用的 ROCm HIP 开发环境。首次构建聊天页面还需要 Node.js 和 npm。以下命令在仓库根目录执行，示例设备为 RX 9070 XT。按本机安装位置设置 `ROCM_PATH`，GPU 架构可用 `rocminfo` 确认。

```bash
python3 -m venv .venv
source .venv/bin/activate
python3 -m pip install -r scripts/requirements-console.txt
python3 scripts/build-webui.py --output ui/dist
export ROCM_PATH=/opt/rocm/core-10.0
export ROCR_VISIBLE_DEVICES=0
scripts/linux/build-video-hip.sh gfx1201
build-video-hip/bin/sd-cli --list-devices
```

构建脚本单独准备 `diffusion` 子模块、GGML、libwebp 和 libwebm，再按 `backends/versions.json` 应用并校验两个 HIP 补丁。可用 `python3 scripts/prepare-backends.py --backend diffusion --check` 离线核对仓库中的源码树。更新补丁后请重新构建，已有二进制不会自动更新。首次运行需要联网。默认语言后端的准备流程可独立执行。如果只需要视频和控制台页面，可以省去聊天页面的构建，使用 `python3 scripts/local-console.py` 启动。

### 权重

下载下表指定版本，保留文件名，按相对路径放在 `models/video/Wan2.2-TI2V-5B/` 下。已下载的三个文件也可以直接放在同一个目录，通过 `--video-model-dir` 指定。控制台按文件名、大小与文件头检查组件，完整性可用下方 SHA-256 校验。

| 组件 | 相对路径 | 字节数 |
| --- | --- | ---: |
| [Wan2.2 TI2V-5B Q6_K](https://huggingface.co/QuantStack/Wan2.2-TI2V-5B-GGUF/resolve/57437632ddd08bdcbd1508c866aa22e126ed51d2/Wan2.2-TI2V-5B-Q6_K.gguf) | `diffusion_models/Wan2.2-TI2V-5B-Q6_K.gguf` | 4211683680 |
| [UMT5-XXL Q8_0](https://huggingface.co/city96/umt5-xxl-encoder-gguf/resolve/b535255bee98c2b0a59ea7c0ae2dcd0c6657b3b7/umt5-xxl-encoder-Q8_0.gguf) | `text_encoders/umt5-xxl-encoder-Q8_0.gguf` | 6043068256 |
| [Wan2.2 VAE FP16](https://huggingface.co/Comfy-Org/Wan-2.2/resolve/5df3a4a3ed0628002308022198249dbbbd045d09/split_files/vae/wan2.2_vae.safetensors) | `vae/wan2.2_vae.safetensors` | 1409400960 |

```bash
sha256sum --check <<'SUMS'
355f6bee35c4c6cbd0f275112619fe8ac6f7b9b067b885723667b3bde29497c3  models/video/Wan2.2-TI2V-5B/diffusion_models/Wan2.2-TI2V-5B-Q6_K.gguf
2521d4de0bf9e1cc6549866463ceae85e4ec3239bc6063f7488810be39033bbc  models/video/Wan2.2-TI2V-5B/text_encoders/umt5-xxl-encoder-Q8_0.gguf
e40321bd36b9709991dae2530eb4ac303dd168276980d3e9bc4b6e2b75fed156  models/video/Wan2.2-TI2V-5B/vae/wan2.2_vae.safetensors
SUMS
scripts/linux/start-ui.sh --video-device ROCm0
```

打开 `http://127.0.0.1:18199/monitor/#video`。可用 `--video-worker` 指定同版本的 `sd-server` 可执行文件。默认优先使用 `workers/diffusion/sd-server`，其次使用 `build-video-hip/bin/sd-server`。子进程仅监听本机随机端口，使用每个任务单独生成的 API 密钥。

## 生成与资源设置

- 文生视频输入提示词。图生视频再选择一张 PNG、JPEG 或 WebP 起始帧，建议与目标宽高比一致。界面限制图片为 16 MiB。复用参数时需要重新选择起始帧。
- 默认 832 × 480、33 帧、16 FPS、20 步、Euler、CFG 6、Flow shift 3。随机种子 `-1` 会在提交时转成实际种子。宽高为 32 的倍数，范围 128–1280，总像素最多 1280 × 704。帧数为 `4n+1`，范围 5–241。片长等于帧数除以原始 FPS，插帧保持片长。约 2、5、10、15 秒的预设分别设为 33、81、161、241 帧，同时将帧率设为 16 FPS。
- 最多 121 帧时单段生成。更长的请求需要后处理环境中的 PyAV 和 Pillow。控制台先检查依赖，再将任务均分为两段，共用一帧。例如 161 帧拆成两段 81 帧。两段默认复用同一个受管进程、预算和文本编码缓存，避免再次等待已经由自己占用的显存。第二段用第一段尾帧作为起始图，同一提示词，种子加 1 并按 32 位无符号整数回绕。拼接时保留第二段的起始关键帧，去掉第一段的末帧，重排时间戳，无需重新编码。接点可能出现姿态、色调或运动方向变化。
- 「从尾帧续拍」将所选 WebM 原片的末帧填入图生表单，沿用参数并切换到随机种子。可以改提示词和时长后另存一段，新任务与历史原片分开保存。
- 默认启用 VAE 时空分块。可选「快速分块」针对 512 × 288、832 × 480、1248 × 704 和 1280 × 704 调整尺寸和重叠率，竖屏交换宽高，其他尺寸沿用默认分块。分块边界会影响画面细节，默认关闭。
- 正数显存和内存预算的单位为 GiB，仅约束后端管理的缓冲区。驱动和额外分配仍会占用显存。权重默认自动放置，`cpu` 和 `disk` 分别指定主机内存和按需从磁盘读取，计算仍使用所选 HIP 设备。内存预算为 0 时使用后端默认值。自动放置且显存预算为 0 时，若整卡容量在 14–18 GiB 且当前空闲至少 14 GiB，根据单段的空间与时间 token 数选取 8–11 GiB 的显存预算，常用的 832 × 480、33 帧为 8 GiB，其余情况按实时空闲量预留 1 GiB，保留后处理缓存时预留 3 GiB。
- 勾选互斥模式时，请先停止本控制台管理的语言服务。排队和生成期间控制台会阻止启动语言服务。独立运行的其他进程仍可占用显存。若后端报告 GPU 分配失败，任务会返回 `error_code=insufficient_vram`。可等显存释放后复用参数，或减少帧数和分辨率。
- 「等待显存」默认每次最多等 120 秒，范围 0–3600 秒，0 表示直接启动。读取不到设备显存时跳过等待。Wan 进程启动前检查空闲 6 GiB，超过 65 帧或超过 832 × 480 像素时检查 8 GiB。音效或增强检查 3 GiB，单独插帧检查 1 GiB。检查门槛最高为整卡容量的 85%。等待中可取消，达到门槛后仍可能因显存竞争而失败。
- 最多一个任务运行，四个任务等候。WebM、可选 MP4 和含提示词、种子、耗时的 JSON 保存在控制台状态目录的 `videos/` 下。第二段失败或取消会保留已生成的第一段，后处理失败或取消会保留完整原片，可在重启后下载或重新处理。主动删除历史记录会清理相应文件。排查问题可查看 `videos/` 下的 `video.log`、`segments.log` 和 `postprocess.log`。

## 音效与插帧

1. 按[安装说明](wan22-postprocess.md#独立环境)准备独立 Python 环境和权重。默认位置是 `${XDG_DATA_HOME:-$HOME/.local/share}/kvmem/wan22-post`。使用其他位置时，启动控制台加 `--video-post-dir /path/to/wan22-post`。该目录包含可执行的 Python 环境和第三方代码，请使用自己准备的可信目录。展开顶部模型状态可查看缺失的文件。
2. 在「音效与插帧」中勾选所需功能。音效提示词可留空，也可描述环境声和动作声，例如 `Gentle waves lapping against the hull, light breeze, distant seabirds`。音频步数默认 25，范围 1–100。音效支持 0.64–16 秒，超过 8 秒自动分窗生成并交叉淡化。插帧可选 2、3、4 倍。高清增强保持宽高比并取偶数，最长边不超过 1920，短边不超过 1080，放大不超过 4 倍。512 × 288 可增强至 1920 × 1080。增强无法还原原片中缺失的真实细节。
3. 点击「生成视频」，或选中历史任务再点击「按当前设置处理原片」。后者仅读取当前后处理、显存等待和互斥选项，直接处理原始 WebM。每次产生独立的历史记录，原片使用同目录硬链接共享。删除其中一条已完成记录仍可从其他记录下载原片。

| 生成音效 | 2 倍插帧 | 下载成片 | 33 帧、16 FPS 的输出 |
| --- | --- | --- | --- |
| 关 | 关 | VP8 WebM | 33 帧、16 FPS |
| 开 | 关 | H.264 MP4，AAC 44.1 kHz 单声道 | 33 帧、16 FPS |
| 关 | 开 | H.264 MP4 | 66 帧、32 FPS |
| 开 | 开 | H.264 MP4，AAC 44.1 kHz 单声道 | 66 帧、32 FPS |

上表以关闭高清增强、插帧倍数设为 2 为例，片长均为 2.0625 秒。只开启高清增强也会导出 MP4。插帧补充相邻帧之间的运动，大幅跳切时保持前一帧。音效以原始画面为条件。

### 后处理进程缓存与显存

展开预览下方的「后处理进程缓存」可查看已缓存的组件和释放倒计时。输入 **0–86400** 秒并保存，设置保存在控制台状态目录的 `video-post.json`，重启后沿用上次设置。默认 **120 秒**，0 表示每次完成就退出。运行中调整时限从本次后处理完成时起算，空闲时调整沿用上次完成时间。关闭网页后计时仍会继续。点击「立即释放」可提前结束空闲进程。

Wan 进程退出后，后处理进程才开始推理。MMAudio 的 CLIP、Synchformer、主网络和解码器依次上卡。音频完成后，按需逐源帧增强，再插帧，CPU 并行编码。各阶段结束即卸载 GPU 权重，空闲时保留主机权重、运行时和 HIP 上下文。首次启用某个组件时才加载它。进程退出同时释放主机缓存和 HIP 上下文。

下一次启动 Wan 前，控制台通过缓存进程查询当前逻辑 HIP 设备的空闲显存。已有正数预算时（含自动选定的 8–11 GiB），空闲显存至少需要达到预算加 1 GiB 才保留缓存。未选定预算时，自动放置要求至少 15 GiB 空闲，CPU 或磁盘放置要求至少 9 GiB。空间不足或查询失败时提前释放缓存。

后端会在设备容量不足时先释放可选文本 KV，再尝试缩小 FFN 和注意力查询分块。分块仍放不下时，控制台每段最多重新启动一次 Wan 进程，保持种子、帧数和分辨率。有缓存可回收时先释放缓存重试。没有缓存且启用了显存等待、能读取显存、权重为自动放置时，改用 CPU 存放权重，重试预算取用户显存上限与 8 GiB 中的较小值。启动本控制台的语言服务也会回收空闲缓存。后处理中的取消、错误或控制台退出会终止受管进程。

## 本地控制台 API

使用与控制台同源的地址。写操作需要 `GET /api/launcher/info` 返回的 `token` 作为 `X-KVMem-Token`。下例在本机提交一个短片，等待完成并保存 WebM。

```python
import json
import time
from pathlib import Path
from urllib.request import Request, urlopen

base = 'http://127.0.0.1:18199'
with urlopen(base + '/api/launcher/info') as response:
    token = json.load(response)['token']
options = dict(prompt='A sailboat crossing a sunlit turquoise bay', seed=42,
               width=512, height=288, num_frames=17, steps=4)
request = Request(base + '/v1/videos', data=json.dumps(options).encode(),
                  headers={'Content-Type': 'application/json', 'X-KVMem-Token': token})
with urlopen(request) as response:
    job_url = base + '/v1/videos/' + json.load(response)['id']
while True:
    with urlopen(job_url) as response:
        job = json.load(response)
    if job['status'] == 'completed':
        with urlopen(job_url + '/content') as response:
            Path(job['id'] + '.webm').write_bytes(response.read())
        break
    if job['status'] in ('failed', 'cancelled'):
        raise RuntimeError(job.get('error', job['status']))
    time.sleep(1)
```

`POST /v1/videos` 接受 JSON，返回 HTTP 202。请求体上限 24 MiB。图生视频通过 `init_image` 提交 `data:image/png;base64,...` 等图片数据 URL。其他可选字段为 `model`（`wan2.2-ti2v-5b`）、`negative_prompt`、`fps`、`sampler`、`cfg_scale`、`flow_shift`、`vae_tiling`、`max_vram`、`max_ram`、`offload`、`exclusive`。

生成请求还支持 `fast_vae`（默认 `false`，依赖 `vae_tiling`）和 `vram_wait`（整数秒，默认 120）。后处理开关为 `audio`、`interpolate`、`upscale`，均默认 `false`。`interpolation_factor` 为 2、3 或 4，默认 2。可将以下 JSON 并入生成请求，也可直接提交到已有任务的 `/postprocess` 路径。后者还接受 `exclusive` 和 `vram_wait`，返回新任务 ID。

```json
{"audio": true, "audio_prompt": "Gentle waves, distant seabirds", "audio_steps": 25, "interpolate": true, "interpolation_factor": 3, "upscale": true}
```

`options` 记录原片参数，`format` 表示下载格式。旧记录缺少该字段时使用 `webm`。若只保留第一段，`requested_frames` 为原请求帧数，`options.num_frames` 为实际保留帧数。失败或取消的任务有 `original_bytes` 时仍可通过 `/original` 取回原片。

成片的 `post` 包含 `frames`、`fps`、`samples`、`seconds` 和 `reused`，启用高清增强时另有 `width` 和 `height`。`reused` 标记是否复用进程，进程内按需追加模型。`samples` 为 0 时成片只有视频轨。处理 MP4 时请将示例中的保存后缀改为 `.mp4`。

| 方法与路径 | 用途 |
| --- | --- |
| `GET /api/video/config` | 后端和权重状态，`post` 中包含缺失组件、缓存状态、空闲时限和剩余秒数 |
| `POST /api/video/config` | `{"idle_seconds":120}` 保存时限，`{"release":true}` 释放空闲进程 |
| `GET /v1/videos` | 按提交时间倒序的任务列表 |
| `GET /v1/videos/{id}` | 参数、状态、阶段进度和错误 |
| `GET /v1/videos/{id}/content` | 完成后的 `video/webm` 或 `video/mp4`，支持单段字节范围 |
| `GET /v1/videos/{id}/original` | 下载 WebM 原片，支持单段字节范围 |
| `POST /v1/videos/{id}/postprocess` | 复用原片生成新成片，跳过 Wan |
| `POST /v1/videos/{id}/cancel` | 取消排队或正在运行的任务 |
| `DELETE /v1/videos/{id}` | 删除已完成、已取消或失败的任务 |

## HIP 工作集与缓存

参见[Wan HIP 优化实测与复现](wan22-hip-benchmark.md)。当前版本只在采样会话内复用静态文本 KV。各层视频自注意力仍访问完整序列，每一步重新计算。没有启用近似跨步缓存。

## 早期版本显存预算与分块对照

RX 9070 XT，图生视频，固定小熊猫输入和种子 73。每 20 ms 采样整卡显存，各配置各测一轮。下表时间包含启动、推理和 WebM 编码，未启用后处理。

| 尺寸，帧数，步数 | 显存预算 | VAE 分块 | VAE 耗时 | 总耗时 | 整卡采样峰值 |
| --- | --- | --- | ---: | ---: | ---: |
| 832 × 480，33，20 | 原自动策略 | 默认 | 21.30 s | 66.08 s | 15.24 GiB |
| 同上 | 11 GiB | 默认 | 21.56 s | 66.12 s | 12.46 GiB |
| 同上 | 11 GiB | 快速 | 19.23 s | 64.11 s | 11.63 GiB |
| 512 × 288，81，4 | 11 GiB | 默认 | 39.74 s | 51.75 s | 12.09 GiB |
| 同上 | 11 GiB | 快速 | 17.27 s | 28.81 s | 11.60 GiB |
| 1248 × 704，17，4 | 11 GiB | 默认 | 24.98 s | 40.08 s | 11.57 GiB |
| 同上 | 11 GiB | 快速 | 22.27 s | 37.27 s | 11.46 GiB |

832 × 480 默认分块下，调整预算后整卡采样峰值降约 18%，逐帧解码 RGB 完全相同。启用快速分块后与对照的 RGB 平均绝对差为 3.79/255，因此只作为可选项。4 步用于验证流程和测量 VAE，无法据此推算高步数任务的提速比例。1280 × 704 和竖屏沿用相应分块规则，未单独测量其提速。

## RX 9070 XT 初版验证

Linux，AMD Radeon RX 9070 XT（gfx1201，16,304 MiB），ROCm `core-10.0`，Ryzen 7 9700X，约 60 GiB 主机内存。后端日志确认使用 ROCm0 和 HIP MMA Flash Attention。下表每行记录一次运行，包括进程启动、模型加载、去噪、VAE 和 WebM 编码。每约 140 毫秒读取一次 AMD 驱动的 `mem_info_vram_used`，记录整卡显存采样峰值。帆船图生视频在页面提交约 10 秒后开始采样，小熊猫图生视频从提交前开始采样。所有显存预算均在同一块 16 GB 显卡上测试。

| 模式 | 分辨率 | 帧数 / 步数 | 权重放置 | 耗时 | 显存采样峰值 |
| --- | --- | --- | --- | ---: | ---: |
| 文生视频，接口验证 | 512 × 288 | 17 / 4 | 自动 | 14.3 s | 13.59 GiB |
| 文生视频 | 832 × 480 | 33 / 20 | 自动 | 64.4 s | 13.92 GiB |
| 文生视频 | 832 × 480 | 33 / 20 | CPU，显存预算 8 GiB，内存预算 16 GiB | 69.9 s | 6.34 GiB |
| 图生视频，帆船 | 832 × 480 | 33 / 20 | 自动 | 65.7 s | 14.19 GiB |
| 图生视频，小熊猫 | 832 × 480 | 33 / 20 | CPU，显存预算 8 GiB，内存预算 16 GiB | 69.3 s | 6.38 GiB |
| 中文文生视频 | 832 × 480 | 33 / 24 | 自动 | 75.7 s | 13.92 GiB |
| 中文文生视频 | 832 × 480 | 33 / 24 | 磁盘，显存预算 8 GiB，内存预算 12 GiB | 76.5 s | 6.36 GiB |

33 帧、20 步的两次文生视频测试固定了帆船提示词、种子 42、Euler、CFG 6 和 Flow shift 3。逐帧解码后，两次输出的 RGB 平均绝对差为 1.76（满量程 255）。

图生视频分别使用对应文生视频的第一帧作为输入，种子均为 73。帆船使用 CFG 6，小熊猫使用 CFG 5，输出首帧与输入图的 RGB 平均绝对差分别为 1.12 和 1.58。小熊猫任务结束后，整卡显存占用回到提交前的约 57 MiB。

输出为 VP8 WebM，16 FPS，33 帧时长约 2.06 秒。已验证 Chrome 播放、页面下载与 API 返回的文件逐字节一致、重启后恢复结果、取消排队和采样中的任务。连续提交文生和图生任务时，两项任务按顺序执行，生成的两个 17 帧短片均通过逐帧解码。4 步配置只用于快速检查接口，画质测试使用 20 步以上。

运行不依赖模型的回归测试可使用 `python3 -m unittest discover -s tests -p test_console_video.py`。
