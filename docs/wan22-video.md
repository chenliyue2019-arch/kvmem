# Wan2.2 TI2V-5B 视频生成（Linux AMD HIP）

在 KVMem 本地控制台打开「视频」，选择文生视频或图生视频。默认导出无声 WebM。安装[本地后处理环境](wan22-postprocess.md)后，可在同一页面独立启用 MMAudio Large 44K V2 音效和 RIFE 4.25 两倍插帧，导出 MP4 并保留原片。控制台每次运行一个视频任务。stable-diffusion.cpp 管理视频权重、采样和 VAE 计算，语言模型的 KV 缓存配置只用于语言服务。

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

构建脚本单独准备 `diffusion` 子模块、GGML、libwebp 和 libwebm。首次运行需要联网。默认语言后端的准备流程可独立执行。如果只需要视频和控制台页面，可以省去聊天页面的构建，使用 `python3 scripts/local-console.py` 启动。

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
- 默认 832 × 480、33 帧、16 FPS、20 步、Euler、CFG 6、Flow shift 3。随机种子 `-1` 会在提交时转成实际种子。宽高为 32 的倍数，范围 128–1280，总像素最多 1280 × 704。帧数为 `4n+1`，范围 5–121。片长等于帧数除以 FPS。
- 默认启用 VAE 时空分块。显存预算为 0 时按实时空闲显存预留 1 GiB，自动放置且保留后处理缓存时预留 3 GiB。内存预算为 0 时使用后端默认值。正数预算的单位为 GiB，适用于后端管理的缓冲区，驱动和额外分配仍会占用内存。权重默认自动放置，`cpu` 和 `disk` 指定主机内存或按需从磁盘读取。计算仍使用所选 HIP 设备。
- 勾选互斥模式时，请先停止本控制台管理的语言服务。排队和生成期间控制台会阻止启动语言服务。独立运行的其他进程仍可占用显存。若后端报告 GPU 分配失败，任务会返回 `error_code=insufficient_vram`。可等显存释放后复用参数，或减少帧数和分辨率。
- 最多一个任务运行，四个任务等候。任务详情显示当前阶段进度。WebM、可选 MP4 和含提示词、种子、耗时的 JSON 保存在控制台状态目录的 `videos/` 下。重启控制台后可继续查看。日志为 `videos/video.log` 和 `videos/postprocess.log`。删除任务时一并清理对应文件。

## 音效与插帧

1. 按[安装说明](wan22-postprocess.md#独立环境)准备独立 Python 环境和权重。默认位置是 `${XDG_DATA_HOME:-$HOME/.local/share}/kvmem/wan22-post`。使用其他位置时，启动控制台加 `--video-post-dir /path/to/wan22-post`。该目录包含可执行的 Python 环境和第三方代码，请使用自己准备的可信目录。展开顶部模型状态可查看缺失的文件。
2. 在「音效与插帧」中勾选所需功能。音效提示词可留空，也可描述环境声和动作声，例如 `Gentle waves lapping against the hull, light breeze, distant seabirds`。音频步数默认 25，范围 1–100，沿用视频种子。音效单段支持 0.64–8 秒。只插帧时适用 Wan 自身的时长范围。
3. 点击「生成视频」，或选中历史任务再点击「按当前设置处理原片」。后者仅使用当前音效、插帧和互斥选项，直接处理该任务的原始 WebM。每次产生独立的历史记录，原片使用同目录硬链接共享。删除其中一条已完成记录仍可从其他记录下载原片。若新视频生成成功而后处理失败，可下载原片或修正设置后单独重试。

| 生成音效 | 2 倍插帧 | 下载成片 | 33 帧、16 FPS 的输出 |
| --- | --- | --- | --- |
| 关 | 关 | VP8 WebM | 33 帧、16 FPS |
| 开 | 关 | H.264 MP4，AAC 44.1 kHz 单声道 | 33 帧、16 FPS |
| 关 | 开 | H.264 MP4 | 66 帧、32 FPS |
| 开 | 开 | H.264 MP4，AAC 44.1 kHz 单声道 | 66 帧、32 FPS |

四种模式片长均为 2.0625 秒。插帧会补充相邻帧之间的运动，大幅跳切时保持前一帧。音效以原始画面为条件。

### 后处理进程缓存与显存

展开预览下方的「后处理进程缓存」可查看已缓存的组件和释放倒计时。输入 **0–86400** 秒并保存，设置保存在控制台状态目录的 `video-post.json`，重启后沿用上次设置。默认 **120 秒**，0 表示每次完成就退出。运行中调整时限从本次后处理完成时起算，空闲时调整沿用上次完成时间。关闭网页后计时仍会继续。点击「立即释放」可提前结束空闲进程。

Wan 进程退出后，后处理进程才开始推理。MMAudio 的 CLIP、Synchformer、主网络和解码器依次上卡，音频完成后再运行 RIFE。各阶段结束即卸载 GPU 权重，空闲时保留主机权重、运行时和 HIP 上下文。首次启用某个组件时才加载它。进程退出同时释放主机缓存和 HIP 上下文。

下一次启动 Wan 前，控制台通过缓存进程查询当前逻辑 HIP 设备的空闲显存。手动指定预算时，空闲显存至少需要达到预算加 1 GiB，才能保留缓存。预算为 0 时，自动放置要求至少 15 GiB 空闲，CPU 或磁盘放置要求至少 9 GiB。空间不足或查询失败时提前释放缓存。自动放置且保留缓存时，向 sd-server 传入 `--max-vram -3`，由后端按加载时的空闲显存预留 3 GiB，给 VAE 解码和驱动分配留出余量。若仍发生 Wan 显存不足且有缓存可回收，控制台回收后用相同种子自动重试一次。启动本控制台的语言服务时也会回收空闲缓存。后处理中的取消、错误或控制台退出会终止受管进程。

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

后处理字段为 `audio` 和 `interpolate`（布尔，默认 `false`）、`audio_prompt`（默认空字符串）和 `audio_steps`（默认 25）。可将以下 JSON 并入生成请求，也可直接提交到已有任务的 `/postprocess` 路径。后者还接受 `exclusive`，返回新任务 ID。

```json
{"audio": true, "audio_prompt": "Gentle waves, distant seabirds", "audio_steps": 25, "interpolate": true}
```

`options` 记录原片参数，`format` 表示下载格式。旧记录缺少该字段时使用 `webm`。成片的 `post` 包含 `frames`、`fps`、`samples`、`seconds` 和 `reused`。`reused` 标记是否复用进程，进程内按需追加模型。`samples` 为 0 时成片只有视频轨。处理 MP4 时请将示例中的保存后缀改为 `.mp4`。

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

## RX 9070 XT 本机验证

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
