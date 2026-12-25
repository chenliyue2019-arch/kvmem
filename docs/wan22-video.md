# Wan2.2 TI2V-5B 视频生成（Linux AMD HIP）

在 KVMem 本地控制台打开「视频」即可使用同一套模型进行文生视频或图生视频。输出为无声 WebM。控制台通过独立的 stable-diffusion.cpp 进程执行推理，每次运行一个任务，退出进程后释放 GPU 资源。视频权重、采样和 VAE 计算由 stable-diffusion.cpp 管理，语言模型的 KV 缓存配置只用于语言服务。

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
- 默认启用 VAE 时空分块。显存预算为 0 时按实时空闲显存预留 1 GiB，内存预算为 0 时使用后端默认值。正数预算的单位为 GiB，适用于后端管理的缓冲区，驱动和额外分配仍会占用内存。权重默认自动放置，`cpu` 和 `disk` 指定主机内存或按需从磁盘读取。计算仍使用所选 HIP 设备。
- 勾选互斥模式时，请先停止本控制台管理的语言服务。排队和生成期间控制台会阻止启动语言服务。独立运行的其他进程仍可占用显存。显存紧张时可先减少帧数和分辨率。
- 最多一个任务运行，四个任务等候。任务详情显示当前阶段进度。成功的 WebM 和含提示词、种子、耗时的 JSON 保存在控制台状态目录的 `videos/` 下。重启控制台时会恢复这些结果。最近一次后端日志为 `videos/video.log`。界面删除操作会同时删除对应结果和元数据。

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

| 方法与路径 | 用途 |
| --- | --- |
| `GET /api/video/config` | 后端和权重状态 |
| `GET /v1/videos` | 按提交时间倒序的任务列表 |
| `GET /v1/videos/{id}` | 参数、状态、阶段进度和错误 |
| `GET /v1/videos/{id}/content` | 完成后的 `video/webm` |
| `POST /v1/videos/{id}/cancel` | 取消排队或正在运行的任务 |
| `DELETE /v1/videos/{id}` | 删除已完成、已取消或失败的任务 |
