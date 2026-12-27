/* The local console owns the queue. Navigating away stops polling only. */
(() => {
  const page = document.querySelector('[data-view="video"]');
  const find = selector => page.querySelector(selector);
  const form = find('form');
  const fields = form.elements;
  const upload = find('input[type=file]');
  const reference = find('img');
  const player = find('video');
  const submit = find('[type=submit]');
  const idle = find('#v-idle');
  const reprocess = find('#v-reprocess');
  const tr = (zh, en) => window.monitorI18n.language === 'en' ? en : zh;
  const stages = {
    queued: ['排队中', 'Queued'], loading: ['加载模型', 'Loading model'],
    waiting: ['等待推理', 'Waiting'], preparing: ['准备输入', 'Preparing inputs'],
    waiting_vram: ['等待空闲显存', 'Waiting for VRAM'], joining: ['衔接视频', 'Joining clips'],
    upscale: ['高清增强与编码', 'Enhancing and encoding'],
    conditioning: ['编码提示词', 'Encoding prompt'], sampling: ['视频去噪', 'Denoising'],
    vae_encode: ['编码起始帧', 'Encoding first frame'], vae_decode: ['解码视频帧', 'Decoding frames'],
    tiling: ['VAE 分块处理', 'Processing VAE tiles'],
    encoding: ['编码 WebM', 'Encoding WebM'], generating: ['生成中', 'Generating'],
    post_loading: ['准备后处理', 'Preparing postprocessing'], audio: ['生成音效', 'Generating audio'],
    interpolate: ['插帧与编码', 'Interpolating and encoding'], mux: ['合成音画', 'Muxing audio and video'],
    completed: ['已完成', 'Completed'], failed: ['生成失败', 'Failed'],
    cancelling: ['正在取消', 'Cancelling'], cancelled: ['已取消', 'Cancelled'],
  };
  let config, selected, timer, historyKey, polling = false, sending = false;
  let jobs = [], editingIdle = false, saving = false;

  async function api(path, method = 'GET', body) {
    const headers = {};
    if (method !== 'GET') {
      headers['X-KVMem-Token'] = (await api('/api/launcher/info')).token;
      headers['Content-Type'] = 'application/json';
    }
    const response = await fetch(path, { method, headers, body: JSON.stringify(body) });
    const data = await response.json();
    if (!response.ok) throw new Error(data.error || response.statusText);
    return data;
  }

  function alertUser(message = '') {
    const alert = find('#v-alert');
    alert.textContent = message;
    alert.hidden = !message;
  }

  function setup(data) {
    if (data.supported === false) return;
    document.querySelector('[data-page=video]').hidden = false;
    if (!config || data.ready !== config.ready) find('#v-setup').open = !data.ready;
    config = data;
    const post = data.post;
    find('#v-cache').hidden = find('#v-post').hidden = !post;
    find('#v-post').disabled = !post;
    if (post) {
      if (!editingIdle && document.activeElement !== idle) idle.value = post.idle_seconds;
      find('#v-release').disabled = saving || post.state !== 'idle';
      find('#v-cache-status').textContent = post.state === 'idle'
        ? `${post.loaded.join(' + ')} · ${tr(`${post.remaining_seconds} 秒后释放`, `Release in ${post.remaining_seconds}s`)}`
        : post.state === 'busy' ? tr('运行中', 'Running') : tr('已释放', 'Released');
    }
    updateForm();
    const state = data.ready ? tr('已就绪', 'Ready') : tr('请检查模型和后端', 'Check models and worker');
    find('#v-model').textContent = `${state} · ${data.device} · Q6_K + UMT5-XXL Q8_0 + Wan2.2 VAE`;
    const files = [{ path: data.worker, error: data.installed ? null : 'missing' }, ...Object.values(data.components)];
    if (post) {
      const missing = new Set(Object.values(post.missing).flat());
      for (const path of missing) files.push({ path, error: tr('可选组件缺失或无效', 'Missing or invalid optional file') });
    }
    find('#v-files').replaceChildren(...files.map(file => {
      const line = document.createElement('div');
      line.textContent = `${file.error || '✓'}  ${file.path}`;
      line.classList.toggle('v-invalid', !!file.error);
      return line;
    }));
  }

  idle.oninput = () => {
    editingIdle = true;
    find('#v-saved').textContent = '';
  };
  async function changeCache(release) {
    if (saving || (!release && !idle.reportValidity())) return;
    saving = idle.disabled = find('#v-save').disabled = find('#v-release').disabled = true;
    alertUser();
    try {
      const body = release ? { release: true } : { idle_seconds: idle.valueAsNumber };
      const state = await api('/api/video/config', 'POST', body);
      if (!release) editingIdle = false;
      setup(state);
      find('#v-saved').textContent = release ? '' : tr('已保存', 'Saved');
    } catch (error) { alertUser(error.message); }
    finally {
      saving = idle.disabled = find('#v-save').disabled = false;
      find('#v-release').disabled = config.post.state !== 'idle';
    }
  }
  find('#v-save').onclick = () => changeCache(false);
  find('#v-release').onclick = () => changeCache(true);

  function showHardware(hardware) {
    const gpu = config.gpu;
    const gib = bytes => (bytes / 2 ** 30).toFixed(1);
    const details = [];
    if (gpu?.total_bytes && gpu.used_bytes != null) {
      details.push(`${gpu.name} · ${gib(gpu.used_bytes)} / ${gib(gpu.total_bytes)} GiB`);
    }
    if (hardware.ram_total_bytes && hardware.ram_used_bytes != null) {
      details.push(`RAM ${gib(hardware.ram_used_bytes)} / ${gib(hardware.ram_total_bytes)} GiB`);
    }
    find('#v-hardware').textContent = details.join(' · ');
  }

  function stage(job) {
    const progress = job.progress || {};
    const status = job.status === 'generating' ? progress.stage : job.status;
    let label = tr(...(stages[status] || stages[job.status] || stages.generating));
    if (status === 'waiting_vram') {
      label += ` · ${progress.free_gib} / ${progress.need_gib} GiB · ${progress.remaining} s`;
    }
    if (job.status === 'generating' && progress.segment) {
      label = tr(`第 ${progress.segment}/2 段`, `Part ${progress.segment}/2`) + ' · ' + label;
    }
    return job.status === 'generating' && progress.total > 0
      ? `${label} ${progress.completed} / ${progress.total}` : label;
  }

  function render() {
    const job = jobs.find(row => row.id === selected) || jobs[0];
    selected = job?.id;
    const history = find('#v-history');
    const key = JSON.stringify([selected, window.monitorI18n.language, jobs.map(row => [row.id, stage(row)])]);
    if (key !== historyKey) {
      historyKey = key;
      history.replaceChildren(...jobs.map(row => {
        const button = document.createElement('button');
        button.setAttribute('aria-pressed', row.id === selected);
        button.onclick = () => { selected = row.id; render(); };
        const prompt = document.createElement('span');
        prompt.textContent = row.options.prompt;
        const status = document.createElement('small');
        const mode = row.source_id ? tr('后处理', 'Effects') : row.mode.toUpperCase();
        status.textContent = [mode, row.post?.samples && tr('音效', 'Audio'),
          row.post && row.options.interpolate && `${row.options.interpolation_factor || 2}×`,
          row.post && row.options.upscale && 'HD', stage(row)].filter(Boolean).join(' · ');
        button.append(prompt, status);
        return button;
      }));
      if (!job) history.textContent = tr('暂无任务', 'No jobs yet');
    }
    const ready = job?.status === 'completed';
    const active = ['queued', 'generating', 'cancelling'].includes(job?.status);
    player.hidden = !ready;
    find('#v-state').hidden = ready;
    if (player.dataset.id && player.dataset.id !== selected) {
      player.pause();
      player.removeAttribute('src');
      player.load();
      delete player.dataset.id;
    }
    if (ready && player.dataset.id !== selected) {
      player.dataset.id = selected;
      player.src = `/v1/videos/${selected}/content`;
      find('#v-download').href = player.src;
      find('#v-download').download = selected + '.' + (job.format || 'webm');
    }
    const format = (job?.format || 'webm') === 'mp4' ? 'MP4' : 'WebM';
    find('#v-download').textContent = `${tr('下载', 'Download')} ${format}`;
    const original = find('#v-original');
    original.hidden = !job?.original_bytes;
    if (!original.hidden) {
      original.href = `/v1/videos/${selected}/original`;
      original.download = selected + '.webm';
    }
    reprocess.hidden = !config?.post || !(ready || job?.original_bytes);
    find('#v-continue').hidden = !(ready || job?.original_bytes);
    find('#v-stage').textContent = job ? stage(job) : tr('视频预览', 'Video preview');
    const error = job?.error_code === 'insufficient_vram'
      ? tr('显存不足。请释放显存，或降低分辨率和帧数后重试。', job.error)
      : job?.error || '';
    find('#v-error').textContent = [error, job?.requested_frames
      ? tr('已保存第一段，可从尾帧续拍。', 'First clip saved. Continue from its last frame.')
      : !ready && job?.original_bytes && tr('原片已保存，可重新处理。', 'Original saved. Effects can be retried.')]
      .filter(Boolean).join(' ');
    const bar = find('progress');
    bar.hidden = !active;
    if (job?.progress?.total) {
      bar.max = job.progress.total;
      bar.value = job.progress.completed;
    } else bar.removeAttribute('value');
    find('#v-actions').hidden = !job;
    find('#v-download').hidden = !ready;
    find('#v-cancel').hidden = !active;
    find('#v-cancel').disabled = job?.status === 'cancelling';
    find('#v-delete').hidden = active;
    const params = job?.options;
    find('#v-meta').textContent = job ? [new Date(job.created * 1000).toLocaleString(),
      `${job.post?.width || params.width} × ${job.post?.height || params.height}`,
      `${(params.num_frames / params.fps).toFixed(2)} s`, `${job.post?.frames || params.num_frames} ${tr('帧', 'frames')}`,
      `${job.post?.fps || params.fps} FPS`, job.post?.samples && 'AAC 44.1 kHz', `Seed ${params.seed}`,
      ready && `${tr('总耗时', 'Total')} ${(job.finished - job.started).toFixed(1)} s`,
      job.post && `${tr('后处理', 'Effects')} ${job.post.seconds.toFixed(2)} s`].filter(Boolean).join(' · ') : '';
  }

  async function refresh() {
    clearTimeout(timer);
    if (page.hidden || polling) return;
    polling = true;
    try {
      const [backend, list, hardware] = await Promise.all([
        api('/api/video/config'), api('/v1/videos'), api('/api/launcher/hardware').catch(() => ({})),
      ]);
      setup(backend);
      showHardware(hardware);
      jobs = list.data;
      render();
    } catch (error) { alertUser(error.message); }
    finally {
      polling = false;
      if (!page.hidden) timer = setTimeout(refresh, document.hidden ? 5000 : 1500);
    }
  }

  function updateForm() {
    const imageMode = fields.mode.value === 'i2v';
    find('#v-reference').hidden = !imageMode;
    upload.required = imageMode;
    upload.disabled = !imageMode;
    const [width, height] = fields.size.value.split(' × ').map(Number);
    const canTile = fields.vae_tiling.checked && config?.fast_tiles?.some(
      ([w, h]) => w === Math.max(width, height) && h === Math.min(width, height));
    find('#v-fast').hidden = fields.fast_vae.disabled = !canTile;
    const audio = fields.audio.checked;
    const interpolate = fields.interpolate.checked;
    const upscale = fields.upscale.checked;
    find('#v-factor').hidden = fields.interpolation_factor.disabled = !interpolate;
    find('#v-audio').hidden = fields.audio_steps.disabled = fields.audio_prompt.disabled = !audio;
    const fps = fields.fps.valueAsNumber;
    const seconds = fields.num_frames.valueAsNumber / fps;
    const long = fields.num_frames.valueAsNumber > 121;
    find('#v-segments').hidden = !long;
    find('#v-segments').textContent = tr('分两段生成，自动用上一段尾帧续拍。', 'Two clips, continued from the last frame.');
    const warning = long && !config?.post?.segments
      ? tr('超过 121 帧需要安装 PyAV 后处理环境。', 'More than 121 frames requires the PyAV environment.')
      : effectWarning(seconds);
    find('#v-post-note').textContent = warning;
    find('#v-post-note').hidden = !warning;
    submit.disabled = sending || !config?.ready || !!warning;
    reprocess.disabled = sending;
    const output = [Number.isFinite(seconds) && `${seconds.toFixed(2)} s`,
      interpolate && Number.isFinite(fps) && `${fps * Number(fields.interpolation_factor.value)} FPS`,
      (audio || interpolate || upscale) && 'MP4'];
    find('#v-duration').textContent = output.filter(Boolean).join(' · ');
  }
  function effectWarning(seconds) {
    const missing = config?.post?.missing;
    if (['audio', 'interpolate', 'upscale'].some(key => fields[key].checked && missing?.[key]?.length)) {
      return tr('请展开顶部模型状态，检查缺失的后处理组件。', 'Expand model status above to check the missing files.');
    }
    if (fields.audio.checked && (seconds < 0.64 || seconds > 16)) {
      return tr('音效支持 0.64 至 16 秒的原片。', 'Audio requires a 0.64 to 16 second original.');
    }
    return '';
  }
  form.oninput = updateForm;
  find('#v-length').onclick = event => {
    const count = event.target.dataset.frames;
    if (!count) return;
    fields.num_frames.value = count;
    fields.fps.value = 16;
    updateForm();
  };
  upload.onchange = () => {
    if (reference.src) URL.revokeObjectURL(reference.src);
    reference.hidden = !upload.files.length;
    if (upload.files.length) reference.src = URL.createObjectURL(upload.files[0]);
  };

  function readImage(file) {
    return new Promise((resolve, reject) => {
      if (file.size > 16 * 1024 ** 2) throw new Error(tr('图片需小于 16 MiB', 'Image must fit in 16 MiB'));
      const reader = new FileReader();
      reader.onload = () => resolve(reader.result);
      reader.onerror = () => reject(reader.error);
      reader.readAsDataURL(file);
    });
  }
  async function generate(source) {
    if (sending) return;
    sending = submit.disabled = reprocess.disabled = true;
    alertUser();
    try {
      const options = {};
      for (const input of fields) {
        if (!input.name || input.matches(':disabled') || ['mode', 'size'].includes(input.name)) continue;
        if (source && !['audio', 'audio_prompt', 'audio_steps', 'interpolate', 'interpolation_factor',
          'upscale', 'exclusive', 'vram_wait'].includes(input.name)) continue;
        if (input.type === 'checkbox') options[input.name] = input.checked;
        else if (input.name === 'interpolation_factor') options[input.name] = Number(input.value);
        else if (input.type === 'number') options[input.name] = input.valueAsNumber;
        else options[input.name] = input.value;
      }
      if (source) {
        if (!options.audio && !options.interpolate && !options.upscale) {
          fields.audio.focus();
          throw new Error(tr('请先选择音效、插帧或高清增强。', 'Choose audio, interpolation or enhancement first.'));
        }
        if (!fields.audio_steps.reportValidity()) return;
        const warning = effectWarning(source.options.num_frames / source.options.fps);
        if (warning) throw new Error(warning);
      } else {
        [options.width, options.height] = fields.size.value.split(' × ').map(Number);
        if (!upload.disabled) options.init_image = await readImage(upload.files[0]);
      }
      const path = source ? `/v1/videos/${source.id}/postprocess` : '/v1/videos';
      const record = await api(path, 'POST', options);
      selected = record.id;
      jobs.unshift(record);
      render();
      await refresh();
    } catch (error) { alertUser(error.message); }
    finally { sending = false; updateForm(); }
  }
  form.onsubmit = event => {
    event.preventDefault();
    generate();
  };
  reprocess.onclick = () => {
    const source = jobs.find(row => row.id === selected);
    if (source) generate(source);
  };

  async function changeJob(remove) {
    if (remove && !confirm(tr('删除此任务和本地视频文件？', 'Delete this job and its local video?'))) return;
    alertUser();
    try {
      await api(`/v1/videos/${selected}` + (remove ? '' : '/cancel'), remove ? 'DELETE' : 'POST');
      await refresh();
    } catch (error) { alertUser(error.message); }
  }
  find('#v-delete').onclick = () => changeJob(true);
  find('#v-cancel').onclick = () => changeJob(false);
  function reuse(job) {
    form.reset();
    const size = `${job.options.width} × ${job.options.height}`;
    if (![...fields.size.options].some(option => option.value === size)) fields.size.add(new Option(size));
    fields.size.value = size;
    fields.mode.value = job.mode;
    for (const [name, value] of Object.entries(job.options)) {
      const input = fields.namedItem(name);
      if (!input) continue;
      if (input.type === 'checkbox') input.checked = value;
      else input.value = value;
    }
    upload.value = '';
    upload.onchange();
    updateForm();
    fields.prompt.focus();
  }
  find('#v-reuse').onclick = () => reuse(jobs.find(row => row.id === selected));
  find('#v-continue').onclick = async event => {
    const button = event.currentTarget;
    const job = jobs.find(row => row.id === selected);
    if (!job) return;
    const source = document.createElement('video');
    button.disabled = true;
    alertUser();
    try {
      await new Promise((resolve, reject) => {
        source.onerror = () => reject(new Error(tr('无法读取原片', 'Cannot load original')));
        source.onloadedmetadata = () => {
          source.currentTime = (job.options.num_frames - .5) / job.options.fps;
        };
        source.onseeked = resolve;
        source.src = `/v1/videos/${job.id}/original`;
      });
      const canvas = document.createElement('canvas');
      canvas.width = source.videoWidth;
      canvas.height = source.videoHeight;
      canvas.getContext('2d').drawImage(source, 0, 0);
      const png = await new Promise(resolve => canvas.toBlob(resolve, 'image/png'));
      if (!png || job.id !== selected) return;
      const transfer = new DataTransfer();
      transfer.items.add(new File([png], 'last-frame.png', { type: 'image/png' }));
      reuse(job);
      fields.mode.value = 'i2v';
      fields.seed.value = -1;
      upload.files = transfer.files;
      upload.onchange();
      updateForm();
    } catch (error) { alertUser(error.message); }
    finally {
      source.removeAttribute('src');
      source.load();
      button.disabled = false;
    }
  };
  window.addEventListener('kvmem-language-change', () => {
    find('#v-saved').textContent = '';
    if (config) setup(config);
    render();
  });
  window.addEventListener('kvmem-page-change', () => {
    if (page.hidden) player.pause();
    refresh();
  });
  updateForm();
  api('/api/video/config').then(data => { if (data.model === 'wan2.2-ti2v-5b') setup(data); }).catch(() => {});
})();
