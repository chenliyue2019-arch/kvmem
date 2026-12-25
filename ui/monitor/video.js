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
  const tr = (zh, en) => window.monitorI18n.language === 'en' ? en : zh;
  const stages = {
    queued: ['排队中', 'Queued'], loading: ['加载模型', 'Loading model'],
    waiting: ['等待推理', 'Waiting'], preparing: ['准备输入', 'Preparing inputs'],
    conditioning: ['编码提示词', 'Encoding prompt'], sampling: ['视频去噪', 'Denoising'],
    vae_encode: ['编码起始帧', 'Encoding first frame'], vae_decode: ['解码视频帧', 'Decoding frames'],
    tiling: ['VAE 分块处理', 'Processing VAE tiles'],
    encoding: ['编码 WebM', 'Encoding WebM'], generating: ['生成中', 'Generating'],
    completed: ['已完成', 'Completed'], failed: ['生成失败', 'Failed'],
    cancelling: ['正在取消', 'Cancelling'], cancelled: ['已取消', 'Cancelled'],
  };
  let config, selected, timer, historyKey, polling = false, sending = false;
  let jobs = [];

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
    submit.disabled = sending || !data.ready;
    const state = data.ready ? tr('已就绪', 'Ready') : tr('请检查模型和后端', 'Check models and worker');
    find('#v-model').textContent = `${state} · ${data.device} · Q6_K + UMT5-XXL Q8_0 + Wan2.2 VAE`;
    const files = [{ path: data.worker, error: data.installed ? null : 'missing' }, ...Object.values(data.components)];
    find('#v-files').replaceChildren(...files.map(file => {
      const line = document.createElement('div');
      line.textContent = `${file.error || '✓'}  ${file.path}`;
      line.classList.toggle('v-invalid', !!file.error);
      return line;
    }));
  }

  function showHardware(hardware) {
    const gpu = hardware.gpus?.find(row => 'ROCm' + row.hip_ordinal === config.device);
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
    const label = tr(...(stages[status] || stages[job.status] || stages.generating));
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
        status.textContent = `${row.mode.toUpperCase()} · ${stage(row)}`;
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
      find('#v-download').download = selected + '.webm';
    }
    find('#v-stage').textContent = job ? stage(job) : tr('视频预览', 'Video preview');
    find('#v-error').textContent = job?.error_code === 'insufficient_vram'
      ? tr('显存不足。请释放显存，或降低分辨率和帧数后重试。', job.error)
      : job?.error || '';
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
      `${params.width} × ${params.height}`, `${params.num_frames} ${tr('帧', 'frames')}`, `${params.fps} FPS`,
      `Seed ${params.seed}`, ready && `${(job.finished - job.started).toFixed(1)} s`].filter(Boolean).join(' · ') : '';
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
    const seconds = fields.num_frames.valueAsNumber / fields.fps.valueAsNumber;
    find('#v-duration').textContent = Number.isFinite(seconds) ? `${seconds.toFixed(2)} s` : '';
  }
  form.oninput = updateForm;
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
  form.onsubmit = async event => {
    event.preventDefault();
    if (sending) return;
    sending = submit.disabled = true;
    alertUser();
    try {
      const [width, height] = fields.size.value.split(' × ').map(Number);
      const options = { width, height };
      for (const input of fields) {
        if (!input.name || ['mode', 'size'].includes(input.name)) continue;
        if (input.type === 'checkbox') options[input.name] = input.checked;
        else if (input.type === 'number') options[input.name] = input.valueAsNumber;
        else options[input.name] = input.value;
      }
      if (!upload.disabled) options.init_image = await readImage(upload.files[0]);
      const record = await api('/v1/videos', 'POST', options);
      selected = record.id;
      jobs.unshift(record);
      render();
      await refresh();
    } catch (error) { alertUser(error.message); }
    finally { sending = false; submit.disabled = !config?.ready; }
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
  find('#v-reuse').onclick = () => {
    const job = jobs.find(row => row.id === selected);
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
  };
  window.addEventListener('kvmem-language-change', () => { if (config) setup(config); render(); });
  window.addEventListener('kvmem-page-change', () => {
    if (page.hidden) player.pause();
    refresh();
  });
  updateForm();
  api('/api/video/config').then(data => { if (data.model === 'wan2.2-ti2v-5b') setup(data); }).catch(() => {});
})();
