(() => {
  'use strict';

  const $ = id => document.getElementById(id);
  const canvas = $('scene'), viewport = canvas.parentElement;
  const {create, frame, project, corners, boxLines, nameFor, colorFor} = window.BevScene;
  const {buildMesh, NAMES, COLORS, FREE_ID} = window.BevOccupancy;
  const emptyBuffer = new Float32Array();
  const entries = [];
  const hostEntries = new Map();
  const camera = {target: [0, 0, 0], distance: 32, azimuth: 2.45, elevation: .65};
  let renderer, current, currentOcc, groundTruth, supervisedPrediction, selected;
  let visible = [], cloud = emptyBuffer, occMesh = null;
  let queued = false, pointer = null, request = 0, cloudRequest = 0;

  function status(text, error = false, box = $('status')) {
    box.textContent = text;
    box.classList.toggle('error', error);
  }

  try {
    renderer = create(canvas);
  } catch (error) {
    status(error.message, true);
    $('empty').querySelector('strong').textContent = '3D 场景不可用';
    $('empty').querySelector('span').textContent = error.message;
    return;
  }

  function cameraFrame() { return frame(camera, Math.max(canvas.clientWidth, 1), Math.max(canvas.clientHeight, 1)); }

  function repaint() {
    if (queued) return;
    queued = true;
    requestAnimationFrame(() => {
      queued = false;
      if (!renderer) return;
      const f = cameraFrame();
      const showBoxes = $('show-boxes').checked;
      renderer.render(f, {
        showCloud: $('show-cloud').checked, showBoxes,
        occMode: $('show-occ').checked ? occMesh?.mode : null,
      });
      const spot = showBoxes && selected && project([selected.box[0], selected.box[1], selected.box[2] + selected.box[5] / 2], f);
      const marker = $('marker');
      marker.hidden = !spot || spot[0] < 0 || spot[0] > f.width || spot[1] < 0 || spot[1] > f.height;
      if (!marker.hidden) {
        marker.style.left = `${spot[0]}px`;
        marker.style.top = `${spot[1]}px`;
      }
    });
  }

  function fit(items, includeOrigin, includeOcc = false) {
    const vertices = items.flatMap(item => corners(item.box));
    if (includeOcc) {
      const {lower, upper} = includeOcc;
      for (const x of [lower[0], upper[0]]) for (const y of [lower[1], upper[1]]) {
        for (const z of [lower[2], upper[2]]) vertices.push([x, y, z]);
      }
    }
    if (includeOrigin || !vertices.length) vertices.push([0, 0, 0]);
    const min = [...vertices[0]], max = [...vertices[0]];
    for (const point of vertices) for (let d = 0; d < 3; d++) {
      min[d] = Math.min(min[d], point[d]);
      max[d] = Math.max(max[d], point[d]);
    }
    camera.target = min.map((x, d) => (x + max[d]) / 2);
    const f = cameraFrame();
    if (includeOcc) {
      const dot = (a, b) => a.reduce((sum, x, i) => sum + x * b[i], 0);
      camera.distance = vertices.reduce((distance, point) => {
        const offset = point.map((x, i) => x - camera.target[i]);
        const screen = Math.max(Math.abs(dot(offset, f.right)) / f.aspect, Math.abs(dot(offset, f.up)));
        return Math.max(distance, screen * f.zoom / .82 - dot(offset, f.forward));
      }, 4);
    } else {
      const radius = Math.hypot(...max.map((x, d) => x - min[d])) / 2;
      camera.distance = Math.max(includeOrigin ? 25 : 4, radius * (1 + 2.8 / Math.min(1, f.aspect)));
    }
    repaint();
  }

  function fitLayers() {
    fit($('show-boxes').checked ? visible : [], true, $('show-occ').checked ? currentOcc : null);
  }

  function reset() {
    camera.azimuth = 2.45;
    camera.elevation = .65;
    fitLayers();
  }

  function showSelection() {
    if (renderer) renderer.upload('boxes', boxLines(visible, selected?.id));
    for (const row of $('detections').querySelectorAll('button')) {
      row.setAttribute('aria-pressed', Number(row.dataset.id) === selected?.id);
    }
    $('focus').disabled = !selected || !$('show-boxes').checked;
    const detail = $('details');
    detail.hidden = !selected;
    if (selected) {
      const {box: [x, y, z, length, width, height, yaw, vx, vy], score, label, id} = selected;
      $('marker').textContent = `${nameFor(label)} · ${score.toFixed(2)} · #${id + 1}`;
      const values = [
        ['中心 (x / y / z)', [x, y, z].map(v => v.toFixed(2)).join(' / ') + ' m'],
        ['长 / 宽 / 高', [length, width, height].map(v => v.toFixed(2)).join(' / ') + ' m'],
        ['Yaw', `${(yaw * 180 / Math.PI).toFixed(1)}°`],
        ['速度 (vx / vy)', `${vx.toFixed(2)} / ${vy.toFixed(2)} m/s`],
      ];
      const list = document.createElement('dl');
      for (const [key, value] of values) {
        const dt = document.createElement('dt'), dd = document.createElement('dd');
        dt.textContent = key;
        dd.textContent = value;
        list.append(dt, dd);
      }
      detail.replaceChildren(list);
    } else {
      detail.replaceChildren();
    }
    repaint();
  }

  function select(item, scroll = false) {
    selected = item;
    showSelection();
    if (item && scroll) $('detections').querySelector(`[data-id="${item.id}"]`)?.scrollIntoView({block: 'nearest'});
  }

  function filters() {
    const items = current?.detections ?? [];
    const threshold = Number($('threshold').value), category = $('category').value;
    $('threshold-value').value = threshold.toFixed(2);
    visible = items.filter(item => item.score >= threshold && (!category || item.label === Number(category)))
      .sort((a, b) => b.score - a.score || a.id - b.id);
    if (!visible.includes(selected)) selected = undefined;
    $('count').textContent = `${visible.length} / ${items.length}`;
    const list = $('detections'), rows = document.createDocumentFragment();
    for (const item of visible) {
      const button = document.createElement('button');
      button.type = 'button';
      button.className = 'detection';
      button.dataset.id = item.id;
      const swatch = document.createElement('span');
      swatch.className = 'swatch';
      swatch.style.backgroundColor = colorFor(item.label);
      const label = document.createElement('span'), score = document.createElement('span');
      label.textContent = `#${item.id + 1} · ${nameFor(item.label)}`;
      score.textContent = item.score.toFixed(3);
      button.append(swatch, label, score);
      button.addEventListener('click', () => select(item));
      rows.append(button);
    }
    if (!visible.length) {
      const info = document.createElement('p');
      info.textContent = items.length ? '没有符合筛选条件的框。' : '当前没有检测框。';
      rows.append(info);
    }
    list.replaceChildren(rows);
    showSelection();
  }

  function occDescription(text, error = false) { status(text, error, $('occ-status')); }

  function setOccMesh(mesh) {
    occMesh = mesh;
    if (renderer) renderer.upload('occ', mesh?.vertices ?? emptyBuffer);
    repaint();
  }

  function updateOcc() {
    if (!currentOcc) return;
    const source = $('occ-source');
    const grids = {prediction: currentOcc, supervised: supervisedPrediction, 'ground-truth': groundTruth};
    const grid = grids[source.value] ?? currentOcc;
    const categoryValue = $('occ-category').value, layerValue = $('occ-layer').value;
    const category = categoryValue === '' ? null : Number(categoryValue);
    const layer = layerValue === '' ? null : Number(layerValue);
    for (const [index, row] of Array.from($('occ-legend').children).entries()) {
      row.classList.toggle('selected', index === category);
      row.lastElementChild.textContent = grid.counts[index].toLocaleString();
    }
    if (!$('show-occ').checked) {
      setOccMesh(null);
      occDescription('Occupancy 图层已隐藏。');
      return;
    }
    try {
      const mesh = buildMesh(grid, category, layer);
      setOccMesh(mesh);
      const occupied = grid.counts.slice(0, FREE_ID).reduce((sum, count) => sum + count, 0);
      const mode = mesh.mode === 'points' ? ' · 复杂网格以体素中心显示' : '';
      occDescription(`${grid.shape.join(' × ')} · ${grid.frame} · ${mesh.count.toLocaleString()} / ${occupied.toLocaleString()} 个占用体素${mode}`);
    } catch (error) {
      setOccMesh(null);
      occDescription(`无法渲染 Occupancy：${error.message}`, true);
    }
  }

  function setupOcc(grid = null, error = null, groundTruthError = null) {
    setOccMesh(null);
    const show = $('show-occ'), category = $('occ-category'), layer = $('occ-layer');
    const source = $('occ-source'), gtStatus = $('occ-gt-status');
    show.disabled = category.disabled = layer.disabled = source.disabled = !grid;
    source.value = 'prediction';
    source.querySelector('[value="supervised"]').disabled = !supervisedPrediction;
    source.querySelector('[value="ground-truth"]').disabled = !groundTruth;
    gtStatus.hidden = !grid || !!groundTruth;
    status(groundTruthError ?? '此结果未附带 Ground Truth。', !!groundTruthError, gtStatus);
    $('occ-legend-panel').hidden = !grid;
    $('occ-layer-axis').textContent = grid?.frame === 'vla_sample_ego' ? '自车 Z' : 'LiDAR Z';
    category.replaceChildren(new Option('全部占用类别', ''));
    layer.replaceChildren(new Option('全部高度', ''));
    $('occ-legend').replaceChildren();
    if (!grid) {
      occDescription(error ?? (current ? '当前预测文件不含 Occupancy。' : '导入含 Occupancy 的预测文件后可查看。'), !!error);
      return;
    }
    for (const [i, name] of NAMES.entries()) {
      if (i !== FREE_ID && (grid.counts[i] || groundTruth?.counts[i])) {
        category.add(new Option(`${i} · ${name}`, String(i)));
      }
      const row = document.createElement('li'), swatch = document.createElement('span');
      const label = document.createElement('span'), count = document.createElement('span');
      swatch.className = 'swatch';
      swatch.style.backgroundColor = COLORS[i];
      label.textContent = `${String(i).padStart(2, '0')} · ${name}${i === FREE_ID ? '（不渲染）' : ''}`;
      count.className = 'amount';
      count.textContent = grid.counts[i].toLocaleString();
      row.append(swatch, label, count);
      $('occ-legend').append(row);
    }
    for (let z = 0; z < grid.shape[2]; z++) {
      const low = grid.lower[2] + z * grid.step[2], high = low + grid.step[2];
      layer.add(new Option(`${z} · ${low.toFixed(1)} 至 ${high.toFixed(1)} m`, String(z)));
    }
    updateOcc();
  }

  function setCloud(data) {
    cloud = data;
    if (renderer) renderer.upload('cloud', cloud);
    $('show-cloud').disabled = !cloud.length;
    repaint();
  }

  function cloudDescription(text, error = false) { status(text, error, $('cloud-status')); }
  const cloudHint = '可选：加载和当前预测同一帧、同一坐标系的 points.bin。';

  async function loadCloud(entry, file, dim) {
    const generation = ++cloudRequest;
    entry.cloud = {file, dim};
    setCloud(emptyBuffer);
    cloudDescription(`正在读取 ${file.name}…`);
    try {
      const stride = 4 * dim;
      if (file.size === 0 || file.size % stride || file.size > 128 * 1024 * 1024) {
        throw new Error(`应为非空 little-endian float32 点云，每点 ${dim} 列，且不超过 128 MiB。`);
      }
      const data = new DataView(await file.arrayBuffer());
      if (generation !== cloudRequest || entry !== current) return;
      const total = file.size / stride, sampled = Math.min(total, 250000);
      const vertices = new Float32Array(sampled * 6);
      let n = 0;
      for (let i = 0; i < sampled; i++) {
        const j = Math.floor(i * total / sampled) * stride;
        const x = data.getFloat32(j, true), y = data.getFloat32(j + 4, true), z = data.getFloat32(j + 8, true);
        if (!Number.isFinite(x) || !Number.isFinite(y) || !Number.isFinite(z)) continue;
        const intensity = data.getFloat32(j + 12, true);
        const light = Math.max(0, Math.min(1, (Number.isFinite(intensity) ? intensity : 0) / 255));
        vertices.set([x, y, z, .27 + light * .23, .37 + light * .23, .48 + light * .20], n * 6);
        n++;
      }
      if (!n) throw new Error('点云没有可用的坐标，请核对文件和列数。');
      setCloud(vertices.subarray(0, n * 6));
      cloudDescription(`${file.name} · ${n.toLocaleString()} / ${total.toLocaleString()} 点${n < total ? '（抽样或跳过无效点）' : ''}`);
    } catch (error) {
      if (generation === cloudRequest && entry === current) {
        cloudDescription(`点云加载失败：${error.message}`, true);
      }
    }
  }

  async function predictionFile(entry) {
    if (entry.file) return entry.file;
    const response = await fetch(`/api/results/${entry.hostId}`);
    if (response.status === 404) throw new Error('主机文件已移动或删除，请刷新列表。');
    if (!response.ok) throw new Error(`读取主机文件失败（HTTP ${response.status}）。`);
    return response.blob();
  }

  async function openEntry(entry) {
    const generation = ++request;
    ++cloudRequest;
    if (current) current.detections = undefined;
    current = currentOcc = groundTruth = supervisedPrediction = selected = undefined;
    syncNavigation();
    $('empty').hidden = true;
    $('threshold').value = '0';
    $('category').replaceChildren(new Option('全部类别', ''));
    for (const id of ['category', 'threshold', 'cloud', 'point-dim', 'show-boxes']) $(id).disabled = true;
    setCloud(emptyBuffer);
    setupOcc();
    cloudDescription(cloudHint);
    filters();
    status(`正在读取 ${entry.title}…`);
    try {
      entry.pending ??= predictionFile(entry).then(window.BevPredictions.readPredictions);
      const {detections, occupancy, occupancyError, groundTruthError,
        groundTruth: targetGrid, supervisedPrediction: maskedPrediction} = await entry.pending;
      // Keep only the active grid decoded when browsing large result directories.
      entry.pending = undefined;
      if (generation !== request) return;
      entry.detections = detections;
      current = entry;
      currentOcc = occupancy;
      groundTruth = targetGrid;
      supervisedPrediction = maskedPrediction;
      const labels = [...new Set(detections.map(box => box.label))].sort((a,b) => a-b);
      for (const label of labels) $('category').add(new Option(`${label} · ${nameFor(label)}`, String(label)));
      $('category').disabled = $('threshold').disabled = $('show-boxes').disabled = !detections.length;
      $('cloud').disabled = $('point-dim').disabled = false;
      $('show-cloud').checked = true;
      $('point-dim').value = String(entry.cloud?.dim ?? 5);
      filters();
      setupOcc(occupancy, occupancyError, groundTruthError);
      reset();
      syncNavigation();
      status(`${entry.title} · ${detections.length} 个已保存的框 · 筛选不会恢复导出时丢弃的框`);
      if (entry.cloud) loadCloud(entry, entry.cloud.file, entry.cloud.dim);
    } catch (error) {
      entry.pending = undefined;
      if (generation === request) {
        status(`${entry.title}：${error.message}`, true);
        $('empty').querySelector('strong').textContent = '未能加载当前结果';
        $('empty').querySelector('span').textContent = '可切换或选择另一个预测文件';
        $('empty').hidden = false;
      }
    }
  }

  function groupedEntry(path) {
    const normalized = String(path).replaceAll('\\\\', '/');
    const match = /^(.*?)(?:^|\/)([^/]+)\/frame_(\d+)\/predictions\.npz$/i.exec(normalized);
    if (!match) return null;
    const scene = match[2], frame = Number(match[3]);
    const prefix = normalized.slice(0, normalized.lastIndexOf(`/frame_${match[3]}/`));
    return {group: prefix || scene, scene, frame};
  }

  function addGroupedOptions(select, records, placeholder) {
    const groups = new Map(), loose = [];
    for (const record of records) {
      const parsed = groupedEntry(record.path);
      if (!parsed) { loose.push(record); continue; }
      Object.assign(record.entry, parsed);
      if (!groups.has(parsed.group)) groups.set(parsed.group, []);
      groups.get(parsed.group).push(record);
    }
    const options = document.createDocumentFragment();
    options.append(new Option(placeholder, ''));
    for (const record of loose) options.append(new Option(record.title, record.value));
    for (const [name, members] of [...groups].sort(([a], [b]) => a.localeCompare(b))) {
      members.sort((a, b) => a.entry.frame - b.entry.frame || a.path.localeCompare(b.path));
      const group = document.createElement('optgroup');
      group.label = name;
      for (const record of members) {
        record.entry.groupEntries = members.map(item => item.entry);
        group.append(new Option(`frame_${record.entry.frame}`, record.value));
      }
      options.append(group);
    }
    select.replaceChildren(options);
  }

  function syncNavigation() {
    const hostActive = !!current?.hostId;
    const entry = current;
    const members = entry?.groupEntries;
    const index = members?.indexOf(entry) ?? -1;
    const prefix = hostActive ? 'host' : 'local';
    $(`${prefix}-prev`).disabled = index <= 0;
    $(`${prefix}-next`).disabled = !members || index < 0 || index >= members.length - 1;
    const other = hostActive ? 'local' : 'host';
    $(`${other}-prev`).disabled = $(`${other}-next`).disabled = true;
  }

  function stepSelection(selectId, direction) {
    const select = $(selectId), entry = selectId === 'host-source'
      ? hostEntries.get(select.value) : entries[Number(select.value)];
    if (!entry?.groupEntries) return;
    const at = entry.groupEntries.indexOf(entry), next = entry.groupEntries[at + direction];
    if (!next) return;
    select.value = String(selectId === 'host-source' ? next.hostId : entries.indexOf(next));
    select.dispatchEvent(new Event('change'));
  }

  async function refreshHostResults() {
    const select = $('host-source'), refresh = $('host-refresh'), hint = $('host-status');
    refresh.disabled = true;
    status('正在读取主机共享目录…', false, hint);
    try {
      const response = await fetch('/api/results');
      if (!response.ok) throw new Error(`HTTP ${response.status}`);
      const results = await response.json();
      if (!Array.isArray(results) || !results.every(item =>
        item && typeof item.id === 'string' && /^[a-f0-9]{64}$/.test(item.id) && typeof item.label === 'string')) {
        throw new Error('主机返回了无效的文件列表。');
      }
      const previous = select.value;
      for (const {id, label} of results) {
        const entry = hostEntries.get(id) ?? {hostId: id, title: `主机 · ${label}`};
        entry.hostId = id;
        entry.title = `主机 · ${label}`;
        entry.path = label;
        entry.groupEntries = undefined;
        hostEntries.set(id, entry);
      }
      const ids = new Set(results.map(({id}) => id));
      if (current?.hostId && !ids.has(current.hostId)) current.groupEntries = undefined;
      for (const id of hostEntries.keys()) if (!ids.has(id)) hostEntries.delete(id);
      addGroupedOptions(select, results.map(({id, label}) => ({
        value: id, title: label, path: label, entry: hostEntries.get(id),
      })), '选择主机上的预测结果');
      select.value = ids.has(previous) ? previous : '';
      select.disabled = !results.length;
      syncNavigation();
      status(results.length ? `主机共享了 ${results.length} 个预测结果。按场景分组，帧可逐个浏览。`
        : '主机共享目录里没有可读取的 predictions.npz。', false, hint);
    } catch (error) {
      status(`无法读取主机结果列表：${error.message}`, true, hint);
    } finally {
      refresh.disabled = false;
    }
  }

  function openLocal(index) {
    $('host-source').value = '';
    openEntry(entries[index]);
  }

  function addFiles(files, folder = false) {
    const accepted = [...files].filter(file => folder ? /^predictions\.npz$/i.test(file.name) : /\.npz$/i.test(file.name));
    if (!accepted.length) {
      status(folder ? '该目录内没有找到 predictions.npz。' : '请选择 .npz 预测文件。', true);
      return;
    }
    const first = entries.length;
    for (const file of accepted) {
      const path = file.webkitRelativePath || file.name;
      const index = entries.length, title = `${index + 1} · ${path}`;
      entries.push({file, title, path});
    }
    addGroupedOptions($('source'), entries.map((entry, index) => ({
      value: String(index), title: entry.title, path: entry.path, entry,
    })), '选择已导入的结果');
    $('source').disabled = false;
    $('source').value = String(first);
    openLocal(first);
  }

  for (const id of ['files', 'folder']) $(id).addEventListener('change', event => {
    if (event.target.files.length) addFiles(event.target.files, id === 'folder');
    event.target.value = '';
  });
  $('source').addEventListener('change', () => {
    if ($('source').value !== '') openLocal(Number($('source').value));
  });
  $('host-source').addEventListener('change', () => {
    const entry = hostEntries.get($('host-source').value);
    if (!entry) return;
    $('source').value = '';
    openEntry(entry);
  });
  $('host-refresh').addEventListener('click', refreshHostResults);
  $('host-prev').addEventListener('click', () => stepSelection('host-source', -1));
  $('host-next').addEventListener('click', () => stepSelection('host-source', 1));
  $('local-prev').addEventListener('click', () => stepSelection('source', -1));
  $('local-next').addEventListener('click', () => stepSelection('source', 1));
  if (location.protocol === 'http:' || location.protocol === 'https:') {
    $('host-results').hidden = false;
    $('source-badge').textContent = '主机共享 · 浏览器渲染';
    status('从「主机结果」选择文件，或从当前设备导入预测。');
    refreshHostResults();
  }
  $('cloud').addEventListener('change', event => {
    const file = event.target.files[0];
    if (current && file) loadCloud(current, file, Number($('point-dim').value));
    event.target.value = '';
  });
  $('point-dim').addEventListener('change', () => {
    if (current?.cloud) loadCloud(current, current.cloud.file, Number($('point-dim').value));
  });
  $('show-cloud').addEventListener('change', repaint);
  $('show-boxes').addEventListener('change', showSelection);
  $('show-occ').addEventListener('change', updateOcc);
  for (const id of ['occ-source', 'occ-category', 'occ-layer']) $(id).addEventListener('change', updateOcc);
  $('threshold').addEventListener('input', filters);
  $('category').addEventListener('change', filters);
  $('reset').addEventListener('click', reset);
  $('top').addEventListener('click', () => {
    camera.azimuth = Math.PI;
    camera.elevation = Math.PI / 2;
    repaint();
  });
  $('focus').addEventListener('click', () => { if (selected) fit([selected], false); });

  viewport.addEventListener('dragover', event => {
    if (!event.dataTransfer.types.includes('Files')) return;
    event.preventDefault();
    event.dataTransfer.dropEffect = 'copy';
    viewport.classList.add('dragging');
  });
  viewport.addEventListener('dragleave', event => {
    if (!viewport.contains(event.relatedTarget)) viewport.classList.remove('dragging');
  });
  viewport.addEventListener('drop', event => {
    event.preventDefault();
    viewport.classList.remove('dragging');
    addFiles(event.dataTransfer.files);
  });

  function pick(clientX, clientY) {
    if (!$('show-boxes').checked) return;
    const f = cameraFrame(), rect = canvas.getBoundingClientRect();
    const sx = (2 * (clientX - rect.left) / f.width - 1) * f.aspect / f.zoom;
    const sy = (1 - 2 * (clientY - rect.top) / f.height) / f.zoom;
    const ray = f.forward.map((v, i) => v + sx * f.right[i] + sy * f.up[i]);
    let best, bestDepth = Infinity;
    for (const item of visible) {
      const [x, y, z, length, width, height, yaw] = item.box;
      const c = Math.cos(yaw), s = Math.sin(yaw);
      const local = ([a,b,d]) => [a*c + b*s, -a*s + b*c, d];
      const p = local([f.eye[0] - x, f.eye[1] - y, f.eye[2] - z]), v = local(ray);
      const half = [length / 2, width / 2, height / 2];
      let near = .08, far = bestDepth;
      for (let i = 0; i < 3 && near <= far; i++) {
        if (Math.abs(v[i]) < 1e-8) {
          if (Math.abs(p[i]) > half[i]) far = -1;
        } else {
          const t0 = (-half[i] - p[i]) / v[i], t1 = (half[i] - p[i]) / v[i];
          near = Math.max(near, Math.min(t0,t1));
          far = Math.min(far, Math.max(t0,t1));
        }
      }
      if (near <= far && near < bestDepth) {
        best = item;
        bestDepth = near;
      }
    }
    select(best, true);
  }

  canvas.addEventListener('contextmenu', event => event.preventDefault());
  canvas.addEventListener('pointerdown', event => {
    if (pointer || ![0, 1, 2].includes(event.button)) return;
    pointer = {id: event.pointerId, x: event.clientX, y: event.clientY, moved: false,
      pan: event.button !== 0 || event.shiftKey};
    canvas.setPointerCapture(event.pointerId);
  });
  canvas.addEventListener('pointermove', event => {
    if (pointer?.id !== event.pointerId) return;
    const dx = event.clientX - pointer.x, dy = event.clientY - pointer.y;
    if (!pointer.moved && Math.hypot(dx, dy) < 3) return;
    pointer.x = event.clientX;
    pointer.y = event.clientY;
    pointer.moved = true;
    if (pointer.pan) {
      const f = cameraFrame(), scale = 2 * camera.distance / (f.height * f.zoom);
      camera.target = camera.target.map((value, i) => value + scale * (-dx * f.right[i] + dy * f.up[i]));
    } else {
      camera.azimuth -= dx * .008;
      camera.elevation = Math.max(-1.55, Math.min(Math.PI / 2, camera.elevation + dy * .008));
    }
    repaint();
  });
  canvas.addEventListener('pointerup', event => {
    if (pointer?.id !== event.pointerId) return;
    if (!pointer.moved && !pointer.pan) pick(event.clientX, event.clientY);
    pointer = null;
  });
  canvas.addEventListener('lostpointercapture', () => { pointer = null; });
  canvas.addEventListener('wheel', event => {
    event.preventDefault();
    const unit = event.deltaMode === 1 ? 16 : event.deltaMode === 2 ? canvas.clientHeight : 1;
    camera.distance = Math.max(.8, Math.min(850, camera.distance * Math.exp(event.deltaY * unit * .001)));
    repaint();
  }, {passive: false});

  canvas.addEventListener('webglcontextlost', event => {
    event.preventDefault();
    renderer = null;
    status('WebGL 上下文暂时不可用，正在等待恢复。', true);
  });
  canvas.addEventListener('webglcontextrestored', () => {
    try {
      renderer = create(canvas);
      renderer.upload('cloud', cloud);
      renderer.upload('occ', occMesh?.vertices ?? emptyBuffer);
      showSelection();
      status(current ? `${current.title} · ${current.detections.length} 个已保存的框` : '选择预测文件开始。');
    } catch (error) { status(error.message, true); }
  });
  new ResizeObserver(repaint).observe(canvas);
  repaint();
})();
