/* Metric Occupancy mesh for the offline browser viewer. */
(() => {
  'use strict';

  const NAMES = Object.freeze([
    'others', 'barrier', 'bicycle', 'bus', 'car', 'construction vehicle',
    'motorcycle', 'pedestrian', 'traffic cone', 'trailer', 'truck',
    'driveable surface', 'other flat', 'sidewalk', 'terrain', 'manmade',
    'vegetation', 'free',
  ]);
  const COLORS = Object.freeze([
    '#808080', '#708090', '#dc143c', '#ff7f50', '#ff9e00', '#e99646',
    '#ff3d63', '#0000e6', '#2f4f4f', '#ff8c00', '#ff6347', '#00cfbf',
    '#af004b', '#4b004b', '#70b43c', '#deb887', '#00af00', '#000000',
  ]);
  const FREE_ID = 17;
  const RGB = COLORS.map(hex => [1, 3, 5].map(i => parseInt(hex.slice(i, i + 2), 16) / 255));
  const SHADE = [[0.71, 0.85], [0.59, 0.75], [0.53, 1]]; // [negative, positive]
  const MAX_QUADS = 100_000;
  const QUAD_WORDS = 7;
  const FRONT = [0, 1, 2, 0, 2, 3];
  const BACK = [0, 2, 1, 0, 3, 2];

  function pointFallback(visible, shape, count, lower, step) {
    const [nx, ny, nz] = shape;
    const vertices = new Float32Array(count * 6);
    let cell = 0, at = 0;
    for (let x = 0; x < nx; x++) for (let y = 0; y < ny; y++) for (let z = 0; z < nz; z++) {
      const code = visible[cell++];
      if (!code) continue;
      vertices[at++] = lower[0] + (x + .5) * step[0];
      vertices[at++] = lower[1] + (y + .5) * step[1];
      vertices[at++] = lower[2] + (z + .5) * step[2];
      vertices.set(RGB[code - 1], at);
      at += 3;
    }
    return {vertices, count, mode: 'points'};
  }

  function buildMesh(occupancy, category = null, layer = null) {
    const {shape, values, lower, step, validMask} = occupancy;
    if (!Array.isArray(shape) || shape.length !== 3 ||
        !shape.every(n => Number.isInteger(n) && n >= 1 && n <= 512) ||
        !(values instanceof Uint8Array) || values.length !== shape[0] * shape[1] * shape[2] ||
        values.length > 2_000_000) {
      throw new Error('占用网格需要按 X、Y、Z 排列的 Uint8Array。');
    }
    if (!Array.isArray(lower) || lower.length !== 3 || !lower.every(Number.isFinite) ||
        !Array.isArray(step) || step.length !== 3 || !step.every(n => Number.isFinite(n) && n > 0)) {
      throw new Error('占用网格需要有效的原点和体素尺寸。');
    }
    if (validMask && (!(validMask instanceof Uint8Array) || validMask.length !== values.length)) {
      throw new Error('监督掩码必须与占用网格一致。');
    }
    if (category !== null && (!Number.isInteger(category) || category < 0 || category > FREE_ID)) {
      throw new Error('无效的占用类别。');
    }
    const [nx, ny, nz] = shape;
    if (layer !== null && (!Number.isInteger(layer) || layer < 0 || layer >= nz)) {
      throw new Error('无效的占用网格 Z 层。');
    }
    const visible = new Uint8Array(values.length);
    let count = 0;
    for (let column = 0; column < nx * ny; column++) {
      const base = column * nz;
      for (let z = layer ?? 0, end = layer === null ? nz : layer + 1; z < end; z++) {
        const index = base + z;
        if (validMask && !validMask[index]) continue;
        const label = values[index];
        if (label > FREE_ID) throw new Error('占用网格包含未知类别。');
        if (label !== FREE_ID && (category === null || category === label)) {
          visible[index] = label + 1; // zero denotes invisible, independent of class 0
          count++;
        }
      }
    }
    if (!count) return {vertices: new Float32Array(), count, mode: 'surface'};

    const strides = [ny * nz, nz, 1];
    const mask = new Int8Array(Math.max(nx * ny, nx * nz, ny * nz));
    // Buffer packed (axis, plane, u, v, width, height, signed class) descriptors
    // instead of growing a JS number array of vertices. If we pass this cap,
    // return point centers for every visible voxel rather than a partial mesh.
    const quads = new Int16Array(MAX_QUADS * QUAD_WORDS);
    let qi = 0;
    for (let d = 0; d < 3; d++) {
      const u = (d + 1) % 3, v = (d + 2) % 3;
      const width = shape[u], height = shape[v];
      const du = strides[u], dv = strides[v], dd = strides[d];
      for (let slice = 0; slice <= shape[d]; slice++) {
        const left = (slice - 1) * dd, right = slice * dd;
        for (let j = 0; j < height; j++) for (let i = 0; i < width; i++) {
          const index = j * dv + i * du;
          const a = slice > 0 ? visible[left + index] : 0;
          const b = slice < shape[d] ? visible[right + index] : 0;
          // Cull interfaces between any two visible occupied cells, even
          // if their classes differ. Filtering can expose either side.
          mask[j * width + i] = a && b ? 0 : a || -b;
        }
        for (let j = 0; j < height; j++) for (let i = 0; i < width;) {
          const start = j * width + i, code = mask[start];
          if (!code) { i++; continue; }
          let w = 1, h = 1;
          while (i + w < width && mask[start + w] === code) w++;
          extend: while (j + h < height) {
            for (let x = 0; x < w; x++) {
              if (mask[start + h * width + x] !== code) break extend;
            }
            h++;
          }
          if (qi === quads.length) return pointFallback(visible, shape, count, lower, step);
          quads[qi++] = d;
          quads[qi++] = slice;
          quads[qi++] = i;
          quads[qi++] = j;
          quads[qi++] = w;
          quads[qi++] = h;
          quads[qi++] = code;
          for (let y = 0; y < h; y++) {
            const row = start + y * width;
            mask.fill(0, row, row + w);
          }
          i += w;
        }
      }
    }

    const vertices = new Float32Array(qi / QUAD_WORDS * 36);
    let at = 0;
    for (let q = 0; q < qi; q += QUAD_WORDS) {
      const d = quads[q], u = (d + 1) % 3, v = (d + 2) % 3;
      const [slice, i, j, w, h, code] = quads.subarray(q + 1, q + QUAD_WORDS);
      const plane = lower[d] + slice * step[d];
      const u0 = lower[u] + i * step[u], u1 = lower[u] + (i + w) * step[u];
      const v0 = lower[v] + j * step[v], v1 = lower[v] + (j + h) * step[v];
      const color = RGB[Math.abs(code) - 1], shade = SHADE[d][code > 0 ? 1 : 0];
      const red = color[0] * shade, green = color[1] * shade, blue = color[2] * shade;
      // Cyclic axes mean du × dv is +d. Reverse winding for the negative side.
      for (const corner of code > 0 ? FRONT : BACK) {
        vertices[at + d] = plane;
        vertices[at + u] = corner === 1 || corner === 2 ? u1 : u0;
        vertices[at + v] = corner >= 2 ? v1 : v0;
        vertices[at + 3] = red;
        vertices[at + 4] = green;
        vertices[at + 5] = blue;
        at += 6;
      }
    }
    return {vertices, count, mode: 'surface'};
  }

  window.BevOccupancy = {buildMesh, NAMES, COLORS, FREE_ID};
})();
