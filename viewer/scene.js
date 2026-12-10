/* Lightweight WebGL viewer: world coordinates are LiDAR x-forward, y-left, z-up. */
(() => {
  'use strict';

  const COLORS = [
    '#5ad9ff', '#ffb765', '#bda7ff', '#f691be', '#ffc668',
    '#69ddb2', '#aaca75', '#ff8f87', '#f8e07b', '#a8b6ff',
  ];
  const CLASSES = [
    'car', 'truck', 'trailer', 'bus', 'construction vehicle', 'bicycle',
    'motorcycle', 'pedestrian', 'traffic cone', 'barrier',
  ];
  const colorFor = label => COLORS[label] || '#e2e8f0';
  const nameFor = label => CLASSES[label] || `class ${label}`;
  const rgb = hex => [1, 3, 5].map(i => parseInt(hex.slice(i, i + 2), 16) / 255);
  const dot = (a, b) => a[0] * b[0] + a[1] * b[1] + a[2] * b[2];

  function corners(box) {
    // HEAL's LiDAR GT and the multitask renderer use local X length at index 3,
    // local Y width at index 4, a geometric center, and yaw about +Z.
    const [x, y, z, length, width, height, yaw] = box;
    const c = Math.cos(yaw), s = Math.sin(yaw);
    return [-1, 1].flatMap(k => [[-1,-1], [1,-1], [1,1], [-1,1]].map(([i,j]) => {
      const dx = i * length / 2, dy = j * width / 2;
      return [x + dx * c - dy * s, y + dx * s + dy * c, z + k * height / 2];
    }));
  }

  function line(out, a, b, color) { out.push(...a, ...color, ...b, ...color); }

  function grid() {
    const data = [];
    for (let i = -60; i <= 60; i += 5) {
      const color = i % 10 === 0 ? [0.21, 0.29, 0.38] : [0.12, 0.18, 0.25];
      line(data, [-60,i,0], [60,i,0], color);
      line(data, [i,-60,0], [i,60,0], color);
    }
    line(data, [0,0,.02], [8,0,.02], rgb('#ff7979'));
    line(data, [0,0,.02], [0,8,.02], rgb('#67dd92'));
    line(data, [0,0,0], [0,0,5], rgb('#75b8ff'));
    return new Float32Array(data);
  }

  function boxLines(items, selected) {
    const rows = [];
    for (const {id, box, label} of items) {
      const color = rgb(id === selected ? '#ffffff' : colorFor(label));
      const v = corners(box);
      for (let i = 0; i < 4; i++) {
        const j = (i + 1) % 4;
        line(rows, v[i], v[j], color);
        line(rows, v[i + 4], v[j + 4], color);
        line(rows, v[i], v[i + 4], color);
      }
      // Draw a chevron on the upper face to show the direction of yaw.
      const mix = (a, b, t) => a.map((value, i) => value * (1 - t) + b[i] * t);
      const rear = mix(v[4], v[7], .5), tip = mix(v[5], v[6], .5);
      const backOfArrow = mix(rear, tip, .55);
      const span = [v[5][0] - tip[0], v[5][1] - tip[1], 0];
      for (const sign of [-.53, .53]) {
        line(rows, backOfArrow.map((x, i) => x + sign * span[i]), tip, color);
      }
    }
    return new Float32Array(rows);
  }

  function frame(camera, width, height) {
    const a = camera.azimuth, e = camera.elevation;
    const out = [Math.cos(a) * Math.cos(e), Math.sin(a) * Math.cos(e), Math.sin(e)];
    return {
      eye: camera.target.map((x, i) => x + out[i] * camera.distance),
      forward: out.map(x => -x), right: [-Math.sin(a), Math.cos(a), 0],
      up: [-Math.cos(a) * Math.sin(e), -Math.sin(a) * Math.sin(e), Math.cos(e)],
      zoom: 1 / Math.tan(Math.PI / 8), aspect: width / height, width, height,
    };
  }

  function project(point, f) {
    const d = point.map((x, i) => x - f.eye[i]);
    const depth = dot(d, f.forward);
    if (depth <= .08) return null;
    return [f.width / 2 + dot(d, f.right) * f.zoom * f.height / (2 * depth),
      f.height / 2 - dot(d, f.up) * f.zoom * f.height / (2 * depth), depth];
  }

  function create(canvas) {
    const gl = canvas.getContext('webgl', {antialias: true, alpha: false});
    if (!gl) throw new Error('当前浏览器无法启用 WebGL，请使用启用了图形加速的浏览器。');
    function shader(type, source) {
      const s = gl.createShader(type);
      gl.shaderSource(s, source);
      gl.compileShader(s);
      if (!gl.getShaderParameter(s, gl.COMPILE_STATUS)) throw new Error(gl.getShaderInfoLog(s));
      return s;
    }
    const vertex = shader(gl.VERTEX_SHADER, `
      attribute vec3 aPosition, aColor;
      varying vec3 vColor;
      uniform vec3 eye, right, up, forward;
      uniform float zoom, aspect, pointSize;
      void main() {
        vec3 d = aPosition - eye;
        float z = dot(d, forward);
        gl_Position = vec4(dot(d, right) * zoom / aspect, dot(d, up) * zoom, z * 1.00008 - 0.1600064, z);
        gl_PointSize = pointSize;
        vColor = aColor;
      }
    `);
    const fragment = shader(gl.FRAGMENT_SHADER, `
      precision mediump float;
      varying vec3 vColor;
      void main() { gl_FragColor = vec4(vColor, 1.0); }
    `);
    const program = gl.createProgram();
    gl.attachShader(program, vertex);
    gl.attachShader(program, fragment);
    gl.linkProgram(program);
    if (!gl.getProgramParameter(program, gl.LINK_STATUS)) throw new Error(gl.getProgramInfoLog(program));
    gl.deleteShader(vertex);
    gl.deleteShader(fragment);
    gl.useProgram(program);
    const positions = gl.getAttribLocation(program, 'aPosition');
    const colors = gl.getAttribLocation(program, 'aColor');
    const uniforms = Object.fromEntries(['eye','right','up','forward','zoom','aspect','pointSize']
      .map(name => [name, gl.getUniformLocation(program, name)]));
    const batches = Object.fromEntries(['grid', 'boxes', 'cloud', 'occ'].map(name => [name, {
      buffer: gl.createBuffer(), count: 0,
    }]));
    function upload(name, data) {
      const batch = batches[name];
      gl.bindBuffer(gl.ARRAY_BUFFER, batch.buffer);
      gl.bufferData(gl.ARRAY_BUFFER, data, name === 'boxes' ? gl.DYNAMIC_DRAW : gl.STATIC_DRAW);
      batch.count = data.length / 6;
    }
    function draw(name, mode) {
      const {buffer, count} = batches[name];
      if (!count) return;
      gl.bindBuffer(gl.ARRAY_BUFFER, buffer);
      gl.vertexAttribPointer(positions, 3, gl.FLOAT, false, 24, 0);
      gl.vertexAttribPointer(colors, 3, gl.FLOAT, false, 24, 12);
      gl.drawArrays(mode, 0, count);
    }
    gl.enableVertexAttribArray(positions);
    gl.enableVertexAttribArray(colors);
    gl.enable(gl.DEPTH_TEST);
    gl.depthFunc(gl.LEQUAL);
    gl.clearColor(11/255, 17/255, 26/255, 1);
    upload('grid', grid());

    return {upload, render(f, {showCloud, showBoxes, occMode}) {
      const pixelRatio = Math.min(window.devicePixelRatio || 1, 2);
      const width = Math.max(1, Math.round(f.width * pixelRatio));
      const height = Math.max(1, Math.round(f.height * pixelRatio));
      if (canvas.width !== width || canvas.height !== height) {
        canvas.width = width;
        canvas.height = height;
      }
      gl.viewport(0, 0, width, height);
      gl.clear(gl.COLOR_BUFFER_BIT | gl.DEPTH_BUFFER_BIT);
      for (const key of ['eye', 'right', 'up', 'forward']) gl.uniform3fv(uniforms[key], f[key]);
      gl.uniform1f(uniforms.zoom, f.zoom);
      gl.uniform1f(uniforms.aspect, f.aspect);
      gl.uniform1f(uniforms.pointSize, pixelRatio);
      draw('grid', gl.LINES);
      if (occMode) {
        if (occMode === 'points') gl.uniform1f(uniforms.pointSize, 2 * pixelRatio);
        draw('occ', occMode === 'points' ? gl.POINTS : gl.TRIANGLES);
        gl.uniform1f(uniforms.pointSize, pixelRatio);
      }
      if (showCloud) draw('cloud', gl.POINTS);
      if (showBoxes) {
        // Keep outlines inspectable even when LiDAR or occupied surfaces occlude them.
        gl.disable(gl.DEPTH_TEST);
        draw('boxes', gl.LINES);
        gl.enable(gl.DEPTH_TEST);
      }
    }};
  }

  window.BevScene = {create, frame, project, corners, boxLines, nameFor, colorFor};
})();
