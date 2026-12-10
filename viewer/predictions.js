/* Local NPZ reader for the BEVFusion viewer. No network or external libraries. */
(() => {
  "use strict";

  const MAX_ARCHIVE_BYTES = 32 * 1024 * 1024;
  const MAX_BOXES = 10_000;
  const MAX_HEADER_BYTES = 8192;
  const MAX_ZIP_ENTRIES = 4096;
  const TENSORS = {
    boxes_3d: { dtype: "f4", columns: 9, bytesPerValue: 4 },
    scores: { dtype: "f4", columns: 1, bytesPerValue: 4 },
    labels: { dtype: "i8", columns: 1, bytesPerValue: 8 },
  };
  const KEYS = Object.keys(TENSORS);
  const OCCUPANCY = "occupancy";
  const GT_OCCUPANCY = "gt_occupancy";
  const GT_VALID_MASK = "gt_valid_mask";
  const GRID_KEYS = ["grid_lower", "grid_upper", "grid_resolution", "grid_axes", "grid_frame"];
  const LEGACY_SHAPE = [200, 200, 16];
  const MAX_OCC_VOXELS = 2_000_000;
  const OCC_CLASSES = 18;
  const BAD_ZIP = "NPZ 的 ZIP 目录无效或已损坏。";

  function fail(message) {
    throw new Error(message);
  }

  function matchesAscii(bytes, offset, length, name) {
    if (length !== name.length) return false;
    for (let i = 0; i < length; i++) {
      if (bytes[offset + i] !== name.charCodeAt(i)) return false;
    }
    return true;
  }

  function findEndOfCentralDirectory(view) {
    // A ZIP comment, if present, is limited to 65,535 bytes.
    for (let at = view.byteLength - 22; at >= Math.max(0, view.byteLength - 22 - 65535); at--) {
      if (view.getUint32(at, true) === 0x06054b50 &&
          at + 22 + view.getUint16(at + 20, true) === view.byteLength) {
        return at;
      }
    }
    fail(BAD_ZIP);
  }

  function zipDirectory(bytes) {
    const view = new DataView(bytes.buffer, bytes.byteOffset, bytes.byteLength);
    const end = findEndOfCentralDirectory(view);
    const count = view.getUint16(end + 10, true);
    const length = view.getUint32(end + 12, true);
    const start = view.getUint32(end + 16, true);
    if (view.getUint16(end + 4, true) !== 0 || view.getUint16(end + 6, true) !== 0 ||
        view.getUint16(end + 8, true) !== count || count > MAX_ZIP_ENTRIES ||
        start + length !== end || count * 46 > length) {
      fail(BAD_ZIP);
    }

    const entries = new Map();
    const recognized = [...KEYS, OCCUPANCY, GT_OCCUPANCY, GT_VALID_MASK, ...GRID_KEYS];
    let at = start;
    for (let i = 0; i < count; i++) {
      if (at + 46 > end || view.getUint32(at, true) !== 0x02014b50) fail(BAD_ZIP);
      const nameSize = view.getUint16(at + 28, true);
      const next = at + 46 + nameSize + view.getUint16(at + 30, true) + view.getUint16(at + 32, true);
      if (next > end) fail(BAD_ZIP);
      const key = recognized.find(name => matchesAscii(bytes, at + 46, nameSize, `${name}.npy`));
      if (key !== undefined) entries.set(key, entries.has(key) ? null : at);
      at = next;
    }
    if (at !== end) fail(BAD_ZIP);
    return { view, start, entries };
  }

  function zipEntry(bytes, directory, key, maxDataBytes) {
    const { view, start, entries } = directory;
    const at = entries.get(key);
    if (at === undefined) fail(`NPZ 缺少 ${key}.npy。`);
    if (at === null) fail(`NPZ 中的 ${key}.npy 重复。`);
    const flags = view.getUint16(at + 8, true);
    const method = view.getUint16(at + 10, true);
    const crc = view.getUint32(at + 16, true);
    const compressedSize = view.getUint32(at + 20, true);
    const size = view.getUint32(at + 24, true);
    const local = view.getUint32(at + 42, true);
    // Only stored/deflate, with optional deflate options, UTF-8 and data descriptor flags.
    if ((flags & ~0x080e) !== 0 || (method !== 0 && method !== 8) ||
        view.getUint16(at + 34, true) !== 0) {
      fail(`不支持 ${key}.npy 的 ZIP 压缩方式、标志或分卷。`);
    }
    if (size < 10 || size > 12 + MAX_HEADER_BYTES + maxDataBytes) {
      fail(`${key}.npy 的解压大小不在允许范围内。`);
    }
    if (local + 30 > start || view.getUint32(local, true) !== 0x04034b50 ||
        view.getUint16(local + 6, true) !== flags || view.getUint16(local + 8, true) !== method) {
      fail(`${key}.npy 的 ZIP 本地头无效。`);
    }
    const localNameSize = view.getUint16(local + 26, true);
    const dataStart = local + 30 + localNameSize + view.getUint16(local + 28, true);
    if (dataStart + compressedSize > start || compressedSize === 0 ||
        !matchesAscii(bytes, local + 30, localNameSize, `${key}.npy`)) {
      fail(`${key}.npy 的 ZIP 名称或数据范围无效。`);
    }
    // NumPy may put ZIP64 sentinels in the local header. Central sizes for a
    // small archive still fit in 32 bits and locate the payload unambiguously.
    if ((flags & 8) === 0) {
      const localCompressedSize = view.getUint32(local + 18, true);
      const localSize = view.getUint32(local + 22, true);
      if (view.getUint32(local + 14, true) !== crc ||
          (localCompressedSize !== 0xffffffff && localCompressedSize !== compressedSize) ||
          (localSize !== 0xffffffff && localSize !== size)) {
        fail(`${key}.npy 的 ZIP 本地头与中央目录不一致。`);
      }
    }
    return { method, crc, size, compressed: bytes.subarray(dataStart, dataStart + compressedSize) };
  }

  const CRC_TABLE = Uint32Array.from({ length: 256 }, (_, index) => {
    for (let i = 0; i < 8; i++) index = (index >>> 1) ^ ((index & 1) ? 0xedb88320 : 0);
    return index;
  });

  function crc32(bytes) {
    let crc = 0xffffffff;
    for (const value of bytes) crc = (crc >>> 8) ^ CRC_TABLE[(crc ^ value) & 0xff];
    return (crc ^ 0xffffffff) >>> 0;
  }

  async function unzip(entry, key) {
    const { method, crc, size, compressed } = entry;
    let result = compressed;
    if (method === 8) {
      // Bound the work done before the next size check even for highly
      // compressible input. Slice the existing buffer rather than copy it.
      let inputOffset = 0;
      let reader;
      try {
        const input = new ReadableStream({
          pull(controller) {
            const next = Math.min(inputOffset + 1024, compressed.length);
            controller.enqueue(compressed.subarray(inputOffset, next));
            inputOffset = next;
            if (next === compressed.length) controller.close();
          },
        });
        reader = input.pipeThrough(new DecompressionStream("deflate-raw")).getReader();
      } catch {
        fail("当前浏览器不支持 NPZ 所需的解压功能，请使用新版 Chromium 浏览器。");
      }
      // Preallocate only the validated central-directory size. Never collect an
      // unbounded decompressor stream with Response.arrayBuffer().
      result = new Uint8Array(size);
      let offset = 0;
      try {
        for (;;) {
          let chunk;
          try {
            chunk = await reader.read();
          } catch {
            fail(`${key}.npy 解压失败，压缩数据可能已损坏。`);
          }
          if (chunk.done) break;
          if (chunk.value.byteLength > size - offset) fail(`${key}.npy 解压后超过声明大小。`);
          result.set(chunk.value, offset);
          offset += chunk.value.byteLength;
        }
        if (offset !== size) fail(`${key}.npy 的解压大小与 ZIP 目录不一致。`);
      } finally {
        try { await reader.cancel(); } catch { /* The stream may have failed. */ }
        reader.releaseLock();
      }
    }
    if (result.byteLength !== size || crc32(result) !== crc) {
      fail(`${key}.npy 的 ZIP 大小或完整性校验不匹配。`);
    }
    return result;
  }

  function parseNpyHeader(text, key) {
    const invalid = () => fail(`${key}.npy 的 NPY 头部格式无效。`);
    if (text[0] !== "{") invalid();
    // The NPY header is a Python literal. Recognize only the three required
    // fields and their scalar/tuple syntax; don't evaluate text as code.
    const field = /[ \t]*(['"])(descr|fortran_order|shape)\1[ \t]*:[ \t]*(?:(['"])([<>|][fiuU]\d{1,3})\3|(True|False)|(\([ \t]*(?:\d{1,5}[ \t]*,(?:[ \t]*\d{1,5}[ \t]*(?:,[ \t]*\d{1,5}[ \t]*)?,?)?)?[ \t]*\)))[ \t]*/y;
    const header = Object.create(null);
    let at = 1;
    for (let i = 0; i < 3; i++) {
      field.lastIndex = at;
      const match = field.exec(text);
      if (!match || header[match[2]] !== undefined) invalid();
      header[match[2]] = match[4] ?? match[5] ?? match[6];
      at = field.lastIndex;
      if (text[at] === ",") at++;
      else if (i < 2) invalid();
    }
    if (!/^[ \t]*}[ \t]*\n$/.test(text.slice(at))) invalid();
    return header;
  }

  function readNpyHeader(bytes, key) {
    const view = new DataView(bytes.buffer, bytes.byteOffset, bytes.byteLength);
    if (bytes.byteLength < 10 || bytes[0] !== 0x93 || !matchesAscii(bytes, 1, 5, "NUMPY")) {
      fail(`${key}.npy 不是有效的 NPY 数据。`);
    }
    const major = bytes[6];
    const prefix = major === 1 ? 10 : 12;
    if ((major !== 1 && major !== 2 && major !== 3) || bytes[7] !== 0 || bytes.byteLength < prefix) {
      fail(`${key}.npy 的 NPY 版本不受支持。`);
    }
    const length = major === 1 ? view.getUint16(8, true) : view.getUint32(8, true);
    const offset = prefix + length;
    if (length > MAX_HEADER_BYTES || offset > bytes.byteLength) {
      fail(`${key}.npy 的 NPY 头部大小无效。`);
    }
    let text;
    try {
      text = new TextDecoder("utf-8", { fatal: true, ignoreBOM: true }).decode(bytes.subarray(prefix, offset));
    } catch {
      fail(`${key}.npy 的 NPY 头部编码无效。`);
    }
    const header = parseNpyHeader(text, key);
    if (header.fortran_order !== "True" && header.fortran_order !== "False") {
      fail(`${key}.npy 的数组存储顺序无效。`);
    }
    return {
      view, offset, descr: header.descr, fortran: header.fortran_order === "True",
      shape: (header.shape.match(/\d+/g) || []).map(Number),
    };
  }

  function parseDetectionTensor(bytes, key) {
    const { view, offset, descr, fortran, shape } = readNpyHeader(bytes, key);
    const { dtype, columns, bytesPerValue } = TENSORS[key];
    if (descr !== `<${dtype}` && descr !== `>${dtype}`) {
      fail(`${key}.npy 的数据类型必须是 ${dtype === "f4" ? "float32" : "int64"}。`);
    }
    const count = shape[0];
    if (shape.length !== (columns === 9 ? 2 : 1) || (columns === 9 && shape[1] !== 9) ||
        count > MAX_BOXES) {
      fail(`${key}.npy 的数组形状无效，需要 ${columns === 9 ? "(N, 9)" : "(N,)"}，且 N 不超过 10000。`);
    }
    if (offset + count * columns * bytesPerValue !== bytes.byteLength) {
      fail(`${key}.npy 的数据大小与数组形状不匹配。`);
    }
    const littleEndian = descr[0] === "<";
    return {
      count,
      value(row, column = 0) {
        const index = fortran ? column * count + row : row * columns + column;
        const at = offset + index * bytesPerValue;
        return dtype === "f4" ? view.getFloat32(at, littleEndian) : Number(view.getBigInt64(at, littleEndian));
      },
    };
  }

  async function readGrid(bytes, directory, shape) {
    if (!GRID_KEYS.some(key => directory.entries.has(key))) {
      if (!LEGACY_SHAPE.every((dim, axis) => shape[axis] === dim)) {
        fail("非标准网格需要提供坐标元数据。");
      }
      return { lower: [-40, -40, -5], upper: [40, 40, 3], step: [0.4, 0.4, 0.5], frame: "lidar" };
    }

    async function readMetadata(key, expectedShape) {
      const entry = zipEntry(bytes, directory, key, 1024);
      const data = await unzip(entry, key);
      const header = readNpyHeader(data, key);
      if (header.shape.length !== expectedShape.length ||
          !expectedShape.every((dim, axis) => header.shape[axis] === dim)) {
        fail(`${key}.npy 的元数据形状无效。`);
      }
      return header;
    }

    async function readNumbers(key, count) {
      const { view, offset, descr } = await readMetadata(key, count === 1 ? [] : [count]);
      if (!/^[<>]f[48]$/.test(descr)) fail(`${key}.npy 需要浮点数。`);
      const size = Number(descr[2]);
      if (view.byteLength !== offset + count * size) fail(`${key}.npy 的数据长度无效。`);
      const read = size === 4 ? "getFloat32" : "getFloat64";
      const values = Array.from({ length: count }, (_, i) => view[read](offset + i * size, descr[0] === "<"));
      if (!values.every(Number.isFinite)) fail(`${key}.npy 包含非有限数值。`);
      return values;
    }

    async function readStrings(key, count) {
      const { view, offset, descr } = await readMetadata(key, count === 1 ? [] : [count]);
      if (!/^[<>]U\d{1,2}$/.test(descr)) fail(`${key}.npy 需要 Unicode 字符串。`);
      const width = Number(descr.slice(2));
      if (!width || view.byteLength !== offset + 4 * count * width) fail(`${key}.npy 的数据长度无效。`);
      return Array.from({ length: count }, (_, i) => {
        const chars = Array.from({ length: width }, (_, j) => view.getUint32(offset + 4 * (i * width + j), descr[0] === "<"));
        return String.fromCodePoint(...chars).replace(/\0+$/, "");
      });
    }

    const lower = await readNumbers("grid_lower", 3);
    const upper = await readNumbers("grid_upper", 3);
    const [resolution] = await readNumbers("grid_resolution", 1);
    const axes = await readStrings("grid_axes", 3);
    const [frame] = await readStrings("grid_frame", 1);
    if (axes.join(",") !== "X,Y,Z" || !/^[a-zA-Z0-9_]+$/.test(frame)) {
      fail("网格必须按 X、Y、Z 排列并提供坐标系名称。");
    }
    const step = upper.map((value, axis) => (value - lower[axis]) / shape[axis]);
    const tolerance = resolution * 1e-5;
    if (resolution <= 0 || step.some(value => !Number.isFinite(value) || value <= 0 || Math.abs(value - resolution) > tolerance)) {
      fail("网格边界、分辨率与体素数量不一致。");
    }
    return { lower, upper, step, frame };
  }

  function parseOccupancy(bytes, key = OCCUPANCY, numClasses = OCC_CLASSES) {
    const { offset, descr, fortran, shape } = readNpyHeader(bytes, key);
    if (descr !== "|u1" || fortran) {
      fail(`${key}.npy 仅支持按 C 顺序存储的 uint8 数组。`);
    }
    const voxels = shape.reduce((size, dim) => size * dim, 1);
    if (shape.length !== 3 || shape.some(dim => dim < 1 || dim > 512) || voxels > MAX_OCC_VOXELS) {
      fail(`${key}.npy 需要三维网格，每轴至多 512 格，总计至多 200 万个体素。`);
    }
    if (bytes.byteLength !== offset + voxels) {
      fail(`${key}.npy 的数据大小与网格形状不匹配。`);
    }
    const values = bytes.slice(offset);
    const counts = Array(numClasses).fill(0);
    for (const label of values) {
      if (label >= numClasses) fail(`${key}.npy 的值必须介于 0 和 ${numClasses - 1} 之间。`);
      counts[label]++;
    }
    return { shape, values, counts };
  }

  function maskedGrid(grid, values, validMask) {
    const counts = Array(OCC_CLASSES).fill(0);
    for (let i = 0; i < values.length; i++) {
      if (validMask[i]) counts[values[i]]++;
    }
    return { ...grid, values, counts, validMask };
  }

  async function readDetections(bytes, directory) {
    const tensors = {};
    for (const key of KEYS) {
      const { columns, bytesPerValue } = TENSORS[key];
      const entry = zipEntry(bytes, directory, key, MAX_BOXES * columns * bytesPerValue);
      tensors[key] = parseDetectionTensor(await unzip(entry, key), key);
    }
    const { boxes_3d: boxes, scores, labels } = tensors;
    if (boxes.count !== scores.count || boxes.count !== labels.count) {
      fail("检测框、置信度和类别的数量不一致。");
    }
    return Array.from({ length: boxes.count }, (_, id) => {
      const box = Array.from({ length: 9 }, (_, column) => boxes.value(id, column));
      const score = scores.value(id);
      const label = labels.value(id);
      if (!box.every(Number.isFinite) || !Number.isFinite(score) || !Number.isSafeInteger(label)) {
        fail(`第 ${id + 1} 个检测结果含有非有限数值或超出安全整数范围的类别。`);
      }
      return { id, box, score, label };
    });
  }

  async function readPredictions(file) {
    if (!file || typeof file.arrayBuffer !== "function" || !Number.isSafeInteger(file.size) || file.size < 22) {
      fail("请选择有效的 NPZ 预测文件。");
    }
    if (file.size > MAX_ARCHIVE_BYTES) fail("NPZ 预测文件不能超过 32 MiB。");
    let bytes;
    try {
      bytes = new Uint8Array(await file.arrayBuffer());
    } catch {
      fail("无法读取 NPZ 预测文件。");
    }
    if (bytes.byteLength !== file.size) fail("NPZ 预测文件的读取长度不正确。");
    const directory = zipDirectory(bytes);
    const hasDetections = KEYS.some(key => directory.entries.has(key));
    const detections = hasDetections ? await readDetections(bytes, directory) : [];
    let occupancy = null, occupancyError = null;
    if (directory.entries.has(OCCUPANCY)) {
      try {
        const entry = zipEntry(bytes, directory, OCCUPANCY, MAX_OCC_VOXELS);
        const voxels = parseOccupancy(await unzip(entry, OCCUPANCY));
        const grid = await readGrid(bytes, directory, voxels.shape);
        occupancy = { ...voxels, ...grid };
      } catch (error) {
        occupancyError = `无法读取占用网格：${error.message}`;
        if (!hasDetections) fail(occupancyError);
      }
    } else if (!hasDetections) {
      fail("NPZ 中没有检测框或占用网格。");
    }
    let groundTruth = null, supervisedPrediction = null, groundTruthError = null;
    if (occupancy && [GT_OCCUPANCY, GT_VALID_MASK].some(key => directory.entries.has(key))) {
      try {
        const targetEntry = zipEntry(bytes, directory, GT_OCCUPANCY, MAX_OCC_VOXELS);
        const maskEntry = zipEntry(bytes, directory, GT_VALID_MASK, MAX_OCC_VOXELS);
        const target = parseOccupancy(await unzip(targetEntry, GT_OCCUPANCY), GT_OCCUPANCY);
        const mask = parseOccupancy(await unzip(maskEntry, GT_VALID_MASK), GT_VALID_MASK, 2);
        if (!occupancy.shape.every((dim, axis) => target.shape[axis] === dim && mask.shape[axis] === dim)) {
          fail("Ground Truth 和监督掩码必须与预测网格形状一致。");
        }
        groundTruth = maskedGrid(occupancy, target.values, mask.values);
        supervisedPrediction = maskedGrid(occupancy, occupancy.values, mask.values);
      } catch (error) {
        groundTruthError = `无法读取 Ground Truth：${error.message}`;
      }
    }
    return { detections, occupancy, occupancyError, groundTruth, supervisedPrediction, groundTruthError };
  }

  window.BevPredictions = { readPredictions };
})();
