'use strict';

const http = require('node:http');
const {createHash} = require('node:crypto');
const {lstat, readFile, readdir, realpath} = require('node:fs/promises');
const {isIPv4} = require('node:net');
const {networkInterfaces} = require('node:os');
const path = require('node:path');
const {parseArgs} = require('node:util');

const viewerRoot = path.join(__dirname, '..', 'viewer');
const assets = Object.freeze({
  '/': ['index.html', 'text/html'],
  '/index.html': ['index.html', 'text/html'],
  '/viewer.css': ['viewer.css', 'text/css'],
  '/predictions.js': ['predictions.js', 'text/javascript'],
  '/scene.js': ['scene.js', 'text/javascript'],
  '/occupancy.js': ['occupancy.js', 'text/javascript'],
  '/viewer.js': ['viewer.js', 'text/javascript'],
});

const maxResultBytes = 32 * 1024 * 1024;

async function checkResult(root, file) {
  const info = await lstat(file);
  if (!info.isFile() || info.size < 22 || info.size > maxResultBytes) return false;
  // Never read redirected files or files beneath a symbolic link/junction.
  const actual = await realpath(file);
  const relative = path.relative(root, actual);
  return actual === file && relative !== '..' && !relative.startsWith(`..${path.sep}`) && !path.isAbsolute(relative);
}

function resultCatalog(root) {
  let indexed = new Map(), pending;
  async function scan() {
    if (await realpath(root) !== root) throw new Error('The shared results directory has moved.');
    const found = new Map(), stack = [root];
    while (stack.length) {
      const dir = stack.pop();
      if (await realpath(dir) !== dir) continue;
      const entries = await readdir(dir, {withFileTypes: true});
      for (const entry of entries) {
        const file = path.join(dir, entry.name);
        if (entry.isDirectory()) stack.push(file);
        else if (entry.isFile() && entry.name === 'predictions.npz' && await checkResult(root, file)) {
          const label = path.relative(root, file).split(path.sep).join('/');
          const id = createHash('sha256').update(label).digest('hex');
          found.set(id, {id, label, file});
        }
      }
    }
    indexed = found;
    return [...found.values()].sort((a, b) => a.label.localeCompare(b.label))
      .map(({id, label}) => ({id, label}));
  }
  return {
    list() {
      pending ??= scan().finally(() => { pending = undefined; });
      return pending;
    },
    async read(id) {
      const entry = indexed.get(id);
      if (!entry) return null;
      try {
        if (await checkResult(root, entry.file)) return await readFile(entry.file);
      } catch (error) {
        if (error.code !== 'ENOENT' && error.code !== 'ENOTDIR') throw error;
      }
      return null;
    },
  };
}

function send(req, res, data, type) {
  res.writeHead(200, {
    'Content-Type': type,
    'Content-Length': data.length,
    'Cache-Control': 'no-store',
    'X-Content-Type-Options': 'nosniff',
  });
  res.end(req.method === 'HEAD' ? undefined : data);
}

async function serve(req, res, catalog) {
  if (req.method !== 'GET' && req.method !== 'HEAD') {
    res.writeHead(405, {Allow: 'GET, HEAD'}).end();
    return;
  }
  const route = req.url.split('?', 1)[0];
  try {
    if (route === '/api/results') {
      send(req, res, Buffer.from(JSON.stringify(await catalog.list())), 'application/json; charset=utf-8');
      return;
    }
    const result = /^\/api\/results\/([a-f0-9]{64})$/.exec(route);
    if (result) {
      const data = await catalog.read(result[1]);
      if (data) send(req, res, data, 'application/octet-stream');
      else res.writeHead(404).end();
      return;
    }
    if (Object.hasOwn(assets, route)) {
      const [file, type] = assets[route];
      send(req, res, await readFile(path.join(viewerRoot, file)), `${type}; charset=utf-8`);
      return;
    }
    res.writeHead(404).end();
  } catch (error) {
    console.error(`Viewer request failed (${route}): ${error.message}`);
    res.writeHead(500).end();
  }
}

function lanAddresses() {
  const addresses = new Set();
  for (const [name, entries] of Object.entries(networkInterfaces())) {
    if (/^(vEthernet|WSL|Docker|veth|br-)/i.test(name)) continue;
    for (const {address, internal} of entries) {
      if (!internal && /^(10\.|172\.(1[6-9]|2\d|3[01])\.|192\.168\.)/.test(address)) {
        addresses.add(address);
      }
    }
  }
  return addresses;
}

async function main() {
  const {values} = parseArgs({options: {
    host: {type: 'string', default: '0.0.0.0'},
    port: {type: 'string', default: '8765'},
    'results-dir': {type: 'string', default: path.join(viewerRoot, '..', 'outputs')},
    help: {type: 'boolean', short: 'h'},
  }});
  if (values.help) {
    console.log('Usage: serve_bevfusion_viewer [--host IPv4] [--port PORT] [--results-dir DIR]');
    console.log('Defaults: --host 0.0.0.0 --port 8765, sharing predictions.npz under the project outputs directory.');
    console.log('Use --host 127.0.0.1 for local access only.');
    return;
  }
  const host = values.host;
  const port = Number(values.port);
  if (!isIPv4(host)) throw new Error('--host must be an IPv4 address.');
  if (!/^\d+$/.test(values.port) || port < 1 || port > 65535) {
    throw new Error('--port must be between 1 and 65535.');
  }
  const shared = await realpath(path.resolve(values['results-dir']));
  if (!(await lstat(shared)).isDirectory()) throw new Error('--results-dir must be a directory.');
  const catalog = resultCatalog(shared);
  const server = http.createServer((req, res) => serve(req, res, catalog));
  server.on('error', error => {
    if (error.code === 'EADDRINUSE') console.error(`Port ${port} is in use. Choose another with --port.`);
    else console.error(`Could not start Viewer on ${host}:${port}: ${error.message}`);
    process.exitCode = 1;
  });
  server.listen(port, host, () => {
    if (host === '0.0.0.0') {
      console.log(`Local: http://127.0.0.1:${port}/`);
      const addresses = lanAddresses();
      for (const address of addresses) console.log(`LAN:   http://${address}:${port}/`);
      if (!addresses.size) console.log('No private IPv4 interface detected. Check the host LAN address.');
    } else {
      console.log(`Viewer: http://${host}:${port}/`);
    }
    console.log(`Shared predictions.npz: ${shared}`);
    console.log('Anyone who can reach this URL can read the listed predictions. Press Ctrl+C to stop.');
  });
}

main().catch(error => {
  console.error(error.message);
  process.exitCode = 1;
});
