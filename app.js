import { TRACE, DENOISE, DISPLAY, BUILD } from './shaders.js';
import { buildBVH } from './bvh.js';
import { buildScene, parseOBJ } from './scene.js';
import { createEditor } from './editor.js';

const $ = s => document.querySelector(s);
const fmt = n => n.toLocaleString('en-US');
const store = {
  get(k, d) { try { const v = localStorage.getItem('pt.' + k); return v == null ? d : JSON.parse(v); } catch { return d; } },
  set(k, v) { try { localStorage.setItem('pt.' + k, JSON.stringify(v)); } catch { /* storage unavailable */ } },
};

/* ---------- settings & controls ---------- */

const DEFAULTS = {
  scene: 'cornell', placement: 'box', material: 'file', denoise: true, strength: 4, passes: 5,
  bounces: 8, spp: 2, ev: 0, aperture: 0, sky: 0, scale: devicePixelRatio >= 2 ? 0.5 : 1, view: 0, stop: 4096, builder: 'gpu',
};
const S = { ...DEFAULTS, ...store.get('settings', {}) };
if (S.scene === 'upload') S.scene = 'cornell';

const SLIDERS = [
  { id: 'bounces', label: 'Bounces', min: 1, max: 16, step: 1, reset: true },
  { id: 'spp', label: 'Samples per frame', min: 1, max: 16, step: 1 },
  { id: 'ev', label: 'Exposure', min: -3, max: 3, step: 0.1, show: v => (v > 0 ? '+' : '') + v.toFixed(1) + ' EV' },
  { id: 'sky', label: 'Sky light', min: 0, max: 3, step: 0.05, reset: true, show: v => v.toFixed(2) },
  { id: 'aperture', label: 'Aperture', min: 0, max: 0.12, step: 0.005, reset: true, show: v => v ? v.toFixed(3) : 'pinhole' },
  { id: 'strength', label: 'Denoise strength', min: 0.5, max: 12, step: 0.5, show: v => v.toFixed(1) },
  { id: 'passes', label: 'Denoise passes', min: 1, max: 5, step: 1 },
];
$('#sliders').innerHTML = SLIDERS.map(s =>
  `<label class="sl"><span>${s.label}<output id="o-${s.id}"></output></span><input type="range" id="${s.id}" min="${s.min}" max="${s.max}" step="${s.step}"></label>`).join('');

/* ---------- camera ---------- */

let cam = { target: [0, 1, 0], yaw: 0, pitch: 0, dist: 3.85, fov: 40 };
function camBasis() {
  const cp = Math.cos(cam.pitch), t = cam.target;
  const pos = [t[0] + cam.dist * Math.sin(cam.yaw) * cp, t[1] + cam.dist * Math.sin(cam.pitch), t[2] + cam.dist * Math.cos(cam.yaw) * cp];
  const f = [t[0] - pos[0], t[1] - pos[1], t[2] - pos[2]].map(x => x / cam.dist);
  let r = [-f[2], 0, f[0]];
  const rl = Math.hypot(r[0], r[2]) || 1; r = r.map(x => x / rl);
  const u = [r[1] * f[2] - r[2] * f[1], r[2] * f[0] - r[0] * f[2], r[0] * f[1] - r[1] * f[0]];
  return { pos, f, r, u };
}

/* ---------- GPU state ---------- */

const canvas = $('#cv');
const G = { device: null, ctx: null, format: null, ready: false };
const DEFAULT_SRC = { trace: TRACE, build: BUILD, denoise: DENOISE, display: DISPLAY };
const SRC = {};
for (const k in DEFAULT_SRC) SRC[k] = store.get('src2.' + k, DEFAULT_SRC[k]);
let pipes = {}, layouts = {}, sceneBufs = null, sizeBufs = null, bgs = {}, uni = {};
let W = 0, H = 0, frameIdx = 0, inFlight = 0, dirty = true, paused = false, pendingResize = true;
let packed = null, sceneInfo = null, sceneSeed = 1;
let userMesh = null, lastScene = null;
const stats = { frames: 0, t0: performance.now(), rate: 0, gpuMs: 0 };

function msg(html, kind = '') {
  const m = $('#msg');
  if (!html) { m.hidden = true; return; }
  m.hidden = false; m.className = 'msg ' + kind; m.innerHTML = html;
}

async function initGPU() {
  if (!navigator.gpu) throw new Error('nogpu');
  const adapter = await navigator.gpu.requestAdapter({ powerPreference: 'high-performance' });
  if (!adapter) throw new Error('noadapter');
  const L = adapter.limits;
  const device = await adapter.requestDevice({
    requiredLimits: {
      maxStorageBufferBindingSize: L.maxStorageBufferBindingSize,
      maxBufferSize: L.maxBufferSize,
      maxStorageBuffersPerShaderStage: Math.min(L.maxStorageBuffersPerShaderStage, 10),
    },
  });
  G.device = device;
  G.format = navigator.gpu.getPreferredCanvasFormat();
  G.ctx = canvas.getContext('webgpu');
  G.ctx.configure({ device, format: G.format, alphaMode: 'opaque' });
  device.lost.then(info => {
    console.warn('device lost', info.reason, info.message);
    G.ready = false;
    if (info.reason === 'destroyed') return;
    msg(`<b>The GPU device was lost.</b> A shader that never finishes (an endless loop, say) can cause this.<br>${esc(info.message || '')}
      <span class="btns"><button id="re1">Restart</button><button id="re2">Restart with default shaders</button></span>`, 'err');
    $('#re1').onclick = () => restart(false);
    $('#re2').onclick = () => restart(true);
  });

  const B = (binding, type, vis) => ({ binding, visibility: vis, buffer: { type } });
  const C = GPUShaderStage.COMPUTE, F = GPUShaderStage.FRAGMENT;
  const bgl = entries => device.createBindGroupLayout({ entries });
  const lay = {
    trace: bgl([B(0, 'uniform', C), ...[1, 2, 3, 4, 5].map(i => B(i, 'read-only-storage', C)), ...[6, 7, 8].map(i => B(i, 'storage', C))]),
    denoise: bgl([B(0, 'uniform', C), ...[1, 2, 3, 4].map(i => B(i, 'read-only-storage', C)), B(5, 'storage', C)]),
    display: bgl([B(0, 'uniform', F), ...[1, 2, 3, 4].map(i => B(i, 'read-only-storage', F))]),
    build: bgl([{ binding: 0, visibility: C, buffer: { type: 'uniform', hasDynamicOffset: true } }, B(1, 'read-only-storage', C), ...[2, 3, 4, 5, 6].map(i => B(i, 'storage', C))]),
  };
  layouts = {};
  for (const k in lay) layouts[k] = { bgl: lay[k], pl: device.createPipelineLayout({ bindGroupLayouts: [lay[k]] }) };

  const U = size => device.createBuffer({ size, usage: GPUBufferUsage.UNIFORM | GPUBufferUsage.COPY_DST });
  uni = { trace: U(112), display: U(32), denoise: Array.from({ length: 6 }, () => U(32)) };
  sizeBufs = null; sceneBufs = null; pipes = {};
}

async function compile(kind, code) {
  const device = G.device, t0 = performance.now();
  device.pushErrorScope('validation');
  const module = device.createShaderModule({ code, label: kind });
  const info = await module.getCompilationInfo();
  const msgs = info.messages.map(m => ({ type: m.type, line: m.lineNum, col: m.linePos, text: m.message }));
  if (msgs.some(m => m.type === 'error')) { await device.popErrorScope(); return { ok: false, msgs }; }
  let p;
  try {
    const layout = layouts[kind].pl;
    if (kind === 'trace') p = { main: await device.createComputePipelineAsync({ layout, compute: { module, entryPoint: 'main' } }) };
    else if (kind === 'build') {
      const names = ['computeBounds', 'computeMorton', 'sortInit', 'sortGlobal', 'sortMerge', 'makeLeaves', 'makeInternal', 'refit'];
      const list = await Promise.all(names.map(entryPoint => device.createComputePipelineAsync({ layout, compute: { module, entryPoint } })));
      p = Object.fromEntries(names.map((nm, i) => [nm, list[i]]));
    } else if (kind === 'denoise') {
      const [prep, atrous] = await Promise.all(['prep', 'atrous'].map(entryPoint => device.createComputePipelineAsync({ layout, compute: { module, entryPoint } })));
      p = { prep, atrous };
    } else {
      p = { render: await device.createRenderPipelineAsync({
        layout, vertex: { module, entryPoint: 'vs' },
        fragment: { module, entryPoint: 'fs', targets: [{ format: G.format }] }, primitive: { topology: 'triangle-list' },
      }) };
    }
  } catch (e) {
    await device.popErrorScope();
    return { ok: false, msgs: [...msgs, { type: 'error', line: 0, col: 0, text: e.message }] };
  }
  const err = await device.popErrorScope();
  if (err) return { ok: false, msgs: [...msgs, { type: 'error', line: 0, col: 0, text: err.message }] };
  return { ok: true, msgs, p, ms: performance.now() - t0 };
}

/* ---------- scene upload ---------- */

function packScene(sc, builder) {
  const n = sc.mat.length;
  let bvh = null, buildMs = 0;
  if (builder === 'cpu') {
    const t0 = performance.now();
    bvh = buildBVH(sc.pos);
    buildMs = performance.now() - t0;
  }
  const order = bvh ? bvh.order : null;
  const tris = new Float32Array(n * 12), triU = new Uint32Array(tris.buffer), norms = new Float32Array(n * 12);
  const lights = [];
  let lightArea = 0;
  const P = sc.pos, N = sc.nrm;
  for (let k = 0; k < n; k++) {
    const i = order ? order[k] : k, p = i * 9, o = k * 12;
    const e1 = [P[p + 3] - P[p], P[p + 4] - P[p + 1], P[p + 5] - P[p + 2]];
    const e2 = [P[p + 6] - P[p], P[p + 7] - P[p + 1], P[p + 8] - P[p + 2]];
    tris[o] = P[p]; tris[o + 1] = P[p + 1]; tris[o + 2] = P[p + 2]; triU[o + 3] = sc.mat[i];
    tris.set(e1, o + 4); tris.set(e2, o + 8);
    for (let v = 0; v < 3; v++) { norms[o + v * 4] = N[p + v * 3]; norms[o + v * 4 + 1] = N[p + v * 3 + 1]; norms[o + v * 4 + 2] = N[p + v * 3 + 2]; }
    const e = sc.materials[sc.mat[i]].emit;
    if (e && Math.max(...e) > 0) {
      const cx = e1[1] * e2[2] - e1[2] * e2[1], cy = e1[2] * e2[0] - e1[0] * e2[2], cz = e1[0] * e2[1] - e1[1] * e2[0];
      const area = 0.5 * Math.hypot(cx, cy, cz);
      if (area > 0) { lightArea += area; lights.push([k, area, lightArea]); }
    }
  }
  const lightBuf = new ArrayBuffer(Math.max(1, lights.length) * 16), lf = new Float32Array(lightBuf), lu = new Uint32Array(lightBuf);
  lights.forEach(([k, a, c], j) => { lu[j * 4] = k; lf[j * 4 + 1] = a; lf[j * 4 + 2] = c; });
  const mats = new Float32Array(sc.materials.length * 12);
  sc.materials.forEach((m, j) => {
    const e = m.emit || [0, 0, 0];
    mats.set([...m.albedo, m.kind || 0, ...e, m.rough || 0, m.ior || 1.5, 0, 0, 0], j * 12);
  });
  return {
    nodes: bvh && bvh.nodes, tris, norms, mats, lights: new Uint8Array(lightBuf),
    lightCount: lights.length, lightArea, triCount: n,
    info: bvh ? { tris: n, nodes: bvh.nodeCount, depth: bvh.maxDepth, ms: buildMs, where: 'cpu' }
      : { tris: n, nodes: 2 * n - 1, ms: null, where: 'gpu' },
  };
}

function uploadScene() {
  const device = G.device;
  if (!packed.nodes && !pipes.build) packed = packScene(lastScene, 'cpu'); // no working build shader
  if (sceneBufs) Object.values(sceneBufs).forEach(b => b.destroy());
  const max = device.limits.maxStorageBufferBindingSize;
  if (packed.tris.byteLength > max) throw new Error(`This model needs ${(packed.tris.byteLength / 2 ** 20).toFixed(0)} MB of triangle data; this GPU allows ${(max / 2 ** 20).toFixed(0)} MB per buffer.`);
  const mk = data => {
    const b = device.createBuffer({ size: Math.max(16, Math.ceil(data.byteLength / 4) * 4), usage: GPUBufferUsage.STORAGE | GPUBufferUsage.COPY_DST });
    device.queue.writeBuffer(b, 0, data);
    return b;
  };
  const nodes = packed.nodes ? mk(packed.nodes)
    : device.createBuffer({ size: (2 * packed.triCount - 1) * 32, usage: GPUBufferUsage.STORAGE | GPUBufferUsage.COPY_SRC });
  sceneBufs = { nodes, tris: mk(packed.tris), norms: mk(packed.norms), mats: mk(packed.mats), lights: mk(packed.lights) };
  if (!packed.nodes) gpuBuild();
  makeBindGroups();
}

// Linear BVH built entirely on the GPU: bounds, Morton codes, bitonic sort,
// parallel hierarchy construction (Karras 2012), then bottom-up refit.
// Submitted ahead of the first trace on the same queue, so no wait is needed.
function gpuBuild() {
  const device = G.device, p = pipes.build, n = packed.triCount;
  const n2 = Math.max(512, 2 ** Math.ceil(Math.log2(n)));
  const nodeCount = 2 * n - 1;
  const SB = GPUBufferUsage.STORAGE;
  const tmp = {
    box: device.createBuffer({ size: 32, usage: SB | GPUBufferUsage.COPY_DST }),
    keys: device.createBuffer({ size: n2 * 4, usage: SB }),
    vals: device.createBuffer({ size: n2 * 4, usage: SB }),
    ready: device.createBuffer({ size: nodeCount * 4, usage: SB }),
  };
  device.queue.writeBuffer(tmp.box, 0, new Uint32Array([~0, ~0, ~0, 0, 0, 0, 0, 0]));

  // One 256-byte slot of parameters per dispatch, chosen by dynamic offset.
  const steps = [];
  const add = (pipe, groups, k = 0, j = 0, level = 0) => steps.push({ pipe, groups, k, j, level });
  const per = count => Math.ceil(count / 256);
  add('computeBounds', per(n));
  add('computeMorton', per(n2));
  add('sortInit', n2 / 512);
  for (let k = 1024; k <= n2; k *= 2) {
    for (let j = k / 2; j >= 512; j /= 2) add('sortGlobal', n2 / 512, k, j);
    add('sortMerge', n2 / 512, k);
  }
  add('makeLeaves', per(n));
  if (n > 1) {
    add('makeInternal', per(n - 1));
    for (let level = 1; level <= 66; level++) add('refit', per(n - 1), 0, 0, level);
  }
  const params = new Uint32Array(steps.length * 64);
  steps.forEach((s, i) => params.set([n, n2, s.k, s.j, s.level], i * 64));
  const ubuf = device.createBuffer({ size: params.byteLength, usage: GPUBufferUsage.UNIFORM | GPUBufferUsage.COPY_DST });
  device.queue.writeBuffer(ubuf, 0, params);
  const bg = device.createBindGroup({
    layout: layouts.build.bgl,
    entries: [{ binding: 0, resource: { buffer: ubuf, size: 32 } }, ...[sceneBufs.tris, tmp.box, tmp.keys, tmp.vals, sceneBufs.nodes, tmp.ready]
      .map((buffer, i) => ({ binding: i + 1, resource: { buffer } }))],
  });

  const t0 = performance.now();
  const enc = device.createCommandEncoder({ label: 'bvh build' });
  const pass = enc.beginComputePass();
  steps.forEach((s, i) => {
    pass.setPipeline(p[s.pipe]);
    pass.setBindGroup(0, bg, [i * 256]);
    pass.dispatchWorkgroups(s.groups);
  });
  pass.end();
  device.queue.submit([enc.finish()]);
  const info = packed.info;
  info.ms = null; info.dispatches = steps.length;
  device.queue.onSubmittedWorkDone().then(() => {
    info.ms = performance.now() - t0;
    [ubuf, ...Object.values(tmp)].forEach(b => b.destroy());
  });
}

function makeSizeBuffers() {
  const device = G.device;
  if (sizeBufs) Object.values(sizeBufs).forEach(b => b.destroy());
  const size = Math.max(16, W * H * 16);
  const mk = () => device.createBuffer({ size, usage: GPUBufferUsage.STORAGE });
  sizeBufs = { accum: mk(), gA: mk(), gN: mk(), ping: mk(), pong: mk() };
  makeBindGroups();
}

function makeBindGroups() {
  if (!sceneBufs || !sizeBufs) return;
  const device = G.device, s = sizeBufs, sc = sceneBufs;
  const bg = (kind, list) => device.createBindGroup({ layout: layouts[kind].bgl, entries: list.map((buffer, binding) => ({ binding, resource: { buffer } })) });
  bgs.trace = bg('trace', [uni.trace, sc.nodes, sc.tris, sc.norms, sc.mats, sc.lights, s.accum, s.gA, s.gN]);
  bgs.prep = bg('denoise', [uni.denoise[0], s.accum, s.gA, s.gN, s.pong, s.ping]);
  bgs.atrous = [0, 1, 2, 3, 4].map(i => bg('denoise', [uni.denoise[i + 1], s.accum, s.gA, s.gN, i % 2 ? s.pong : s.ping, i % 2 ? s.ping : s.pong]));
  bgs.display = [s.ping, s.pong].map(d => bg('display', [uni.display, s.accum, s.gA, s.gN, d]));
  reset();
}

function reset() { frameIdx = 0; dirty = true; sceneSeed = 1; }

/* ---------- frame loop ---------- */

const tw = new Float32Array(28), twu = new Uint32Array(tw.buffer);
function writeTrace() {
  const { pos, f, r, u } = camBasis();
  tw.set(pos, 0); twu[3] = frameIdx;
  tw.set(f, 4); twu[7] = S.spp;
  tw.set(r, 8); twu[11] = S.bounces;
  tw.set(u, 12); twu[15] = packed.lightCount;
  twu[16] = W; twu[17] = H; twu[18] = packed.triCount; twu[19] = S.view === 4 ? 1 : 0;
  tw[20] = tw[21] = tw[22] = S.sky; tw[23] = packed.lightArea;
  tw[24] = Math.tan(cam.fov * Math.PI / 360); tw[25] = S.aperture; tw[26] = cam.dist; twu[27] = sceneSeed;
  G.device.queue.writeBuffer(uni.trace, 0, tw);
}

const dw = new Float32Array(8), dwu = new Uint32Array(dw.buffer);
function writeDenoise() {
  const spp = frameIdx * S.spp;
  for (let i = 0; i < 6; i++) {
    dwu[0] = W; dwu[1] = H; dwu[2] = i ? 1 << (i - 1) : 1; dw[3] = spp;
    dw[4] = S.strength; dw[5] = 64; dw[6] = 0.03; dw[7] = 0;
    G.device.queue.writeBuffer(uni.denoise[i], 0, dw);
  }
}

function writeDisplay() {
  dwu[0] = W; dwu[1] = H; dwu[2] = 0; dwu[3] = 0;
  dw[4] = 2 ** S.ev; dwu[5] = S.view; dwu[6] = S.denoise && pipes.denoise && S.view !== 4 ? 1 : 0; dw[7] = frameIdx * S.spp;
  G.device.queue.writeBuffer(uni.display, 0, dw);
}

function resize() {
  const rect = $('#view').getBoundingClientRect();
  const w = Math.max(8, Math.round(rect.width * devicePixelRatio * S.scale));
  const h = Math.max(8, Math.round(rect.height * devicePixelRatio * S.scale));
  pendingResize = false;
  if (w === W && h === H && sizeBufs) return;
  W = canvas.width = w; H = canvas.height = h;
  makeSizeBuffers();
}

function tick() {
  requestAnimationFrame(tick);
  if (!G.ready || !pipes.trace || !pipes.display || !sceneBufs) return;
  if (pendingResize) resize();
  const device = G.device;
  const enc = device.createCommandEncoder();
  const target = S.stop > 0 ? Math.ceil(S.stop / S.spp) : Infinity;
  let traced = false;
  if (!paused && frameIdx < target && inFlight < 2) {
    writeTrace();
    const p = enc.beginComputePass();
    p.setPipeline(pipes.trace.main); p.setBindGroup(0, bgs.trace);
    p.dispatchWorkgroups(Math.ceil(W / 8), Math.ceil(H / 8)); p.end();
    frameIdx++; traced = true;
  }
  if (!traced && !dirty) return;
  let final = 0;
  if (S.denoise && pipes.denoise && S.view !== 4) {
    writeDenoise();
    const p = enc.beginComputePass();
    const gx = Math.ceil(W / 8), gy = Math.ceil(H / 8);
    p.setPipeline(pipes.denoise.prep); p.setBindGroup(0, bgs.prep); p.dispatchWorkgroups(gx, gy);
    p.setPipeline(pipes.denoise.atrous);
    for (let i = 0; i < S.passes; i++) { p.setBindGroup(0, bgs.atrous[i]); p.dispatchWorkgroups(gx, gy); }
    p.end();
    final = S.passes % 2;
  }
  writeDisplay();
  const rp = enc.beginRenderPass({ colorAttachments: [{ view: G.ctx.getCurrentTexture().createView(), loadOp: 'clear', storeOp: 'store', clearValue: [0, 0, 0, 1] }] });
  rp.setPipeline(pipes.display.render); rp.setBindGroup(0, bgs.display[final]); rp.draw(3); rp.end();
  device.queue.submit([enc.finish()]);
  dirty = false;
  if (traced) {
    inFlight++;
    const t0 = performance.now(), px = W * H * S.spp;
    device.queue.onSubmittedWorkDone().then(() => {
      inFlight--; stats.frames += px; stats.gpuMs = performance.now() - t0;
    }).catch(() => { inFlight = 0; });
  }
}

/* ---------- HUD ---------- */

function hud() {
  const now = performance.now(), dt = (now - stats.t0) / 1000;
  if (dt > 0.5) { stats.rate = stats.frames / dt; stats.frames = 0; stats.t0 = now; }
  const spp = frameIdx * S.spp, done = S.stop > 0 && spp >= S.stop;
  $('#spp').textContent = fmt(spp);
  $('#prog i').style.width = S.stop > 0 ? Math.min(100, spp / S.stop * 100) + '%' : '0%';
  $('#spp-note').textContent = paused ? 'paused' : done ? 'converged' : 'samples per pixel';
  const i = sceneInfo;
  $('#stats').textContent = !i ? '' : [
    paused || done ? 'idle' : `${(stats.rate / 1e6).toFixed(1)} M samples/s`, `${fmt(W)} × ${fmt(H)}`,
    `${fmt(i.tris)} triangles`,
    i.where === 'gpu'
      ? `LBVH ${fmt(i.nodes)} nodes built on the GPU in ${i.ms == null ? '…' : i.ms.toFixed(0) + ' ms'} (${i.dispatches} dispatches)`
      : `SAH BVH ${fmt(i.nodes)} nodes, depth ${i.depth}, built on the CPU in ${i.ms.toFixed(0)} ms`,
  ].join('  ·  ');
}
setInterval(hud, 250);

/* ---------- scenes ---------- */

let lastKind = null;
async function loadScene(keepCamera = false) {
  const kind = S.scene;
  if (kind === 'upload' && !userMesh) return;
  const n = kind === 'upload' ? userMesh.mat.length : 0;
  if (n > 50000) { msg(`Preparing ${fmt(n)} triangles…`); await new Promise(r => setTimeout(r, 30)); }
  try {
    const { scene, camera, sky } = buildScene(kind, { placement: S.placement, override: S.material, mesh: userMesh });
    lastScene = scene;
    packed = packScene(scene, S.builder);
    sceneInfo = packed.info;
    if (!keepCamera || lastKind !== kind) {
      cam = camera;
      S.sky = sky; syncControls();
    }
    lastKind = kind;
    if (G.device) uploadScene();
    msg('');
  } catch (e) {
    msg(`<b>Could not load that scene.</b> ${esc(e.message)}`, 'err');
  }
  document.body.dataset.mesh = kind === 'knot' || kind === 'upload' ? '1' : '';
  reset();
}

async function readFiles(files) {
  const list = [...files];
  const obj = list.find(f => /\.obj$/i.test(f.name)), mtl = list.find(f => /\.mtl$/i.test(f.name));
  if (!obj) { msg('<b>No .obj file found.</b> Choose an .obj, optionally with its .mtl.', 'err'); return; }
  msg(`Reading ${esc(obj.name)}…`);
  try {
    const [text, mtext] = await Promise.all([obj.text(), mtl ? mtl.text() : null]);
    userMesh = parseOBJ(text, mtext, obj.name.replace(/\.obj$/i, ''));
    const opt = $('#scene option[value=upload]');
    opt.disabled = false; opt.textContent = userMesh.name;
    S.scene = 'upload'; $('#scene').value = 'upload';
    if (!mtl && S.material === 'file') S.material = 'clay';
    syncControls();
    await loadScene();
  } catch (e) {
    msg(`<b>Could not read ${esc(obj.name)}.</b> ${esc(e.message)}`, 'err');
  }
}

/* ---------- controls ---------- */

function fill(el) { el.style.setProperty('--p', ((el.value - el.min) / (el.max - el.min) * 100) + '%'); }
function save() { const { scene, ...rest } = S; store.set('settings', { ...rest, scene: scene === 'upload' ? 'cornell' : scene }); }
function syncControls() {
  for (const s of SLIDERS) { $('#' + s.id).value = S[s.id]; $('#o-' + s.id).textContent = s.show ? s.show(+S[s.id]) : S[s.id]; fill($('#' + s.id)); }
  $('#scene').value = S.scene; $('#placement').value = S.placement; $('#material').value = S.material;
  $('#dn').checked = S.denoise; $('#builder').value = S.builder; $('#view-mode').value = S.view; $('#stop').value = S.stop; $('#scale').value = S.scale;
  $('#pause').textContent = paused ? 'Resume' : 'Pause';
  document.body.classList.toggle('nodn', !S.denoise);
}
for (const s of SLIDERS) {
  $('#' + s.id).addEventListener('input', e => {
    S[s.id] = +e.target.value;
    $('#o-' + s.id).textContent = s.show ? s.show(S[s.id]) : S[s.id];
    fill(e.target);
    if (s.reset) reset(); else dirty = true;
    save();
  });
}
$('#scene').onchange = e => { S.scene = e.target.value; save(); loadScene(); };
$('#placement').onchange = e => { S.placement = e.target.value; save(); lastKind = null; loadScene(); };
$('#material').onchange = e => { S.material = e.target.value; save(); loadScene(true); };
$('#dn').onchange = e => { S.denoise = e.target.checked; syncControls(); save(); dirty = true; };
$('#view-mode').onchange = e => { const was = S.view; S.view = +e.target.value; save(); if (was === 4 || S.view === 4) reset(); else dirty = true; };
$('#stop').onchange = e => { S.stop = +e.target.value; save(); };
$('#builder').onchange = e => { S.builder = e.target.value; save(); loadScene(true); };
$('#scale').onchange = e => { S.scale = +e.target.value; save(); pendingResize = true; };
$('#pause').onclick = () => { paused = !paused; syncControls(); };
$('#reset').onclick = () => reset();
$('#file').onchange = e => { if (e.target.files.length) readFiles(e.target.files); e.target.value = ''; };

const view = $('#view');
new ResizeObserver(() => { pendingResize = true; }).observe(view);
view.addEventListener('dragover', e => { e.preventDefault(); view.classList.add('drag'); });
view.addEventListener('dragleave', () => view.classList.remove('drag'));
view.addEventListener('drop', e => { e.preventDefault(); view.classList.remove('drag'); readFiles(e.dataTransfer.files); });

// Orbit (drag), pan (shift/right drag, two fingers), dolly (wheel, pinch).
const ptrs = new Map();
let pinch = 0;
canvas.addEventListener('contextmenu', e => e.preventDefault());
canvas.addEventListener('pointerdown', e => { canvas.setPointerCapture(e.pointerId); ptrs.set(e.pointerId, { x: e.clientX, y: e.clientY, b: e.button, shift: e.shiftKey }); pinch = 0; });
canvas.addEventListener('pointerup', e => { ptrs.delete(e.pointerId); pinch = 0; });
canvas.addEventListener('pointercancel', e => { ptrs.delete(e.pointerId); pinch = 0; });
canvas.addEventListener('pointermove', e => {
  const p = ptrs.get(e.pointerId);
  if (!p) return;
  const dx = e.clientX - p.x, dy = e.clientY - p.y;
  p.x = e.clientX; p.y = e.clientY;
  if (ptrs.size === 2) {
    const [a, b] = [...ptrs.values()], d = Math.hypot(a.x - b.x, a.y - b.y);
    if (pinch) cam.dist = Math.min(40, Math.max(0.3, cam.dist * pinch / d));
    pinch = d;
    pan(dx / 2, dy / 2);
  } else if (p.b === 2 || p.b === 1 || p.shift || e.shiftKey) pan(dx, dy);
  else {
    cam.yaw -= dx * 0.006;
    cam.pitch = Math.min(1.5, Math.max(-1.5, cam.pitch + dy * 0.006));
  }
  reset();
});
function pan(dx, dy) {
  const { r, u } = camBasis(), k = cam.dist * 0.0018;
  for (let i = 0; i < 3; i++) cam.target[i] += (-r[i] * dx + u[i] * dy) * k;
}
canvas.addEventListener('wheel', e => {
  e.preventDefault();
  cam.dist = Math.min(40, Math.max(0.3, cam.dist * Math.exp(e.deltaY * 0.001)));
  reset();
}, { passive: false });
canvas.addEventListener('dblclick', () => { lastKind = null; loadScene(); });

/* ---------- shader editor ---------- */

const ed = createEditor($('#editor'));
const TABS = [['trace', 'Tracer'], ['build', 'BVH build'], ['denoise', 'Denoiser'], ['display', 'Display']];
window.__pt = () => ({ frameIdx, inFlight, W, H, ready: G.ready, info: sceneInfo });
window.__ptNodes = async () => {
  const d = G.device, src = sceneBufs.nodes, b = d.createBuffer({ size: src.size, usage: GPUBufferUsage.MAP_READ | GPUBufferUsage.COPY_DST });
  const e = d.createCommandEncoder(); e.copyBufferToBuffer(src, 0, b, 0, src.size); d.queue.submit([e.finish()]);
  await b.mapAsync(GPUMapMode.READ); const out = Array.from(new Uint32Array(b.getMappedRange().slice(0))); b.destroy();
  const tris = packed.tris; return { words: out, n: packed.triCount, tris: Array.from(tris) };
};
let tab = 'trace', timer = 0, revertStash = null;
const status = { trace: null, build: null, denoise: null, display: null };
$('#tabs').innerHTML = TABS.map(([k, l]) => `<button role="tab" id="tab-${k}" data-k="${k}">${l}<i></i></button>`).join('');
$('#tabs').onclick = e => { const b = e.target.closest('button'); if (b) showTab(b.dataset.k); };
$('#live').checked = store.get('live', true);
$('#live').onchange = e => store.set('live', e.target.checked);

function showTab(k) {
  tab = k;
  for (const [key] of TABS) $('#tab-' + key).setAttribute('aria-selected', key === k);
  ed.value = SRC[k];
  revertStash = null;
  renderStatus();
}
ed.onInput(() => {
  SRC[tab] = ed.value;
  store.set('src2.' + tab, ed.value);
  clearTimeout(timer);
  if ($('#live').checked) timer = setTimeout(() => run(tab), 650);
  $('#st').innerHTML = '<span class="dot"></span>Edited';
});
ed.onRun(() => run(tab));
$('#run').onclick = () => run(tab);
$('#revert').onclick = () => {
  if (SRC[tab] === DEFAULT_SRC[tab]) return;
  revertStash = SRC[tab];
  SRC[tab] = DEFAULT_SRC[tab]; store.set('src2.' + tab, SRC[tab]); ed.value = SRC[tab];
  run(tab, true);
};

async function run(kind, reverted = false) {
  if (!G.device) return;
  const code = SRC[kind];
  const r = await compile(kind, code);
  if (SRC[kind] !== code) return;
  status[kind] = { ...r, reverted };
  if (r.ok) {
    pipes[kind] = r.p;
    if (kind === 'trace') reset();
    else if (kind === 'build') { if (sceneBufs && packed && !packed.nodes) { gpuBuild(); reset(); } }
    else dirty = true;
  }
  if (kind === tab) renderStatus();
  for (const [k] of TABS) $('#tab-' + k).classList.toggle('bad', !!status[k] && !status[k].ok);
}

function renderStatus() {
  const s = status[tab];
  const errs = s ? s.msgs.filter(m => m.type !== 'info') : [];
  ed.setErrors(errs.filter(m => m.type === 'error' && m.line).map(m => m.line));
  let head;
  if (!s) head = '<span class="dot"></span>Not compiled yet';
  else if (s.ok) head = `<span class="dot ok"></span>Compiled in ${s.ms.toFixed(0)} ms${tab === 'trace' ? ', accumulation restarted' : tab === 'build' ? (S.builder === 'gpu' ? ', BVH rebuilt' : '; switch the BVH setting to GPU to use it') : ''}`;
  else { const n = errs.filter(m => m.type === 'error').length || 1; head = `<span class="dot bad"></span>${n} error${n === 1 ? '' : 's'}; the last working version keeps running`; }
  if (s && s.reverted && revertStash) head += ' · <button class="link" id="undo-rev">Undo revert</button>';
  $('#st').innerHTML = head;
  $('#errs').innerHTML = errs.map((m, i) =>
    `<li><button class="link ${m.type}" data-i="${i}">${m.line ? `Line ${m.line}:${m.col}` : 'Pipeline'}</button> ${esc(m.text)}</li>`).join('');
  $('#errs').onclick = e => { const b = e.target.closest('button'); if (b) { const m = errs[+b.dataset.i]; if (m.line) ed.goto(m.line, m.col); } };
  const u = $('#undo-rev');
  if (u) u.onclick = () => { SRC[tab] = revertStash; store.set('src2.' + tab, revertStash); revertStash = null; ed.value = SRC[tab]; run(tab); };
}

function esc(s) { return String(s).replace(/[&<>"']/g, c => ({ '&': '&amp;', '<': '&lt;', '>': '&gt;', '"': '&quot;', "'": '&#39;' })[c]); }

/* ---------- boot ---------- */

async function compileAll(useDefaults) {
  for (const [k] of TABS) {
    if (useDefaults) { SRC[k] = DEFAULT_SRC[k]; store.set('src2.' + k, SRC[k]); }
    await run(k);
    if (!pipes[k]) { // a broken saved shader must not leave the renderer dark
      const r = await compile(k, DEFAULT_SRC[k]);
      if (r.ok) pipes[k] = r.p;
    }
  }
  if (useDefaults) ed.value = SRC[tab];
}

async function restart(useDefaults) {
  msg('Restarting the GPU device…');
  try {
    await initGPU();
    await compileAll(useDefaults);
    uploadScene();
    pendingResize = true; W = H = 0;
    G.ready = true;
    msg('');
  } catch (e) { msg(`<b>Restart failed.</b> ${esc(e.message)}`, 'err'); }
}

async function boot() {
  syncControls();
  showTab('trace');
  await loadScene();
  try {
    await initGPU();
  } catch (e) {
    msg(`<b>WebGPU is not available in this browser.</b> This path tracer needs WebGPU: Chrome or Edge 113+, Safari 26+, or Firefox 141+ on Windows. On Linux, Chrome needs WebGPU enabled in chrome://flags.`, 'err');
    $('#st').innerHTML = '<span class="dot bad"></span>No WebGPU device, so shaders cannot be compiled here';
    return;
  }
  await compileAll(false);
  uploadScene();
  G.ready = true;
  requestAnimationFrame(tick);
}
boot();
