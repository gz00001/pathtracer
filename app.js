import { TRACE, DENOISE, DISPLAY, BUILD } from './shaders.js';
import { buildBVH } from './bvh.js';
import { buildScene, parseOBJ, concreteTextures } from './scene.js';
import { loadGLTFFiles, loadGLTFUrl } from './gltf.js';
import { parseHDR, sunSky, envCDF, envHalf, fetchAsset } from './env.js';
import { createEditor } from './editor.js';

const $ = s => document.querySelector(s);
const fmt = n => n.toLocaleString('en-US');
const store = {
  get(k, d) { try { const v = localStorage.getItem('pt.' + k); return v == null ? d : JSON.parse(v); } catch { return d; } },
  set(k, v) { try { localStorage.setItem('pt.' + k, JSON.stringify(v)); } catch { /* storage unavailable */ } },
};
// Drop what earlier versions saved under keys this one no longer reads.
try {
  for (const k of Object.keys(localStorage)) if (/^pt\.(settings2?|src2?\..*)$/.test(k)) localStorage.removeItem(k);
} catch { /* storage unavailable */ }

/* ---------- settings & controls ---------- */

const ENVS = {
  none: { label: 'None' },
  sunsky: { label: 'Sun and sky' },
  bridge: { label: 'Canal bridge, Venice', url: 'assets/hdri/san_giuseppe_bridge_2k.hdr' },
  venice: { label: 'Venice sunset', url: 'assets/hdri/venice_sunset_1k.hdr' },
  spruit: { label: 'Misty sunrise', url: 'assets/hdri/spruit_sunrise_1k.hdr' },
  quarry: { label: 'Quarry at noon', url: 'assets/hdri/quarry_01_1k.hdr' },
  upload: { label: 'Your .hdr' },
};
const TONES = { agx: 0, aces: 1, neutral: 2, linear: 3 };

const DEFAULTS = {
  scene: 'helmet', placement: 'open', material: 'file', denoise: true, strength: 4, passes: 5,
  bounces: 12, spp: 2, ev: 0, aperture: 0.012, scale: devicePixelRatio >= 2 ? 0.5 : 1, view: 0, stop: 4096, builder: 'gpu',
  env: 'bridge', envScale: 1, envRot: 230, sun: 35, tone: 'agx', clamp: 100, bloom: 0.3,
};
const saved = store.get('settings3', null);
const S = { ...DEFAULTS, ...(saved || {}) };
if (S.scene === 'upload') S.scene = DEFAULTS.scene;
if (!ENVS[S.env] || S.env === 'upload') S.env = DEFAULTS.env;

const SLIDERS = [
  { id: 'bounces', label: 'Bounces', min: 1, max: 32, step: 1, reset: true },
  { id: 'spp', label: 'Samples per frame', min: 1, max: 16, step: 1 },
  { id: 'ev', label: 'Exposure', min: -4, max: 4, step: 0.1, show: v => (v > 0 ? '+' : '') + v.toFixed(1) + ' EV' },
  { id: 'envScale', label: 'Environment light', min: 0, max: 4, step: 0.05, reset: true, show: v => v.toFixed(2) + '×' },
  { id: 'envRot', label: 'Turn environment', min: 0, max: 360, step: 1, reset: true, show: v => v + '°' },
  { id: 'sun', label: 'Sun height', min: 1, max: 89, step: 1, show: v => v + '°', cls: 'sunonly', change: () => applyEnv() },
  { id: 'aperture', label: 'Aperture', min: 0, max: 0.12, step: 0.002, reset: true, show: v => v ? v.toFixed(3) : 'pinhole' },
  { id: 'bloom', label: 'Bloom', min: 0, max: 1, step: 0.05, show: v => v ? v.toFixed(2) : 'off' },
  { id: 'strength', label: 'Denoise strength', min: 0.5, max: 12, step: 0.5, show: v => v.toFixed(1), cls: 'dnonly' },
  { id: 'passes', label: 'Denoise passes', min: 1, max: 5, step: 1, cls: 'dnonly' },
];
$('#sliders').innerHTML = SLIDERS.map(s =>
  `<label class="sl ${s.cls || ''}"><span>${s.label}<output id="o-${s.id}"></output></span><input type="range" id="${s.id}" min="${s.min}" max="${s.max}" step="${s.step}"></label>`).join('');
$('#env').innerHTML = Object.entries(ENVS).map(([k, e]) => `<option value="${k}"${k === 'upload' ? ' disabled' : ''}>${e.label}</option>`).join('');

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
for (const k in DEFAULT_SRC) SRC[k] = store.get('src3.' + k, DEFAULT_SRC[k]);
let pipes = {}, layouts = {}, sceneBufs = null, sizeBufs = null, envBufs = null, bgs = {}, uni = {}, samplers = null;
let W = 0, H = 0, frameIdx = 0, inFlight = 0, dirty = true, paused = false, pendingResize = true, wantSave = false;
let packed = null, sceneInfo = null, sceneSeed = 1;
let userMesh = null, userEnv = null, lastScene = null, envData = null;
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
      maxTextureArrayLayers: L.maxTextureArrayLayers,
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
    trace: bgl([B(0, 'uniform', C), ...[1, 2, 3, 4, 5, 6].map(i => B(i, 'read-only-storage', C)), B(7, 'storage', C),
      { binding: 8, visibility: C, texture: { sampleType: 'float', viewDimension: '2d-array' } },
      { binding: 9, visibility: C, sampler: { type: 'filtering' } },
      { binding: 10, visibility: C, texture: { sampleType: 'float' } },
      { binding: 11, visibility: C, sampler: { type: 'filtering' } }]),
    denoise: bgl([B(0, 'uniform', C), B(1, 'read-only-storage', C), B(2, 'read-only-storage', C), B(3, 'storage', C)]),
    display: bgl([B(0, 'uniform', F), ...[1, 2, 3].map(i => B(i, 'read-only-storage', F))]),
    build: bgl([{ binding: 0, visibility: C, buffer: { type: 'uniform', hasDynamicOffset: true } }, B(1, 'read-only-storage', C), ...[2, 3, 4, 5, 6].map(i => B(i, 'storage', C))]),
  };
  layouts = {};
  for (const k in lay) layouts[k] = { bgl: lay[k], pl: device.createPipelineLayout({ bindGroupLayouts: [lay[k]] }) };

  const U = size => device.createBuffer({ size, usage: GPUBufferUsage.UNIFORM | GPUBufferUsage.COPY_DST });
  uni = { trace: U(128), display: U(48), denoise: Array.from({ length: 6 }, () => U(32)), bloom: Array.from({ length: 7 }, () => U(32)) };
  samplers = {
    tex: device.createSampler({ magFilter: 'linear', minFilter: 'linear', addressModeU: 'repeat', addressModeV: 'repeat' }),
    env: device.createSampler({ magFilter: 'linear', minFilter: 'linear', addressModeU: 'repeat', addressModeV: 'clamp-to-edge' }),
  };
  sizeBufs = null; sceneBufs = null; envBufs = null; pipes = {};
}

const ENTRY = {
  trace: ['main'],
  build: ['computeBounds', 'computeMorton', 'sortInit', 'sortGlobal', 'sortMerge', 'makeLeaves', 'makeInternal', 'refit'],
  denoise: ['prep', 'atrous', 'bloomPrep', 'bloomBlur'],
};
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
    if (ENTRY[kind]) {
      const list = await Promise.all(ENTRY[kind].map(entryPoint => device.createComputePipelineAsync({ layout, compute: { module, entryPoint } })));
      p = Object.fromEntries(ENTRY[kind].map((nm, i) => [nm, list[i]]));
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

/* ---------- scene packing ---------- */

const NONE = 0xffffffff;
const lumOf = c => c[0] * 0.2126 + c[1] * 0.7152 + c[2] * 0.0722;
const f32v = new Float32Array(2), i16v = new Int16Array(f32v.buffer, 0, 2), u32v = new Uint32Array(f32v.buffer, 0, 1);
function oct(x, y, z) { // octahedral unit vector, packed like WGSL's pack2x16snorm
  const s = Math.abs(x) + Math.abs(y) + Math.abs(z);
  if (!(s > 0)) return oct(0, 0, 1);
  let u = x / s, v = y / s;
  if (z < 0) { const ou = (1 - Math.abs(v)) * (u >= 0 ? 1 : -1), ov = (1 - Math.abs(u)) * (v >= 0 ? 1 : -1); u = ou; v = ov; }
  i16v[0] = Math.round(Math.max(-1, Math.min(1, u)) * 32767);
  i16v[1] = Math.round(Math.max(-1, Math.min(1, v)) * 32767);
  return u32v[0];
}

function packScene(sc, builder) {
  const n = sc.mat.length;
  let bvh = null, buildMs = 0;
  if (builder === 'cpu') {
    const t0 = performance.now();
    bvh = buildBVH(sc.pos);
    buildMs = performance.now() - t0;
  }
  const order = bvh ? bvh.order : null;
  const tris = new Float32Array(n * 12), triU = new Uint32Array(tris.buffer);
  const attrs = new Uint32Array(n * 12), attrF = new Float32Array(attrs.buffer);
  const lights = [];
  let lightTotal = 0;
  const P = sc.pos, N = sc.nrm, UV = sc.uv;
  const emitLum = sc.materials.map(m => (m.emit ? lumOf(m.emit) : 0));
  for (let k = 0; k < n; k++) {
    const i = order ? order[k] : k, p = i * 9, o = k * 12, t = i * 6;
    const e1 = [P[p + 3] - P[p], P[p + 4] - P[p + 1], P[p + 5] - P[p + 2]];
    const e2 = [P[p + 6] - P[p], P[p + 7] - P[p + 1], P[p + 8] - P[p + 2]];
    tris[o] = P[p]; tris[o + 1] = P[p + 1]; tris[o + 2] = P[p + 2]; triU[o + 3] = sc.mat[i];
    tris.set(e1, o + 4); tris.set(e2, o + 8);
    for (let v = 0; v < 3; v++) attrs[o + v] = oct(N[p + v * 3], N[p + v * 3 + 1], N[p + v * 3 + 2]);
    // Tangent from the UV layout; the sign says which way the texture's "up" runs.
    const du1 = UV[t + 2] - UV[t], dv1 = UV[t + 3] - UV[t + 1], du2 = UV[t + 4] - UV[t], dv2 = UV[t + 5] - UV[t + 1];
    const nx = N[p] + N[p + 3] + N[p + 6], ny = N[p + 1] + N[p + 4] + N[p + 7], nz = N[p + 2] + N[p + 5] + N[p + 8];
    const r = du1 * dv2 - du2 * dv1;
    let T = [1, 0, 0], sign = 1;
    if (Math.abs(r) > 1e-20) {
      T = [(e1[0] * dv2 - e2[0] * dv1) / r, (e1[1] * dv2 - e2[1] * dv1) / r, (e1[2] * dv2 - e2[2] * dv1) / r];
      const Bv = [(e2[0] * du1 - e1[0] * du2) / r, (e2[1] * du1 - e1[1] * du2) / r, (e2[2] * du1 - e1[2] * du2) / r];
      const c = [ny * T[2] - nz * T[1], nz * T[0] - nx * T[2], nx * T[1] - ny * T[0]];
      sign = c[0] * Bv[0] + c[1] * Bv[1] + c[2] * Bv[2] > 0 ? -1 : 1; // glTF's texture "up" is -v
    }
    if (!(Math.hypot(...T) > 1e-12)) T = Math.abs(nx) < 0.9 * Math.hypot(nx, ny, nz) ? [1, 0, 0] : [0, 1, 0];
    attrs[o + 3] = oct(T[0], T[1], T[2]);
    attrF[o + 4] = UV[t]; attrF[o + 5] = UV[t + 1]; attrF[o + 6] = UV[t + 2]; attrF[o + 7] = UV[t + 3];
    attrF[o + 8] = UV[t + 4]; attrF[o + 9] = UV[t + 5]; attrF[o + 10] = sign;
    const el = emitLum[sc.mat[i]];
    if (el > 0) {
      const cx = e1[1] * e2[2] - e1[2] * e2[1], cy = e1[2] * e2[0] - e1[0] * e2[2], cz = e1[0] * e2[1] - e1[1] * e2[0];
      const area = 0.5 * Math.hypot(cx, cy, cz);
      if (area > 0) { lightTotal += area * el; lights.push([k, area, lightTotal]); }
    }
  }
  const lightBuf = new ArrayBuffer(Math.max(1, lights.length) * 16), lf = new Float32Array(lightBuf), lu = new Uint32Array(lightBuf);
  lights.forEach(([k, a, c], j) => { lu[j * 4] = k; lf[j * 4 + 1] = a; lf[j * 4 + 2] = c; });
  const mats = new Float32Array(sc.materials.length * 24), matU = new Uint32Array(mats.buffer);
  let hasAlpha = false;
  sc.materials.forEach((m, j) => {
    const o = j * 24, t = m.tex;
    mats.set([...m.albedo, m.alpha], o);
    mats.set([...m.emit, m.normalScale], o + 4);
    mats.set([m.metal, m.rough, m.trans, m.ior], o + 8);
    mats.set([m.spec, m.alphaMode, m.thin, 0], o + 12);
    mats.set([...m.attColor, m.attDist], o + 16);
    [t.base, t.mr, t.normal, t.emit].forEach((v, s) => { matU[o + 20 + s] = v >= 0 ? v : NONE; });
    if (m.alphaMode >= 0) hasAlpha = true;
  });
  return {
    nodes: bvh && bvh.nodes, tris, attrs, mats, lights: new Uint8Array(lightBuf),
    lightCount: lights.length, lightTotal, triCount: n, textures: sc.textures, hasAlpha, layers: null, layerSize: 1,
    info: bvh ? { tris: n, nodes: bvh.nodeCount, depth: bvh.maxDepth, ms: buildMs, where: 'cpu' }
      : { tris: n, nodes: 2 * n - 1, ms: null, where: 'gpu' },
  };
}

// All textures go into one array of square layers, resized to a common size
// that keeps the whole array within a memory budget.
async function prepareTextures(pk) {
  const list = pk.textures || [];
  if (!list.length) { pk.layers = []; pk.layerSize = 1; return; }
  const maxDim = G.device ? G.device.limits.maxTextureDimension2D : 8192;
  const biggest = Math.max(...list.map(b => Math.max(b.width, b.height)));
  let size = Math.min(2048, maxDim, 2 ** Math.ceil(Math.log2(Math.max(biggest, 4))));
  while (size > 256 && list.length * size * size * 4 > 192 * 2 ** 20) size /= 2;
  pk.layerSize = size;
  pk.layers = await Promise.all(list.map(b => (b.width === size && b.height === size ? b
    : createImageBitmap(b, { resizeWidth: size, resizeHeight: size, resizeQuality: 'high', premultiplyAlpha: 'none', colorSpaceConversion: 'none' }))));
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
  const layers = packed.layers || [], size = packed.layerSize || 1;
  const texture = device.createTexture({
    size: [size, size, Math.max(1, layers.length)], format: 'rgba8unorm',
    usage: GPUTextureUsage.TEXTURE_BINDING | GPUTextureUsage.COPY_DST | GPUTextureUsage.RENDER_ATTACHMENT,
  });
  if (!layers.length) device.queue.writeTexture({ texture }, new Uint8Array([255, 255, 255, 255]), { bytesPerRow: 4 }, [1, 1, 1]);
  layers.forEach((bmp, z) => device.queue.copyExternalImageToTexture({ source: bmp }, { texture, origin: [0, 0, z] }, [size, size]));
  sceneBufs = { nodes, tris: mk(packed.tris), attrs: mk(packed.attrs), mats: mk(packed.mats), lights: mk(packed.lights), texture };
  if (!packed.nodes) gpuBuild();
  makeBindGroups();
}

/* ---------- environment ---------- */

const envCache = new Map();
let envToken = 0, envOn = false, envMeta = { w: 1, h: 1, scale: 1 };
async function loadEnvData(key) {
  if (key === 'none') return null;
  if (key === 'upload') return userEnv;
  if (key === 'sunsky') return sunSky(S.sun);
  if (!envCache.has(key)) {
    envCache.set(key, (async () => {
      return parseHDR(await fetchAsset(ENVS[key].url));
    })());
  }
  try { return await envCache.get(key); } catch (e) { envCache.delete(key); throw e; }
}
async function applyEnv() {
  const token = ++envToken;
  const slow = setTimeout(() => msg('Loading the lighting…'), 150);
  try {
    const data = await loadEnvData(S.env);
    if (token !== envToken) return;
    if (data && !data.cdf) { data.cdf = envCDF(data); Object.assign(data, envHalf(data)); }
    envData = data;
    if (G.device) { uploadEnv(); makeBindGroups(); }
    msg('');
  } catch (e) {
    if (token === envToken) msg(`<b>Could not load that lighting.</b> ${esc(e.message)}`, 'err');
  } finally { clearTimeout(slow); }
  document.body.dataset.env = S.env;
}
function uploadEnv() {
  const device = G.device;
  if (envBufs) { envBufs.tex.destroy(); envBufs.cdf.destroy(); }
  const d = envData;
  const w = d ? d.width : 1, h = d ? d.height : 1;
  const tex = device.createTexture({ size: [w, h], format: 'rgba16float', usage: GPUTextureUsage.TEXTURE_BINDING | GPUTextureUsage.COPY_DST });
  device.queue.writeTexture({ texture: tex }, d ? d.half : new Uint16Array(4), { bytesPerRow: w * 8 }, [w, h]);
  const cdfData = d ? d.cdf : new Float32Array([1, 1]);
  const cdf = device.createBuffer({ size: cdfData.byteLength, usage: GPUBufferUsage.STORAGE | GPUBufferUsage.COPY_DST });
  device.queue.writeBuffer(cdf, 0, cdfData);
  envBufs = { tex, cdf };
  envOn = !!d; envMeta = { w, h, scale: d ? d.scale : 1 };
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
  const mk = size => device.createBuffer({ size: Math.max(16, size), usage: GPUBufferUsage.STORAGE });
  const half = Math.ceil(W / 2) * Math.ceil(H / 2) * 16;
  sizeBufs = { film: mk(W * H * 48), ping: mk(W * H * 16), pong: mk(W * H * 16), glowA: mk(half), glowB: mk(half) };
  makeBindGroups();
}

function makeBindGroups() {
  if (!sceneBufs || !sizeBufs || !envBufs) return;
  const device = G.device, s = sizeBufs, sc = sceneBufs;
  const res = r => (r instanceof GPUBuffer ? { buffer: r } : r);
  const bg = (kind, list) => device.createBindGroup({ layout: layouts[kind].bgl, entries: list.map((r, binding) => ({ binding, resource: res(r) })) });
  bgs.trace = bg('trace', [uni.trace, sc.nodes, sc.tris, sc.attrs, sc.mats, sc.lights, envBufs.cdf, s.film,
    sc.texture.createView({ dimension: '2d-array' }), samplers.tex, envBufs.tex.createView(), samplers.env]);
  bgs.prep = bg('denoise', [uni.denoise[0], s.film, s.pong, s.ping]);
  bgs.atrous = [0, 1, 2, 3, 4].map(i => bg('denoise', [uni.denoise[i + 1], s.film, i % 2 ? s.pong : s.ping, i % 2 ? s.ping : s.pong]));
  bgs.bloomPrep = [s.ping, s.pong].map(d => bg('denoise', [uni.bloom[0], s.film, d, s.glowA]));
  bgs.bloomBlur = [0, 1, 2, 3, 4, 5].map(i => bg('denoise', [uni.bloom[i + 1], s.film, i % 2 ? s.glowB : s.glowA, i % 2 ? s.glowA : s.glowB]));
  bgs.display = [s.ping, s.pong].map(d => bg('display', [uni.display, s.film, d, s.glowA]));
  reset();
}

function reset() { frameIdx = 0; dirty = true; sceneSeed = 1; }

/* ---------- frame loop ---------- */

const tw = new Float32Array(32), twu = new Uint32Array(tw.buffer);
function writeTrace() {
  const { pos, f, r, u } = camBasis();
  const envProb = envOn ? (packed.lightCount ? 0.5 : 1) : 0;
  const rot = S.envRot * Math.PI / 180;
  tw.set(pos, 0); twu[3] = frameIdx;
  tw.set(f, 4); twu[7] = S.spp;
  tw.set(r, 8); twu[11] = S.bounces;
  tw.set(u, 12); twu[15] = packed.lightCount;
  twu[16] = W; twu[17] = H; twu[18] = packed.triCount;
  twu[19] = (S.view === 4 ? 1 : 0) | (envOn ? 2 : 0) | (packed.hasAlpha ? 4 : 0);
  tw[20] = Math.cos(rot); tw[21] = Math.sin(rot); tw[22] = packed.lightTotal; tw[23] = envProb;
  tw[24] = Math.tan(cam.fov * Math.PI / 360); tw[25] = S.aperture; tw[26] = cam.dist; twu[27] = sceneSeed;
  twu[28] = envMeta.w; twu[29] = envMeta.h; tw[30] = envMeta.scale * S.envScale; tw[31] = S.clamp;
  G.device.queue.writeBuffer(uni.trace, 0, tw);
}

const dw = new Float32Array(8), dwu = new Uint32Array(dw.buffer);
function writeDenoise() {
  const spp = frameIdx * S.spp;
  for (let i = 0; i < 6; i++) {
    dwu[0] = W; dwu[1] = H; dwu[2] = i ? 1 << (i - 1) : 1; dw[3] = spp;
    dw[4] = S.strength; dw[5] = 64; dw[6] = 0.03; dwu[7] = 0;
    G.device.queue.writeBuffer(uni.denoise[i], 0, dw);
  }
}
function writeBloom(denoised) {
  for (let i = 0; i < 7; i++) {
    dwu[0] = W; dwu[1] = H; dwu[2] = i ? 1 << (i - 1) : 1; dw[3] = 0;
    dw[4] = 0; dw[5] = 0; dw[6] = 0; dwu[7] = denoised ? 1 : 0;
    G.device.queue.writeBuffer(uni.bloom[i], 0, dw);
  }
}

const pw = new Float32Array(12), pwu = new Uint32Array(pw.buffer);
function writeDisplay(denoised, bloom) {
  pwu[0] = W; pwu[1] = H; pwu[2] = Math.ceil(W / 2); pwu[3] = Math.ceil(H / 2);
  pw[4] = 2 ** S.ev; pwu[5] = S.view; pwu[6] = denoised ? 1 : 0; pw[7] = frameIdx * S.spp;
  pwu[8] = TONES[S.tone] ?? 0; pw[9] = bloom ? S.bloom * 0.12 : 0;
  G.device.queue.writeBuffer(uni.display, 0, pw);
}

function resize() {
  const rect = $('#view').getBoundingClientRect();
  let w = Math.max(8, Math.round(rect.width * devicePixelRatio * S.scale));
  let h = Math.max(8, Math.round(rect.height * devicePixelRatio * S.scale));
  const max = G.device.limits.maxStorageBufferBindingSize;
  while (w * h * 48 > max) { w = Math.floor(w * 0.9); h = Math.floor(h * 0.9); }
  pendingResize = false;
  if (w === W && h === H && sizeBufs) return;
  W = canvas.width = w; H = canvas.height = h;
  makeSizeBuffers();
}

function tick() {
  requestAnimationFrame(tick);
  if (!G.ready || !pipes.trace || !pipes.display || !sceneBufs || !envBufs) return;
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
  const gx = Math.ceil(W / 8), gy = Math.ceil(H / 8);
  const denoised = !!(S.denoise && pipes.denoise && S.view !== 4);
  if (denoised) {
    writeDenoise();
    const p = enc.beginComputePass();
    p.setPipeline(pipes.denoise.prep); p.setBindGroup(0, bgs.prep); p.dispatchWorkgroups(gx, gy);
    p.setPipeline(pipes.denoise.atrous);
    for (let i = 0; i < S.passes; i++) { p.setBindGroup(0, bgs.atrous[i]); p.dispatchWorkgroups(gx, gy); }
    p.end();
    final = S.passes % 2;
  }
  const bloom = !!(S.bloom > 0 && pipes.denoise && S.view === 0);
  if (bloom) {
    writeBloom(denoised);
    const hx = Math.ceil(Math.ceil(W / 2) / 8), hy = Math.ceil(Math.ceil(H / 2) / 8);
    const p = enc.beginComputePass();
    p.setPipeline(pipes.denoise.bloomPrep); p.setBindGroup(0, bgs.bloomPrep[final]); p.dispatchWorkgroups(hx, hy);
    p.setPipeline(pipes.denoise.bloomBlur);
    for (let i = 0; i < 6; i++) { p.setBindGroup(0, bgs.bloomBlur[i]); p.dispatchWorkgroups(hx, hy); }
    p.end();
  }
  writeDisplay(denoised, bloom);
  const rp = enc.beginRenderPass({ colorAttachments: [{ view: G.ctx.getCurrentTexture().createView(), loadOp: 'clear', storeOp: 'store', clearValue: [0, 0, 0, 1] }] });
  rp.setPipeline(pipes.display.render); rp.setBindGroup(0, bgs.display[final]); rp.draw(3); rp.end();
  device.queue.submit([enc.finish()]);
  dirty = false;
  if (wantSave) { wantSave = false; savePNG(); }
  if (traced) {
    inFlight++;
    const t0 = performance.now(), px = W * H * S.spp;
    device.queue.onSubmittedWorkDone().then(() => {
      inFlight--; stats.frames += px; stats.gpuMs = performance.now() - t0;
    }).catch(() => { inFlight = 0; });
  }
}

// The canvas can only be read in the task that drew it, so tick() calls this.
function savePNG() {
  const name = `pathtracer-${S.scene}-${frameIdx * S.spp}spp.png`;
  canvas.toBlob(blob => {
    if (!blob) { msg('<b>Could not save the image.</b>', 'err'); return; }
    const a = document.createElement('a');
    a.href = URL.createObjectURL(blob);
    a.download = name;
    a.click();
    setTimeout(() => URL.revokeObjectURL(a.href), 10000);
  }, 'image/png');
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

let lastKind = null, loadToken = 0, groundPromise = null, helmetPromise = null;
const ground = () => (groundPromise ||= concreteTextures().catch(() => null));
const helmet = () => {
  helmetPromise ||= loadGLTFUrl('assets/flight-helmet.glb', 'Flight Helmet');
  return helmetPromise.catch(e => { helmetPromise = null; throw e; });
};

async function loadScene(keepCamera = false, keepLight = false) {
  const kind = S.scene;
  if (kind === 'upload' && !userMesh) return;
  const token = ++loadToken;
  const n = kind === 'upload' ? userMesh.mat.length : 0;
  const slow = setTimeout(() => msg(kind === 'helmet' ? 'Loading the Flight Helmet…' : `Preparing ${n ? fmt(n) + ' triangles' : 'the scene'}…`), 150);
  try {
    const [gr, hm] = await Promise.all([ground(), kind === 'helmet' ? helmet() : null]);
    if (token !== loadToken) return;
    const { scene, camera, look } = buildScene(kind, { placement: S.placement, override: S.material, mesh: userMesh, helmet: hm, ground: gr });
    lastScene = scene;
    const pk = packScene(scene, S.builder);
    await prepareTextures(pk);
    if (token !== loadToken) return;
    packed = pk;
    sceneInfo = packed.info;
    let envChange = false;
    if (!keepCamera || lastKind !== kind) {
      cam = camera;
      // A scene brings its own lighting, except on the first load when the visitor's saved choice wins.
      if (lastKind !== null || !saved) {
        // A .hdr that arrived together with the model stays on.
        if (!keepLight) { envChange = S.env !== look.env || !envBufs; S.env = look.env; S.envRot = look.rot; }
        S.aperture = look.aperture;
        syncControls(); save();
      }
    }
    lastKind = kind;
    if (envChange || !envData && S.env !== 'none') await applyEnv();
    if (token !== loadToken) return;
    if (G.device) uploadScene();
    msg('');
  } catch (e) {
    if (token === loadToken) msg(`<b>Could not load that scene.</b> ${esc(e.message)}`, 'err');
  } finally { clearTimeout(slow); }
  document.body.dataset.mesh = kind === 'knot' || kind === 'upload' ? '1' : '';
  reset();
}

async function readFiles(files) {
  const list = [...files];
  const byName = new Map(list.map(f => [f.name.toLowerCase(), f]));
  const hdr = list.find(f => /\.hdr$/i.test(f.name));
  const gl = list.find(f => /\.(glb|gltf)$/i.test(f.name));
  const obj = list.find(f => /\.obj$/i.test(f.name)), mtl = list.find(f => /\.mtl$/i.test(f.name));
  if (!hdr && !gl && !obj) { msg('<b>Nothing to open.</b> Choose a .glb or .gltf (with its files), an .obj (with its .mtl and textures), or an .hdr environment.', 'err'); return; }
  if (hdr) {
    msg(`Reading ${esc(hdr.name)}…`);
    try {
      userEnv = parseHDR(await hdr.arrayBuffer());
      userEnv.name = hdr.name;
      const opt = $('#env option[value=upload]');
      opt.disabled = false; opt.textContent = hdr.name.replace(/\.hdr$/i, '');
      S.env = 'upload'; syncControls();
      await applyEnv();
    } catch (e) { msg(`<b>Could not read ${esc(hdr.name)}.</b> ${esc(e.message)}`, 'err'); return; }
  }
  const main = gl || obj;
  if (!main) return;
  msg(`Reading ${esc(main.name)}…`);
  try {
    if (gl) {
      userMesh = await loadGLTFFiles(gl, byName);
      if (S.material !== 'file') S.material = 'file';
      S.placement = 'open';
    } else {
      const [text, mtext] = await Promise.all([obj.text(), mtl ? mtl.text() : null]);
      userMesh = parseOBJ(text, mtext, obj.name.replace(/\.obj$/i, ''));
      // Colour textures named by the .mtl, when they were uploaded too.
      for (const m of userMesh.materials) {
        const f = m.texName && byName.get(m.texName.split(/[\\/]/).pop().toLowerCase());
        if (!f) continue;
        try {
          userMesh.textures.push(await createImageBitmap(f, { premultiplyAlpha: 'none', colorSpaceConversion: 'none' }));
          m.tex = { base: userMesh.textures.length - 1 };
        } catch { /* unreadable image: keep the flat colour */ }
      }
      if (!mtl && S.material === 'file') S.material = 'clay';
    }
    const opt = $('#scene option[value=upload]');
    opt.disabled = false; opt.textContent = userMesh.name;
    S.scene = 'upload';
    syncControls();
    await loadScene(false, !!hdr);
    if (userMesh.warnings && userMesh.warnings.length) msg(`Loaded, but ${esc(userMesh.warnings.join('; '))}.`);
  } catch (e) {
    msg(`<b>Could not read ${esc(main.name)}.</b> ${esc(e.message)}`, 'err');
  }
}

/* ---------- controls ---------- */

function fill(el) { el.style.setProperty('--p', ((el.value - el.min) / (el.max - el.min) * 100) + '%'); }
function save() {
  const { scene, env, ...rest } = S;
  store.set('settings3', { ...rest, scene: scene === 'upload' ? DEFAULTS.scene : scene, env: env === 'upload' ? DEFAULTS.env : env });
}
function syncControls() {
  for (const s of SLIDERS) { $('#' + s.id).value = S[s.id]; $('#o-' + s.id).textContent = s.show ? s.show(+S[s.id]) : S[s.id]; fill($('#' + s.id)); }
  $('#scene').value = S.scene; $('#placement').value = S.placement; $('#material').value = S.material;
  $('#dn').checked = S.denoise; $('#builder').value = S.builder; $('#view-mode').value = S.view; $('#stop').value = S.stop; $('#scale').value = S.scale;
  $('#env').value = S.env; $('#tone').value = S.tone; $('#clamp').value = S.clamp;
  $('#pause').textContent = paused ? 'Resume' : 'Pause';
  document.body.classList.toggle('nodn', !S.denoise);
  document.body.dataset.env = S.env;
}
for (const s of SLIDERS) {
  const el = $('#' + s.id);
  el.addEventListener('input', e => {
    S[s.id] = +e.target.value;
    $('#o-' + s.id).textContent = s.show ? s.show(S[s.id]) : S[s.id];
    fill(e.target);
    if (s.reset) reset(); else dirty = true;
    save();
  });
  if (s.change) el.addEventListener('change', s.change);
}
$('#scene').onchange = e => { S.scene = e.target.value; save(); loadScene(); };
$('#placement').onchange = e => { S.placement = e.target.value; save(); lastKind = null; loadScene(); };
$('#material').onchange = e => { S.material = e.target.value; save(); loadScene(true); };
$('#env').onchange = e => { S.env = e.target.value; save(); applyEnv(); };
$('#tone').onchange = e => { S.tone = e.target.value; save(); dirty = true; };
$('#clamp').onchange = e => { S.clamp = +e.target.value; save(); reset(); };
$('#dn').onchange = e => { S.denoise = e.target.checked; syncControls(); save(); dirty = true; };
$('#view-mode').onchange = e => { const was = S.view; S.view = +e.target.value; save(); if (was === 4 || S.view === 4) reset(); else dirty = true; };
$('#stop').onchange = e => { S.stop = +e.target.value; save(); };
$('#builder').onchange = e => { S.builder = e.target.value; save(); loadScene(true); };
$('#scale').onchange = e => { S.scale = +e.target.value; save(); pendingResize = true; };
$('#pause').onclick = () => { paused = !paused; syncControls(); };
$('#reset').onclick = () => reset();
$('#save').onclick = () => { wantSave = true; dirty = true; };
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
const TABS = [['trace', 'Tracer'], ['build', 'BVH build'], ['denoise', 'Post'], ['display', 'Display']];
window.__pt = () => ({ frameIdx, inFlight, W, H, ready: G.ready, info: sceneInfo, env: S.env, envOn, envMeta, layers: packed && packed.layers ? packed.layers.length : 0, layerSize: packed && packed.layerSize });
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
  store.set('src3.' + tab, ed.value);
  clearTimeout(timer);
  if ($('#live').checked) timer = setTimeout(() => run(tab), 650);
  $('#st').innerHTML = '<span class="dot"></span>Edited';
});
ed.onRun(() => run(tab));
$('#run').onclick = () => run(tab);
$('#revert').onclick = () => {
  if (SRC[tab] === DEFAULT_SRC[tab]) return;
  revertStash = SRC[tab];
  SRC[tab] = DEFAULT_SRC[tab]; store.set('src3.' + tab, SRC[tab]); ed.value = SRC[tab];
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
  if (u) u.onclick = () => { SRC[tab] = revertStash; store.set('src3.' + tab, revertStash); revertStash = null; ed.value = SRC[tab]; run(tab); };
}

function esc(s) { return String(s).replace(/[&<>"']/g, c => ({ '&': '&amp;', '<': '&lt;', '>': '&gt;', '"': '&quot;', "'": '&#39;' })[c]); }

/* ---------- boot ---------- */

async function compileAll(useDefaults) {
  for (const [k] of TABS) {
    if (useDefaults) { SRC[k] = DEFAULT_SRC[k]; store.set('src3.' + k, SRC[k]); }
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
    uploadEnv();
    uploadScene();
    pendingResize = true; W = H = 0;
    G.ready = true;
    msg('');
  } catch (e) { msg(`<b>Restart failed.</b> ${esc(e.message)}`, 'err'); }
}

async function boot() {
  syncControls();
  showTab('trace');
  try {
    await initGPU();
  } catch (e) {
    msg(`<b>WebGPU is not available in this browser.</b> This path tracer needs WebGPU: Chrome or Edge 113+, Safari 26+, or Firefox 141+ on Windows. On Linux, Chrome needs WebGPU enabled in chrome://flags.`, 'err');
    $('#st').innerHTML = '<span class="dot bad"></span>No WebGPU device, so shaders cannot be compiled here';
    return;
  }
  await compileAll(false);
  uploadEnv();
  await loadScene();
  G.ready = true;
  requestAnimationFrame(tick);
}
boot();
