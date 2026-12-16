// Scene construction: Cornell boxes, a material study, a generated torus knot,
// the Flight Helmet, and OBJ/MTL import. Every scene ends up as a triangle soup:
// pos (9 floats/tri), nrm (9 floats/tri), uv (6 floats/tri), mat (one index/tri),
// a material list and a list of textures (ImageBitmaps).
//
// Materials use glTF's metallic-roughness parameters:
//   albedo, alpha, metal, rough, trans (transmission), ior, spec (specular weight),
//   emit, normalScale, alphaMode (-1 opaque, 0..1 cutoff, 2 blend), thin,
//   attColor / attDist (absorption inside glass), tex { base, mr, normal, emit }.

const sub = (a, b) => [a[0] - b[0], a[1] - b[1], a[2] - b[2]];
const cross = (a, b) => [a[1] * b[2] - a[2] * b[1], a[2] * b[0] - a[0] * b[2], a[0] * b[1] - a[1] * b[0]];
const dot = (a, b) => a[0] * b[0] + a[1] * b[1] + a[2] * b[2];
const norm = a => { const l = Math.hypot(a[0], a[1], a[2]) || 1; return [a[0] / l, a[1] / l, a[2] / l]; };

export const MATERIALS = {
  clay: { albedo: [0.8, 0.76, 0.7], rough: 0.65 },
  gold: { albedo: [1.0, 0.766, 0.336], metal: 1, rough: 0.3 },
  copper: { albedo: [0.955, 0.638, 0.538], metal: 1, rough: 0.45 },
  mirror: { albedo: [0.97, 0.97, 0.97], metal: 1, rough: 0 },
  glass: { albedo: [1, 1, 1], trans: 1, rough: 0, ior: 1.5, thin: 0 },
};

const NO_TEX = { base: -1, mr: -1, normal: -1, emit: -1 };

class Builder {
  constructor() { this.P = []; this.N = []; this.T = []; this.M = []; this.mats = []; this.textures = []; this.mesh = null; }
  mat(m) {
    this.mats.push({
      albedo: [0.8, 0.8, 0.8], alpha: 1, metal: 0, rough: 1, trans: 0, ior: 1.5, spec: 1, emit: [0, 0, 0],
      normalScale: 1, alphaMode: -1, thin: 0, attColor: [1, 1, 1], attDist: 0, ...m, tex: { ...NO_TEX, ...(m.tex || {}) },
    });
    return this.mats.length - 1;
  }
  texture(bitmap) { this.textures.push(bitmap); return this.textures.length - 1; }
  tri(a, b, c, na, nb, nc, m, orient, uv = [0, 0, 0, 0, 0, 0]) {
    if (orient && dot(cross(sub(b, a), sub(c, a)), orient) < 0) { [b, c] = [c, b]; [nb, nc] = [nc, nb]; uv = [uv[0], uv[1], uv[4], uv[5], uv[2], uv[3]]; }
    this.P.push(...a, ...b, ...c); this.N.push(...na, ...nb, ...nc); this.T.push(...uv); this.M.push(m);
  }
  quad(a, b, c, d, n, m, uvs) {
    const u = uvs || [0, 0, 0, 0, 0, 0, 0, 0];
    this.tri(a, b, c, n, n, n, m, n, [u[0], u[1], u[2], u[3], u[4], u[5]]);
    this.tri(a, c, d, n, n, n, m, n, [u[0], u[1], u[4], u[5], u[6], u[7]]);
  }
  finish() {
    const k = this.M.length, mk = this.mesh ? this.mesh.mat.length : 0;
    const pos = new Float32Array((k + mk) * 9), nrm = new Float32Array((k + mk) * 9), uv = new Float32Array((k + mk) * 6), mat = new Uint32Array(k + mk);
    pos.set(this.P); nrm.set(this.N); uv.set(this.T); mat.set(this.M);
    if (this.mesh) { pos.set(this.mesh.pos, k * 9); nrm.set(this.mesh.nrm, k * 9); uv.set(this.mesh.uv, k * 6); mat.set(this.mesh.mat, k); }
    return { pos, nrm, uv, mat, materials: this.mats, textures: this.textures };
  }
}

function cornellShell(B) {
  const wall = { rough: 1, spec: 0 }; // pure Lambert, as in the original box
  const white = B.mat({ ...wall, albedo: [0.73, 0.73, 0.73] });
  const red = B.mat({ ...wall, albedo: [0.65, 0.05, 0.05] });
  const green = B.mat({ ...wall, albedo: [0.12, 0.45, 0.15] });
  const light = B.mat({ ...wall, albedo: [0.78, 0.78, 0.78], emit: [17, 12, 4] });
  B.quad([-1, 0, -1], [1, 0, -1], [1, 0, 1], [-1, 0, 1], [0, 1, 0], white);
  B.quad([-1, 2, -1], [1, 2, -1], [1, 2, 1], [-1, 2, 1], [0, -1, 0], white);
  B.quad([-1, 0, -1], [1, 0, -1], [1, 2, -1], [-1, 2, -1], [0, 0, 1], white);
  B.quad([-1, 0, -1], [-1, 0, 1], [-1, 2, 1], [-1, 2, -1], [1, 0, 0], red);
  B.quad([1, 0, -1], [1, 0, 1], [1, 2, 1], [1, 2, -1], [-1, 0, 0], green);
  B.quad([-0.25, 1.995, -0.2], [0.25, 1.995, -0.2], [0.25, 1.995, 0.2], [-0.25, 1.995, 0.2], [0, -1, 0], light);
  return white;
}

// A floor of polished concrete, textured when the generated textures are ready.
function floor(B, ground, size = 30) {
  const tex = ground ? { base: B.texture(ground.base), mr: B.texture(ground.mr), normal: B.texture(ground.normal) } : {};
  const m = B.mat({ albedo: ground ? [1, 1, 1] : [0.4, 0.39, 0.37], rough: ground ? 1 : 0.5, normalScale: 0.6, tex });
  const s = size, k = 0.4; // texture repeats every 2.5 units
  B.quad([-s, 0, -s], [s, 0, -s], [s, 0, s], [-s, 0, s], [0, 1, 0], m, [-s * k, -s * k, s * k, -s * k, s * k, s * k, -s * k, s * k]);
}

function box(B, cx, cz, w, h, d, ang, m) {
  const c = Math.cos(ang), s = Math.sin(ang), X = w / 2, Z = d / 2;
  const R = (x, y, z) => [cx + c * x + s * z, y, cz - s * x + c * z];
  const Rn = (x, y, z) => [c * x + s * z, y, -s * x + c * z];
  const v = (i, j, k) => R(i ? X : -X, j ? h : 0, k ? Z : -Z);
  B.quad(v(1, 0, 0), v(1, 0, 1), v(1, 1, 1), v(1, 1, 0), Rn(1, 0, 0), m);
  B.quad(v(0, 0, 0), v(0, 0, 1), v(0, 1, 1), v(0, 1, 0), Rn(-1, 0, 0), m);
  B.quad(v(0, 0, 1), v(1, 0, 1), v(1, 1, 1), v(0, 1, 1), Rn(0, 0, 1), m);
  B.quad(v(0, 0, 0), v(1, 0, 0), v(1, 1, 0), v(0, 1, 0), Rn(0, 0, -1), m);
  B.quad(v(0, 1, 0), v(1, 1, 0), v(1, 1, 1), v(0, 1, 1), [0, 1, 0], m);
}

function icosphere(level) {
  const t = (1 + Math.sqrt(5)) / 2;
  let v = [[-1, t, 0], [1, t, 0], [-1, -t, 0], [1, -t, 0], [0, -1, t], [0, 1, t], [0, -1, -t], [0, 1, -t], [t, 0, -1], [t, 0, 1], [-t, 0, -1], [-t, 0, 1]].map(norm);
  let f = [[0, 11, 5], [0, 5, 1], [0, 1, 7], [0, 7, 10], [0, 10, 11], [1, 5, 9], [5, 11, 4], [11, 10, 2], [10, 7, 6], [7, 1, 8], [3, 9, 4], [3, 4, 2], [3, 2, 6], [3, 6, 8], [3, 8, 9], [4, 9, 5], [2, 4, 11], [6, 2, 10], [8, 6, 7], [9, 8, 1]];
  for (let l = 0; l < level; l++) {
    const cache = new Map(), nf = [];
    const mid = (a, b) => {
      const key = a < b ? a * 1e6 + b : b * 1e6 + a;
      if (!cache.has(key)) { v.push(norm([(v[a][0] + v[b][0]) / 2, (v[a][1] + v[b][1]) / 2, (v[a][2] + v[b][2]) / 2])); cache.set(key, v.length - 1); }
      return cache.get(key);
    };
    for (const [a, b, c] of f) { const ab = mid(a, b), bc = mid(b, c), ca = mid(c, a); nf.push([a, ab, ca], [b, bc, ab], [c, ca, bc], [ab, bc, ca]); }
    f = nf;
  }
  return { v, f };
}

function sphere(B, c, r, m, level = 4) {
  const { v, f } = icosphere(level);
  const P = p => [c[0] + p[0] * r, c[1] + p[1] * r, c[2] + p[2] * r];
  for (const [a, b, d] of f) {
    const o = norm([v[a][0] + v[b][0] + v[d][0], v[a][1] + v[b][1] + v[d][1], v[a][2] + v[b][2] + v[d][2]]);
    B.tri(P(v[a]), P(v[b]), P(v[d]), v[a], v[b], v[d], m, o);
  }
}

export function torusKnot(p = 2, q = 3, segs = 600, rads = 40, tube = 0.33) {
  const C = t => { const a = t * Math.PI * 2, r = 2 + Math.cos(q * a); return [r * Math.cos(p * a), r * Math.sin(p * a), Math.sin(q * a) * 1.2]; };
  const rings = [];
  for (let i = 0; i < segs; i++) {
    const t = i / segs, dt = 1e-4;
    const c = C(t), a = C(t - dt), b = C(t + dt);
    const T = norm(sub(b, a));
    const N0 = norm([a[0] + b[0] - 2 * c[0], a[1] + b[1] - 2 * c[1], a[2] + b[2] - 2 * c[2]]);
    const Bn = norm(cross(T, N0)), N = cross(Bn, T), ring = [];
    for (let j = 0; j < rads; j++) {
      const ang = j / rads * Math.PI * 2, cs = Math.cos(ang), sn = Math.sin(ang);
      const nn = [cs * N[0] + sn * Bn[0], cs * N[1] + sn * Bn[1], cs * N[2] + sn * Bn[2]];
      ring.push([[c[0] + tube * nn[0], c[1] + tube * nn[1], c[2] + tube * nn[2]], nn]);
    }
    rings.push(ring);
  }
  const count = segs * rads * 2, pos = new Float32Array(count * 9), nrm = new Float32Array(count * 9);
  let k = 0;
  const put = (A, Bv, Cv) => {
    const o = norm([A[1][0] + Bv[1][0] + Cv[1][0], A[1][1] + Bv[1][1] + Cv[1][1], A[1][2] + Bv[1][2] + Cv[1][2]]);
    if (dot(cross(sub(Bv[0], A[0]), sub(Cv[0], A[0])), o) < 0) [Bv, Cv] = [Cv, Bv];
    [A, Bv, Cv].forEach((x, i) => { pos.set(x[0], k * 9 + i * 3); nrm.set(x[1], k * 9 + i * 3); });
    k++;
  };
  for (let i = 0; i < segs; i++) for (let j = 0; j < rads; j++) {
    const a = rings[i][j], b = rings[(i + 1) % segs][j], c = rings[(i + 1) % segs][(j + 1) % rads], d = rings[i][(j + 1) % rads];
    put(a, b, c); put(a, c, d);
  }
  // Stand the knot upright (swap y and z).
  for (const arr of [pos, nrm]) for (let i = 0; i < arr.length; i += 3) { const y = arr[i + 1]; arr[i + 1] = arr[i + 2]; arr[i + 2] = -y; }
  return { pos, nrm, uv: new Float32Array(count * 6), mat: new Uint32Array(count), materials: [MATERIALS.gold], textures: [], name: 'Torus knot' };
}

function parseMTL(text) {
  const out = {};
  let cur = null;
  for (const raw of text.split(/\r?\n/)) {
    const parts = raw.trim().split(/\s+/), k = parts[0], r = parts.slice(1);
    if (k === 'newmtl') { cur = out[r.join(' ')] = { Kd: [0.8, 0.8, 0.8], Ks: [0, 0, 0], Ke: [0, 0, 0], Ns: 10, Ni: 1.5, d: 1, illum: 2, map: null }; continue; }
    if (!cur) continue;
    if (k === 'Kd' || k === 'Ks' || k === 'Ke') cur[k] = r.slice(0, 3).map(Number);
    else if (k === 'Ns' || k === 'Ni' || k === 'd') cur[k] = Number(r[0]);
    else if (k === 'Tr') cur.d = 1 - Number(r[0]);
    else if (k === 'illum') cur.illum = Number(r[0]);
    else if (k === 'map_Kd' && r.length) cur.map = r[r.length - 1];
  }
  return out;
}

function fromMTL(m) {
  const avg = a => (a[0] + a[1] + a[2]) / 3;
  const rough = Math.min(1, Math.max(0.05, Math.sqrt(2 / (m.Ns + 2))));
  if (Math.max(...m.Ke) > 0) return { albedo: m.Kd, emit: m.Ke };
  if (m.d < 0.9 || [4, 6, 7].includes(m.illum)) return { albedo: [1, 1, 1], trans: 1, rough: 0, ior: m.Ni > 1 ? m.Ni : 1.5 };
  if (m.illum === 3 || (avg(m.Ks) > 0.5 && avg(m.Kd) < 0.1)) return { albedo: m.Ks, metal: 1, rough };
  return { albedo: m.map ? [1, 1, 1] : m.Kd, rough: avg(m.Ks) > 0.01 ? rough : 0.9, spec: avg(m.Ks) > 0.01 ? 1 : 0.5, texName: m.map };
}

export function parseOBJ(text, mtlText, name = 'Model') {
  const mtl = mtlText ? parseMTL(mtlText) : {};
  const V = [], VN = [], VT = [], P = [], N = [], T = [], M = [], materials = [], names = new Map();
  let cur = -1;
  const matFor = nm => {
    if (!names.has(nm)) { names.set(nm, materials.length); materials.push(mtl[nm] ? fromMTL(mtl[nm]) : { ...MATERIALS.clay }); }
    return names.get(nm);
  };
  const lines = text.split('\n');
  for (let li = 0; li < lines.length; li++) {
    const line = lines[li];
    const c0 = line.charCodeAt(0), c1 = line.charCodeAt(1);
    if (c0 === 118 && (c1 === 32 || c1 === 9)) { const s = line.trim().split(/\s+/); V.push(+s[1], +s[2], +s[3]); }
    else if (c0 === 118 && c1 === 110) { const s = line.trim().split(/\s+/); VN.push(+s[1], +s[2], +s[3]); }
    else if (c0 === 118 && c1 === 116) { const s = line.trim().split(/\s+/); VT.push(+s[1] || 0, 1 - (+s[2] || 0)); } // OBJ's v runs upward
    else if (c0 === 102 && (c1 === 32 || c1 === 9)) {
      if (cur < 0) cur = matFor('default');
      const toks = line.trim().split(/\s+/).slice(1);
      const vs = toks.map(t => {
        const s = t.split('/');
        let vi = parseInt(s[0], 10); vi = vi < 0 ? V.length / 3 + vi : vi - 1;
        let ti = s[1] ? parseInt(s[1], 10) : NaN; ti = ti < 0 ? VT.length / 2 + ti : ti - 1;
        let ni = s[2] ? parseInt(s[2], 10) : NaN; ni = ni < 0 ? VN.length / 3 + ni : ni - 1;
        return [vi, ni, ti];
      });
      for (let k = 1; k + 1 < vs.length; k++) {
        const tri = [vs[0], vs[k], vs[k + 1]];
        const p = tri.map(([vi]) => [V[vi * 3], V[vi * 3 + 1], V[vi * 3 + 2]]);
        if (p.some(x => x.some(Number.isNaN))) continue;
        const fn = cross(sub(p[1], p[0]), sub(p[2], p[0]));
        if (!Math.hypot(...fn)) continue;
        const flat = norm(fn);
        const hasN = tri.every(([, ni]) => ni >= 0 && ni * 3 + 2 < VN.length);
        const hasT = tri.every(([, , ti]) => ti >= 0 && ti * 2 + 1 < VT.length);
        for (let j = 0; j < 3; j++) {
          P.push(...p[j]);
          N.push(...(hasN ? norm([VN[tri[j][1] * 3], VN[tri[j][1] * 3 + 1], VN[tri[j][1] * 3 + 2]]) : flat));
          T.push(hasT ? VT[tri[j][2] * 2] : 0, hasT ? VT[tri[j][2] * 2 + 1] : 0);
        }
        M.push(cur);
      }
    } else if (line.startsWith('usemtl')) cur = matFor(line.slice(6).trim());
  }
  if (!M.length) throw new Error('No faces found in this OBJ file.');
  return { pos: Float32Array.from(P), nrm: Float32Array.from(N), uv: Float32Array.from(T), mat: Uint32Array.from(M), materials, textures: [], name };
}

// Scales a model to the stage and copies its materials and textures into B.
function placeMesh(B, mesh, placement, override) {
  const p = mesh.pos;
  const lo = [Infinity, Infinity, Infinity], hi = [-Infinity, -Infinity, -Infinity];
  for (let i = 0; i < p.length; i += 3) for (let a = 0; a < 3; a++) { lo[a] = Math.min(lo[a], p[i + a]); hi[a] = Math.max(hi[a], p[i + a]); }
  const ex = hi[0] - lo[0] || 1e-3, ey = hi[1] - lo[1] || 1e-3, ez = hi[2] - lo[2] || 1e-3;
  const s = placement === 'box' ? Math.min(1.3 / Math.max(ex, ez), 1.55 / ey) : 2.2 / Math.max(ex, ey, ez);
  const cx = (lo[0] + hi[0]) / 2, cz = (lo[2] + hi[2]) / 2;
  const pos = new Float32Array(p.length);
  for (let i = 0; i < p.length; i += 3) {
    pos[i] = (p[i] - cx) * s; pos[i + 1] = (p[i + 1] - lo[1]) * s + 1e-4; pos[i + 2] = (p[i + 2] - cz) * s;
  }
  const base = B.mats.length;
  let mat;
  if (override !== 'file' && MATERIALS[override]) {
    B.mat(MATERIALS[override]);
    mat = new Uint32Array(mesh.mat.length).fill(base);
  } else {
    const t0 = B.textures.length;
    B.textures.push(...(mesh.textures || []));
    const shift = i => (i >= 0 ? i + t0 : -1);
    mesh.materials.forEach(m => {
      const t = m.tex || NO_TEX;
      B.mat({ ...m, tex: { base: shift(t.base ?? -1), mr: shift(t.mr ?? -1), normal: shift(t.normal ?? -1), emit: shift(t.emit ?? -1) } });
    });
    mat = mesh.mat.map(m => m + base);
  }
  B.mesh = { pos, nrm: mesh.nrm, uv: mesh.uv || new Float32Array(mesh.mat.length * 6), mat };
  return { h: ey * s, w: Math.max(ex, ez) * s };
}

const CORNELL_CAM = { target: [0, 1, 0], yaw: 0, pitch: 0, dist: 3.85, fov: 40 };
const BOX_LOOK = { env: 'none', rot: 0, aperture: 0 };

// kind: 'helmet' | 'materials' | 'cornell' | 'spheres' | 'knot' | 'upload'
// Returns the scene, a camera, and the look it was made for (environment, its turn, aperture).
export function buildScene(kind, { placement = 'box', override = 'file', mesh = null, helmet = null, ground = null } = {}) {
  const B = new Builder();
  let camera = { ...CORNELL_CAM, target: [...CORNELL_CAM.target] }, look = BOX_LOOK;
  if (kind === 'cornell') {
    const white = cornellShell(B);
    box(B, -0.33, -0.28, 0.6, 1.2, 0.6, 0.3, white);
    box(B, 0.35, 0.3, 0.6, 0.6, 0.6, -0.3, white);
  } else if (kind === 'spheres') {
    cornellShell(B);
    sphere(B, [-0.4, 0.45, -0.35], 0.45, B.mat(MATERIALS.mirror));
    sphere(B, [0.42, 0.4, 0.3], 0.4, B.mat(MATERIALS.glass));
  } else if (kind === 'materials') {
    floor(B, ground);
    const rows = [
      { albedo: [1.0, 0.766, 0.336], metal: 1 },          // gold
      { albedo: [0.56, 0.05, 0.04], spec: 1 },              // lacquered red
      { albedo: [0.95, 0.97, 1.0], trans: 1, ior: 1.5, attColor: [0.72, 0.9, 0.97], attDist: 1.2 }, // tinted glass
    ];
    rows.forEach((m, r) => {
      for (let i = 0; i < 5; i++) {
        const rough = i / 4;
        sphere(B, [(i - 2) * 0.62, 0.27, (r - 1) * 0.66], 0.27, B.mat({ ...m, rough: m.trans ? rough * 0.5 : rough }), 3);
      }
    });
    camera = { target: [0, 0.3, 0.05], yaw: 0.0, pitch: 0.5, dist: 3.6, fov: 38 };
    look = { env: 'bridge', rot: 40, aperture: 0 };
  } else if (kind === 'helmet') {
    floor(B, ground);
    const { h } = placeMesh(B, helmet, 'open', 'file');
    camera = { target: [0, h * 0.46, 0], yaw: -0.62, pitch: 0.1, dist: 4.3, fov: 36 };
    look = { env: 'bridge', rot: 230, aperture: 0.012 };
  } else {
    const m = kind === 'knot' ? torusKnot() : mesh;
    if (placement === 'box') {
      cornellShell(B);
      placeMesh(B, m, 'box', override);
    } else {
      floor(B, ground);
      const { h } = placeMesh(B, m, 'open', override);
      camera = { target: [0, h * 0.5, 0], yaw: 0.55, pitch: 0.18, dist: 4.6, fov: 40 };
      look = { env: 'bridge', rot: 230, aperture: 0 };
    }
  }
  return { scene: B.finish(), camera, look };
}

// Polished concrete: colour, roughness and a faint normal map, tiling, made with value noise.
export async function concreteTextures(size = 512) {
  const P = 64; // lattice period
  const lat = new Float32Array(P * P).map(() => Math.random());
  const val = (x, y, f) => { // periodic value noise at frequency f
    const px = x * f, py = y * f;
    const xi = Math.floor(px), yi = Math.floor(py), fx = px - xi, fy = py - yi;
    const m = Math.min(P, Math.round(f));
    const g = (i, j) => lat[((j % m + m) % m) * P + ((i % m + m) % m)];
    const sx = fx * fx * (3 - 2 * fx), sy = fy * fy * (3 - 2 * fy);
    return (g(xi, yi) * (1 - sx) + g(xi + 1, yi) * sx) * (1 - sy) + (g(xi, yi + 1) * (1 - sx) + g(xi + 1, yi + 1) * sx) * sy;
  };
  const h = new Float32Array(size * size), spots = new Float32Array(size * size);
  for (let y = 0; y < size; y++) for (let x = 0; x < size; x++) {
    const u = x / size, v = y / size;
    let n = 0, a = 0.5;
    for (const f of [4, 8, 16, 32, 64]) { n += a * val(u, v, f); a *= 0.5; }
    h[y * size + x] = n;
    spots[y * size + x] = val(u + 0.37, v + 0.11, 8) * 0.6 + val(u, v, 64) * 0.4;
  }
  const base = new ImageData(size, size), mr = new ImageData(size, size), nm = new ImageData(size, size);
  for (let y = 0; y < size; y++) for (let x = 0; x < size; x++) {
    const i = y * size + x, o = i * 4, n = h[i];
    const tone = 0.43 + (n - 0.47) * 0.32 - Math.max(0, spots[i] - 0.62) * 0.35;
    const c = Math.max(0, Math.min(1, tone)) * 255;
    base.data[o] = c * 1.0; base.data[o + 1] = c * 0.985; base.data[o + 2] = c * 0.96; base.data[o + 3] = 255;
    mr.data[o] = 255; mr.data[o + 1] = Math.min(255, (0.42 + (n - 0.47) * 0.7 + Math.max(0, spots[i] - 0.55) * 0.6) * 255); mr.data[o + 2] = 0; mr.data[o + 3] = 255;
    const hx = h[y * size + (x + 1) % size] - h[y * size + (x + size - 1) % size];
    const hy = h[((y + 1) % size) * size + x] - h[((y + size - 1) % size) * size + x];
    const nn = norm([-hx * 6, hy * 6, 1]);
    nm.data[o] = (nn[0] * 0.5 + 0.5) * 255; nm.data[o + 1] = (nn[1] * 0.5 + 0.5) * 255; nm.data[o + 2] = (nn[2] * 0.5 + 0.5) * 255; nm.data[o + 3] = 255;
  }
  const bm = d => createImageBitmap(d, { premultiplyAlpha: 'none', colorSpaceConversion: 'none' });
  const [b, m, n] = await Promise.all([bm(base), bm(mr), bm(nm)]);
  return { base: b, mr: m, normal: n };
}
