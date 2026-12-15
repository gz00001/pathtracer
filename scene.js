// Scene construction: Cornell boxes, a generated torus knot, and OBJ/MTL import.
// Every scene ends up as a triangle soup: pos (9 floats/tri), nrm (9 floats/tri),
// mat (one index/tri) and a material list.

const sub = (a, b) => [a[0] - b[0], a[1] - b[1], a[2] - b[2]];
const cross = (a, b) => [a[1] * b[2] - a[2] * b[1], a[2] * b[0] - a[0] * b[2], a[0] * b[1] - a[1] * b[0]];
const dot = (a, b) => a[0] * b[0] + a[1] * b[1] + a[2] * b[2];
const norm = a => { const l = Math.hypot(a[0], a[1], a[2]) || 1; return [a[0] / l, a[1] / l, a[2] / l]; };

export const MATERIALS = {
  clay: { albedo: [0.8, 0.76, 0.7] },
  gold: { albedo: [1.0, 0.78, 0.34], kind: 1, rough: 0.22 },
  copper: { albedo: [0.95, 0.55, 0.4], kind: 1, rough: 0.35 },
  mirror: { albedo: [0.95, 0.95, 0.95], kind: 1, rough: 0 },
  glass: { albedo: [0.97, 0.99, 1.0], kind: 2, ior: 1.5 },
};

class Builder {
  constructor() { this.P = []; this.N = []; this.M = []; this.mats = []; this.mesh = null; }
  mat(m) {
    this.mats.push({ albedo: [0.8, 0.8, 0.8], kind: 0, emit: [0, 0, 0], rough: 0, ior: 1.5, ...m });
    return this.mats.length - 1;
  }
  tri(a, b, c, na, nb, nc, m, orient) {
    if (orient && dot(cross(sub(b, a), sub(c, a)), orient) < 0) { [b, c] = [c, b]; [nb, nc] = [nc, nb]; }
    this.P.push(...a, ...b, ...c); this.N.push(...na, ...nb, ...nc); this.M.push(m);
  }
  quad(a, b, c, d, n, m) { this.tri(a, b, c, n, n, n, m, n); this.tri(a, c, d, n, n, n, m, n); }
  finish() {
    const k = this.M.length, mk = this.mesh ? this.mesh.mat.length : 0;
    const pos = new Float32Array((k + mk) * 9), nrm = new Float32Array((k + mk) * 9), mat = new Uint32Array(k + mk);
    pos.set(this.P); nrm.set(this.N); mat.set(this.M);
    if (this.mesh) { pos.set(this.mesh.pos, k * 9); nrm.set(this.mesh.nrm, k * 9); mat.set(this.mesh.mat, k); }
    return { pos, nrm, mat, materials: this.mats };
  }
}

function cornellShell(B) {
  const white = B.mat({ albedo: [0.73, 0.73, 0.73] });
  const red = B.mat({ albedo: [0.65, 0.05, 0.05] });
  const green = B.mat({ albedo: [0.12, 0.45, 0.15] });
  const light = B.mat({ albedo: [0.78, 0.78, 0.78], emit: [17, 12, 4] });
  B.quad([-1, 0, -1], [1, 0, -1], [1, 0, 1], [-1, 0, 1], [0, 1, 0], white);
  B.quad([-1, 2, -1], [1, 2, -1], [1, 2, 1], [-1, 2, 1], [0, -1, 0], white);
  B.quad([-1, 0, -1], [1, 0, -1], [1, 2, -1], [-1, 2, -1], [0, 0, 1], white);
  B.quad([-1, 0, -1], [-1, 0, 1], [-1, 2, 1], [-1, 2, -1], [1, 0, 0], red);
  B.quad([1, 0, -1], [1, 0, 1], [1, 2, 1], [1, 2, -1], [-1, 0, 0], green);
  B.quad([-0.25, 1.995, -0.2], [0.25, 1.995, -0.2], [0.25, 1.995, 0.2], [-0.25, 1.995, 0.2], [0, -1, 0], light);
  return white;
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

function sphere(B, c, r, m) {
  const { v, f } = icosphere(4);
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
  return { pos, nrm, mat: new Uint32Array(count), materials: [MATERIALS.gold], name: 'Torus knot' };
}

function parseMTL(text) {
  const out = {};
  let cur = null;
  for (const raw of text.split(/\r?\n/)) {
    const parts = raw.trim().split(/\s+/), k = parts[0], r = parts.slice(1);
    if (k === 'newmtl') { cur = out[r.join(' ')] = { Kd: [0.8, 0.8, 0.8], Ks: [0, 0, 0], Ke: [0, 0, 0], Ns: 10, Ni: 1.5, d: 1, illum: 2 }; continue; }
    if (!cur) continue;
    if (k === 'Kd' || k === 'Ks' || k === 'Ke') cur[k] = r.slice(0, 3).map(Number);
    else if (k === 'Ns' || k === 'Ni' || k === 'd') cur[k] = Number(r[0]);
    else if (k === 'Tr') cur.d = 1 - Number(r[0]);
    else if (k === 'illum') cur.illum = Number(r[0]);
  }
  return out;
}

function fromMTL(m) {
  const avg = a => (a[0] + a[1] + a[2]) / 3;
  if (Math.max(...m.Ke) > 0) return { albedo: m.Kd, emit: m.Ke };
  if (m.d < 0.9 || [4, 6, 7].includes(m.illum)) return { albedo: [0.97, 0.98, 0.99], kind: 2, ior: m.Ni > 1 ? m.Ni : 1.5 };
  if (m.illum === 3 || (avg(m.Ks) > 0.5 && avg(m.Kd) < 0.1)) return { albedo: m.Ks, kind: 1, rough: Math.min(1, Math.sqrt(2 / (m.Ns + 2))) };
  return { albedo: m.Kd };
}

export function parseOBJ(text, mtlText, name = 'Model') {
  const mtl = mtlText ? parseMTL(mtlText) : {};
  const V = [], VN = [], P = [], N = [], M = [], materials = [], names = new Map();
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
    else if (c0 === 102 && (c1 === 32 || c1 === 9)) {
      if (cur < 0) cur = matFor('default');
      const toks = line.trim().split(/\s+/).slice(1);
      const vs = toks.map(t => {
        const s = t.split('/');
        let vi = parseInt(s[0], 10); vi = vi < 0 ? V.length / 3 + vi : vi - 1;
        let ni = s[2] ? parseInt(s[2], 10) : NaN; ni = ni < 0 ? VN.length / 3 + ni : ni - 1;
        return [vi, ni];
      });
      for (let k = 1; k + 1 < vs.length; k++) {
        const tri = [vs[0], vs[k], vs[k + 1]];
        const p = tri.map(([vi]) => [V[vi * 3], V[vi * 3 + 1], V[vi * 3 + 2]]);
        if (p.some(x => x.some(Number.isNaN))) continue;
        const fn = cross(sub(p[1], p[0]), sub(p[2], p[0]));
        if (!Math.hypot(...fn)) continue;
        const flat = norm(fn);
        const hasN = tri.every(([, ni]) => ni >= 0 && ni * 3 + 2 < VN.length);
        for (let j = 0; j < 3; j++) {
          P.push(...p[j]);
          N.push(...(hasN ? norm([VN[tri[j][1] * 3], VN[tri[j][1] * 3 + 1], VN[tri[j][1] * 3 + 2]]) : flat));
        }
        M.push(cur);
      }
    } else if (line.startsWith('usemtl')) cur = matFor(line.slice(6).trim());
  }
  if (!M.length) throw new Error('No faces found in this OBJ file.');
  return { pos: Float32Array.from(P), nrm: Float32Array.from(N), mat: Uint32Array.from(M), materials, name };
}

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
    mesh.materials.forEach(m => B.mat(m));
    mat = mesh.mat.map(m => m + base);
  }
  B.mesh = { pos, nrm: mesh.nrm, mat };
  return ey * s;
}

const CORNELL_CAM = { target: [0, 1, 0], yaw: 0, pitch: 0, dist: 3.85, fov: 40 };

// kind: 'cornell' | 'spheres' | 'knot' | 'upload'
export function buildScene(kind, { placement = 'box', override = 'file', mesh = null } = {}) {
  const B = new Builder();
  let camera = { ...CORNELL_CAM, target: [...CORNELL_CAM.target] }, sky = 0;
  if (kind === 'cornell') {
    const white = cornellShell(B);
    box(B, -0.33, -0.28, 0.6, 1.2, 0.6, 0.3, white);
    box(B, 0.35, 0.3, 0.6, 0.6, 0.6, -0.3, white);
  } else if (kind === 'spheres') {
    cornellShell(B);
    sphere(B, [-0.4, 0.45, -0.35], 0.45, B.mat(MATERIALS.mirror));
    sphere(B, [0.42, 0.4, 0.3], 0.4, B.mat(MATERIALS.glass));
  } else {
    const m = kind === 'knot' ? torusKnot() : mesh;
    if (placement === 'box') {
      cornellShell(B);
      placeMesh(B, m, 'box', override);
    } else {
      B.quad([-40, 0, -40], [40, 0, -40], [40, 0, 40], [-40, 0, 40], [0, 1, 0], B.mat({ albedo: [0.42, 0.41, 0.4] }));
      const h = placeMesh(B, m, 'open', override);
      camera = { target: [0, h * 0.5, 0], yaw: 0.55, pitch: 0.18, dist: 4.6, fov: 40 };
      sky = 1;
    }
  }
  return { scene: B.finish(), camera, sky };
}
