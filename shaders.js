// Default WGSL sources. Each one is shown, editable, in the shader editor.

export const TRACE = /* wgsl */ `// Path tracer kernel: one invocation per pixel, progressive.
// Ctrl/Cmd+Enter recompiles and restarts accumulation.
// Keep the @group/@binding declarations as they are.

struct Uniforms {
  camPos: vec3f, frame: u32,
  camFwd: vec3f, spp: u32,
  camRight: vec3f, maxBounces: u32,
  camUp: vec3f, lightCount: u32,
  res: vec2u, triCount: u32, flags: u32,
  sky: vec3f, lightArea: f32,
  tanHalfFov: f32, aperture: f32, focusDist: f32, seed: u32,
};

// BVH node (32 bytes), built on the GPU (or the CPU, if chosen).
// Interior: children a and b. Leaf: b has the top bit set; it holds
// (b & 0x7fffffff) triangles starting at a.
struct Node { bmin: vec3f, a: u32, bmax: vec3f, b: u32 };

// base.rgb albedo, base.w kind (0 diffuse, 1 metal, 2 glass)
// emit.rgb emission, emit.w roughness, extra.x index of refraction
struct Material { base: vec4f, emit: vec4f, extra: vec4f };
struct Light { tri: u32, area: f32, cdf: f32, pad: f32 };
struct Hit { t: f32, u: f32, v: f32, tri: u32 };
struct Sample { color: vec3f, albedo: vec3f, normal: vec3f, depth: f32 };

@group(0) @binding(0) var<uniform> U: Uniforms;
@group(0) @binding(1) var<storage, read> nodes: array<Node>;
@group(0) @binding(2) var<storage, read> tris: array<vec4f>;   // per triangle: v0 (+material in w), edge1, edge2
@group(0) @binding(3) var<storage, read> norms: array<vec4f>;  // per triangle: n0, n1, n2
@group(0) @binding(4) var<storage, read> mats: array<Material>;
@group(0) @binding(5) var<storage, read> lights: array<Light>;
@group(0) @binding(6) var<storage, read_write> accum: array<vec4f>; // mean radiance, mean demodulated luminance^2
@group(0) @binding(7) var<storage, read_write> gA: array<vec4f>;    // albedo, depth (denoiser guides)
@group(0) @binding(8) var<storage, read_write> gN: array<vec4f>;    // normal, mean demodulated luminance

const PI = 3.14159265;
const NO_HIT = 0xffffffffu;
const LEAF = 0x80000000u;
const FIREFLY_CLAMP = 20.0; // max luminance of one indirect contribution

var<private> rngState: u32;
var<private> heat: f32;

fn pcg(v: u32) -> u32 {
  let s = v * 747796405u + 2891336453u;
  let w = ((s >> ((s >> 28u) + 4u)) ^ s) * 277803737u;
  return (w >> 22u) ^ w;
}
fn rand() -> f32 { rngState = pcg(rngState); return f32(rngState >> 8u) * (1.0 / 16777216.0); }
fn lum(c: vec3f) -> f32 { return dot(c, vec3f(0.2126, 0.7152, 0.0722)); }
fn clampLum(c: vec3f) -> vec3f { let l = lum(c); return select(c, c * (FIREFLY_CLAMP / l), l > FIREFLY_CLAMP); }

fn onb(n: vec3f) -> mat3x3f {
  let s = select(-1.0, 1.0, n.z >= 0.0);
  let a = -1.0 / (s + n.z);
  let b = n.x * n.y * a;
  return mat3x3f(vec3f(1.0 + s * n.x * n.x * a, s * b, -s * n.x), vec3f(b, s + n.y * n.y * a, -n.y), n);
}
fn cosineSample(n: vec3f) -> vec3f {
  let r1 = rand(); let r2 = rand();
  let r = sqrt(r1); let phi = 2.0 * PI * r2;
  return normalize(onb(n) * vec3f(r * cos(phi), r * sin(phi), sqrt(max(0.0, 1.0 - r1))));
}
fn sphereSample() -> vec3f {
  let z = rand() * 2.0 - 1.0; let a = rand() * 2.0 * PI; let r = sqrt(max(0.0, 1.0 - z * z));
  return vec3f(r * cos(a), r * sin(a), z);
}

// Environment seen by rays that leave the scene. Try a sunset:
//   return mix(vec3f(1.0, 0.45, 0.2), vec3f(0.2, 0.3, 0.7), sqrt(max(d.y, 0.0))) * U.sky;
fn skyColor(d: vec3f) -> vec3f {
  let t = clamp(d.y * 0.5 + 0.5, 0.0, 1.0);
  return mix(vec3f(0.95, 0.88, 0.80), vec3f(0.30, 0.50, 0.85), t) * U.sky;
}

fn heatRamp(x0: f32) -> vec3f {
  let x = clamp(x0, 0.0, 1.0);
  return clamp(vec3f(x * 2.0 - 0.3, 1.0 - abs(x * 2.0 - 1.0) * 1.2, 1.0 - x * 2.0), vec3f(0.0), vec3f(1.0));
}

// Slab test. Returns entry distance or 1e30 on a miss.
fn boxHit(ro: vec3f, inv: vec3f, n: Node, tmax: f32) -> f32 {
  let t1 = (n.bmin - ro) * inv;
  let t2 = (n.bmax - ro) * inv;
  let tn = max(max(min(t1.x, t2.x), min(t1.y, t2.y)), min(t1.z, t2.z));
  let tf = min(min(max(t1.x, t2.x), max(t1.y, t2.y)), max(t1.z, t2.z));
  if (tf >= tn && tn < tmax && tf > 0.0) { return tn; }
  return 1e30;
}

// Moller-Trumbore. Returns (t, u, v), t = 1e30 on a miss.
fn triHit(ro: vec3f, rd: vec3f, i: u32) -> vec3f {
  let a = tris[3u * i].xyz; let e1 = tris[3u * i + 1u].xyz; let e2 = tris[3u * i + 2u].xyz;
  let p = cross(rd, e2);
  let det = dot(e1, p);
  if (abs(det) < 1e-12) { return vec3f(1e30, 0.0, 0.0); }
  let inv = 1.0 / det;
  let s = ro - a;
  let u = dot(s, p) * inv;
  if (u < 0.0 || u > 1.0) { return vec3f(1e30, 0.0, 0.0); }
  let q = cross(s, e1);
  let v = dot(rd, q) * inv;
  if (v < 0.0 || u + v > 1.0) { return vec3f(1e30, 0.0, 0.0); }
  let t = dot(e2, q) * inv;
  if (t <= 0.0) { return vec3f(1e30, 0.0, 0.0); }
  return vec3f(t, u, v);
}

fn safeInv(rd: vec3f) -> vec3f { return 1.0 / select(rd, vec3f(1e-9), abs(rd) < vec3f(1e-9)); }

// Closest hit: stack-based BVH traversal, nearer child first.
fn traceClosest(ro: vec3f, rd: vec3f) -> Hit {
  var best = Hit(1e30, 0.0, 0.0, NO_HIT);
  let inv = safeInv(rd);
  if (boxHit(ro, inv, nodes[0], 1e30) >= 1e30) { return best; }
  var stack: array<u32, 64>;
  var sp = 0u;
  var node = 0u;
  loop {
    heat += 1.0;
    let n = nodes[node];
    if ((n.b & LEAF) != 0u) {
      for (var i = n.a; i < n.a + (n.b & ~LEAF); i++) {
        let h = triHit(ro, rd, i);
        if (h.x < best.t) { best = Hit(h.x, h.y, h.z, i); }
      }
      if (sp == 0u) { break; }
      sp--; node = stack[sp];
      continue;
    }
    var c1 = n.a; var c2 = n.b;
    var d1 = boxHit(ro, inv, nodes[c1], best.t);
    var d2 = boxHit(ro, inv, nodes[c2], best.t);
    if (d1 > d2) { let tc = c1; c1 = c2; c2 = tc; let td = d1; d1 = d2; d2 = td; }
    if (d1 >= 1e30) {
      if (sp == 0u) { break; }
      sp--; node = stack[sp];
      continue;
    }
    node = c1;
    if (d2 < 1e30 && sp < 64u) { stack[sp] = c2; sp++; }
  }
  return best;
}

// Any hit closer than tmax (shadow rays).
fn occluded(ro: vec3f, rd: vec3f, tmax: f32) -> bool {
  let inv = safeInv(rd);
  var stack: array<u32, 64>;
  var sp = 0u;
  var node = 0u;
  if (boxHit(ro, inv, nodes[0], tmax) >= 1e30) { return false; }
  loop {
    let n = nodes[node];
    if ((n.b & LEAF) != 0u) {
      for (var i = n.a; i < n.a + (n.b & ~LEAF); i++) {
        if (triHit(ro, rd, i).x < tmax) { return true; }
      }
    } else {
      let c1 = n.a; let c2 = n.b;
      let d1 = boxHit(ro, inv, nodes[c1], tmax);
      let d2 = boxHit(ro, inv, nodes[c2], tmax);
      if (d1 < 1e30 && d2 < 1e30) {
        node = select(c2, c1, d1 <= d2);
        if (sp < 64u) { stack[sp] = select(c1, c2, d1 <= d2); sp++; }
        continue;
      }
      if (d1 < 1e30) { node = c1; continue; }
      if (d2 < 1e30) { node = c2; continue; }
    }
    if (sp == 0u) { break; }
    sp--; node = stack[sp];
  }
  return false;
}

// Next event estimation: sample a point on an emissive triangle, chosen by area.
fn directLight(p: vec3f, n: vec3f) -> vec3f {
  let r = rand() * U.lightArea;
  var lo = 0u; var hi = U.lightCount - 1u;
  loop {
    if (lo >= hi) { break; }
    let mid = (lo + hi) / 2u;
    if (lights[mid].cdf < r) { lo = mid + 1u; } else { hi = mid; }
  }
  let b = 3u * lights[lo].tri;
  let v0 = tris[b]; let e1 = tris[b + 1u].xyz; let e2 = tris[b + 2u].xyz;
  var su = rand(); var sv = rand();
  if (su + sv > 1.0) { su = 1.0 - su; sv = 1.0 - sv; }
  let q = v0.xyz + su * e1 + sv * e2;
  let ln = normalize(cross(e1, e2));
  let d = q - p;
  let dist2 = dot(d, d);
  let dist = sqrt(dist2);
  let wi = d / dist;
  let cosS = dot(n, wi);
  let cosL = -dot(ln, wi);
  if (cosS <= 0.0 || cosL <= 0.0) { return vec3f(0.0); }
  if (occluded(p, wi, dist * 0.999)) { return vec3f(0.0); }
  let m = mats[bitcast<u32>(v0.w)];
  return m.emit.rgb * cosS * cosL / dist2 * U.lightArea / PI;
}

fn radiance(ro0: vec3f, rd0: vec3f) -> Sample {
  var s = Sample(vec3f(0.0), vec3f(1.0), -rd0, 1e4);
  var guided = false;
  var ro = ro0; var rd = rd0;
  var tp = vec3f(1.0);
  var L = vec3f(0.0);
  var specular = true;
  var travelled = 0.0;

  for (var bounce = 0u; bounce <= U.maxBounces; bounce++) {
    let h = traceClosest(ro, rd);
    if (bounce == 0u && (U.flags & 1u) != 0u) { s.color = heatRamp(heat / 120.0); return s; }

    if (h.tri == NO_HIT) {
      var sky = tp * skyColor(rd);
      if (bounce > 1u) { sky = clampLum(sky); }
      L += sky;
      if (!guided) { s.albedo = tp; }
      break;
    }

    let b = 3u * h.tri;
    let v0 = tris[b]; let e1 = tris[b + 1u].xyz; let e2 = tris[b + 2u].xyz;
    let m = mats[bitcast<u32>(v0.w)];
    let p = ro + rd * h.t;
    travelled += h.t;

    var ng = normalize(cross(e1, e2));
    let front = dot(rd, ng) < 0.0;
    if (!front) { ng = -ng; }
    let w = 1.0 - h.u - h.v;
    var n = normalize(norms[b].xyz * w + norms[b + 1u].xyz * h.u + norms[b + 2u].xyz * h.v);
    if (dot(n, ng) < 0.0) { n = -n; }

    let kind = u32(m.base.w);
    let albedo = m.base.rgb;
    let rough = m.emit.w;
    let emissive = front && max(m.emit.r, max(m.emit.g, m.emit.b)) > 0.0;

    if (emissive && specular) {
      var e = tp * m.emit.rgb;
      if (bounce > 1u) { e = clampLum(e); }
      L += e;
    }
    if (bounce == 0u) { s.normal = n; s.depth = travelled; }
    // Guide buffers come from the first non-mirror surface, seen through any glass.
    if (!guided && (kind == 0u || emissive || (kind == 1u && rough > 0.3))) {
      s.albedo = tp * select(albedo, vec3f(1.0), emissive);
      s.normal = n; s.depth = travelled; guided = true;
    }
    if (bounce == U.maxBounces) { break; }

    let eps = 1e-4 * (1.0 + max(abs(p.x), max(abs(p.y), abs(p.z))));
    if (kind == 0u) {
      if (U.lightCount > 0u) {
        var dl = tp * albedo * directLight(p + ng * eps, n);
        if (bounce > 0u) { dl = clampLum(dl); }
        L += dl;
      }
      rd = cosineSample(n);
      if (dot(rd, ng) <= 0.0) { break; }
      tp *= albedo;
      specular = false;
    } else if (kind == 1u) {
      rd = normalize(reflect(rd, n) + rough * sphereSample());
      if (dot(rd, ng) <= 0.0) { break; }
      tp *= albedo;
      specular = true;
    } else {
      let ior = max(m.extra.x, 1.0001);
      let eta = select(ior, 1.0 / ior, front);
      let cosi = min(-dot(rd, n), 1.0);
      let k = 1.0 - eta * eta * (1.0 - cosi * cosi);
      var F = 1.0;
      if (k > 0.0) {
        let c = select(sqrt(k), cosi, front);
        let r0 = (1.0 - ior) / (1.0 + ior);
        F = r0 * r0 + (1.0 - r0 * r0) * pow(1.0 - c, 5.0);
      }
      if (rand() < F) {
        rd = reflect(rd, n);
      } else {
        rd = normalize(eta * rd + (eta * cosi - sqrt(k)) * n);
        if (front) { tp *= albedo; }
      }
      specular = true;
    }
    ro = p + ng * select(-eps, eps, dot(rd, ng) > 0.0);

    if (bounce > 2u) { // Russian roulette
      let q = min(max(tp.x, max(tp.y, tp.z)), 0.95);
      if (rand() > q) { break; }
      tp /= q;
    }
  }
  s.color = L;
  return s;
}

@compute @workgroup_size(8, 8)
fn main(@builtin(global_invocation_id) gid: vec3u) {
  if (gid.x >= U.res.x || gid.y >= U.res.y) { return; }
  let idx = gid.y * U.res.x + gid.x;
  rngState = pcg(idx * 1973u + pcg(U.frame * 9277u + U.seed));
  let aspect = f32(U.res.x) / f32(U.res.y);

  var c = vec3f(0.0); var alb = vec3f(0.0); var nor = vec3f(0.0);
  var dep = 0.0; var m1 = 0.0; var m2 = 0.0;
  for (var i = 0u; i < U.spp; i++) {
    let ndc = (vec2f(gid.xy) + vec2f(rand(), rand())) / vec2f(U.res) * 2.0 - 1.0;
    var rd = normalize(U.camFwd + U.camRight * (ndc.x * U.tanHalfFov * aspect) - U.camUp * (ndc.y * U.tanHalfFov));
    var ro = U.camPos;
    if (U.aperture > 0.0) { // thin lens
      let focus = ro + rd * (U.focusDist / dot(rd, U.camFwd));
      let r = sqrt(rand()) * U.aperture; let a = rand() * 2.0 * PI;
      ro += U.camRight * (r * cos(a)) + U.camUp * (r * sin(a));
      rd = normalize(focus - ro);
    }
    heat = 0.0;
    let s = radiance(ro, rd);
    var col = s.color;
    if (!all(col >= vec3f(0.0)) || !all(col < vec3f(1e5))) { col = vec3f(0.0); }
    let ld = lum(col / max(s.albedo, vec3f(1e-3)));
    c += col; alb += s.albedo; nor += s.normal; dep += s.depth;
    m1 += ld; m2 += ld * ld;
  }
  let k = 1.0 / f32(U.spp);
  let a = vec4f(c * k, m2 * k);
  let g = vec4f(alb * k, dep * k);
  let nn = vec4f(nor * k, m1 * k);
  if (U.frame == 0u) {
    accum[idx] = a; gA[idx] = g; gN[idx] = nn;
  } else {
    let w = 1.0 / f32(U.frame + 1u);
    accum[idx] = mix(accum[idx], a, w);
    gA[idx] = mix(gA[idx], g, w);
    gN[idx] = mix(gN[idx], nn, w);
  }
}
`;

export const DENOISE = /* wgsl */ `// Denoiser: edge-avoiding a-trous wavelet filter (SVGF-style, spatial only).
// prep  - divides out albedo and estimates per-pixel variance of the mean
// atrous - one 5x5 pass with holes; run with step 1, 2, 4, 8, 16
// Luminance edge-stopping scales with the variance, so the filter fades out
// by itself as samples accumulate.

struct Params {
  res: vec2u, stepSize: u32, spp: f32,
  sigmaL: f32, sigmaN: f32, sigmaZ: f32, pad: f32,
};

@group(0) @binding(0) var<uniform> P: Params;
@group(0) @binding(1) var<storage, read> accum: array<vec4f>;
@group(0) @binding(2) var<storage, read> gA: array<vec4f>;
@group(0) @binding(3) var<storage, read> gN: array<vec4f>;
@group(0) @binding(4) var<storage, read> src: array<vec4f>;
@group(0) @binding(5) var<storage, read_write> dst: array<vec4f>;

fn lum(c: vec3f) -> f32 { return dot(c, vec3f(0.2126, 0.7152, 0.0722)); }
fn at(p: vec2i) -> u32 { return u32(p.y) * P.res.x + u32(p.x); }
fn inside(p: vec2i) -> bool { return p.x >= 0 && p.y >= 0 && p.x < i32(P.res.x) && p.y < i32(P.res.y); }
fn demod(i: u32) -> vec3f { return accum[i].xyz / max(gA[i].xyz, vec3f(1e-3)); }
fn nrm(v: vec3f) -> vec3f { let l = length(v); return select(vec3f(0.0, 0.0, 1.0), v / l, l > 1e-6); }
fn k3(a: i32) -> f32 { return select(0.25, 0.5, a == 0); }
fn k5(a: i32) -> f32 {
  if (a == 0) { return 0.375; }
  if (abs(a) == 1) { return 0.25; }
  return 0.0625;
}

@compute @workgroup_size(8, 8)
fn prep(@builtin(global_invocation_id) gid: vec3u) {
  if (gid.x >= P.res.x || gid.y >= P.res.y) { return; }
  let p = vec2i(gid.xy);
  let i = at(p);
  let m1 = gN[i].w;
  var variance = max(accum[i].w - m1 * m1, 0.0) / max(P.spp, 1.0);
  if (P.spp < 4.0) {
    // Too few samples for a per-pixel estimate: borrow one from the neighbourhood.
    let n0 = nrm(gN[i].xyz);
    var s1 = 0.0; var s2 = 0.0; var ws = 0.0;
    for (var y = -2; y <= 2; y++) {
      for (var x = -2; x <= 2; x++) {
        let q = p + vec2i(x, y);
        if (!inside(q)) { continue; }
        let j = at(q);
        let w = max(dot(n0, nrm(gN[j].xyz)), 0.0);
        let l = lum(demod(j));
        s1 += w * l; s2 += w * l * l; ws += w;
      }
    }
    if (ws > 0.0) { s1 /= ws; s2 /= ws; variance = max(variance, max(s2 - s1 * s1, 0.0)); }
  }
  dst[i] = vec4f(demod(i), variance);
}

@compute @workgroup_size(8, 8)
fn atrous(@builtin(global_invocation_id) gid: vec3u) {
  if (gid.x >= P.res.x || gid.y >= P.res.y) { return; }
  let p = vec2i(gid.xy);
  let i = at(p);
  let c = src[i];
  let n = nrm(gN[i].xyz);
  let z = gA[i].w;
  let hi = vec2i(P.res) - 1;

  var v = 0.0; // 3x3 blurred variance steers the luminance weight
  for (var y = -1; y <= 1; y++) {
    for (var x = -1; x <= 1; x++) {
      v += k3(x) * k3(y) * src[at(clamp(p + vec2i(x, y), vec2i(0), hi))].w;
    }
  }
  let lc = lum(c.xyz);
  let phiL = P.sigmaL * sqrt(max(v, 0.0)) + 1e-5;
  let step = i32(P.stepSize);

  var sum = vec3f(0.0); var sumV = 0.0; var ws = 0.0;
  for (var y = -2; y <= 2; y++) {
    for (var x = -2; x <= 2; x++) {
      let q = p + vec2i(x, y) * step;
      if (!inside(q)) { continue; }
      let j = at(q);
      let s = src[j];
      let wl = exp(-abs(lc - lum(s.xyz)) / phiL);
      let wn = pow(max(dot(n, nrm(gN[j].xyz)), 1e-4), P.sigmaN);
      let wz = exp(-abs(z - gA[j].w) / (P.sigmaZ * max(z, 1e-2) * f32(step) + 1e-4));
      let w = k5(x) * k5(y) * wl * wn * wz;
      sum += w * s.xyz; sumV += w * w * s.w; ws += w;
    }
  }
  dst[i] = vec4f(sum / ws, sumV / (ws * ws));
}
`;

export const DISPLAY = /* wgsl */ `// Display: tone mapping and debug views, drawn as one full-screen triangle.

struct Display {
  res: vec2u, pad: vec2u,
  exposure: f32, mode: u32, denoise: u32, spp: f32,
};

@group(0) @binding(0) var<uniform> D: Display;
@group(0) @binding(1) var<storage, read> accum: array<vec4f>;
@group(0) @binding(2) var<storage, read> gA: array<vec4f>;
@group(0) @binding(3) var<storage, read> gN: array<vec4f>;
@group(0) @binding(4) var<storage, read> den: array<vec4f>;

struct VOut { @builtin(position) pos: vec4f, @location(0) uv: vec2f };

@vertex
fn vs(@builtin(vertex_index) i: u32) -> VOut {
  let p = vec2f(f32((i << 1u) & 2u), f32(i & 2u));
  var o: VOut;
  o.pos = vec4f(p * 2.0 - 1.0, 0.0, 1.0);
  o.uv = vec2f(p.x, 1.0 - p.y);
  return o;
}

// ACES filmic fit (Narkowicz). Swap in your own curve here.
fn tonemap(x: vec3f) -> vec3f {
  return clamp((x * (2.51 * x + 0.03)) / (x * (2.43 * x + 0.59) + 0.14), vec3f(0.0), vec3f(1.0));
}
fn toSrgb(c: vec3f) -> vec3f {
  return select(1.055 * pow(c, vec3f(1.0 / 2.4)) - 0.055, c * 12.92, c <= vec3f(0.0031308));
}
fn ramp(x0: f32) -> vec3f {
  let x = clamp(x0, 0.0, 1.0);
  return clamp(vec3f(x * 2.0 - 0.3, 1.0 - abs(x * 2.0 - 1.0) * 1.2, 1.0 - x * 2.0), vec3f(0.0), vec3f(1.0));
}

@fragment
fn fs(in: VOut) -> @location(0) vec4f {
  let px = min(vec2u(in.uv * vec2f(D.res)), D.res - 1u);
  let i = px.y * D.res.x + px.x;
  if (D.mode == 1u) { return vec4f(toSrgb(clamp(gA[i].xyz, vec3f(0.0), vec3f(1.0))), 1.0); }
  if (D.mode == 2u) {
    let n = gN[i].xyz;
    return vec4f(n / max(length(n), 1e-6) * 0.5 + 0.5, 1.0);
  }
  if (D.mode == 3u) {
    var v = max(accum[i].w - gN[i].w * gN[i].w, 0.0) / max(D.spp, 1.0);
    if (D.denoise == 1u) { v = den[i].w; }
    return vec4f(ramp(sqrt(v) * 2.0), 1.0);
  }
  if (D.mode == 4u) { return vec4f(accum[i].xyz, 1.0); }
  var c = accum[i].xyz;
  if (D.denoise == 1u) { c = den[i].xyz * max(gA[i].xyz, vec3f(1e-3)); }
  return vec4f(toSrgb(tonemap(c * D.exposure)), 1.0);
}
`;

export const BUILD = /* wgsl */ `// GPU BVH builder: a linear BVH (Karras 2012) over Morton-sorted centroids.
// The host runs these entry points in order, one dispatch each:
//   computeBounds - centroid bounds of the scene (workgroup, then global atomics)
//   computeMorton - 30-bit Morton code per triangle, padded to a power of two
//   sortInit, sortGlobal, sortMerge - bitonic sort of (code, triangle) pairs
//   makeLeaves    - one leaf per triangle, in sorted order
//   makeInternal  - each of the n-1 inner nodes finds its range and split alone
//   refit         - bottom-up boxes; a node is filled once both children were
//                   filled in an earlier pass (the host runs 66 passes)
// Node layout: internal nodes 0..n-2 (0 is the root), leaves n-1..2n-2.
// Saving an edit here rebuilds the BVH and restarts accumulation.

struct Params { n: u32, n2: u32, k: u32, j: u32, level: u32, pad0: u32, pad1: u32, pad2: u32 };
struct Node { bmin: vec3f, a: u32, bmax: vec3f, b: u32 };

@group(0) @binding(0) var<uniform> P: Params;
@group(0) @binding(1) var<storage, read> tris: array<vec4f>;
@group(0) @binding(2) var<storage, read_write> sceneBox: array<atomic<u32>, 6>;
@group(0) @binding(3) var<storage, read_write> keys: array<u32>;
@group(0) @binding(4) var<storage, read_write> vals: array<u32>;
@group(0) @binding(5) var<storage, read_write> nodes: array<Node>;
@group(0) @binding(6) var<storage, read_write> ready: array<u32>;

const LEAF = 0x80000000u;
const NOT_READY = 0xffffffffu;

fn triMin(i: u32) -> vec3f { let a = tris[3u * i].xyz; return min(a, min(a + tris[3u * i + 1u].xyz, a + tris[3u * i + 2u].xyz)); }
fn triMax(i: u32) -> vec3f { let a = tris[3u * i].xyz; return max(a, max(a + tris[3u * i + 1u].xyz, a + tris[3u * i + 2u].xyz)); }
fn centroid(i: u32) -> vec3f { return (triMin(i) + triMax(i)) * 0.5; }

// Floats mapped to u32 so that integer order matches float order.
fn f2u(f: f32) -> u32 { let b = bitcast<u32>(f); return select(b | 0x80000000u, ~b, (b & 0x80000000u) != 0u); }
fn u2f(u: u32) -> f32 { return select(bitcast<f32>(~u), bitcast<f32>(u & 0x7fffffffu), (u & 0x80000000u) != 0u); }

var<workgroup> wb: array<atomic<u32>, 6>;

@compute @workgroup_size(256)
fn computeBounds(@builtin(global_invocation_id) g: vec3u, @builtin(local_invocation_index) li: u32) {
  if (li < 3u) { atomicStore(&wb[li], 0xffffffffu); } else if (li < 6u) { atomicStore(&wb[li], 0u); }
  workgroupBarrier();
  if (g.x < P.n) {
    let c = centroid(g.x);
    atomicMin(&wb[0], f2u(c.x)); atomicMin(&wb[1], f2u(c.y)); atomicMin(&wb[2], f2u(c.z));
    atomicMax(&wb[3], f2u(c.x)); atomicMax(&wb[4], f2u(c.y)); atomicMax(&wb[5], f2u(c.z));
  }
  workgroupBarrier();
  if (li < 3u) { atomicMin(&sceneBox[li], atomicLoad(&wb[li])); }
  else if (li < 6u) { atomicMax(&sceneBox[li], atomicLoad(&wb[li])); }
}

fn expandBits(x: u32) -> u32 {
  var v = x & 1023u;
  v = (v * 0x00010001u) & 0xFF0000FFu;
  v = (v * 0x00000101u) & 0x0F00F00Fu;
  v = (v * 0x00000011u) & 0xC30C30C3u;
  v = (v * 0x00000005u) & 0x49249249u;
  return v;
}

@compute @workgroup_size(256)
fn computeMorton(@builtin(global_invocation_id) g: vec3u) {
  let i = g.x;
  if (i >= P.n2) { return; }
  if (i >= P.n) { keys[i] = 0xffffffffu; vals[i] = 0xffffffffu; return; }
  let lo = vec3f(u2f(atomicLoad(&sceneBox[0])), u2f(atomicLoad(&sceneBox[1])), u2f(atomicLoad(&sceneBox[2])));
  let hi = vec3f(u2f(atomicLoad(&sceneBox[3])), u2f(atomicLoad(&sceneBox[4])), u2f(atomicLoad(&sceneBox[5])));
  let q = clamp((centroid(i) - lo) / max(hi - lo, vec3f(1e-20)), vec3f(0.0), vec3f(1.0)) * 1023.0;
  keys[i] = (expandBits(u32(q.x)) << 2u) | (expandBits(u32(q.y)) << 1u) | expandBits(u32(q.z));
  vals[i] = i;
}

// (code, triangle) pairs are compared as one 64-bit key, so every key is unique.
fn greater(ka: u32, va: u32, kb: u32, vb: u32) -> bool { return ka > kb || (ka == kb && va > vb); }

@compute @workgroup_size(256)
fn sortGlobal(@builtin(global_invocation_id) g: vec3u) {
  let t = g.x;
  let i = 2u * P.j * (t / P.j) + (t % P.j);
  let l = i + P.j;
  if (l >= P.n2) { return; }
  let ka = keys[i]; let kb = keys[l]; let va = vals[i]; let vb = vals[l];
  if (greater(ka, va, kb, vb) == ((i & P.k) == 0u)) {
    keys[i] = kb; keys[l] = ka; vals[i] = vb; vals[l] = va;
  }
}

// Blocks of 512 pairs sorted in workgroup memory: every step with j <= 256.
var<workgroup> sk: array<u32, 512>;
var<workgroup> sv: array<u32, 512>;

fn localSteps(base: u32, t: u32, k: u32, jStart: u32) {
  var j = jStart;
  loop {
    if (j == 0u) { break; }
    workgroupBarrier();
    let i = 2u * j * (t / j) + (t % j);
    let l = i + j;
    let ka = sk[i]; let kb = sk[l]; let va = sv[i]; let vb = sv[l];
    if (greater(ka, va, kb, vb) == (((base + i) & k) == 0u)) {
      sk[i] = kb; sk[l] = ka; sv[i] = vb; sv[l] = va;
    }
    j = j >> 1u;
  }
}
fn loadBlock(base: u32, t: u32) {
  sk[t] = keys[base + t]; sk[t + 256u] = keys[base + t + 256u];
  sv[t] = vals[base + t]; sv[t + 256u] = vals[base + t + 256u];
}
fn storeBlock(base: u32, t: u32) {
  workgroupBarrier();
  keys[base + t] = sk[t]; keys[base + t + 256u] = sk[t + 256u];
  vals[base + t] = sv[t]; vals[base + t + 256u] = sv[t + 256u];
}

@compute @workgroup_size(256)
fn sortInit(@builtin(workgroup_id) wg: vec3u, @builtin(local_invocation_index) t: u32) {
  let base = wg.x * 512u;
  loadBlock(base, t);
  var k = 2u;
  loop {
    if (k > 512u) { break; }
    localSteps(base, t, k, k >> 1u);
    k = k << 1u;
  }
  storeBlock(base, t);
}

@compute @workgroup_size(256)
fn sortMerge(@builtin(workgroup_id) wg: vec3u, @builtin(local_invocation_index) t: u32) {
  let base = wg.x * 512u;
  loadBlock(base, t);
  localSteps(base, t, P.k, 256u);
  storeBlock(base, t);
}

@compute @workgroup_size(256)
fn makeLeaves(@builtin(global_invocation_id) g: vec3u) {
  let j = g.x;
  if (j >= P.n) { return; }
  let tri = vals[j];
  nodes[P.n - 1u + j] = Node(triMin(tri), tri, triMax(tri), 1u | LEAF);
  ready[P.n - 1u + j] = 0u;
}

// Length of the common prefix of keys i and j (ties broken by index).
fn delta(i: i32, j: i32) -> i32 {
  if (j < 0 || j >= i32(P.n)) { return -1; }
  let a = keys[i]; let b = keys[j];
  if (a == b) { return 32 + i32(countLeadingZeros(u32(i) ^ u32(j))); }
  return i32(countLeadingZeros(a ^ b));
}

@compute @workgroup_size(256)
fn makeInternal(@builtin(global_invocation_id) g: vec3u) {
  if (g.x + 1u >= P.n) { return; }
  let i = i32(g.x);
  let d = select(-1, 1, delta(i, i + 1) > delta(i, i - 1));
  // Find the far end of this node's key range.
  let dmin = delta(i, i - d);
  var lmax = 2;
  loop { if (delta(i, i + lmax * d) <= dmin) { break; } lmax *= 2; }
  var l = 0;
  var t = lmax / 2;
  loop { if (t < 1) { break; } if (delta(i, i + (l + t) * d) > dmin) { l += t; } t /= 2; }
  let j = i + l * d;
  // Binary search for the split: where the highest differing bit flips.
  let dnode = delta(i, j);
  var s = 0;
  var div = 2;
  loop {
    let step = (l + div - 1) / div;
    if (delta(i, i + (s + step) * d) > dnode) { s += step; }
    if (step <= 1) { break; }
    div *= 2;
  }
  let gamma = i + s * d + min(d, 0);
  let leaves = i32(P.n) - 1;
  let left = select(u32(gamma), u32(leaves + gamma), min(i, j) == gamma);
  let right = select(u32(gamma + 1), u32(leaves + gamma + 1), max(i, j) == gamma + 1);
  nodes[i] = Node(vec3f(0.0), left, vec3f(0.0), right);
  ready[i] = NOT_READY;
}

@compute @workgroup_size(256)
fn refit(@builtin(global_invocation_id) g: vec3u) {
  if (g.x + 1u >= P.n) { return; }
  let i = g.x;
  if (ready[i] != NOT_READY) { return; }
  let L = nodes[i].a; let R = nodes[i].b;
  // Only trust children finished in an earlier pass, never this one.
  if (ready[L] >= P.level || ready[R] >= P.level) { return; }
  let lb = nodes[L]; let rb = nodes[R];
  nodes[i].bmin = min(lb.bmin, rb.bmin);
  nodes[i].bmax = max(lb.bmax, rb.bmax);
  ready[i] = P.level;
}
`;
