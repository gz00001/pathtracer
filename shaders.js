// Default WGSL sources. Each one is shown, editable, in the shader editor.

export const TRACE = /* wgsl */ `// Path tracer kernel: one invocation per pixel, progressive.
// Ctrl/Cmd+Enter recompiles and restarts accumulation.
// Keep the @group/@binding declarations as they are.
//
// Materials follow glTF's metallic-roughness model: GGX microfacet reflection
// (sampled from the visible normals), Lambert diffuse under a Fresnel layer,
// and smooth or rough transmission with absorption inside the volume.
// Direct light comes from emissive triangles and the environment map. Both are
// importance-sampled and combined with BSDF sampling by multiple importance
// sampling (power heuristic).

struct Uniforms {
  camPos: vec3f, frame: u32,
  camFwd: vec3f, spp: u32,
  camRight: vec3f, maxBounces: u32,
  camUp: vec3f, lightCount: u32,
  res: vec2u, triCount: u32, flags: u32,       // flags: 1 heat view, 2 environment on, 4 alpha-tested materials
  envRot: vec2f, lightTotal: f32, envProb: f32, // envRot = (cos, sin) of the environment's turn about +y
  tanHalfFov: f32, aperture: f32, focusDist: f32, seed: u32,
  envSize: vec2u, envScale: f32, clampLum: f32, // clampLum 0 = no firefly clamp
};

// BVH node (32 bytes), built on the GPU (or the CPU, if chosen).
// Interior: children a and b. Leaf: b has the top bit set; it holds
// (b & 0x7fffffff) triangles starting at a.
struct Node { bmin: vec3f, a: u32, bmax: vec3f, b: u32 };

struct Material {
  base: vec4f,  // base colour (linear) and alpha
  emit: vec4f,  // emitted radiance (rgb), normal-map strength (w)
  pbr: vec4f,   // metallic, roughness, transmission, index of refraction
  misc: vec4f,  // specular weight, alpha mode (-1 opaque, 0..1 cutoff, 2 blend), thin-walled (1), unused
  vol: vec4f,   // absorption colour, absorption distance (0 = clear)
  tex: vec4u,   // texture layers: base colour, metal-rough, normal, emission (NONE = no texture)
};
struct Light { tri: u32, area: f32, cdf: f32, pad: f32 };
struct Hit { t: f32, u: f32, v: f32, tri: u32 };
struct Sample { color: vec3f, albedo: vec3f, normal: vec3f, depth: f32 };

@group(0) @binding(0) var<uniform> U: Uniforms;
@group(0) @binding(1) var<storage, read> nodes: array<Node>;
@group(0) @binding(2) var<storage, read> tris: array<vec4f>;   // per triangle: v0 (+material in w), edge1, edge2
@group(0) @binding(3) var<storage, read> attrs: array<vec4u>;  // per triangle: packed normals + tangent, uvs
@group(0) @binding(4) var<storage, read> mats: array<Material>;
@group(0) @binding(5) var<storage, read> lights: array<Light>;
@group(0) @binding(6) var<storage, read> envCdf: array<f32>;   // a CDF per row, then the CDF over rows
@group(0) @binding(7) var<storage, read_write> film: array<vec4f>; // 3 planes: radiance, guides (albedo, depth), (normal, luminance)
@group(0) @binding(8) var texs: texture_2d_array<f32>;
@group(0) @binding(9) var samp: sampler;
@group(0) @binding(10) var envTex: texture_2d<f32>;
@group(0) @binding(11) var envSamp: sampler;

const PI = 3.14159265;
const NO_HIT = 0xffffffffu;
const NONE = 0xffffffffu;
const LEAF = 0x80000000u;

var<private> rngState: u32;
var<private> heat: f32;

fn pcg(v: u32) -> u32 {
  let s = v * 747796405u + 2891336453u;
  let w = ((s >> ((s >> 28u) + 4u)) ^ s) * 277803737u;
  return (w >> 22u) ^ w;
}
fn rand() -> f32 { rngState = pcg(rngState); return f32(rngState >> 8u) * (1.0 / 16777216.0); }
fn lum(c: vec3f) -> f32 { return dot(c, vec3f(0.2126, 0.7152, 0.0722)); }
// Firefly clamp: caps the luminance of one indirect contribution (0 turns it off).
fn clampLum(c: vec3f) -> vec3f {
  let l = lum(c);
  if (U.clampLum <= 0.0 || l <= U.clampLum) { return c; }
  return c * (U.clampLum / l);
}
fn powerH(a: f32, b: f32) -> f32 { let a2 = a * a; return a2 / max(a2 + b * b, 1e-30); }
fn srgbToLinear(c: vec3f) -> vec3f { return select(pow((c + 0.055) / 1.055, vec3f(2.4)), c / 12.92, c <= vec3f(0.04045)); }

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

fn heatRamp(x0: f32) -> vec3f {
  let x = clamp(x0, 0.0, 1.0);
  return clamp(vec3f(x * 2.0 - 0.3, 1.0 - abs(x * 2.0 - 1.0) * 1.2, 1.0 - x * 2.0), vec3f(0.0), vec3f(1.0));
}

/* ---------- geometry ---------- */

fn octDecode(p: u32) -> vec3f {
  let e = unpack2x16snorm(p);
  var v = vec3f(e.x, e.y, 1.0 - abs(e.x) - abs(e.y));
  let t = max(-v.z, 0.0);
  v.x += select(t, -t, v.x >= 0.0);
  v.y += select(t, -t, v.y >= 0.0);
  return normalize(v);
}
fn triMat(i: u32) -> u32 { return bitcast<u32>(tris[3u * i].w); }
fn triUV(i: u32, u: f32, v: f32) -> vec2f {
  let B = attrs[3u * i + 1u]; let C = attrs[3u * i + 2u];
  return bitcast<vec2f>(B.xy) * (1.0 - u - v) + bitcast<vec2f>(B.zw) * u + bitcast<vec2f>(C.xy) * v;
}
fn tex(layer: u32, uv: vec2f) -> vec4f { return textureSampleLevel(texs, samp, uv, layer, 0.0); }

// Alpha-tested and alpha-blended surfaces: is the surface there at this point?
fn opaqueAt(i: u32, u: f32, v: f32) -> bool {
  if ((U.flags & 4u) == 0u) { return true; }
  let m = mats[triMat(i)];
  let mode = m.misc.y;
  if (mode < 0.0) { return true; }
  var a = m.base.a;
  if (m.tex.x != NONE) { a *= tex(m.tex.x, triUV(i, u, v)).a; }
  if (mode > 1.5) { return rand() < a; }
  return a >= mode;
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
        if (h.x < best.t && opaqueAt(i, h.y, h.z)) { best = Hit(h.x, h.y, h.z, i); }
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
        let h = triHit(ro, rd, i);
        if (h.x < tmax && opaqueAt(i, h.y, h.z)) { return true; }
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

/* ---------- environment ---------- */

fn rotY(d: vec3f, cs: vec2f) -> vec3f { return vec3f(cs.x * d.x - cs.y * d.z, d.y, cs.y * d.x + cs.x * d.z); }
fn envUV(d: vec3f) -> vec2f {
  let r = rotY(d, vec2f(U.envRot.x, -U.envRot.y));
  return vec2f(atan2(r.z, r.x) / (2.0 * PI) + 0.5, acos(clamp(r.y, -1.0, 1.0)) / PI);
}
fn envLe(d: vec3f) -> vec3f {
  if ((U.flags & 2u) == 0u) { return vec3f(0.0); }
  return textureSampleLevel(envTex, envSamp, envUV(d), 0.0).rgb * U.envScale;
}
fn cdfAt(i: u32, first: u32) -> f32 { if (i == first) { return 0.0; } return envCdf[i - 1u]; }
// Density (per solid angle) with which envSample picks direction d.
fn envPdf(d: vec3f) -> f32 {
  let W = U.envSize.x; let H = U.envSize.y;
  let uv = envUV(d);
  let c = min(u32(uv.x * f32(W)), W - 1u); let r = min(u32(uv.y * f32(H)), H - 1u);
  let pc = envCdf[r * W + c] - cdfAt(r * W + c, r * W);
  let pr = envCdf[W * H + r] - cdfAt(W * H + r, W * H);
  let st = sin(uv.y * PI);
  return pc * pr * f32(W * H) / (2.0 * PI * PI * max(st, 1e-6));
}
fn search(first: u32, count: u32, x: f32) -> u32 {
  var lo = 0u; var hi = count - 1u;
  loop {
    if (lo >= hi) { break; }
    let mid = (lo + hi) / 2u;
    if (envCdf[first + mid] < x) { lo = mid + 1u; } else { hi = mid; }
  }
  return lo;
}
// Picks a direction in proportion to the environment's brightness: (direction, pdf).
fn envSample() -> vec4f {
  let W = U.envSize.x; let H = U.envSize.y;
  let r1 = rand(); let r2 = rand();
  let r = search(W * H, H, r1);
  let m0 = cdfAt(W * H + r, W * H); let m1 = envCdf[W * H + r];
  let c = search(r * W, W, r2);
  let c0 = cdfAt(r * W + c, r * W); let c1 = envCdf[r * W + c];
  let u = (f32(c) + clamp((r2 - c0) / max(c1 - c0, 1e-12), 0.0, 1.0)) / f32(W);
  let v = (f32(r) + clamp((r1 - m0) / max(m1 - m0, 1e-12), 0.0, 1.0)) / f32(H);
  let phi = (u - 0.5) * 2.0 * PI; let theta = v * PI;
  let st = sin(theta);
  let d = rotY(vec3f(st * cos(phi), cos(theta), st * sin(phi)), U.envRot);
  return vec4f(d, (c1 - c0) * (m1 - m0) * f32(W * H) / (2.0 * PI * PI * max(st, 1e-6)));
}

/* ---------- materials ---------- */

struct Surf {
  base: vec3f, metal: f32,
  emit: vec3f, rough: f32,
  n: vec3f, trans: f32,
  ior: f32, spec: f32, thin: f32, entering: f32, // entering: 1 when the ray arrives from the side the normals face
};

// Everything about the surface at a hit, textures and normal map applied.
// ng is the geometric normal turned to face the incoming ray.
fn surface(i: u32, u: f32, v: f32, ng: vec3f, wo: vec3f, m: Material) -> Surf {
  let A = attrs[3u * i];
  var n = normalize(octDecode(A.x) * (1.0 - u - v) + octDecode(A.y) * u + octDecode(A.z) * v);
  let flip = dot(n, ng) < 0.0;
  let uv = triUV(i, u, v);
  var s: Surf;
  s.base = m.base.rgb; s.metal = m.pbr.x; s.rough = m.pbr.y; s.trans = m.pbr.z; s.ior = max(m.pbr.w, 1.0001);
  s.spec = m.misc.x; s.thin = m.misc.z; s.emit = m.emit.rgb; s.entering = select(1.0, 0.0, flip);
  if (m.tex.x != NONE) { s.base *= srgbToLinear(tex(m.tex.x, uv).rgb); }
  if (m.tex.y != NONE) { let mr = tex(m.tex.y, uv); s.rough *= mr.g; s.metal *= mr.b; }
  if (m.tex.w != NONE) { s.emit *= srgbToLinear(tex(m.tex.w, uv).rgb); }
  if (m.tex.z != NONE) {
    let tn = (tex(m.tex.z, uv).xyz * 2.0 - 1.0) * vec3f(m.emit.w, m.emit.w, 1.0);
    let t0 = octDecode(A.w);
    let T = normalize(t0 - n * dot(n, t0));
    let B = cross(n, T) * bitcast<f32>(attrs[3u * i + 2u].z);
    n = normalize(T * tn.x + B * tn.y + n * max(tn.z, 1e-3));
  }
  if (flip) { n = -n; }
  // Keep the shading normal facing the viewer, or grazing reflections turn black.
  let c = dot(n, wo);
  if (c < 0.01) { n = normalize(n + wo * (0.01 - c)); }
  s.n = n;
  return s;
}

fn ggxD(nh: f32, a2: f32) -> f32 { let d = nh * nh * (a2 - 1.0) + 1.0; return a2 / (PI * d * d); }
fn smithL(c: f32, a2: f32) -> f32 { let c2 = max(c * c, 1e-7); return 0.5 * (sqrt(1.0 + a2 * (1.0 - c2) / c2) - 1.0); }
fn smithG1(c: f32, a2: f32) -> f32 { return 1.0 / (1.0 + smithL(c, a2)); }
fn alphaOf(s: Surf) -> f32 { return max(s.rough * s.rough, 1e-3); }
fn dielF0(s: Surf) -> f32 { let r = (s.ior - 1.0) / (s.ior + 1.0); return min(r * r * s.spec, 1.0); }

// Visible-normal sampling of GGX (Heitz 2018), in the local frame (normal = +z).
fn sampleVNDF(wo: vec3f, a: f32) -> vec3f {
  let vh = normalize(vec3f(a * wo.x, a * wo.y, wo.z));
  let l2 = vh.x * vh.x + vh.y * vh.y;
  let T1 = select(vec3f(1.0, 0.0, 0.0), vec3f(-vh.y, vh.x, 0.0) / sqrt(l2), l2 > 0.0);
  let T2 = cross(vh, T1);
  let r = sqrt(rand()); let phi = 2.0 * PI * rand();
  let t1 = r * cos(phi);
  let sh = 0.5 * (1.0 + vh.z);
  let t2 = (1.0 - sh) * sqrt(max(0.0, 1.0 - t1 * t1)) + sh * r * sin(phi);
  let nh = t1 * T1 + t2 * T2 + sqrt(max(0.0, 1.0 - t1 * t1 - t2 * t2)) * vh;
  return normalize(vec3f(a * nh.x, a * nh.y, max(1e-6, nh.z)));
}

// How often each lobe is chosen: (diffuse, specular, transmission), summing to 1.
fn lobes(s: Surf, nv: f32) -> vec3f {
  let f0 = dielF0(s);
  let fd = f0 + (1.0 - f0) * pow(1.0 - nv, 5.0);
  let opaque = (1.0 - s.metal) * (1.0 - s.trans);
  let w = vec3f(opaque * (1.0 - fd) * max(lum(s.base), 0.04), s.metal + opaque * fd, (1.0 - s.metal) * s.trans);
  let sum = w.x + w.y + w.z;
  if (sum <= 0.0) { return vec3f(0.0); }
  return w / sum;
}

// BSDF of the reflecting lobes times the cosine (rgb), and the density with
// which the lobe sampler below picks wi (w). p = lobe probabilities.
fn evalBSDF(s: Surf, wo: vec3f, wi: vec3f, p: vec3f) -> vec4f {
  let nl = dot(s.n, wi); let nv = dot(s.n, wo);
  if (nl <= 0.0 || nv <= 0.0) { return vec4f(0.0); }
  let h = normalize(wo + wi);
  let nh = max(dot(s.n, h), 0.0); let vh = max(dot(wo, h), 0.0);
  let a2 = alphaOf(s) * alphaOf(s);
  let D = ggxD(nh, a2);
  let spec = D / (4.0 * nl * nv * (1.0 + smithL(nl, a2) + smithL(nv, a2)));
  let w5 = pow(1.0 - vh, 5.0);
  let f0 = dielF0(s);
  let fd = f0 + (1.0 - f0) * w5;
  let fm = s.base + (1.0 - s.base) * w5;
  let opaque = (1.0 - s.metal) * (1.0 - s.trans);
  let f = s.metal * fm * spec + opaque * (fd * spec + (1.0 - fd) * s.base / PI);
  let pdf = p.x * nl / PI + p.y * smithG1(nv, a2) * D / (4.0 * nv);
  return vec4f(f * nl, pdf);
}

fn fresnelDielectric(ci: f32, eta: f32) -> f32 { // eta = n_incident / n_transmitted
  let s2 = eta * eta * (1.0 - ci * ci);
  if (s2 >= 1.0) { return 1.0; }
  let ct = sqrt(1.0 - s2);
  let rs = (eta * ci - ct) / (eta * ci + ct);
  let rp = (ci - eta * ct) / (ci + eta * ct);
  return 0.5 * (rs * rs + rp * rp);
}

// The transmission lobe: reflect or refract through a GGX microfacet, picked by
// Fresnel. Returns (direction, 1 if it went through). Scales tp in place.
fn transmit(s: Surf, wo: vec3f, tp: ptr<function, vec3f>) -> vec4f {
  let a = s.rough * s.rough;
  let F = onb(s.n);
  var h = s.n;
  if (a > 1e-3) { h = F * sampleVNDF(transpose(F) * wo, a); }
  let ci = max(dot(wo, h), 1e-6);
  var wi = reflect(-wo, h);
  var through = 0.0;
  if (s.thin > 0.5) { // an infinitely thin sheet: light passes straight on
    if (rand() >= fresnelDielectric(ci, 1.0 / s.ior)) { wi = wi - 2.0 * dot(wi, s.n) * s.n; through = 1.0; *tp *= s.base; }
  } else {
    let eta = select(s.ior, 1.0 / s.ior, s.entering > 0.5);
    if (rand() >= fresnelDielectric(ci, eta)) {
      wi = refract(-wo, h, eta); through = 1.0;
      if (s.entering > 0.5) { *tp *= s.base; }
    }
  }
  if (a > 1e-3) { *tp *= smithG1(abs(dot(s.n, wi)), a * a); }
  return vec4f(wi, through);
}

/* ---------- lights ---------- */

struct LightSample { dir: vec3f, dist: f32, Le: vec3f, pdf: f32 };

// One light sample: the environment with probability envProb, else an emissive
// triangle picked by power (area times brightness), then a uniform point on it.
fn sampleLight(p: vec3f) -> LightSample {
  var ls: LightSample;
  ls.pdf = 0.0;
  if (rand() < U.envProb) {
    let e = envSample();
    ls.dir = e.xyz; ls.dist = 1e30; ls.Le = envLe(e.xyz); ls.pdf = e.w * U.envProb;
    return ls;
  }
  let r = rand() * U.lightTotal;
  var lo = 0u; var hi = U.lightCount - 1u;
  loop {
    if (lo >= hi) { break; }
    let mid = (lo + hi) / 2u;
    if (lights[mid].cdf < r) { lo = mid + 1u; } else { hi = mid; }
  }
  let i = lights[lo].tri;
  let b = 3u * i;
  let v0 = tris[b]; let e1 = tris[b + 1u].xyz; let e2 = tris[b + 2u].xyz;
  var su = rand(); var sv = rand();
  if (su + sv > 1.0) { su = 1.0 - su; sv = 1.0 - sv; }
  let q = v0.xyz + su * e1 + sv * e2;
  var ln = normalize(cross(e1, e2));
  if (dot(ln, octDecode(attrs[b].x)) < 0.0) { ln = -ln; }
  let d = q - p;
  let dist2 = dot(d, d);
  let dist = sqrt(dist2);
  let wi = d / dist;
  let cosL = -dot(ln, wi);
  if (cosL <= 0.0) { return ls; }
  let m = mats[bitcast<u32>(v0.w)];
  var Le = m.emit.rgb;
  if (m.tex.w != NONE) { Le *= srgbToLinear(tex(m.tex.w, triUV(i, su, sv)).rgb); }
  ls.dir = wi; ls.dist = dist * 0.999; ls.Le = Le;
  ls.pdf = (1.0 - U.envProb) * lum(m.emit.rgb) / U.lightTotal * dist2 / cosL;
  return ls;
}

/* ---------- paths ---------- */

fn radiance(ro0: vec3f, rd0: vec3f) -> Sample {
  var s = Sample(vec3f(0.0), vec3f(1.0), -rd0, 1e4);
  var guided = false;
  var ro = ro0; var rd = rd0;
  var tp = vec3f(1.0);
  var L = vec3f(0.0);
  var prevPdf = 0.0;      // BSDF density of the last bounce direction
  var prevNEE = false;    // whether that bounce also sampled a light (then hits are MIS-weighted)
  var sigma = vec3f(0.0); // absorption of the medium the ray travels in
  var travelled = 0.0;
  let hasLights = U.lightCount > 0u || (U.flags & 2u) != 0u;

  for (var bounce = 0u; bounce <= U.maxBounces; bounce++) {
    let h = traceClosest(ro, rd);
    if (bounce == 0u && (U.flags & 1u) != 0u) { s.color = heatRamp(heat / 120.0); return s; }

    if (h.tri == NO_HIT) {
      var e = tp * envLe(rd);
      if (prevNEE) { e *= powerH(prevPdf, U.envProb * envPdf(rd)); }
      if (bounce > 1u) { e = clampLum(e); }
      L += e;
      if (!guided) { s.albedo = tp; }
      break;
    }
    tp *= exp(-sigma * h.t);

    let b = 3u * h.tri;
    let v0 = tris[b]; let e1 = tris[b + 1u].xyz; let e2 = tris[b + 2u].xyz;
    let m = mats[bitcast<u32>(v0.w)];
    let p = ro + rd * h.t;
    travelled += h.t;
    var ng = normalize(cross(e1, e2));
    if (dot(rd, ng) > 0.0) { ng = -ng; }
    let wo = -rd;
    let sf = surface(h.tri, h.u, h.v, ng, wo, m);

    let emissive = sf.entering > 0.5 && max(sf.emit.r, max(sf.emit.g, sf.emit.b)) > 0.0;
    if (emissive) {
      var e = tp * sf.emit;
      if (prevNEE) {
        let pdfL = (1.0 - U.envProb) * lum(m.emit.rgb) / U.lightTotal * h.t * h.t / max(dot(ng, wo), 1e-6);
        e *= powerH(prevPdf, pdfL);
      }
      if (bounce > 1u) { e = clampLum(e); }
      L += e;
    }
    if (bounce == 0u) { s.normal = sf.n; s.depth = travelled; }
    // Denoiser guides come from the first rough-looking surface, seen through glass and mirrors.
    if (!guided && (emissive || (sf.trans < 0.5 && (sf.metal < 0.5 || sf.rough > 0.3)))) {
      s.albedo = tp * select(sf.base, vec3f(1.0), emissive);
      s.normal = sf.n; s.depth = travelled; guided = true;
    }
    if (bounce == U.maxBounces) { break; }

    let eps = 1e-4 * (1.0 + max(abs(p.x), max(abs(p.y), abs(p.z))));
    let nv = dot(sf.n, wo);
    let lp = lobes(sf, nv);
    if (lp.x + lp.y + lp.z <= 0.0) { break; }

    // Next event estimation, MIS-weighted against BSDF sampling.
    prevNEE = hasLights && (lp.x > 0.0 || (lp.y > 0.0 && sf.rough > 0.03));
    if (prevNEE) {
      let pl = p + ng * eps;
      let ls = sampleLight(pl);
      if (ls.pdf > 0.0) {
        let fb = evalBSDF(sf, wo, ls.dir, lp);
        if (fb.w > 0.0 && dot(ls.dir, ng) > 0.0 && max(fb.r, max(fb.g, fb.b)) > 0.0 && !occluded(pl, ls.dir, ls.dist)) {
          var c = tp * fb.rgb * ls.Le * (powerH(ls.pdf, fb.w) / ls.pdf);
          if (bounce > 0u) { c = clampLum(c); }
          L += c;
        }
      }
    }

    // Continue the path through one lobe.
    let r = rand();
    if (r < lp.z) {
      let t = transmit(sf, wo, &tp);
      tp /= lp.z;
      rd = t.xyz;
      let below = dot(rd, ng) < 0.0;
      if (below != (t.w > 0.5) || dot(rd, rd) < 0.5) { break; }
      if (t.w > 0.5 && sf.thin < 0.5) {
        sigma = vec3f(0.0);
        if (sf.entering > 0.5 && m.vol.w > 0.0) { sigma = -log(max(m.vol.rgb, vec3f(1e-4))) / m.vol.w; }
      }
      prevNEE = false;
    } else {
      var wi: vec3f;
      if (r < lp.z + lp.y) {
        let F = onb(sf.n);
        wi = reflect(-wo, F * sampleVNDF(transpose(F) * wo, alphaOf(sf)));
      } else {
        wi = cosineSample(sf.n);
      }
      let fb = evalBSDF(sf, wo, wi, lp);
      if (fb.w <= 0.0 || dot(wi, ng) <= 0.0) { break; }
      tp *= fb.rgb / fb.w;
      rd = wi; prevPdf = fb.w;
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
  let N = U.res.x * U.res.y;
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
    if (!all(col >= vec3f(0.0)) || !all(col < vec3f(1e6))) { col = vec3f(0.0); }
    let ld = lum(col / max(s.albedo, vec3f(1e-3)));
    c += col; alb += s.albedo; nor += s.normal; dep += s.depth;
    m1 += ld; m2 += ld * ld;
  }
  let k = 1.0 / f32(U.spp);
  let a = vec4f(c * k, m2 * k);
  let g = vec4f(alb * k, dep * k);
  let nn = vec4f(nor * k, m1 * k);
  if (U.frame == 0u) {
    film[idx] = a; film[N + idx] = g; film[2u * N + idx] = nn;
  } else {
    let w = 1.0 / f32(U.frame + 1u);
    film[idx] = mix(film[idx], a, w);
    film[N + idx] = mix(film[N + idx], g, w);
    film[2u * N + idx] = mix(film[2u * N + idx], nn, w);
  }
}
`;

export const DENOISE = /* wgsl */ `// Post: denoiser and bloom.
// Denoiser: edge-avoiding a-trous wavelet filter (SVGF-style, spatial only).
//   prep   - divides out albedo and estimates per-pixel variance of the mean
//   atrous - one 5x5 pass with holes; run with step 1, 2, 4, 8, 16
// Luminance edge-stopping scales with the variance, so the filter fades out
// by itself as samples accumulate.
// Bloom: the light a real lens scatters around bright points.
//   bloomPrep - the image at half resolution
//   bloomBlur - a wide blur, one 5x5 pass with holes per step (1 to 32)
// The display pass mixes a little of the blurred image back in.

struct Params {
  res: vec2u, stepSize: u32, spp: f32,
  sigmaL: f32, sigmaN: f32, sigmaZ: f32, denoised: u32,
};

@group(0) @binding(0) var<uniform> P: Params;
@group(0) @binding(1) var<storage, read> film: array<vec4f>; // radiance, guides (albedo, depth), (normal, luminance)
@group(0) @binding(2) var<storage, read> src: array<vec4f>;
@group(0) @binding(3) var<storage, read_write> dst: array<vec4f>;

fn lum(c: vec3f) -> f32 { return dot(c, vec3f(0.2126, 0.7152, 0.0722)); }
fn pixCount() -> u32 { return P.res.x * P.res.y; }
fn accum(i: u32) -> vec4f { return film[i]; }
fn gA(i: u32) -> vec4f { return film[pixCount() + i]; }
fn gN(i: u32) -> vec4f { return film[2u * pixCount() + i]; }
fn at(p: vec2i) -> u32 { return u32(p.y) * P.res.x + u32(p.x); }
fn inside(p: vec2i) -> bool { return p.x >= 0 && p.y >= 0 && p.x < i32(P.res.x) && p.y < i32(P.res.y); }
fn demod(i: u32) -> vec3f { return accum(i).xyz / max(gA(i).xyz, vec3f(1e-3)); }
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
  let m1 = gN(i).w;
  var variance = max(accum(i).w - m1 * m1, 0.0) / max(P.spp, 1.0);
  if (P.spp < 4.0) {
    // Too few samples for a per-pixel estimate: borrow one from the neighbourhood.
    let n0 = nrm(gN(i).xyz);
    var s1 = 0.0; var s2 = 0.0; var ws = 0.0;
    for (var y = -2; y <= 2; y++) {
      for (var x = -2; x <= 2; x++) {
        let q = p + vec2i(x, y);
        if (!inside(q)) { continue; }
        let j = at(q);
        let w = max(dot(n0, nrm(gN(j).xyz)), 0.0);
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
  let n = nrm(gN(i).xyz);
  let z = gA(i).w;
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
      let wn = pow(max(dot(n, nrm(gN(j).xyz)), 1e-4), P.sigmaN);
      let wz = exp(-abs(z - gA(j).w) / (P.sigmaZ * max(z, 1e-2) * f32(step) + 1e-4));
      let w = k5(x) * k5(y) * wl * wn * wz;
      sum += w * s.xyz; sumV += w * w * s.w; ws += w;
    }
  }
  dst[i] = vec4f(sum / ws, sumV / (ws * ws));
}

fn halfRes() -> vec2u { return (P.res + 1u) / 2u; }

@compute @workgroup_size(8, 8)
fn bloomPrep(@builtin(global_invocation_id) gid: vec3u) {
  let hr = halfRes();
  if (gid.x >= hr.x || gid.y >= hr.y) { return; }
  var c = vec3f(0.0); var k = 0.0;
  for (var y = 0u; y < 2u; y++) {
    for (var x = 0u; x < 2u; x++) {
      let q = gid.xy * 2u + vec2u(x, y);
      if (q.x >= P.res.x || q.y >= P.res.y) { continue; }
      let i = q.y * P.res.x + q.x;
      var v = accum(i).xyz;
      if (P.denoised == 1u) { v = src[i].xyz * max(gA(i).xyz, vec3f(1e-3)); }
      c += v; k += 1.0;
    }
  }
  dst[gid.y * hr.x + gid.x] = vec4f(c / k, 1.0);
}

@compute @workgroup_size(8, 8)
fn bloomBlur(@builtin(global_invocation_id) gid: vec3u) {
  let hr = halfRes();
  if (gid.x >= hr.x || gid.y >= hr.y) { return; }
  let p = vec2i(gid.xy);
  let hi = vec2i(hr) - 1;
  let step = i32(P.stepSize);
  var sum = vec3f(0.0);
  for (var y = -2; y <= 2; y++) {
    for (var x = -2; x <= 2; x++) {
      let q = clamp(p + vec2i(x, y) * step, vec2i(0), hi);
      sum += k5(x) * k5(y) * src[u32(q.y) * hr.x + u32(q.x)].xyz;
    }
  }
  dst[gid.y * hr.x + gid.x] = vec4f(sum, 1.0);
}
`;

export const DISPLAY = /* wgsl */ `// Display: bloom, exposure, tone mapping and debug views, drawn as one full-screen triangle.

struct Display {
  res: vec2u, bloomRes: vec2u,
  exposure: f32, mode: u32, denoise: u32, spp: f32,
  tone: u32, bloom: f32, pad0: f32, pad1: f32,
};

@group(0) @binding(0) var<uniform> D: Display;
@group(0) @binding(1) var<storage, read> film: array<vec4f>; // radiance, guides (albedo, depth), (normal, luminance)
@group(0) @binding(2) var<storage, read> den: array<vec4f>;
@group(0) @binding(3) var<storage, read> glow: array<vec4f>;

struct VOut { @builtin(position) pos: vec4f, @location(0) uv: vec2f };

@vertex
fn vs(@builtin(vertex_index) i: u32) -> VOut {
  let p = vec2f(f32((i << 1u) & 2u), f32(i & 2u));
  var o: VOut;
  o.pos = vec4f(p * 2.0 - 1.0, 0.0, 1.0);
  o.uv = vec2f(p.x, 1.0 - p.y);
  return o;
}

// AgX (Troy Sobotka), with Benjamin Wrensch's polynomial fit of its curve.
fn agx(c: vec3f) -> vec3f {
  let inset = mat3x3f(0.842479062253094, 0.0423282422610123, 0.0423756549057051,
                      0.0784335999999992, 0.878468636469772, 0.0784336,
                      0.0792237451477643, 0.0791661274605434, 0.879142973793104);
  let outset = mat3x3f(1.19687900512017, -0.0528968517574562, -0.0529716355144438,
                       -0.0980208811401368, 1.15190312990417, -0.0980434501171241,
                       -0.0990297440797205, -0.0989611768448433, 1.15107367264116);
  let lo = -12.47393; let hi = 4.026069;
  var x = clamp((log2(max(inset * c, vec3f(1e-10))) - lo) / (hi - lo), vec3f(0.0), vec3f(1.0));
  let x2 = x * x; let x4 = x2 * x2;
  x = 15.5 * x4 * x2 - 40.14 * x4 * x + 31.96 * x4 - 6.868 * x2 * x + 0.4298 * x2 + 0.1191 * x - 0.00232;
  return pow(max(outset * x, vec3f(0.0)), vec3f(2.2));
}
// ACES filmic fit (Narkowicz).
fn aces(x: vec3f) -> vec3f {
  return clamp((x * (2.51 * x + 0.03)) / (x * (2.43 * x + 0.59) + 0.14), vec3f(0.0), vec3f(1.0));
}
// Khronos PBR Neutral: keeps base colours as authored, compresses only highlights.
fn neutral(c0: vec3f) -> vec3f {
  let start = 0.76; let desat = 0.15;
  let x = min(c0.r, min(c0.g, c0.b));
  var c = c0 - select(0.04, x - 6.25 * x * x, x < 0.08);
  let peak = max(c.r, max(c.g, c.b));
  if (peak < start) { return c; }
  let d = 1.0 - start;
  let np = 1.0 - d * d / (peak + d - start);
  c *= np / peak;
  return mix(c, vec3f(np), 1.0 - 1.0 / (desat * (peak - np) + 1.0));
}
fn tonemap(x: vec3f) -> vec3f {
  if (D.tone == 1u) { return aces(x); }
  if (D.tone == 2u) { return neutral(x); }
  if (D.tone == 3u) { return clamp(x, vec3f(0.0), vec3f(1.0)); }
  return agx(x);
}
fn toSrgb(c: vec3f) -> vec3f {
  let x = clamp(c, vec3f(0.0), vec3f(1.0));
  return select(1.055 * pow(x, vec3f(1.0 / 2.4)) - 0.055, x * 12.92, x <= vec3f(0.0031308));
}
fn ramp(x0: f32) -> vec3f {
  let x = clamp(x0, 0.0, 1.0);
  return clamp(vec3f(x * 2.0 - 0.3, 1.0 - abs(x * 2.0 - 1.0) * 1.2, 1.0 - x * 2.0), vec3f(0.0), vec3f(1.0));
}
// The half-resolution bloom buffer, filtered bilinearly.
fn bloomAt(px: vec2f) -> vec3f {
  let q = px * 0.5 - 0.5;
  let f = fract(q);
  let b = vec2i(floor(q));
  let hi = vec2i(D.bloomRes) - 1;
  var c = vec3f(0.0);
  for (var y = 0; y < 2; y++) {
    for (var x = 0; x < 2; x++) {
      let p = clamp(b + vec2i(x, y), vec2i(0), hi);
      let w = select(1.0 - f.x, f.x, x == 1) * select(1.0 - f.y, f.y, y == 1);
      c += w * glow[u32(p.y) * D.bloomRes.x + u32(p.x)].xyz;
    }
  }
  return c;
}

@fragment
fn fs(in: VOut) -> @location(0) vec4f {
  let px = min(vec2u(in.uv * vec2f(D.res)), D.res - 1u);
  let i = px.y * D.res.x + px.x;
  let n = D.res.x * D.res.y;
  if (D.mode == 1u) { return vec4f(toSrgb(film[n + i].xyz), 1.0); }
  if (D.mode == 2u) {
    let v = film[2u * n + i].xyz;
    return vec4f(v / max(length(v), 1e-6) * 0.5 + 0.5, 1.0);
  }
  if (D.mode == 3u) {
    var v = max(film[i].w - film[2u * n + i].w * film[2u * n + i].w, 0.0) / max(D.spp, 1.0);
    if (D.denoise == 1u) { v = den[i].w; }
    return vec4f(ramp(sqrt(v) * 2.0), 1.0);
  }
  if (D.mode == 4u) { return vec4f(film[i].xyz, 1.0); }
  var c = film[i].xyz;
  if (D.denoise == 1u) { c = den[i].xyz * max(film[n + i].xyz, vec3f(1e-3)); }
  if (D.bloom > 0.0) { c = mix(c, bloomAt(in.uv * vec2f(D.res)), D.bloom); }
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
