import { fetchAsset } from './env.js';
// glTF 2.0 loader (.glb, or .gltf with its .bin and images): meshes, node
// transforms and metallic-roughness materials with their textures.
// Returns a triangle soup like the OBJ reader: pos, nrm (9 floats/tri),
// uv (6 floats/tri), mat (one index/tri), materials and textures (ImageBitmaps).

const COMP = { 5120: [1, 'getInt8', 127], 5121: [1, 'getUint8', 255], 5122: [2, 'getInt16', 32767], 5123: [2, 'getUint16', 65535], 5125: [4, 'getUint32', 0], 5126: [4, 'getFloat32', 0] };
const SIZE = { SCALAR: 1, VEC2: 2, VEC3: 3, VEC4: 4, MAT2: 4, MAT3: 9, MAT4: 16 };
const UNSUPPORTED = ['KHR_draco_mesh_compression', 'EXT_meshopt_compression', 'KHR_mesh_quantization', 'KHR_texture_basisu'];

// files: Map of lower-case file name to File, for .gltf files with separate parts.
export async function loadGLTFFiles(main, files) {
  const lookup = async uri => {
    if (uri.startsWith('data:')) return (await fetch(uri)).arrayBuffer();
    const name = decodeURIComponent(uri).split(/[\\/]/).pop().toLowerCase();
    const f = files.get(name);
    if (!f) throw new Error(`${main.name} refers to ${decodeURIComponent(uri)}; add it to the upload as well.`);
    return f.arrayBuffer();
  };
  return parseGLTF(await main.arrayBuffer(), lookup, main.name.replace(/\.(glb|gltf)$/i, ''));
}

export async function loadGLTFUrl(url, name) {
  return parseGLTF(await fetchAsset(url), async uri => (await fetch(new URL(uri, new URL(url, location.href)))).arrayBuffer(), name);
}

async function parseGLTF(buffer, lookup, name) {
  let json, bin = null;
  const head = new DataView(buffer);
  if (buffer.byteLength >= 12 && head.getUint32(0, true) === 0x46546c67) {
    let o = 12;
    while (o + 8 <= buffer.byteLength) {
      const len = head.getUint32(o, true), type = head.getUint32(o + 4, true);
      if (type === 0x4e4f534a) json = JSON.parse(new TextDecoder().decode(new Uint8Array(buffer, o + 8, len)));
      else if (type === 0x004e4942) bin = buffer.slice(o + 8, o + 8 + len);
      o += 8 + len;
    }
  } else json = JSON.parse(new TextDecoder().decode(buffer));
  if (!json || !json.asset || !String(json.asset.version).startsWith('2')) throw new Error('This is not a glTF 2.0 file.');
  const missing = (json.extensionsRequired || []).filter(e => UNSUPPORTED.includes(e));
  if (missing.length) throw new Error(`It needs ${missing.join(', ')}, which this viewer does not decode. Export it without compression.`);

  const buffers = await Promise.all((json.buffers || []).map((b, i) => (b.uri === undefined ? (i === 0 && bin ? bin : null) : lookup(b.uri))));
  const accessor = (idx, asInt = false) => {
    const a = json.accessors[idx], n = SIZE[a.type], [bytes, get, max] = COMP[a.componentType];
    const out = asInt ? new Uint32Array(a.count * n) : new Float32Array(a.count * n);
    if (a.bufferView === undefined) return out;
    const bv = json.bufferViews[a.bufferView], buf = buffers[bv.buffer];
    if (!buf) throw new Error('A buffer of this model is missing.');
    const dv = new DataView(buf, (bv.byteOffset || 0) + (a.byteOffset || 0));
    const stride = bv.byteStride || bytes * n;
    const norm = a.normalized && max ? 1 / max : 0;
    for (let i = 0; i < a.count; i++) {
      for (let c = 0; c < n; c++) {
        let v = dv[get](i * stride + c * bytes, true);
        if (norm) v = Math.max(v * norm, -1);
        out[i * n + c] = v;
      }
    }
    return out;
  };

  // Textures: decode each image once; a material slot points at a layer.
  const imageLayer = new Map(), images = [], warnings = new Set();
  const decode = async idx => {
    const img = json.images[idx];
    let blob;
    if (img.bufferView !== undefined) {
      const bv = json.bufferViews[img.bufferView];
      blob = new Blob([new Uint8Array(buffers[bv.buffer], bv.byteOffset || 0, bv.byteLength)], { type: img.mimeType || 'image/png' });
    } else blob = new Blob([await lookup(img.uri)]);
    return createImageBitmap(blob, { premultiplyAlpha: 'none', colorSpaceConversion: 'none' });
  };
  const texLayer = async info => {
    if (!info) return -1;
    const t = json.textures && json.textures[info.index];
    if (!t) return -1;
    const src = t.source ?? (t.extensions && (t.extensions.EXT_texture_webp || t.extensions.EXT_texture_avif || {}).source);
    if (src === undefined) { warnings.add('some textures use a format this viewer cannot read'); return -1; }
    if ((info.texCoord || 0) !== 0) warnings.add('a second UV set is not supported');
    if (!imageLayer.has(src)) {
      imageLayer.set(src, (async () => {
        try { images.push(await decode(src)); return images.length - 1; } catch { warnings.add('an image could not be decoded'); return -1; }
      })());
    }
    return imageLayer.get(src);
  };
  // Decode in order so layer numbers are stable.
  const materials = [];
  for (const m of json.materials || []) {
    const pbr = m.pbrMetallicRoughness || {}, ext = m.extensions || {};
    const bc = pbr.baseColorFactor || [1, 1, 1, 1];
    const strength = (ext.KHR_materials_emissive_strength || {}).emissiveStrength ?? 1;
    const vol = ext.KHR_materials_volume;
    const tex = { base: await texLayer(pbr.baseColorTexture), mr: await texLayer(pbr.metallicRoughnessTexture), normal: await texLayer(m.normalTexture), emit: await texLayer(m.emissiveTexture) };
    materials.push({
      albedo: bc.slice(0, 3), alpha: bc[3],
      metal: pbr.metallicFactor ?? 1, rough: pbr.roughnessFactor ?? 1,
      trans: (ext.KHR_materials_transmission || {}).transmissionFactor ?? 0,
      ior: (ext.KHR_materials_ior || {}).ior ?? 1.5,
      spec: (ext.KHR_materials_specular || {}).specularFactor ?? 1,
      emit: (m.emissiveFactor || [0, 0, 0]).map(v => v * strength),
      normalScale: m.normalTexture ? m.normalTexture.scale ?? 1 : 1,
      alphaMode: m.alphaMode === 'MASK' ? (m.alphaCutoff ?? 0.5) : m.alphaMode === 'BLEND' ? 2 : -1,
      thin: vol && vol.thicknessFactor > 0 ? 0 : 1,
      attColor: vol ? vol.attenuationColor || [1, 1, 1] : [1, 1, 1],
      attDist: vol && vol.attenuationDistance ? vol.attenuationDistance : 0,
      tex,
    });
  }
  const defaultMat = materials.length;
  materials.push({ albedo: [0.8, 0.8, 0.8], metal: 0, rough: 0.6 });

  // Walk the scene graph, flattening every triangle primitive into world space.
  const P = [], N = [], T = [], M = [];
  const sceneIdx = json.scene ?? 0;
  const roots = json.scenes && json.scenes[sceneIdx] ? json.scenes[sceneIdx].nodes : (json.nodes || []).map((_, i) => i);
  const visit = (ni, parent) => {
    const node = json.nodes[ni];
    const mtx = mul(parent, node.matrix || trs(node.translation, node.rotation, node.scale));
    if (node.mesh !== undefined) addMesh(json.meshes[node.mesh], mtx);
    for (const c of node.children || []) visit(c, mtx);
  };
  const addMesh = (mesh, mtx) => {
    const nm = normalMatrix(mtx);
    for (const prim of mesh.primitives) {
      const mode = prim.mode ?? 4;
      if (mode < 4 || prim.attributes.POSITION === undefined) continue;
      const pos = accessor(prim.attributes.POSITION);
      const nrm = prim.attributes.NORMAL !== undefined ? accessor(prim.attributes.NORMAL) : null;
      const uv = prim.attributes.TEXCOORD_0 !== undefined ? accessor(prim.attributes.TEXCOORD_0) : null;
      const count = pos.length / 3;
      let idx = prim.indices !== undefined ? accessor(prim.indices, true) : Uint32Array.from({ length: count }, (_, i) => i);
      if (mode === 5) { const o = []; for (let i = 0; i + 2 < idx.length; i++) o.push(...(i % 2 ? [idx[i + 1], idx[i], idx[i + 2]] : [idx[i], idx[i + 1], idx[i + 2]])); idx = o; }
      else if (mode === 6) { const o = []; for (let i = 1; i + 1 < idx.length; i++) o.push(idx[0], idx[i], idx[i + 1]); idx = o; }
      const wp = new Float32Array(count * 3), wn = nrm ? new Float32Array(count * 3) : null;
      for (let v = 0; v < count; v++) {
        const x = pos[v * 3], y = pos[v * 3 + 1], z = pos[v * 3 + 2];
        wp[v * 3] = mtx[0] * x + mtx[4] * y + mtx[8] * z + mtx[12];
        wp[v * 3 + 1] = mtx[1] * x + mtx[5] * y + mtx[9] * z + mtx[13];
        wp[v * 3 + 2] = mtx[2] * x + mtx[6] * y + mtx[10] * z + mtx[14];
        if (wn) {
          const a = nrm[v * 3], b = nrm[v * 3 + 1], c = nrm[v * 3 + 2];
          const nx = nm[0] * a + nm[3] * b + nm[6] * c, ny = nm[1] * a + nm[4] * b + nm[7] * c, nz = nm[2] * a + nm[5] * b + nm[8] * c;
          const l = Math.hypot(nx, ny, nz) || 1;
          wn[v * 3] = nx / l; wn[v * 3 + 1] = ny / l; wn[v * 3 + 2] = nz / l;
        }
      }
      const mat = prim.material ?? defaultMat;
      for (let t = 0; t + 2 < idx.length; t += 3) {
        const a = idx[t], b = idx[t + 1], c = idx[t + 2];
        if (a >= count || b >= count || c >= count) continue;
        const e1 = [wp[b * 3] - wp[a * 3], wp[b * 3 + 1] - wp[a * 3 + 1], wp[b * 3 + 2] - wp[a * 3 + 2]];
        const e2 = [wp[c * 3] - wp[a * 3], wp[c * 3 + 1] - wp[a * 3 + 1], wp[c * 3 + 2] - wp[a * 3 + 2]];
        const fn = [e1[1] * e2[2] - e1[2] * e2[1], e1[2] * e2[0] - e1[0] * e2[2], e1[0] * e2[1] - e1[1] * e2[0]];
        const fl = Math.hypot(...fn);
        if (!(fl > 0)) continue;
        for (const v of [a, b, c]) {
          P.push(wp[v * 3], wp[v * 3 + 1], wp[v * 3 + 2]);
          if (wn) N.push(wn[v * 3], wn[v * 3 + 1], wn[v * 3 + 2]); else N.push(fn[0] / fl, fn[1] / fl, fn[2] / fl);
          T.push(uv ? uv[v * 2] : 0, uv ? uv[v * 2 + 1] : 0);
        }
        M.push(mat);
      }
    }
  };
  for (const r of roots) visit(r, IDENTITY);
  if (!M.length) throw new Error('No triangles found in this model.');
  return {
    pos: Float32Array.from(P), nrm: Float32Array.from(N), uv: Float32Array.from(T), mat: Uint32Array.from(M),
    materials, textures: images, name, warnings: [...warnings],
  };
}

const IDENTITY = [1, 0, 0, 0, 0, 1, 0, 0, 0, 0, 1, 0, 0, 0, 0, 1];
function trs(t = [0, 0, 0], q = [0, 0, 0, 1], s = [1, 1, 1]) {
  const [x, y, z, w] = q;
  return [
    (1 - 2 * (y * y + z * z)) * s[0], 2 * (x * y + z * w) * s[0], 2 * (x * z - y * w) * s[0], 0,
    2 * (x * y - z * w) * s[1], (1 - 2 * (x * x + z * z)) * s[1], 2 * (y * z + x * w) * s[1], 0,
    2 * (x * z + y * w) * s[2], 2 * (y * z - x * w) * s[2], (1 - 2 * (x * x + y * y)) * s[2], 0,
    t[0], t[1], t[2], 1,
  ];
}
function mul(a, b) { // column-major 4x4
  const o = new Array(16);
  for (let c = 0; c < 4; c++) for (let r = 0; r < 4; r++) {
    o[c * 4 + r] = a[r] * b[c * 4] + a[4 + r] * b[c * 4 + 1] + a[8 + r] * b[c * 4 + 2] + a[12 + r] * b[c * 4 + 3];
  }
  return o;
}
function normalMatrix(m) { // inverse transpose of the upper 3x3, column-major
  const a = m[0], b = m[1], c = m[2], d = m[4], e = m[5], f = m[6], g = m[8], h = m[9], i = m[10];
  const A = e * i - f * h, B = -(d * i - f * g), C = d * h - e * g;
  const det = a * A + b * B + c * C || 1;
  return [A / det, B / det, C / det, -(b * i - c * h) / det, (a * i - c * g) / det, -(a * h - b * g) / det, (b * f - c * e) / det, -(a * f - c * d) / det, (a * e - b * d) / det];
}
