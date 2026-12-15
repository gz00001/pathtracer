// CPU binned-SAH BVH builder, kept as an alternative to the GPU LBVH builder.
// 8 words per node: bmin.xyz, a (u32), bmax.xyz, b (u32).
// Interior: children a and b. Leaf: b = count | 0x80000000, triangles from a.

const BINS = 16;
const LEAF = 0x80000000;

export function buildBVH(pos) {
  const n = pos.length / 9;
  const lo = new Float32Array(n * 3), hi = new Float32Array(n * 3), ce = new Float32Array(n * 3);
  for (let i = 0; i < n; i++) {
    for (let a = 0; a < 3; a++) {
      const x = pos[i * 9 + a], y = pos[i * 9 + 3 + a], z = pos[i * 9 + 6 + a];
      const mn = Math.min(x, y, z), mx = Math.max(x, y, z);
      lo[i * 3 + a] = mn; hi[i * 3 + a] = mx; ce[i * 3 + a] = (mn + mx) * 0.5;
    }
  }
  const idx = new Uint32Array(n);
  for (let i = 0; i < n; i++) idx[i] = i;

  const cap = Math.max(1, 2 * n - 1);
  const buf = new ArrayBuffer(cap * 32), f = new Float32Array(buf), u = new Uint32Array(buf);
  const bLo = new Float32Array(BINS * 3), bHi = new Float32Array(BINS * 3), bN = new Uint32Array(BINS);
  const rA = new Float32Array(BINS), rN = new Uint32Array(BINS);
  const area = (x0, y0, z0, x1, y1, z1) => {
    const dx = x1 - x0, dy = y1 - y0, dz = z1 - z0;
    return dx < 0 ? 0 : 2 * (dx * dy + dy * dz + dz * dx);
  };

  let used = 1, maxDepth = 0, leaves = 0;
  const stack = [0, 0, n, 0];
  while (stack.length) {
    const depth = stack.pop(), count = stack.pop(), start = stack.pop(), node = stack.pop();
    let x0 = Infinity, y0 = Infinity, z0 = Infinity, x1 = -Infinity, y1 = -Infinity, z1 = -Infinity;
    const cmn = [Infinity, Infinity, Infinity], cmx = [-Infinity, -Infinity, -Infinity];
    for (let k = start; k < start + count; k++) {
      const i = idx[k] * 3;
      if (lo[i] < x0) x0 = lo[i]; if (lo[i + 1] < y0) y0 = lo[i + 1]; if (lo[i + 2] < z0) z0 = lo[i + 2];
      if (hi[i] > x1) x1 = hi[i]; if (hi[i + 1] > y1) y1 = hi[i + 1]; if (hi[i + 2] > z1) z1 = hi[i + 2];
      for (let a = 0; a < 3; a++) {
        const c = ce[i + a];
        if (c < cmn[a]) cmn[a] = c;
        if (c > cmx[a]) cmx[a] = c;
      }
    }
    const o = node * 8;
    f[o] = x0; f[o + 1] = y0; f[o + 2] = z0; f[o + 4] = x1; f[o + 5] = y1; f[o + 6] = z1;
    if (depth > maxDepth) maxDepth = depth;
    if (count <= 2 || depth >= 48) { u[o + 3] = start; u[o + 7] = count | LEAF; leaves++; continue; }

    let bestCost = Infinity, bestAxis = -1, bestSplit = 0;
    for (let a = 0; a < 3; a++) {
      const ext = cmx[a] - cmn[a];
      if (ext < 1e-9) continue;
      const scale = BINS / ext;
      bLo.fill(Infinity); bHi.fill(-Infinity); bN.fill(0);
      for (let k = start; k < start + count; k++) {
        const i = idx[k] * 3;
        const b = Math.min(BINS - 1, ((ce[i + a] - cmn[a]) * scale) | 0) * 3;
        bN[b / 3]++;
        for (let c = 0; c < 3; c++) {
          if (lo[i + c] < bLo[b + c]) bLo[b + c] = lo[i + c];
          if (hi[i + c] > bHi[b + c]) bHi[b + c] = hi[i + c];
        }
      }
      let ax = Infinity, ay = Infinity, az = Infinity, bx = -Infinity, by = -Infinity, bz = -Infinity, cnt = 0;
      for (let b = BINS - 1; b > 0; b--) {
        if (bN[b]) {
          const q = b * 3;
          ax = Math.min(ax, bLo[q]); ay = Math.min(ay, bLo[q + 1]); az = Math.min(az, bLo[q + 2]);
          bx = Math.max(bx, bHi[q]); by = Math.max(by, bHi[q + 1]); bz = Math.max(bz, bHi[q + 2]);
          cnt += bN[b];
        }
        rN[b] = cnt; rA[b] = cnt ? area(ax, ay, az, bx, by, bz) : 0;
      }
      ax = ay = az = Infinity; bx = by = bz = -Infinity; cnt = 0;
      for (let b = 0; b < BINS - 1; b++) {
        if (bN[b]) {
          const q = b * 3;
          ax = Math.min(ax, bLo[q]); ay = Math.min(ay, bLo[q + 1]); az = Math.min(az, bLo[q + 2]);
          bx = Math.max(bx, bHi[q]); by = Math.max(by, bHi[q + 1]); bz = Math.max(bz, bHi[q + 2]);
          cnt += bN[b];
        }
        if (!cnt || !rN[b + 1]) continue;
        const cost = area(ax, ay, az, bx, by, bz) * cnt + rA[b + 1] * rN[b + 1];
        if (cost < bestCost) { bestCost = cost; bestAxis = a; bestSplit = b; }
      }
    }

    let mid;
    if (bestAxis < 0) {
      if (count <= 8) { u[o + 3] = start; u[o + 7] = count | LEAF; leaves++; continue; }
      mid = start + (count >> 1);
    } else {
      const nodeArea = Math.max(area(x0, y0, z0, x1, y1, z1), 1e-20);
      const splitCost = 1 + bestCost / nodeArea;
      if (splitCost >= count && count <= 8) { u[o + 3] = start; u[o + 7] = count | LEAF; leaves++; continue; }
      const a = bestAxis, cmin = cmn[a], scale = BINS / (cmx[a] - cmin);
      let i = start, j = start + count - 1;
      while (i <= j) {
        const b = Math.min(BINS - 1, ((ce[idx[i] * 3 + a] - cmin) * scale) | 0);
        if (b <= bestSplit) i++;
        else { const t = idx[i]; idx[i] = idx[j]; idx[j] = t; j--; }
      }
      mid = i;
      if (mid === start || mid === start + count) mid = start + (count >> 1);
    }
    const left = used;
    used += 2;
    u[o + 3] = left; u[o + 7] = left + 1;
    stack.push(left, start, mid - start, depth + 1, left + 1, mid, start + count - mid, depth + 1);
  }
  return { nodes: new Uint8Array(buf, 0, used * 32), order: idx, nodeCount: used, leaves, maxDepth };
}
