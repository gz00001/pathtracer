// Environment lighting: Radiance .hdr decoding, a generated sun and sky,
// and the tables that let the tracer sample bright directions more often.
// An environment is { width, height, data: Float32Array RGB, name }, laid out
// as an equirectangular map with the top row looking straight up.

// Download a binary asset. Where a host cannot serve the file itself (some
// sandboxes only serve web types), a copy beside it named <file>.json holds the
// same bytes as {"base64": "..."}.
export async function fetchAsset(url) {
  const res = await fetch(url).catch(() => null);
  if (res && res.ok && !/text\/html/.test(res.headers.get('content-type') || '')) return res.arrayBuffer();
  const alt = await fetch(url + '.json').catch(() => null);
  if (!alt || !alt.ok) throw new Error(`Could not download ${url} (${res ? res.status : 'network error'}).`);
  const bin = atob((await alt.json()).base64);
  const out = new Uint8Array(bin.length);
  for (let i = 0; i < bin.length; i++) out[i] = bin.charCodeAt(i);
  return out.buffer;
}

export function parseHDR(buffer) {
  const bytes = new Uint8Array(buffer);
  let i = 0;
  const line = () => {
    let s = '';
    while (i < bytes.length && bytes[i] !== 10) s += String.fromCharCode(bytes[i++]);
    i++;
    return s;
  };
  const magic = line();
  if (!magic.startsWith('#?')) throw new Error('This is not a Radiance .hdr file.');
  let format = '';
  for (let l = line(); l !== ''; l = line()) {
    if (i >= bytes.length) throw new Error('The .hdr header never ends.');
    if (l.startsWith('FORMAT=')) format = l.slice(7);
  }
  if (format && format !== '32-bit_rle_rgbe') throw new Error(`Unsupported .hdr format: ${format}.`);
  const m = line().match(/^-Y (\d+) \+X (\d+)$/);
  if (!m) throw new Error('Only top-to-bottom, left-to-right .hdr files are supported.');
  const height = +m[1], width = +m[2];
  const rgbe = new Uint8Array(width * height * 4);
  const scan = new Uint8Array(width * 4);
  for (let y = 0; y < height; y++) {
    if (width >= 8 && width < 32768 && bytes[i] === 2 && bytes[i + 1] === 2 && ((bytes[i + 2] << 8) | bytes[i + 3]) === width) {
      i += 4;
      for (let c = 0; c < 4; c++) {
        let x = 0;
        while (x < width) {
          let n = bytes[i++];
          if (n > 128) { n -= 128; const v = bytes[i++]; for (let k = 0; k < n; k++) scan[(x++) * 4 + c] = v; }
          else for (let k = 0; k < n; k++) scan[(x++) * 4 + c] = bytes[i++];
        }
      }
      rgbe.set(scan, y * width * 4);
    } else {
      rgbe.set(bytes.subarray(i, i + width * 4), y * width * 4);
      i += width * 4;
    }
  }
  const data = new Float32Array(width * height * 3);
  for (let p = 0; p < width * height; p++) {
    const e = rgbe[p * 4 + 3];
    if (!e) continue;
    const f = 2 ** (e - 136);
    data[p * 3] = rgbe[p * 4] * f; data[p * 3 + 1] = rgbe[p * 4 + 1] * f; data[p * 3 + 2] = rgbe[p * 4 + 2] * f;
  }
  return { width, height, data };
}

// Preetham, Shirley and Smits (1999) daylight sky, plus a sun disc whose
// colour is the sunlight left after the air it crosses. Values are scaled so
// that a midday sky has a radiance of about 1.
export function sunSky(elevationDeg, { width = 2048, height = 1024, turbidity = 2.6 } = {}) {
  const T = turbidity, ts = Math.PI / 2 - Math.max(elevationDeg, 0.5) * Math.PI / 180;
  const perez = (A, B, C, D, E) => (th, g) => (1 + A * Math.exp(B / Math.max(Math.cos(th), 0.01))) * (1 + C * Math.exp(D * g) + E * Math.cos(g) ** 2);
  const FY = perez(0.1787 * T - 1.4630, -0.3554 * T + 0.4275, -0.0227 * T + 5.3251, 0.1206 * T - 2.5771, -0.0670 * T + 0.3703);
  const Fx = perez(-0.0193 * T - 0.2592, -0.0665 * T + 0.0008, -0.0004 * T + 0.2125, -0.0641 * T - 0.8989, -0.0033 * T + 0.0452);
  const Fy = perez(-0.0167 * T - 0.2608, -0.0950 * T + 0.0092, -0.0079 * T + 0.2102, -0.0441 * T - 1.6537, -0.0109 * T + 0.0529);
  const chi = (4 / 9 - T / 120) * (Math.PI - 2 * ts);
  const Yz = (4.0453 * T - 4.9710) * Math.tan(chi) - 0.2155 * T + 2.4192;
  const t3 = ts ** 3, t2 = ts ** 2;
  const xz = T * T * (0.00166 * t3 - 0.00375 * t2 + 0.00209 * ts) + T * (-0.02903 * t3 + 0.06377 * t2 - 0.03202 * ts + 0.00394) + (0.11693 * t3 - 0.21196 * t2 + 0.06052 * ts + 0.25886);
  const yz = T * T * (0.00275 * t3 - 0.00610 * t2 + 0.00317 * ts) + T * (-0.04214 * t3 + 0.08970 * t2 - 0.04153 * ts + 0.00516) + (0.15346 * t3 - 0.26756 * t2 + 0.06670 * ts + 0.26688);
  const sun = [Math.sin(ts), Math.cos(ts), 0]; // the sun sits in the +x half; turn it with the rotation control
  const scale = 1 / 9;
  const xyY = (x, y, Y) => {
    const X = x / y * Y, Z = (1 - x - y) / y * Y;
    return [3.2406 * X - 1.5372 * Y - 0.4986 * Z, -0.9689 * X + 1.8758 * Y + 0.0415 * Z, 0.0557 * X - 0.2040 * Y + 1.0570 * Z].map(v => Math.max(v, 0) * scale);
  };
  const skyAt = (th, g) => xyY(xz * Fx(th, g) / Fx(0, ts), yz * Fy(th, g) / Fy(0, ts), Yz * FY(th, g) / FY(0, ts));

  // Sunlight colour after the atmosphere: per-channel optical depth times air mass.
  const airMass = 1 / (Math.cos(ts) + 0.50572 * (96.07995 - ts * 180 / Math.PI) ** -1.6364);
  const tau = [0.065, 0.12, 0.25].map(k => k * (0.6 + T * 0.18));
  const sunColor = tau.map(t => Math.exp(-t * airMass));

  const data = new Float32Array(width * height * 3);
  const horizon = skyAt(Math.PI / 2 - 0.02, Math.PI / 2);
  const ground = horizon.map(v => v * 0.35);
  let skyIrr = 0; // irradiance on a horizontal plane, to size the sun against
  const sunR = 0.0047, cosR = Math.cos(sunR);
  const disc = [];
  for (let y = 0; y < height; y++) {
    const th = (y + 0.5) / height * Math.PI, st = Math.sin(th), ct = Math.cos(th);
    for (let x = 0; x < width; x++) {
      const ph = ((x + 0.5) / width - 0.5) * 2 * Math.PI;
      const d = [st * Math.cos(ph), ct, st * Math.sin(ph)];
      const cg = Math.min(1, d[0] * sun[0] + d[1] * sun[1] + d[2] * sun[2]);
      let c;
      if (ct > 0) {
        c = skyAt(th, Math.acos(cg));
        skyIrr += (c[0] * 0.2126 + c[1] * 0.7152 + c[2] * 0.0722) * ct * st;
      } else {
        const k = Math.min(1, -ct * 8);
        c = horizon.map((v, j) => v * (1 - k) + ground[j] * k);
      }
      const o = (y * width + x) * 3;
      data[o] = c[0]; data[o + 1] = c[1]; data[o + 2] = c[2];
      if (cg > cosR) disc.push([o, st]);
    }
  }
  skyIrr *= (2 * Math.PI / width) * (Math.PI / height);
  // At mid elevations the sun gives about 3 to 4 times the sky's irradiance under a clear sky, less when low.
  const texel = (2 * Math.PI / width) * (Math.PI / height);
  let omega = 0;
  for (const [, st] of disc) omega += texel * st;
  const elev = Math.max(elevationDeg, 0.5) * Math.PI / 180;
  const target = skyIrr * 3.5 * Math.min(1, Math.sin(elev) * 3) / Math.max(Math.sin(elev), 0.05);
  const L = target / Math.max(omega, 1e-9) / (sunColor[0] * 0.2126 + sunColor[1] * 0.7152 + sunColor[2] * 0.0722);
  for (const [o] of disc) for (let j = 0; j < 3; j++) data[o + j] += L * sunColor[j];
  // Expose like a photograph: sun and sky together light a white floor to about 1.2.
  const k = 1.2 * Math.PI / (skyIrr + target * Math.sin(elev));
  for (let i = 0; i < data.length; i++) data[i] *= k;
  return { width, height, data, name: 'Sun and sky' };
}

// Marginal and conditional CDFs over luminance times sin(theta): one CDF per
// row (width * height floats), then the CDF over rows (height floats).
export function envCDF(env) {
  const { width: W, height: H, data } = env;
  const cdf = new Float32Array(W * H + H);
  let total = 0, mean = 0;
  for (let p = 0; p < W * H; p++) mean += data[p * 3] * 0.2126 + data[p * 3 + 1] * 0.7152 + data[p * 3 + 2] * 0.0722;
  mean /= W * H;
  const floor = mean * 1e-3 + 1e-8; // never let a direction be impossible to pick
  const rows = new Float64Array(H);
  for (let y = 0; y < H; y++) {
    const st = Math.sin((y + 0.5) / H * Math.PI);
    let s = 0;
    for (let x = 0; x < W; x++) {
      const p = (y * W + x) * 3;
      s += (data[p] * 0.2126 + data[p + 1] * 0.7152 + data[p + 2] * 0.0722 + floor) * st;
      cdf[y * W + x] = s;
    }
    for (let x = 0; x < W; x++) cdf[y * W + x] /= s;
    cdf[y * W + W - 1] = 1;
    rows[y] = s; total += s;
  }
  let run = 0;
  for (let y = 0; y < H; y++) { run += rows[y]; cdf[W * H + y] = run / total; }
  cdf[W * H + H - 1] = 1;
  return cdf;
}

// RGBA half floats for an rgba16float texture. Values are scaled so the
// brightest texel fits; the returned scale undoes that in the shader.
export function envHalf(env) {
  const { width: W, height: H, data } = env;
  let max = 0;
  for (let i = 0; i < data.length; i++) if (data[i] > max) max = data[i];
  const k = max > 60000 ? 60000 / max : 1;
  const out = new Uint16Array(W * H * 4);
  for (let p = 0; p < W * H; p++) {
    out[p * 4] = toHalf(data[p * 3] * k); out[p * 4 + 1] = toHalf(data[p * 3 + 1] * k); out[p * 4 + 2] = toHalf(data[p * 3 + 2] * k);
    out[p * 4 + 3] = 0x3c00;
  }
  return { half: out, scale: 1 / k };
}

const f32 = new Float32Array(1), u32 = new Uint32Array(f32.buffer);
function toHalf(v) {
  f32[0] = v;
  const x = u32[0], sign = (x >>> 16) & 0x8000;
  const e = ((x >>> 23) & 0xff) - 127 + 15;
  let m = x & 0x7fffff;
  if (e <= 0) {
    if (e < -10) return sign;
    m = (m | 0x800000) >>> (1 - e);
    return sign | ((m + 0x1000) >>> 13);
  }
  if (e >= 31) return sign | 0x7c00;
  const h = sign | (e << 10) | (m >>> 13);
  return (m & 0x1000) ? h + 1 : h;
}
