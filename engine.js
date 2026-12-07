/*
 * Steel Defect Finder - in-browser engine (JavaScript port of app.py).
 * Runs MobileNetV2 (+ optional U-Net) with TensorFlow.js. Nothing is uploaded anywhere.
 *
 * Model files expected next to index.html:
 *   model/feat/model.json (+ .bin)   MobileNetV2 feature extractor  (image -> conv features)
 *   model/head.json                  final Dense layer weights + default thresholds
 *   model/unet/model.json (+ .bin)   optional U-Net
 * Create them with export_to_tfjs.py.
 */
(function (root) {
"use strict";

const TW = 800, TH = 128;                 // network input size (same as the notebook)
const MAX_PIXELS = 25e6;
const VERSION = "2.0.0-web";

const cfg = { threshold: 0.5, high_recall_threshold: 0.30, model: "mobilenetv2_steel_defect (in browser)",
              unet_available: false, max_upload_mb: 15, version: VERSION };
let feat = null, headW = null, headB = 0, unet = null, unetThr = 0.5, unetMinPx = 30;

/* ============================================================ small image-processing toolbox */
const clampI = (i, n) => i < 0 ? 0 : (i >= n ? n - 1 : i);
const clip = (v, lo, hi) => v < lo ? lo : (v > hi ? hi : v);
const round3 = v => Math.round(v * 1000) / 1000;

function reflect101(i, n) {               // OpenCV BORDER_REFLECT_101
  if (n === 1) return 0;
  while (i < 0 || i >= n) { if (i < 0) i = -i; if (i >= n) i = 2 * (n - 1) - i; }
  return i;
}

/* cv2.resize INTER_AREA (uint8 -> uint8). Exact 2x2 box average for the usual 1600x256 -> 800x128. */
function areaTaps(sn, dn) {
  const scale = sn / dn, taps = [];
  for (let i = 0; i < dn; i++) {
    const x0 = i * scale, x1 = (i + 1) * scale;
    const s = Math.floor(x0), e = Math.min(sn, Math.ceil(x1));
    const w = []; let sum = 0;
    for (let k = s; k < e; k++) { const v = Math.max(0, Math.min(k + 1, x1) - Math.max(k, x0)); w.push(v); sum += v; }
    taps.push({ s, w: w.map(v => v / sum) });
  }
  return taps;
}
function resizeAreaU8(src, sw, sh, dw, dh) {
  if (sw === dw && sh === dh) return Uint8Array.from(src);
  const tx = areaTaps(sw, dw), ty = areaTaps(sh, dh);
  const tmp = new Float32Array(dw * sh), out = new Uint8Array(dw * dh);
  for (let y = 0; y < sh; y++) for (let x = 0; x < dw; x++) {
    const t = tx[x]; let s = 0;
    for (let k = 0; k < t.w.length; k++) s += src[y * sw + t.s + k] * t.w[k];
    tmp[y * dw + x] = s;
  }
  for (let y = 0; y < dh; y++) { const t = ty[y]; for (let x = 0; x < dw; x++) {
    let s = 0;
    for (let k = 0; k < t.w.length; k++) s += tmp[(t.s + k) * dw + x] * t.w[k];
    out[y * dw + x] = Math.round(s);
  } }
  return out;
}

/* cv2.resize INTER_LINEAR / INTER_CUBIC for float images */
function interpTaps(sn, dn, mode) {
  const scale = sn / dn, taps = [];
  for (let i = 0; i < dn; i++) {
    const f = (i + 0.5) * scale - 0.5, i0 = Math.floor(f), t = f - i0;
    if (mode === "linear") {
      taps.push({ idx: [clampI(i0, sn), clampI(i0 + 1, sn)], w: [1 - t, t] });
    } else {
      const A = -0.75, u = 1 - t;
      const w0 = ((A * (t + 1) - 5 * A) * (t + 1) + 8 * A) * (t + 1) - 4 * A;
      const w1 = ((A + 2) * t - (A + 3)) * t * t + 1;
      const w2 = ((A + 2) * u - (A + 3)) * u * u + 1;
      taps.push({ idx: [i0 - 1, i0, i0 + 1, i0 + 2].map(j => clampI(j, sn)), w: [w0, w1, w2, 1 - w0 - w1 - w2] });
    }
  }
  return taps;
}
function resizeF32(src, sw, sh, dw, dh, mode) {
  if (sw === dw && sh === dh) return Float32Array.from(src);
  const tx = interpTaps(sw, dw, mode), ty = interpTaps(sh, dh, mode);
  const tmp = new Float32Array(dw * sh), out = new Float32Array(dw * dh);
  for (let y = 0; y < sh; y++) for (let x = 0; x < dw; x++) {
    const t = tx[x]; let s = 0;
    for (let k = 0; k < t.idx.length; k++) s += src[y * sw + t.idx[k]] * t.w[k];
    tmp[y * dw + x] = s;
  }
  for (let y = 0; y < dh; y++) { const t = ty[y]; for (let x = 0; x < dw; x++) {
    let s = 0;
    for (let k = 0; k < t.idx.length; k++) s += tmp[t.idx[k] * dw + x] * t.w[k];
    out[y * dw + x] = s;
  } }
  return out;
}

/* cv2.medianBlur(img, 3), replicate border */
function median3(src, w, h) {
  const out = new Uint8Array(w * h), v = new Uint8Array(9);
  for (let y = 0; y < h; y++) for (let x = 0; x < w; x++) {
    let n = 0;
    for (let dy = -1; dy <= 1; dy++) { const yy = clampI(y + dy, h) * w;
      for (let dx = -1; dx <= 1; dx++) v[n++] = src[yy + clampI(x + dx, w)]; }
    for (let i = 1; i < 9; i++) { const k = v[i]; let j = i - 1; while (j >= 0 && v[j] > k) { v[j + 1] = v[j]; j--; } v[j + 1] = k; }
    out[y * w + x] = v[4];
  }
  return out;
}

/* cv2.equalizeHist (same integer arithmetic as OpenCV) */
function equalizeHist(src) {
  const hist = new Int32Array(256);
  for (let i = 0; i < src.length; i++) hist[src[i]]++;
  let i = 0; while (i < 256 && !hist[i]) i++;
  const total = src.length;
  if (hist[i] === total) return new Uint8Array(src.length).fill(i);
  const scale = Math.fround(255 / (total - hist[i]));
  const lut = new Uint8Array(256); let sum = 0;
  lut[i++] = 0;
  for (; i < 256; i++) { sum += hist[i]; lut[i] = clip(Math.round(Math.fround(sum * scale)), 0, 255); }
  const out = new Uint8Array(src.length);
  for (let k = 0; k < src.length; k++) out[k] = lut[src[k]];
  return out;
}

/* preprocessing used by the network: resize -> median 3x3 -> histogram equalisation */
function prepU8(gray, W, H) {
  const r = resizeAreaU8(gray, W, H, TW, TH);
  return equalizeHist(median3(r, TW, TH));
}

/* cv2.GaussianBlur(float32, ksize=0, sigmaX=sigma), reflect-101 border */
function gaussianBlurF32(src, w, h, sigma) {
  const ks = Math.round(sigma * 6 + 1) | 1, r = (ks - 1) >> 1;
  const k = new Float32Array(ks); let s = 0;
  for (let i = 0; i < ks; i++) { const d = i - r; k[i] = Math.exp(-d * d / (2 * sigma * sigma)); s += k[i]; }
  for (let i = 0; i < ks; i++) k[i] /= s;
  const tmp = new Float32Array(w * h), out = new Float32Array(w * h);
  for (let y = 0; y < h; y++) { const row = y * w;
    for (let x = 0; x < w; x++) {
      let a = 0;
      if (x >= r && x < w - r) { for (let i = 0; i < ks; i++) a += src[row + x - r + i] * k[i]; }
      else { for (let i = 0; i < ks; i++) a += src[row + reflect101(x - r + i, w)] * k[i]; }
      tmp[row + x] = a;
    } }
  for (let y = 0; y < h; y++) for (let x = 0; x < w; x++) {
    let a = 0;
    if (y >= r && y < h - r) { for (let i = 0; i < ks; i++) a += tmp[(y - r + i) * w + x] * k[i]; }
    else { for (let i = 0; i < ks; i++) a += tmp[reflect101(y - r + i, h) * w + x] * k[i]; }
    out[y * w + x] = a;
  }
  return out;
}

/* rectangular erode / dilate, borders ignored (OpenCV default) */
function boxMorph(src, w, h, kx, ky, isMax) {
  const rx = (kx - 1) >> 1, ry = (ky - 1) >> 1;
  const tmp = new Uint8Array(w * h), out = new Uint8Array(w * h);
  for (let y = 0; y < h; y++) for (let x = 0; x < w; x++) {
    let m = isMax ? 0 : 255;
    for (let xx = Math.max(0, x - rx), e = Math.min(w - 1, x + rx); xx <= e; xx++) { const v = src[y * w + xx]; if (isMax ? v > m : v < m) m = v; }
    tmp[y * w + x] = m;
  }
  for (let y = 0; y < h; y++) for (let x = 0; x < w; x++) {
    let m = isMax ? 0 : 255;
    for (let yy = Math.max(0, y - ry), e = Math.min(h - 1, y + ry); yy <= e; yy++) { const v = tmp[yy * w + x]; if (isMax ? v > m : v < m) m = v; }
    out[y * w + x] = m;
  }
  return out;
}

/* 1 where there is steel, 0 on the black background */
function steelMask(gray, w, h) {
  const m = new Uint8Array(w * h);
  for (let i = 0; i < m.length; i++) m[i] = gray[i] > 8 ? 1 : 0;
  let c = boxMorph(m, w, h, 25, 25, true);       // close = dilate ...
  c = boxMorph(c, w, h, 25, 25, false);          // ... then erode
  c = boxMorph(c, w, h, 9, 9, false);            // drop the blurry band at the black edge
  return Float32Array.from(c);
}

/* flood fill (8-connected) from a seed over pixels where ok(i) is true; returns array of pixel indices */
function flood(seed, w, h, ok, seen) {
  const q = [seed]; seen[seed] = 1;
  for (let head = 0; head < q.length; head++) {
    const p = q[head], px = p % w, py = (p - px) / w;
    for (let dy = -1; dy <= 1; dy++) { const yy = py + dy; if (yy < 0 || yy >= h) continue;
      for (let dx = -1; dx <= 1; dx++) { const xx = px + dx; if (xx < 0 || xx >= w) continue;
        const n = yy * w + xx;
        if (!seen[n] && ok(n)) { seen[n] = 1; q.push(n); } } }
  }
  return q;
}

/* Grad-CAM version (approximate): hot-spots of the heat-map -> circles, in ORIGINAL pixels */
function findRegions(camFull, w, h, sensitivity, maxRegions = 3) {
  let sm = gaussianBlurF32(camFull, w, h, Math.max(3, w / 200));
  let mn = Infinity, mx = -Infinity;
  for (let i = 0; i < sm.length; i++) { if (sm[i] < mn) mn = sm[i]; if (sm[i] > mx) mx = sm[i]; }
  for (let i = 0; i < sm.length; i++) sm[i] = (sm[i] - mn) / (mx - mn + 1e-8);
  const work = Float32Array.from(sm);
  const rMin = 0.10 * h, rMax = 0.30 * h, regions = [];
  for (let n = 0; n < maxRegions; n++) {
    let peak = -Infinity, pi = 0;
    for (let i = 0; i < work.length; i++) if (work[i] > peak) { peak = work[i]; pi = i; }
    if (peak < 0.70) break;
    const thr = sensitivity * peak;
    const comp = flood(pi, w, h, i => work[i] >= thr, new Uint8Array(w * h));
    const area = comp.length;
    let m00 = 0, m10 = 0, m01 = 0, sc = 0;
    for (const p of comp) { const x = p % w, y = (p - x) / w, v = sm[p]; m00 += v; m10 += v * x; m01 += v * y; sc += camFull[p]; }
    const px = pi % w, py = (pi - px) / w;
    const cx = m00 > 0 ? m10 / m00 : px, cy = m00 > 0 ? m01 / m00 : py;
    const r = clip(Math.sqrt(area / Math.PI) * 1.3, rMin, rMax);
    regions.push({ shape: "circle", x: Math.round(cx), y: Math.round(cy), a: Math.round(r), b: Math.round(r), angle: 0,
                   strength: round3(sc / area) });
    for (const p of comp) work[p] = 0;                       // erase this spot ...
    const ri = Math.trunc(r), ci = Math.trunc(cx), cj = Math.trunc(cy);
    for (let y = Math.max(0, cj - ri); y <= Math.min(h - 1, cj + ri); y++)
      for (let x = Math.max(0, ci - ri); x <= Math.min(w - 1, ci + ri); x++)
        if ((x - ci) ** 2 + (y - cj) ** 2 <= ri * ri) work[y * w + x] = 0;   // ... and look for the next one
  }
  return regions;
}

/* cv2.minEnclosingCircle (exact, via convex hull + incremental algorithm) */
function convexHull(pts) {
  const p = pts.slice().sort((a, b) => a[0] - b[0] || a[1] - b[1]);
  if (p.length < 3) return p;
  const cross = (o, a, b) => (a[0] - o[0]) * (b[1] - o[1]) - (a[1] - o[1]) * (b[0] - o[0]);
  const lo = [], up = [];
  for (const q of p) { while (lo.length >= 2 && cross(lo[lo.length - 2], lo[lo.length - 1], q) <= 0) lo.pop(); lo.push(q); }
  for (let i = p.length - 1; i >= 0; i--) { const q = p[i]; while (up.length >= 2 && cross(up[up.length - 2], up[up.length - 1], q) <= 0) up.pop(); up.push(q); }
  lo.pop(); up.pop(); return lo.concat(up);
}
function minEnclosingCircle(pts) {
  const P = convexHull(pts);
  const inC = (c, p) => Math.hypot(p[0] - c.x, p[1] - c.y) <= c.r + 1e-7;
  const c2 = (a, b) => ({ x: (a[0] + b[0]) / 2, y: (a[1] + b[1]) / 2, r: Math.hypot(a[0] - b[0], a[1] - b[1]) / 2 });
  const c3 = (a, b, c) => {
    const bx = b[0] - a[0], by = b[1] - a[1], cx = c[0] - a[0], cy = c[1] - a[1];
    const d = 2 * (bx * cy - by * cx);
    if (Math.abs(d) < 1e-12) { const cs = [c2(a, b), c2(a, c), c2(b, c)]; return cs.reduce((m, q) => q.r > m.r ? q : m); }
    const ux = (cy * (bx * bx + by * by) - by * (cx * cx + cy * cy)) / d, uy = (bx * (cx * cx + cy * cy) - cx * (bx * bx + by * by)) / d;
    return { x: a[0] + ux, y: a[1] + uy, r: Math.hypot(ux, uy) };
  };
  if (!P.length) return { x: 0, y: 0, r: 0 };
  let c = { x: P[0][0], y: P[0][1], r: 0 };
  for (let i = 1; i < P.length; i++) if (!inC(c, P[i])) {
    c = { x: P[i][0], y: P[i][1], r: 0 };
    for (let j = 0; j < i; j++) if (!inC(c, P[j])) {
      c = c2(P[i], P[j]);
      for (let k = 0; k < j; k++) if (!inC(c, P[k])) c = c3(P[i], P[j], P[k]);
    }
  }
  return c;
}

/* U-Net version (precise): one shape per defect blob - circle for compact blobs, ellipse for long thin ones */
function maskToRegions(mask, probFull, w, h, minArea, maxRegions = 8) {
  const seen = new Uint8Array(w * h), regs = [];
  for (let s = 0; s < mask.length; s++) {
    if (!mask[s] || seen[s]) continue;
    const comp = flood(s, w, h, i => mask[i] > 0, seen);
    const area = comp.length;
    if (area < minArea) continue;
    let mx = 0, my = 0, ps = 0;
    for (const p of comp) { const x = p % w; mx += x; my += (p - x) / w; ps += probFull[p]; }
    mx /= area; my /= area;
    let sxx = 0, sxy = 0, syy = 0;
    for (const p of comp) { const x = p % w - mx, y = Math.floor(p / w) - my; sxx += x * x; sxy += x * y; syy += y * y; }
    const th = 0.5 * Math.atan2(2 * sxy, sxx - syy), v0 = [Math.cos(th), Math.sin(th)], v1 = [-Math.sin(th), Math.cos(th)];
    let a = 0, b = 0;
    for (const p of comp) { const x = p % w - mx, y = Math.floor(p / w) - my;
      a = Math.max(a, Math.abs(x * v0[0] + y * v0[1])); b = Math.max(b, Math.abs(x * v1[0] + y * v1[1])); }
    a += 1; b += 1;
    let shape, ang, cx = mx, cy = my;
    if (a > 1.8 * b && a > 20) {
      a = a * 1.25; b = Math.max(b * 1.5, 8); ang = Math.atan2(v0[1], v0[0]) * 180 / Math.PI; shape = "ellipse";
    } else {
      const pts = comp.map(p => { const x = p % w; return [x, (p - x) / w]; });
      const c = minEnclosingCircle(pts);
      cx = c.x; cy = c.y; a = Math.max(c.r * 1.2, 10); b = a; ang = 0; shape = "circle";
    }
    regs.push({ shape, x: Math.round(cx), y: Math.round(cy), a: Math.round(a), b: Math.round(b),
                angle: Math.round(ang * 10) / 10, area, strength: round3(ps / area) });
  }
  regs.sort((p, q) => q.area - p.area);
  return regs.slice(0, maxRegions);
}

/* ============================================================ model part */
const firstTensor = o => Array.isArray(o) ? o[0] : (o instanceof tf.Tensor ? o : Object.values(o)[0]);

/* conv features -> probability and class-activation map.
   Head = sigmoid(Dense(GlobalAveragePooling(conv))).  Grad-CAM weights for such a head are
   (sigmoid'(z) * W_k / (h*w)): a positive constant times W_k, so after normalisation Grad-CAM == relu(sum_k W_k * conv_k). */
async function classify(pre) {
  const x = tf.tensor4d(Float32Array.from(pre), [1, TH, TW, 1]);
  const out = feat.predict(x);
  const t = firstTensor(out);
  const [, h, w, C] = t.shape;
  const f = await t.data();
  tf.dispose([x, out]);
  if (C !== headW.length) throw new Error("Model and head.json do not match (re-run export_to_tfjs.py).");
  const cam = new Float32Array(h * w); let acc = 0;
  for (let p = 0; p < h * w; p++) {
    let s = 0; const base = p * C;
    for (let k = 0; k < C; k++) s += f[base + k] * headW[k];
    acc += s; cam[p] = s > 0 ? s : 0;
  }
  const z = acc / (h * w) + headB;
  const prob = 1 / (1 + Math.exp(-z));
  let c = resizeF32(cam, w, h, TW, TH, "cubic");
  let mn = Infinity, mx = -Infinity;
  for (let i = 0; i < c.length; i++) { if (c[i] < 0) c[i] = 0; if (c[i] < mn) mn = c[i]; if (c[i] > mx) mx = c[i]; }
  for (let i = 0; i < c.length; i++) c[i] = (c[i] - mn) / (mx - mn + 1e-8);
  return { prob, cam: c };
}

async function runUnet(pre) {
  const x = tf.tensor4d(Float32Array.from(pre), [1, TH, TW, 1]);
  const out = unet.predict(x), t = firstTensor(out);
  const d = await t.data();
  tf.dispose([x, out]);
  return Float32Array.from(d);                     // TH*TW probabilities
}

/* ============================================================ drawing */
const JET = (() => {                                // OpenCV COLORMAP_JET
  const lut = new Uint8Array(256 * 3), f = v => clip(v, 0, 1);
  for (let i = 0; i < 256; i++) { const v = i / 255;
    lut[i * 3] = Math.round(255 * f(1.5 - Math.abs(4 * v - 3)));
    lut[i * 3 + 1] = Math.round(255 * f(1.5 - Math.abs(4 * v - 2)));
    lut[i * 3 + 2] = Math.round(255 * f(1.5 - Math.abs(4 * v - 1))); }
  return lut;
})();

function mkCanvas(w, h) { const c = document.createElement("canvas"); c.width = w; c.height = h; return c; }
function grayCanvas(gray, w, h) {
  const c = mkCanvas(w, h), ctx = c.getContext("2d"), id = ctx.createImageData(w, h), d = id.data;
  for (let i = 0; i < gray.length; i++) { const g = gray[i]; d[i * 4] = g; d[i * 4 + 1] = g; d[i * 4 + 2] = g; d[i * 4 + 3] = 255; }
  ctx.putImageData(id, 0, 0); return c;
}
const toUrl = c => c.toDataURL("image/jpeg", 0.92);

function annotatedCanvas(base, regions, W, H) {
  const c = mkCanvas(W, H), ctx = c.getContext("2d");
  ctx.drawImage(base, 0, 0);
  const thick = Math.max(2, Math.floor(W / 400));
  ctx.strokeStyle = "#ff0000"; ctx.fillStyle = "#ff0000"; ctx.lineWidth = thick;
  const fs = Math.round(22 * Math.max(0.6, W / 1600 * 0.8));
  ctx.font = `bold ${fs}px Arial, sans-serif`;
  regions.forEach((r, i) => {
    ctx.beginPath(); ctx.ellipse(r.x, r.y, Math.max(r.a, 1), Math.max(r.b, 1), r.angle * Math.PI / 180, 0, 2 * Math.PI); ctx.stroke();
    const t = r.angle * Math.PI / 180;
    const ex = Math.hypot(r.a * Math.cos(t), r.b * Math.sin(t)), ey = Math.hypot(r.a * Math.sin(t), r.b * Math.cos(t));
    ctx.fillText(String(i + 1), clip(r.x - ex, 2, W - 30), clip(r.y - ey - 6, 20, H - 4));
  });
  return c;
}
function heatCanvas(gray, camFull, W, H) {
  const c = mkCanvas(W, H), ctx = c.getContext("2d"), id = ctx.createImageData(W, H), d = id.data;
  for (let i = 0; i < gray.length; i++) {
    const j = Math.trunc(clip(camFull[i], 0, 1) * 255) * 3, g = 0.6 * gray[i];
    d[i * 4] = g + 0.4 * JET[j]; d[i * 4 + 1] = g + 0.4 * JET[j + 1]; d[i * 4 + 2] = g + 0.4 * JET[j + 2]; d[i * 4 + 3] = 255;
  }
  ctx.putImageData(id, 0, 0); return c;
}
function maskCanvas(gray, mask, W, H) {
  const c = mkCanvas(W, H), ctx = c.getContext("2d"), id = ctx.createImageData(W, H), d = id.data;
  for (let i = 0; i < gray.length; i++) {
    const g = gray[i];
    if (mask[i]) { d[i * 4] = 0.45 * g + 0.55 * 255; d[i * 4 + 1] = 0.45 * g; d[i * 4 + 2] = 0.45 * g; }
    else { d[i * 4] = g; d[i * 4 + 1] = g; d[i * 4 + 2] = g; }
    d[i * 4 + 3] = 255;
  }
  ctx.putImageData(id, 0, 0); return c;
}

/* ============================================================ decode + analyse */
async function decode(file) {
  let bmp;
  try { bmp = await createImageBitmap(file); }
  catch (e) { throw new Error("This file is not a readable image (use JPG, PNG or BMP)."); }
  const W = bmp.width, H = bmp.height;
  if (W * H > MAX_PIXELS) { if (bmp.close) bmp.close(); throw new Error("Image is too large. Maximum is 25 megapixels."); }
  const c = mkCanvas(W, H), ctx = c.getContext("2d", { willReadFrequently: true });
  ctx.drawImage(bmp, 0, 0); if (bmp.close) bmp.close();
  const rgba = ctx.getImageData(0, 0, W, H).data, gray = new Uint8Array(W * H);
  for (let i = 0; i < gray.length; i++)               // same weights as OpenCV's grayscale conversion
    gray[i] = (rgba[i * 4] * 4899 + rgba[i * 4 + 1] * 9617 + rgba[i * 4 + 2] * 1868 + 8192) >> 14;
  return { gray, W, H };
}

const tick = () => new Promise(r => setTimeout(r, 0));    // let the page repaint between heavy steps

async function analyze(file, thrIn, sensIn, mode) {
  if (!feat && loading) await loading;                 // images added while the model is still loading just wait
  if (!feat) throw new Error("The model is not loaded. Check that the model/ folder was uploaded.");
  const thr0 = parseFloat(thrIn), sens0 = parseFloat(sensIn);
  if (isNaN(thr0) || isNaN(sens0)) throw new Error("Threshold and tightness must be numbers.");
  const thr = clip(thr0, 0, 1), sens = clip(sens0, 0.2, 0.95);
  const t0 = performance.now();
  const { gray, W, H } = await decode(file);
  await tick();

  const pre = prepU8(gray, W, H);
  const { prob, cam } = await classify(pre);
  const steel = steelMask(gray, W, H);
  const camFull = resizeF32(cam, TW, TH, W, H, "cubic");
  let mx = 0;
  for (let i = 0; i < camFull.length; i++) { camFull[i] *= steel[i]; if (camFull[i] > mx) mx = camFull[i]; }
  if (mx > 0) for (let i = 0; i < camFull.length; i++) camFull[i] /= mx;
  const defective = prob >= thr;
  await tick();

  let localizer = "gradcam", maskFull = null, unetRegions = [];
  if (unet && mode !== "gradcam") {
    const pm = await runUnet(pre);
    const pmFull = resizeF32(pm, TW, TH, W, H, "linear");
    maskFull = new Uint8Array(W * H);
    for (let i = 0; i < maskFull.length; i++) maskFull[i] = (pmFull[i] >= unetThr && steel[i] > 0) ? 1 : 0;
    unetRegions = maskToRegions(maskFull, pmFull, W, H, unetMinPx * (W * H) / (TW * TH));
    localizer = "unet";
  }

  let regions = [], note = "";
  if (defective) {
    if (localizer === "unet" && unetRegions.length) regions = unetRegions;
    else {
      regions = findRegions(camFull, W, H, sens);
      if (localizer === "unet") { localizer = "gradcam"; note = "The U-Net found no defect pixels, so these circles come from the approximate Grad-CAM attention map."; }
    }
  } else if (localizer === "unet" && unetRegions.length) {
    note = `The U-Net marks ${unetRegions.length} suspicious spot(s), but the classifier says NORMAL (P=${prob.toFixed(2)}). Lower the decision threshold to see them.`;
  }
  await tick();

  const base = grayCanvas(gray, W, H);
  const images = { original: toUrl(base), annotated: toUrl(annotatedCanvas(base, regions, W, H)), heatmap: toUrl(heatCanvas(gray, camFull, W, H)) };
  if (maskFull) images.mask = toUrl(maskCanvas(gray, maskFull, W, H));

  return { probability: Math.round(prob * 1e4) / 1e4, threshold: thr, verdict: defective ? "DEFECTIVE" : "NORMAL",
           localizer, unet_available: !!unet, note, regions, size: { width: W, height: H },
           expected_size: W === 1600 && H === 256, elapsed_ms: Math.round(performance.now() - t0), images };
}

/* ============================================================ loading */
let loading = null;
function load() { return loading || (loading = doLoad()); }
async function doLoad() {
  await tf.ready();
  const h = await fetch("model/head.json").then(r => { if (!r.ok) throw new Error("model/head.json not found"); return r.json(); });
  headW = Float32Array.from(h.kernel); headB = h.bias;
  if (typeof h.threshold === "number") cfg.threshold = h.threshold;
  if (typeof h.high_recall_threshold === "number") cfg.high_recall_threshold = h.high_recall_threshold;
  feat = await tf.loadGraphModel("model/feat/model.json");
  try {                                              // optional U-Net
    const r = await fetch("model/unet/model.json", { method: "HEAD" });
    if (r.ok) {
      unet = await tf.loadGraphModel("model/unet/model.json");
      if (h.unet) { unetThr = h.unet.threshold ?? unetThr; unetMinPx = h.unet.min_pixels_128x800 ?? unetMinPx; }
      cfg.unet_available = true;
    }
  } catch (e) { unet = null; }
  tf.tidy(() => { feat.predict(tf.zeros([1, TH, TW, 1])); if (unet) unet.predict(tf.zeros([1, TH, TW, 1])); });   // warm-up
  cfg.backend = tf.getBackend();
  return cfg;
}

root.Engine = { load, analyze, config: cfg,
  _t: { resizeAreaU8, resizeF32, median3, equalizeHist, prepU8, gaussianBlurF32, steelMask, findRegions, maskToRegions, minEnclosingCircle } };
if (typeof module !== "undefined") module.exports = root.Engine;
})(typeof window !== "undefined" ? window : globalThis);
