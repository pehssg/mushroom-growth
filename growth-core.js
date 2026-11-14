/*
 * growth-core.js
 * YOLO11-seg 출력 해석, 갓 마스크 생성, 크기 계산, 라벨 변환 등 화면과 무관한 계산 모음.
 * 브라우저에서는 window.GrowthCore, Node에서는 module.exports 로 사용.
 */
(function (root, factory) {
  if (typeof module === 'object' && module.exports) module.exports = factory();
  else root.GrowthCore = factory();
})(typeof self !== 'undefined' ? self : this, function () {
  'use strict';

  /* ---------- 전처리 ---------- */

  // Ultralytics 방식 letterbox: 비율 유지 축소 후 회색(114) 여백
  function letterbox(W, H, size) {
    const r = Math.min(size / W, size / H);
    const nw = Math.round(W * r);
    const nh = Math.round(H * r);
    const left = Math.round((size - nw) / 2 - 0.1);
    const top = Math.round((size - nh) / 2 - 0.1);
    return { r, nw, nh, left, top, size };
  }

  // RGBA(HWC, 0~255) -> RGB(CHW, 0~1)
  function toCHW(rgba, size) {
    const n = size * size;
    const out = new Float32Array(3 * n);
    for (let i = 0, p = 0; i < n; i++, p += 4) {
      out[i] = rgba[p] / 255;
      out[n + i] = rgba[p + 1] / 255;
      out[2 * n + i] = rgba[p + 2] / 255;
    }
    return out;
  }

  /* ---------- 출력 해석 ---------- */

  function decode(pred, dims, nm, conf) {
    let C = dims[1], N = dims[2], tr = false;
    if (C > N) { tr = true; C = dims[2]; N = dims[1]; }
    const nc = C - 4 - nm;
    if (nc < 1) throw new Error('모델 출력 형식을 해석할 수 없습니다 (채널 수 ' + C + ')');
    const g = tr ? (c, i) => pred[i * C + c] : (c, i) => pred[c * N + i];
    const out = [];
    for (let i = 0; i < N; i++) {
      let best = -Infinity, cls = 0;
      for (let c = 0; c < nc; c++) {
        const s = g(4 + c, i);
        if (s > best) { best = s; cls = c; }
      }
      if (best < conf) continue;
      const cx = g(0, i), cy = g(1, i), w = g(2, i), h = g(3, i);
      const coeffs = new Float32Array(nm);
      for (let k = 0; k < nm; k++) coeffs[k] = g(4 + nc + k, i);
      out.push({ x1: cx - w / 2, y1: cy - h / 2, x2: cx + w / 2, y2: cy + h / 2, score: best, cls, coeffs });
    }
    return out;
  }

  function iou(a, b) {
    const ix = Math.max(0, Math.min(a.x2, b.x2) - Math.max(a.x1, b.x1));
    const iy = Math.max(0, Math.min(a.y2, b.y2) - Math.max(a.y1, b.y1));
    const inter = ix * iy;
    const ua = (a.x2 - a.x1) * (a.y2 - a.y1) + (b.x2 - b.x1) * (b.y2 - b.y1) - inter;
    return ua > 0 ? inter / ua : 0;
  }

  function nms(dets, thr, maxDet) {
    const sorted = dets.slice().sort((a, b) => b.score - a.score);
    const keep = [];
    for (const d of sorted) {
      if (keep.length >= maxDet) break;
      if (keep.every(k => iou(k, d) <= thr)) keep.push(d);
    }
    return keep;
  }

  /* ---------- 마스크 ---------- */

  // 프로토타입 마스크 x 계수 -> 작업 이미지 해상도의 이진 마스크(박스 영역만)
  function buildMask(d, proto, pd, lb, W, H) {
    const nm = pd[1], mh = pd[2], mw = pd[3];
    const sx = mw / lb.size, sy = mh / lb.size;
    const x0 = Math.max(0, Math.floor((d.x1 - lb.left) / lb.r));
    const y0 = Math.max(0, Math.floor((d.y1 - lb.top) / lb.r));
    const x1 = Math.min(W, Math.ceil((d.x2 - lb.left) / lb.r));
    const y1 = Math.min(H, Math.ceil((d.y2 - lb.top) / lb.r));
    const w = x1 - x0, h = y1 - y0;
    if (w < 2 || h < 2) return null;

    const px0 = Math.max(0, Math.floor(d.x1 * sx) - 1);
    const py0 = Math.max(0, Math.floor(d.y1 * sy) - 1);
    const px1 = Math.min(mw - 1, Math.ceil(d.x2 * sx) + 1);
    const py1 = Math.min(mh - 1, Math.ceil(d.y2 * sy) + 1);
    const rw = px1 - px0 + 1, rh = py1 - py0 + 1;
    if (rw < 2 || rh < 2) return null;

    const logit = new Float32Array(rw * rh);
    const plane = mh * mw;
    for (let k = 0; k < nm; k++) {
      const c = d.coeffs[k];
      if (c === 0) continue;
      const base = k * plane;
      for (let yy = 0; yy < rh; yy++) {
        const row = base + (py0 + yy) * mw + px0;
        const o = yy * rw;
        for (let xx = 0; xx < rw; xx++) logit[o + xx] += c * proto[row + xx];
      }
    }

    const data = new Uint8Array(w * h);
    let area = 0;
    for (let y = 0; y < h; y++) {
      const ly = (y0 + y + 0.5) * lb.r + lb.top;
      if (ly < d.y1 || ly > d.y2) continue;
      const fy = Math.min(Math.max(ly * sy - 0.5 - py0, 0), rh - 1);
      const iy = Math.min(Math.floor(fy), rh - 2);
      const ty = fy - iy;
      for (let x = 0; x < w; x++) {
        const lx = (x0 + x + 0.5) * lb.r + lb.left;
        if (lx < d.x1 || lx > d.x2) continue;
        const fx = Math.min(Math.max(lx * sx - 0.5 - px0, 0), rw - 1);
        const ix = Math.min(Math.floor(fx), rw - 2);
        const tx = fx - ix;
        const i0 = iy * rw + ix, i1 = i0 + rw;
        const v = (logit[i0] * (1 - tx) + logit[i0 + 1] * tx) * (1 - ty) +
                  (logit[i1] * (1 - tx) + logit[i1 + 1] * tx) * ty;
        if (v > 0) { data[y * w + x] = 1; area++; }   // sigmoid(v) > 0.5
      }
    }
    return { x0, y0, w, h, data, area };
  }

  // 가장 큰 연결 영역만 남기고 그 영역에 딱 맞게 잘라냄 (4방향 연결)
  function largestComponent(m) {
    const { w, h, data } = m;
    const lab = new Int32Array(w * h);
    const queue = new Int32Array(w * h);
    let bestId = 0, bestN = 0, id = 0;
    for (let s = 0; s < w * h; s++) {
      if (!data[s] || lab[s]) continue;
      id++;
      let qh = 0, qt = 0, n = 0;
      queue[qt++] = s; lab[s] = id;
      while (qh < qt) {
        const p = queue[qh++]; n++;
        const x = p % w, y = (p / w) | 0;
        if (x > 0 && data[p - 1] && !lab[p - 1]) { lab[p - 1] = id; queue[qt++] = p - 1; }
        if (x < w - 1 && data[p + 1] && !lab[p + 1]) { lab[p + 1] = id; queue[qt++] = p + 1; }
        if (y > 0 && data[p - w] && !lab[p - w]) { lab[p - w] = id; queue[qt++] = p - w; }
        if (y < h - 1 && data[p + w] && !lab[p + w]) { lab[p + w] = id; queue[qt++] = p + w; }
      }
      if (n > bestN) { bestN = n; bestId = id; }
    }
    if (!bestN) return { x0: m.x0, y0: m.y0, w: 0, h: 0, data: new Uint8Array(0), area: 0 };
    let minx = w, miny = h, maxx = -1, maxy = -1;
    for (let p = 0; p < w * h; p++) {
      if (lab[p] !== bestId) continue;
      const x = p % w, y = (p / w) | 0;
      if (x < minx) minx = x; if (x > maxx) maxx = x;
      if (y < miny) miny = y; if (y > maxy) maxy = y;
    }
    const nw = maxx - minx + 1, nh = maxy - miny + 1;
    const out = new Uint8Array(nw * nh);
    for (let y = 0; y < nh; y++)
      for (let x = 0; x < nw; x++)
        if (lab[(y + miny) * w + x + minx] === bestId) out[y * nw + x] = 1;
    return { x0: m.x0 + minx, y0: m.y0 + miny, w: nw, h: nh, data: out, area: bestN };
  }

  // 중심, 장경·단경 (같은 2차 모멘트를 갖는 타원 기준, 픽셀)
  function moments(m) {
    let n = 0, sx = 0, sy = 0, sxx = 0, syy = 0, sxy = 0;
    for (let y = 0; y < m.h; y++) for (let x = 0; x < m.w; x++) {
      if (!m.data[y * m.w + x]) continue;
      n++; sx += x; sy += y; sxx += x * x; syy += y * y; sxy += x * y;
    }
    if (!n) return { cx: 0, cy: 0, major: 0, minor: 0 };
    const mx = sx / n, my = sy / n;
    const a = sxx / n - mx * mx + 1 / 12, b = syy / n - my * my + 1 / 12, c = sxy / n - mx * my;
    const t = Math.sqrt(((a - b) / 2) ** 2 + c * c);
    const l1 = (a + b) / 2 + t, l2 = Math.max((a + b) / 2 - t, 0);
    return { cx: m.x0 + mx + 0.5, cy: m.y0 + my + 0.5, major: 4 * Math.sqrt(l1), minor: 4 * Math.sqrt(l2) };
  }

  /* ---------- 윤곽선 ---------- */

  const DX = [-1, -1, 0, 1, 1, 1, 0, -1];   // W, NW, N, NE, E, SE, S, SW (시계 방향)
  const DY = [0, -1, -1, -1, 0, 1, 1, 1];
  function dirOf(dx, dy) {
    for (let k = 0; k < 8; k++) if (DX[k] === dx && DY[k] === dy) return k;
    return 0;
  }

  // Moore 이웃 추적: 단일 영역의 바깥 윤곽 (이미지 좌표, 픽셀 중심)
  function traceContour(m) {
    const W = m.w + 2, H = m.h + 2;
    const g = new Uint8Array(W * H);
    for (let y = 0; y < m.h; y++) for (let x = 0; x < m.w; x++) g[(y + 1) * W + x + 1] = m.data[y * m.w + x];
    let start = -1;
    for (let i = 0; i < W * H; i++) if (g[i]) { start = i; break; }
    if (start < 0) return [];
    const sx = start % W, sy = (start / W) | 0;
    let cx = sx, cy = sy, back = 0, firstDir = -1;
    const pts = [[cx, cy]];
    const limit = W * H * 4;
    for (let it = 0; it < limit; it++) {
      let moved = false;
      for (let k = 1; k <= 8; k++) {
        const d = (back + k) % 8;
        const nx = cx + DX[d], ny = cy + DY[d];
        if (!g[ny * W + nx]) continue;
        if (cx === sx && cy === sy) {
          if (firstDir < 0) firstDir = d;
          else if (d === firstDir) { pts.pop(); return pts.map(([x, y]) => [m.x0 + x - 1 + 0.5, m.y0 + y - 1 + 0.5]); }
        }
        const pd = (back + k - 1) % 8;
        back = dirOf(cx + DX[pd] - nx, cy + DY[pd] - ny);
        cx = nx; cy = ny; pts.push([cx, cy]); moved = true;
        break;
      }
      if (!moved) break; // 외톨이 픽셀
    }
    return pts.map(([x, y]) => [m.x0 + x - 1 + 0.5, m.y0 + y - 1 + 0.5]);
  }

  // Douglas-Peucker 단순화
  function simplify(pts, eps) {
    if (pts.length < 4) return pts.slice();
    const keep = new Uint8Array(pts.length);
    keep[0] = keep[pts.length - 1] = 1;
    // 닫힌 곡선: 시작점에서 가장 먼 점으로 나눠 두 구간 처리
    let far = 0, fd = -1;
    for (let i = 1; i < pts.length; i++) {
      const d = (pts[i][0] - pts[0][0]) ** 2 + (pts[i][1] - pts[0][1]) ** 2;
      if (d > fd) { fd = d; far = i; }
    }
    keep[far] = 1;
    const stack = [[0, far], [far, pts.length - 1]];
    while (stack.length) {
      const [a, b] = stack.pop();
      if (b - a < 2) continue;
      const [ax, ay] = pts[a], [bx, by] = pts[b];
      const dx = bx - ax, dy = by - ay, len = Math.hypot(dx, dy) || 1;
      let mi = -1, md = 0;
      for (let i = a + 1; i < b; i++) {
        const dd = Math.abs(dy * pts[i][0] - dx * pts[i][1] + bx * ay - by * ax) / len;
        if (dd > md) { md = dd; mi = i; }
      }
      if (md > eps) { keep[mi] = 1; stack.push([a, mi], [mi, b]); }
    }
    const out = [];
    for (let i = 0; i < pts.length; i++) if (keep[i]) out.push([+pts[i][0].toFixed(1), +pts[i][1].toFixed(1)]);
    return out;
  }

  /* ---------- 전체 흐름 ---------- */

  function detectCaps(o) {
    const nm = o.protoDims[1];
    const dets = nms(decode(o.pred, o.predDims, nm, o.conf), o.iou, 300);
    const caps = [];
    for (const d of dets) {
      const m = buildMask(d, o.proto, o.protoDims, o.lb, o.W, o.H);
      if (!m || !m.area) continue;
      const lc = largestComponent(m);
      if (lc.area < (o.minArea || 0)) continue;
      const mo = moments(lc);
      const poly = simplify(traceContour(lc), 1.0);
      if (poly.length < 3) continue;
      caps.push({
        conf: +d.score.toFixed(3), cls: d.cls,
        bbox: [lc.x0, lc.y0, lc.w, lc.h],
        areaPx: lc.area,
        cx: +mo.cx.toFixed(1), cy: +mo.cy.toFixed(1),
        majorPx: +mo.major.toFixed(2), minorPx: +mo.minor.toFixed(2),
        poly, excluded: false
      });
    }
    // 위에서 아래, 왼쪽에서 오른쪽 순서로 번호
    const band = Math.max(o.H / 8, 1);
    caps.sort((a, b) => (Math.floor(a.cy / band) - Math.floor(b.cy / band)) || (a.cx - b.cx));
    caps.forEach((c, i) => { c.n = i + 1; });
    return caps;
  }

  /* ---------- 측정값 ---------- */

  function capMetrics(c, mmPerPx, w) {
    const s = mmPerPx > 0 ? mmPerPx : 0;
    const eqDpx = 2 * Math.sqrt(c.areaPx / Math.PI);
    if (!s) return { scaled: false, area: c.areaPx, eqD: eqDpx, major: c.majorPx, minor: c.minorPx, weight: null };
    const area = c.areaPx * s * s;
    const eqD = eqDpx * s;
    let weight = null;
    if (w && w.wA > 0 && w.wB > 0) weight = w.wA * Math.pow(w.wBasis === 'diameter' ? eqD : area, w.wB);
    return { scaled: true, area, eqD, major: c.majorPx * s, minor: c.minorPx * s, weight };
  }

  function summarize(caps, mmPerPx, w) {
    const inc = caps.filter(c => !c.excluded);
    const ms = inc.map(c => capMetrics(c, mmPerPx, w));
    const sum = k => ms.reduce((t, m) => t + (m[k] || 0), 0);
    return {
      total: caps.length, count: inc.length,
      scaled: mmPerPx > 0,
      meanEqD: ms.length ? sum('eqD') / ms.length : null,
      areaSum: sum('area'),
      weightSum: ms.length && ms[0].weight != null ? sum('weight') : null
    };
  }

  // YOLO 분할 라벨 한 줄씩: "class x1 y1 x2 y2 ..." (0~1 정규화)
  function yoloSegLabel(caps, W, H) {
    return caps.filter(c => !c.excluded).map(c =>
      [c.cls || 0].concat(...c.poly.map(([x, y]) => [
        Math.min(Math.max(x / W, 0), 1).toFixed(5),
        Math.min(Math.max(y / H, 0), 1).toFixed(5)
      ])).join(' ')
    ).join('\n');
  }

  function csvCell(v) {
    if (v == null) return '';
    const s = String(v);
    return /[",\n\r]/.test(s) ? '"' + s.replace(/"/g, '""') + '"' : s;
  }

  return { letterbox, toCHW, decode, nms, iou, buildMask, largestComponent, moments,
           traceContour, simplify, detectCaps, capMetrics, summarize, yoloSegLabel, csvCell };
});
