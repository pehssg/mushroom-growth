/*
 * growth.js — 느타리 갓 측정 모듈
 * 사용: GrowthModule.mount(document.getElementById('원하는-영역'))
 * 기존 병해진단 앱에 탭으로 합칠 때도 같은 한 줄로 붙일 수 있도록 모든 요소와 스타일을 .gm-root 안에 가둠.
 * 필요: onnxruntime-web(ort), JSZip(데이터셋 내보내기), growth-core.js
 */
(function (global) {
  'use strict';
  const Core = global.GrowthCore;

  const CONFIG = Object.assign({
    modelUrl: './models/cap_seg.onnx',
    modelLabel: 'cap_seg.onnx',
    inputSize: 640,
    workMaxSide: 1280,
    ortWasmPath: 'https://cdn.jsdelivr.net/npm/onnxruntime-web@1.19.2/dist/',
    className: 'cap',
    minAreaPx: 80
  }, global.GM_CONFIG || {});

  const DEFAULTS = { conf: 0.35, iou: 0.5, mmPerPx: 0, wA: 0, wB: 0, wBasis: 'area' };
  const LS_SETTINGS = 'gm.settings', LS_META = 'gm.lastMeta';

  /* ---------- 저장소 ---------- */
  const store = {
    get(k, d) { try { const v = localStorage.getItem(k); return v ? JSON.parse(v) : d; } catch (e) { return d; } },
    set(k, v) { try { localStorage.setItem(k, JSON.stringify(v)); } catch (e) { /* 저장 불가 환경 */ } }
  };

  const DB = (function () {
    let dbp = null; const mem = new Map();
    const req = r => new Promise((res, rej) => { r.onsuccess = () => res(r.result); r.onerror = () => rej(r.error); });
    function open() {
      if (dbp) return dbp;
      dbp = new Promise(res => {
        try {
          const r = indexedDB.open('gm-growth', 1);
          r.onupgradeneeded = () => r.result.createObjectStore('records', { keyPath: 'id' });
          r.onsuccess = () => res(r.result);
          r.onerror = () => res(null);
        } catch (e) { res(null); }
      });
      return dbp;
    }
    const os = (db, mode) => db.transaction('records', mode).objectStore('records');
    return {
      async put(rec) { const db = await open(); if (!db) { mem.set(rec.id, rec); return; } await req(os(db, 'readwrite').put(rec)); },
      async all() { const db = await open(); if (!db) return [...mem.values()]; return req(os(db, 'readonly').getAll()); },
      async del(id) { const db = await open(); if (!db) { mem.delete(id); return; } await req(os(db, 'readwrite').delete(id)); },
      async clear() { const db = await open(); if (!db) { mem.clear(); return; } await req(os(db, 'readwrite').clear()); },
      persistent: async () => !!(await open())
    };
  })();

  /* ---------- 상태 ---------- */
  const S = {
    settings: Object.assign({}, DEFAULTS, store.get(LS_SETTINGS, {})),
    session: null, modelName: '', modelState: 'idle',
    current: null, calib: null, overlay: true, view: 'measure',
    records: [], urls: []
  };
  const paths = new WeakMap();
  let R = {}; // DOM 참조
  let root = null;

  /* ---------- 보조 ---------- */
  const $ = sel => root.querySelector(sel);
  const esc = s => String(s == null ? '' : s).replace(/[&<>"']/g, c => ({ '&': '&amp;', '<': '&lt;', '>': '&gt;', '"': '&quot;', "'": '&#39;' }[c]));
  const uid = () => Date.now().toString(36) + Math.random().toString(36).slice(2, 7);
  const frame = () => new Promise(r => requestAnimationFrame(() => setTimeout(r, 0)));
  const fmt = (v, d) => v == null || !isFinite(v) ? '–' : v.toLocaleString('ko-KR', { minimumFractionDigits: d, maximumFractionDigits: d });
  const two = n => String(n).padStart(2, '0');
  function stamp(iso) { const d = new Date(iso); return `${d.getFullYear()}.${two(d.getMonth() + 1)}.${two(d.getDate())} ${two(d.getHours())}:${two(d.getMinutes())}`; }
  function fileStamp(iso) { const d = new Date(iso); return `${d.getFullYear()}${two(d.getMonth() + 1)}${two(d.getDate())}_${two(d.getHours())}${two(d.getMinutes())}${two(d.getSeconds())}`; }
  const safe = s => String(s || '').replace(/[^\w가-힣-]+/g, '-').replace(/^-+|-+$/g, '');

  let toastTimer = 0;
  function toast(msg) {
    R.toast.textContent = msg; R.toast.classList.add('gm-on');
    clearTimeout(toastTimer); toastTimer = setTimeout(() => R.toast.classList.remove('gm-on'), 3600);
  }

  function download(blob, name) {
    const a = document.createElement('a');
    a.href = URL.createObjectURL(blob); a.download = name;
    document.body.appendChild(a); a.click(); a.remove();
    setTimeout(() => URL.revokeObjectURL(a.href), 4000);
  }

  function pathOf(cap) {
    let p = paths.get(cap);
    if (!p) { p = new Path2D(); cap.poly.forEach(([x, y], i) => i ? p.lineTo(x, y) : p.moveTo(x, y)); p.closePath(); paths.set(cap, p); }
    return p;
  }

  function loadImage(src) {
    return new Promise((res, rej) => { const img = new Image(); img.onload = () => res(img); img.onerror = () => rej(new Error('이미지를 열 수 없습니다')); img.src = src; });
  }

  function toWorkCanvas(img) {
    const iw = img.naturalWidth, ih = img.naturalHeight;
    const k = Math.min(1, CONFIG.workMaxSide / Math.max(iw, ih));
    const c = document.createElement('canvas');
    c.width = Math.round(iw * k); c.height = Math.round(ih * k);
    c.getContext('2d').drawImage(img, 0, 0, c.width, c.height);
    return c;
  }

  const toBlob = (c, type, q) => new Promise(res => c.toBlob(res, type, q));

  /* ---------- 화면 골격 ---------- */
  const TEMPLATE = `
  <header class="gm-head">
    <div>
      <h1 class="gm-h1">느타리 갓 측정</h1>
      <p class="gm-sub">다발 사진에서 갓을 찾아 크기를 기록합니다</p>
    </div>
    <span class="gm-pill" data-ref="pill">모델 확인 중</span>
  </header>

  <nav class="gm-tabs" role="tablist">
    <button type="button" role="tab" data-view="measure" aria-selected="true">측정</button>
    <button type="button" role="tab" data-view="records" aria-selected="false">기록<span class="gm-count" data-ref="recCount"></span></button>
    <button type="button" role="tab" data-view="settings" aria-selected="false">설정</button>
  </nav>

  <section data-panel="measure" role="tabpanel">
    <div class="gm-capture">
      <label class="gm-btn gm-primary">촬영<input type="file" accept="image/*" capture="environment" data-ref="cam" hidden></label>
      <label class="gm-btn">사진 불러오기<input type="file" accept="image/*" data-ref="file" hidden></label>
    </div>
    <div class="gm-layout">
      <div class="gm-stagecol">
        <div class="gm-stage" data-ref="stage">
          <p class="gm-empty" data-ref="empty">다발 전체가 화면에 들어오도록 위에서 찍어 주세요.<br>매번 같은 높이에서 찍어야 크기를 비교할 수 있습니다.</p>
          <canvas data-ref="canvas" hidden></canvas>
          <div class="gm-busy" data-ref="busy" hidden><span class="gm-spin" aria-hidden="true"></span>갓을 찾는 중</div>
        </div>
        <div class="gm-stagebar" data-ref="stagebar" hidden>
          <button type="button" class="gm-btn gm-sm" data-act="calib">기준 길이 지정</button>
          <button type="button" class="gm-btn gm-sm" data-act="overlay">윤곽 숨기기</button>
          <button type="button" class="gm-btn gm-sm" data-act="redetect">다시 탐지</button>
        </div>
        <p class="gm-hint" data-ref="stageHint" hidden>잘못 잡힌 갓은 사진에서 누르면 측정에서 빠집니다. 다시 누르면 돌아옵니다.</p>
        <div class="gm-calib" data-ref="calibBox" hidden>
          <p data-ref="calibMsg">자나 눈금의 두 지점을 차례로 누르세요.</p>
          <div class="gm-calibrow">
            <label>두 점 사이 실제 길이 <input type="number" inputmode="decimal" min="0" step="0.1" value="10" data-ref="calibMm"> mm</label>
            <button type="button" class="gm-btn gm-sm gm-primary" data-act="calibApply" disabled>적용</button>
            <button type="button" class="gm-btn gm-sm" data-act="calibCancel">취소</button>
          </div>
        </div>
      </div>

      <div class="gm-sidecol">
        <dl class="gm-summary" data-ref="summary"></dl>
        <fieldset class="gm-meta">
          <legend>촬영 정보</legend>
          <label>배지·다발 번호<input data-ref="mBed" placeholder="예: A-03" autocomplete="off"></label>
          <label>생육 일차<input type="number" inputmode="numeric" min="0" data-ref="mDay" placeholder="예: 5"></label>
          <label>품종<input data-ref="mVariety" placeholder="예: 춘추2호" autocomplete="off"></label>
          <label>메모<input data-ref="mNote" autocomplete="off"></label>
        </fieldset>
        <div class="gm-tablewrap"><table class="gm-table" data-ref="table"></table></div>
        <div class="gm-actions">
          <button type="button" class="gm-btn gm-primary gm-wide" data-act="save" disabled>기록 저장</button>
        </div>
      </div>
    </div>
  </section>

  <section data-panel="records" role="tabpanel" hidden>
    <div class="gm-recbar">
      <button type="button" class="gm-btn" data-act="exportCsv">측정값 CSV 내보내기</button>
      <button type="button" class="gm-btn" data-act="exportZip">학습 데이터셋 ZIP 내보내기</button>
    </div>
    <p class="gm-note">기록은 이 기기의 브라우저에만 저장됩니다. 측정이 끝나면 CSV나 ZIP으로 내보내 따로 보관하세요.</p>
    <ul class="gm-reclist" data-ref="recList"></ul>
  </section>

  <section data-panel="settings" role="tabpanel" hidden>
    <fieldset class="gm-set">
      <legend>탐지 모델</legend>
      <p data-ref="modelInfo"></p>
      <label class="gm-btn gm-sm">모델 파일 선택 (.onnx)<input type="file" accept=".onnx" data-ref="modelFile" hidden></label>
      <div class="gm-grid2">
        <label>탐지 기준 신뢰도<input type="number" step="0.05" min="0.05" max="0.95" data-set="conf"></label>
        <label>겹침 제거 기준 (IoU)<input type="number" step="0.05" min="0.1" max="0.9" data-set="iou"></label>
      </div>
      <p class="gm-hint">값을 바꾼 뒤 측정 탭에서 ‘다시 탐지’를 누르면 적용됩니다.</p>
    </fieldset>
    <fieldset class="gm-set">
      <legend>크기 환산</legend>
      <label>축척 (mm/픽셀)<input type="number" step="any" min="0" data-set="mmPerPx"></label>
      <p class="gm-hint">사진에서 기준 길이를 지정하면 자동으로 채워집니다. 카메라 높이가 같으면 다음 사진에도 그대로 쓰입니다.</p>
    </fieldset>
    <fieldset class="gm-set">
      <legend>무게 환산식</legend>
      <p class="gm-formula">무게(g) = a × 기준값<sup>b</sup></p>
      <div class="gm-grid3">
        <label>기준값<select data-set="wBasis"><option value="area">갓 면적 (mm²)</option><option value="diameter">등가 직경 (mm)</option></select></label>
        <label>a<input type="number" step="any" data-set="wA"></label>
        <label>b<input type="number" step="any" data-set="wB"></label>
      </div>
      <p class="gm-hint">실측 무게로 계수를 구하기 전에는 비워 두세요. 비어 있으면 추정 무게를 표시하지 않습니다.</p>
    </fieldset>
    <fieldset class="gm-set">
      <legend>데이터</legend>
      <button type="button" class="gm-btn gm-sm gm-danger" data-act="clearAll">모든 기록 삭제</button>
    </fieldset>
  </section>

  <div class="gm-toast" data-ref="toast" role="status" aria-live="polite"></div>`;

  /* ---------- 모델 ---------- */
  function setModel(state, msg) {
    S.modelState = state;
    const label = { idle: '모델 확인 중', loading: '모델 불러오는 중', ready: '모델 준비됨', missing: '모델 없음', error: '모델 오류' }[state];
    R.pill.textContent = label; R.pill.dataset.state = state;
    R.modelInfo.textContent = msg || (state === 'ready' ? `사용 중인 모델: ${S.modelName}`
      : state === 'missing' ? `${CONFIG.modelUrl} 파일을 찾지 못했습니다. 아래에서 학습한 모델 파일(.onnx)을 직접 선택하세요.` : label);
  }

  async function createSession(buf, name) {
    setModel('loading');
    try {
      S.session = await ort.InferenceSession.create(buf, { executionProviders: ['wasm'], graphOptimizationLevel: 'all' });
      S.modelName = name; setModel('ready');
      if (S.current && !S.current.caps.length && !S.current.fromRecord) detect();
    } catch (e) {
      console.error(e); S.session = null;
      setModel('error', '모델을 불러오지 못했습니다: ' + e.message);
    }
  }

  async function initModel() {
    if (!global.ort) { setModel('error', '모델 실행 라이브러리(onnxruntime-web)를 불러오지 못했습니다. 인터넷 연결을 확인하세요.'); return; }
    ort.env.wasm.wasmPaths = CONFIG.ortWasmPath;
    ort.env.wasm.numThreads = 1;
    setModel('loading');
    try {
      const res = await fetch(CONFIG.modelUrl);
      if (!res.ok) throw new Error(res.status);
      await createSession(await res.arrayBuffer(), CONFIG.modelLabel);
    } catch (e) { setModel('missing'); }
  }

  async function infer(work) {
    const size = CONFIG.inputSize, W = work.width, H = work.height;
    const lb = Core.letterbox(W, H, size);
    const c = document.createElement('canvas'); c.width = c.height = size;
    const x = c.getContext('2d', { willReadFrequently: true });
    x.fillStyle = 'rgb(114,114,114)'; x.fillRect(0, 0, size, size);
    x.drawImage(work, lb.left, lb.top, lb.nw, lb.nh);
    const tensor = new ort.Tensor('float32', Core.toCHW(x.getImageData(0, 0, size, size).data, size), [1, 3, size, size]);
    const out = await S.session.run({ [S.session.inputNames[0]]: tensor });
    let pred = null, proto = null;
    for (const k of S.session.outputNames) { const t = out[k]; if (t.dims.length === 3) pred = t; else if (t.dims.length === 4) proto = t; }
    if (!pred || !proto) throw new Error('분할(seg) 모델이 아닙니다. YOLO11-seg로 학습한 모델을 사용하세요');
    return Core.detectCaps({ pred: pred.data, predDims: pred.dims, proto: proto.data, protoDims: proto.dims,
      lb, W, H, conf: S.settings.conf, iou: S.settings.iou, minArea: CONFIG.minAreaPx });
  }

  async function detect() {
    const cur = S.current; if (!cur) return;
    if (!S.session) { toast('모델이 없어 갓을 찾지 못했습니다. 설정 탭에서 모델 파일을 선택하세요.'); renderMeasure(); return; }
    R.busy.hidden = false; await frame();
    try {
      cur.caps = await infer(cur.canvas);
      cur.modelName = S.modelName; cur.dirty = true;
      if (!cur.caps.length) toast('갓을 찾지 못했습니다. 설정에서 탐지 기준 신뢰도를 낮춰 보세요.');
    } catch (e) { console.error(e); toast('갓 탐지 중 오류: ' + e.message); }
    R.busy.hidden = true;
    if (S.current === cur) renderMeasure();
  }

  /* ---------- 사진 ---------- */
  async function loadPhoto(file) {
    if (!file) return;
    if (S.current && S.current.dirty && S.current.caps.length && !confirm('저장하지 않은 측정이 있습니다. 새 사진으로 바꿀까요?')) return;
    const url = URL.createObjectURL(file);
    try {
      const canvas = toWorkCanvas(await loadImage(url));
      const blob = await toBlob(canvas, 'image/jpeg', 0.9);
      S.current = { id: uid(), createdAt: new Date().toISOString(), width: canvas.width, height: canvas.height,
        canvas, blob, caps: [], mmPerPx: S.settings.mmPerPx || 0, scaleSource: 'default', modelName: '', dirty: false };
      S.calib = null; R.calibBox.hidden = true;
      fillMeta(store.get(LS_META, {}));
      renderMeasure();
      await detect();
    } catch (e) { toast(e.message); }
    finally { URL.revokeObjectURL(url); }
  }

  async function openRecord(rec) {
    if (S.current && S.current.dirty && S.current.caps.length && !confirm('저장하지 않은 측정이 있습니다. 이 기록을 열까요?')) return;
    const url = URL.createObjectURL(rec.blob);
    try {
      const img = await loadImage(url);
      const canvas = document.createElement('canvas'); canvas.width = rec.width; canvas.height = rec.height;
      canvas.getContext('2d').drawImage(img, 0, 0, rec.width, rec.height);
      S.current = Object.assign({}, rec, { canvas, caps: rec.caps.map(c => Object.assign({}, c)), fromRecord: true, dirty: false });
      fillMeta(rec.meta || {});
      switchView('measure'); renderMeasure();
    } finally { URL.revokeObjectURL(url); }
  }

  function fillMeta(m) {
    R.mBed.value = m.bed || ''; R.mDay.value = m.day != null ? m.day : '';
    R.mVariety.value = m.variety || ''; R.mNote.value = m.note || '';
  }

  async function save() {
    const c = S.current; if (!c) return;
    const meta = { bed: R.mBed.value.trim(), day: R.mDay.value === '' ? null : Number(R.mDay.value), variety: R.mVariety.value.trim(), note: R.mNote.value.trim() };
    const rec = { id: c.id, createdAt: c.createdAt, updatedAt: new Date().toISOString(), width: c.width, height: c.height,
      blob: c.blob, mmPerPx: c.mmPerPx, scaleSource: c.scaleSource, modelName: c.modelName || '', meta,
      caps: c.caps.map(({ n, conf, cls, bbox, areaPx, cx, cy, majorPx, minorPx, poly, excluded }) => ({ n, conf, cls, bbox, areaPx, cx, cy, majorPx, minorPx, poly, excluded })) };
    try {
      await DB.put(rec);
      store.set(LS_META, { bed: meta.bed, day: meta.day, variety: meta.variety });
      toast(c.fromRecord ? '기록을 수정했습니다' : `기록을 저장했습니다. 갓 ${rec.caps.filter(x => !x.excluded).length}개`);
      S.current = null; S.calib = null; R.calibBox.hidden = true; R.mNote.value = '';
      renderMeasure(); refreshCount();
    } catch (e) { console.error(e); toast('저장하지 못했습니다: ' + e.message); }
  }

  /* ---------- 측정 화면 ---------- */
  function draw() {
    const c = S.current; const cv = R.canvas;
    if (cv.width !== c.width || cv.height !== c.height) { cv.width = c.width; cv.height = c.height; }
    const x = cv.getContext('2d');
    x.setLineDash([]); x.drawImage(c.canvas, 0, 0);
    const lw = Math.max(1.5, c.width / 640);
    if (S.overlay) {
      for (const cap of c.caps) {
        const p = pathOf(cap);
        x.fillStyle = cap.excluded ? 'rgba(40,40,40,.35)' : 'rgba(240,178,52,.30)';
        x.fill(p);
        x.lineWidth = lw; x.setLineDash(cap.excluded ? [lw * 4, lw * 3] : []);
        x.strokeStyle = cap.excluded ? 'rgba(255,255,255,.75)' : '#F2B434';
        x.stroke(p);
      }
      x.setLineDash([]);
      const fs = Math.max(12, Math.round(c.width / 32));
      x.font = `600 ${fs}px 'IBM Plex Sans KR', sans-serif`; x.textAlign = 'center'; x.textBaseline = 'middle';
      for (const cap of c.caps) {
        const r = fs * 0.8;
        x.beginPath(); x.arc(cap.cx, cap.cy, r, 0, Math.PI * 2);
        x.fillStyle = cap.excluded ? 'rgba(60,60,60,.85)' : '#1E2925'; x.fill();
        x.fillStyle = cap.excluded ? '#BBBBBB' : '#F2B434';
        x.fillText(cap.excluded ? '×' : String(cap.n), cap.cx, cap.cy + 1);
      }
    }
    if (S.calib) {
      x.strokeStyle = '#4FD1E8'; x.fillStyle = '#4FD1E8'; x.lineWidth = lw * 1.5;
      const pts = S.calib.pts;
      if (pts.length === 2) { x.beginPath(); x.moveTo(pts[0][0], pts[0][1]); x.lineTo(pts[1][0], pts[1][1]); x.stroke(); }
      for (const [px, py] of pts) { x.beginPath(); x.arc(px, py, lw * 4, 0, Math.PI * 2); x.fill(); }
    }
  }

  function unit(scaled, kind) { return scaled ? (kind === 'area' ? 'mm²' : 'mm') : (kind === 'area' ? 'px²' : 'px'); }

  function renderMeasure() {
    const c = S.current;
    const has = !!c;
    R.empty.hidden = has; R.canvas.hidden = !has; R.stagebar.hidden = !has;
    R.stageHint.hidden = !(has && c.caps.length);
    R.save.disabled = !(has && c.caps.length);
    R.save.textContent = has && c.fromRecord ? '수정 내용 저장' : '기록 저장';
    R.redetect.disabled = !(has && S.session);
    R.overlayBtn.textContent = S.overlay ? '윤곽 숨기기' : '윤곽 보기';
    if (!has) { R.summary.innerHTML = ''; R.table.innerHTML = ''; return; }
    draw();

    const w = S.settings;
    const sm = Core.summarize(c.caps, c.mmPerPx, w);
    const sc = sm.scaled;
    R.summary.innerHTML = `
      <div><dt>측정 갓</dt><dd>${sm.count}<small>개${sm.total !== sm.count ? ` / 전체 ${sm.total}` : ''}</small></dd></div>
      <div><dt>평균 등가 직경</dt><dd>${fmt(sm.meanEqD, 1)}<small>${unit(sc, 'len')}</small></dd></div>
      <div><dt>갓 면적 합계</dt><dd>${fmt(sm.areaSum, 0)}<small>${unit(sc, 'area')}</small></dd></div>
      <div><dt>추정 무게 합계</dt><dd>${sm.weightSum != null ? fmt(sm.weightSum, 1) + '<small>g</small>' : '<small class="gm-dim">환산식 미설정</small>'}</dd></div>
      ${sc ? '' : '<p class="gm-warn">축척이 없어 픽셀 단위로 표시합니다. ‘기준 길이 지정’으로 mm 환산을 켜세요.</p>'}`;

    if (!c.caps.length) { R.table.innerHTML = ''; return; }
    const showW = sm.weightSum != null;
    R.table.innerHTML = `
      <thead><tr><th scope="col">번호</th><th scope="col">면적 (${unit(sc, 'area')})</th><th scope="col">등가 직경</th><th scope="col">장경 × 단경</th>${showW ? '<th scope="col">추정 무게 (g)</th>' : ''}<th scope="col">신뢰도</th><th scope="col">포함</th></tr></thead>
      <tbody>${c.caps.map((cap, i) => {
        const m = Core.capMetrics(cap, c.mmPerPx, w);
        return `<tr class="${cap.excluded ? 'gm-off' : ''}">
          <td>${cap.n}</td><td>${fmt(m.area, 0)}</td><td>${fmt(m.eqD, 1)}</td>
          <td>${fmt(m.major, 1)} × ${fmt(m.minor, 1)}</td>${showW ? `<td>${fmt(m.weight, 2)}</td>` : ''}
          <td>${fmt(cap.conf * 100, 0)}%</td>
          <td><input type="checkbox" data-cap="${i}" ${cap.excluded ? '' : 'checked'} aria-label="${cap.n}번 갓 측정에 포함"></td></tr>`;
      }).join('')}</tbody>`;
  }

  function canvasPoint(e) {
    const r = R.canvas.getBoundingClientRect();
    return [(e.clientX - r.left) * R.canvas.width / r.width, (e.clientY - r.top) * R.canvas.height / r.height];
  }

  function onCanvasClick(e) {
    const c = S.current; if (!c) return;
    const [x, y] = canvasPoint(e);
    if (S.calib) {
      const pts = S.calib.pts;
      if (pts.length >= 2) pts.length = 0;
      pts.push([x, y]);
      if (pts.length === 2) {
        const d = Math.hypot(pts[1][0] - pts[0][0], pts[1][1] - pts[0][1]);
        R.calibMsg.textContent = `두 점 사이 ${fmt(d, 0)}픽셀. 실제 길이를 입력하고 적용하세요.`;
        R.calibApply.disabled = d < 5;
      } else { R.calibMsg.textContent = '두 번째 지점을 누르세요.'; R.calibApply.disabled = true; }
      draw(); return;
    }
    const ctx = R.canvas.getContext('2d');
    let hit = null;
    for (const cap of c.caps) if (ctx.isPointInPath(pathOf(cap), x, y) && (!hit || cap.areaPx < hit.areaPx)) hit = cap;
    if (hit) { hit.excluded = !hit.excluded; c.dirty = true; renderMeasure(); }
  }

  function startCalib() {
    S.calib = { pts: [] }; R.calibBox.hidden = false; R.calibApply.disabled = true;
    R.calibMsg.textContent = '자나 눈금의 두 지점을 차례로 누르세요.'; draw();
    R.calibBox.scrollIntoView({ block: 'nearest', behavior: 'smooth' });
  }
  function applyCalib() {
    const pts = S.calib && S.calib.pts; const mm = parseFloat(R.calibMm.value);
    if (!pts || pts.length !== 2 || !(mm > 0)) { toast('두 지점과 실제 길이를 확인하세요.'); return; }
    const d = Math.hypot(pts[1][0] - pts[0][0], pts[1][1] - pts[0][1]);
    const s = +(mm / d).toPrecision(5);
    S.current.mmPerPx = s; S.current.scaleSource = 'calib'; S.current.dirty = true;
    S.settings.mmPerPx = s; store.set(LS_SETTINGS, S.settings); fillSettings();
    S.calib = null; R.calibBox.hidden = true;
    toast(`축척을 저장했습니다: 1픽셀 = ${s} mm`);
    renderMeasure();
  }

  /* ---------- 기록 화면 ---------- */
  async function loadRecords() {
    S.records = (await DB.all()).sort((a, b) => b.createdAt.localeCompare(a.createdAt));
    return S.records;
  }
  async function refreshCount() { await loadRecords(); R.recCount.textContent = S.records.length ? S.records.length : ''; }

  async function renderRecords() {
    await refreshCount();
    S.urls.forEach(u => URL.revokeObjectURL(u)); S.urls = [];
    if (!S.records.length) {
      R.recList.innerHTML = '<li class="gm-recempty">저장된 기록이 없습니다. 측정 탭에서 사진을 찍고 기록을 저장하세요.</li>';
      return;
    }
    R.recList.innerHTML = S.records.map((r, i) => {
      const url = URL.createObjectURL(r.blob); S.urls.push(url);
      const sm = Core.summarize(r.caps, r.mmPerPx, S.settings);
      const m = r.meta || {};
      const title = [m.bed ? esc(m.bed) : '번호 없음', m.day != null ? `${esc(m.day)}일차` : '', m.variety ? esc(m.variety) : ''].filter(Boolean).join(', ');
      return `<li class="gm-rec">
        <img src="${url}" alt="" loading="lazy">
        <div class="gm-recbody">
          <p class="gm-rectitle">${title}</p>
          <p class="gm-recmeta">${stamp(r.createdAt)}</p>
          <p class="gm-recmeta">갓 ${sm.count}개, 평균 직경 ${fmt(sm.meanEqD, 1)} ${unit(sm.scaled, 'len')}${sm.weightSum != null ? `, 추정 ${fmt(sm.weightSum, 1)} g` : ''}</p>
          ${m.note ? `<p class="gm-recmeta">${esc(m.note)}</p>` : ''}
        </div>
        <div class="gm-recacts">
          <button type="button" class="gm-btn gm-sm" data-open="${i}">열기</button>
          <button type="button" class="gm-btn gm-sm gm-ghost" data-del="${i}">삭제</button>
        </div></li>`;
    }).join('');
  }

  function csvOf(records) {
    const head = ['기록ID', '촬영일시', '배지·다발 번호', '생육 일차', '품종', '메모', '갓 번호', '신뢰도', '면적_px', '면적_mm2',
      '등가직경_mm', '장경_mm', '단경_mm', '추정무게_g', '측정 제외', 'mm_per_px', '모델', '실측무게_g'];
    const rows = [head];
    for (const r of records) {
      const m = r.meta || {};
      for (const c of r.caps) {
        const k = Core.capMetrics(c, r.mmPerPx, S.settings);
        rows.push([r.id, stamp(r.createdAt), m.bed, m.day, m.variety, m.note, c.n, c.conf, c.areaPx,
          k.scaled ? k.area.toFixed(1) : '', k.scaled ? k.eqD.toFixed(2) : '', k.scaled ? k.major.toFixed(2) : '',
          k.scaled ? k.minor.toFixed(2) : '', k.weight != null ? k.weight.toFixed(3) : '', c.excluded ? 'Y' : '',
          r.mmPerPx || '', r.modelName, '']);
      }
    }
    return '\ufeff' + rows.map(r => r.map(Core.csvCell).join(',')).join('\r\n');
  }

  async function exportCsv() {
    await loadRecords();
    if (!S.records.length) { toast('내보낼 기록이 없습니다.'); return; }
    download(new Blob([csvOf(S.records)], { type: 'text/csv;charset=utf-8' }), `느타리_갓측정_${fileStamp(new Date().toISOString())}.csv`);
    toast(`기록 ${S.records.length}건을 CSV로 내보냈습니다`);
  }

  async function exportZip() {
    await loadRecords();
    if (!S.records.length) { toast('내보낼 기록이 없습니다.'); return; }
    if (!global.JSZip) { toast('압축 라이브러리를 불러오지 못했습니다. 인터넷 연결을 확인하세요.'); return; }
    toast('데이터셋을 묶는 중입니다');
    const zip = new JSZip();
    for (const r of S.records) {
      const m = r.meta || {};
      const name = [fileStamp(r.createdAt), safe(m.bed), m.day != null ? `d${m.day}` : '', r.id].filter(Boolean).join('_');
      zip.file(`images/${name}.jpg`, r.blob);
      zip.file(`labels/${name}.txt`, Core.yoloSegLabel(r.caps, r.width, r.height));
    }
    zip.file('data.yaml', `# 느타리 갓 분할 학습 데이터 (앱 자동 라벨 - 학습 전 검수 필요)\npath: .\ntrain: images\nval: images\nnames:\n  0: ${CONFIG.className}\n`);
    zip.file('measurements.csv', csvOf(S.records));
    const blob = await zip.generateAsync({ type: 'blob' });
    download(blob, `느타리_갓데이터셋_${fileStamp(new Date().toISOString())}.zip`);
    toast(`사진 ${S.records.length}장과 라벨을 ZIP으로 내보냈습니다`);
  }

  /* ---------- 설정 화면 ---------- */
  function fillSettings() {
    root.querySelectorAll('[data-set]').forEach(el => {
      const v = S.settings[el.dataset.set];
      el.value = el.tagName === 'SELECT' ? v : (v ? v : '');
    });
  }
  function onSetting(el) {
    const k = el.dataset.set;
    if (k === 'wBasis') S.settings[k] = el.value;
    else {
      const v = parseFloat(el.value);
      S.settings[k] = isFinite(v) && v >= 0 ? v : DEFAULTS[k];
      if (k === 'conf' || k === 'iou') S.settings[k] = Math.min(Math.max(S.settings[k] || DEFAULTS[k], 0.05), 0.95);
    }
    store.set(LS_SETTINGS, S.settings);
    if (k === 'mmPerPx' && S.current && S.current.scaleSource !== 'calib') S.current.mmPerPx = S.settings.mmPerPx;
    if (S.current) renderMeasure();
  }

  /* ---------- 탭 ---------- */
  function switchView(v) {
    S.view = v;
    root.querySelectorAll('[role=tab]').forEach(b => b.setAttribute('aria-selected', String(b.dataset.view === v)));
    root.querySelectorAll('[data-panel]').forEach(p => { p.hidden = p.dataset.panel !== v; });
    if (v === 'records') renderRecords();
  }

  /* ---------- 연결 ---------- */
  function bind() {
    root.addEventListener('click', async e => {
      const t = e.target.closest('button'); if (!t || !root.contains(t)) return;
      if (t.dataset.view) return switchView(t.dataset.view);
      if (t.dataset.open != null) return openRecord(S.records[+t.dataset.open]);
      if (t.dataset.del != null) {
        const r = S.records[+t.dataset.del];
        if (r && confirm('이 기록을 삭제할까요? 되돌릴 수 없습니다.')) { await DB.del(r.id); renderRecords(); toast('기록을 삭제했습니다'); }
        return;
      }
      switch (t.dataset.act) {
        case 'calib': startCalib(); break;
        case 'calibApply': applyCalib(); break;
        case 'calibCancel': S.calib = null; R.calibBox.hidden = true; draw(); break;
        case 'overlay': S.overlay = !S.overlay; renderMeasure(); break;
        case 'redetect':
          if (S.current && (!S.current.caps.some(c => c.excluded) || confirm('다시 탐지하면 직접 제외한 갓 표시가 초기화됩니다. 계속할까요?'))) detect();
          break;
        case 'save': save(); break;
        case 'exportCsv': exportCsv(); break;
        case 'exportZip': exportZip(); break;
        case 'clearAll':
          if (confirm('저장된 모든 측정 기록을 삭제할까요? 되돌릴 수 없습니다. 먼저 CSV나 ZIP으로 내보냈는지 확인하세요.')) { await DB.clear(); refreshCount(); toast('모든 기록을 삭제했습니다'); }
          break;
      }
    });
    R.canvas.addEventListener('click', onCanvasClick);
    R.table.addEventListener('change', e => {
      const i = e.target.dataset.cap; if (i == null) return;
      const cap = S.current.caps[+i]; cap.excluded = !e.target.checked; S.current.dirty = true; renderMeasure();
    });
    [R.cam, R.file].forEach(inp => inp.addEventListener('change', () => { const f = inp.files[0]; inp.value = ''; loadPhoto(f); }));
    R.modelFile.addEventListener('change', async () => {
      const f = R.modelFile.files[0]; R.modelFile.value = ''; if (!f) return;
      if (!global.ort) { toast('모델 실행 라이브러리를 불러오지 못했습니다.'); return; }
      ort.env.wasm.wasmPaths = CONFIG.ortWasmPath; ort.env.wasm.numThreads = 1;
      await createSession(new Uint8Array(await f.arrayBuffer()), f.name);
      if (S.session) toast(`${f.name} 모델을 불러왔습니다`);
    });
    root.addEventListener('change', e => { if (e.target.dataset && e.target.dataset.set) onSetting(e.target); });
    [R.mBed, R.mDay, R.mVariety, R.mNote].forEach(el => el.addEventListener('input', () => { if (S.current) S.current.dirty = true; }));
  }

  /* ---------- 공개 API ---------- */
  global.GrowthModule = {
    config: CONFIG,
    mount(container) {
      root = document.createElement('div');
      root.className = 'gm-root';
      root.innerHTML = TEMPLATE;
      container.appendChild(root);
      R = {};
      root.querySelectorAll('[data-ref]').forEach(el => { R[el.dataset.ref] = el; });
      R.save = $('[data-act=save]'); R.redetect = $('[data-act=redetect]'); R.overlayBtn = $('[data-act=overlay]');
      R.calibApply = $('[data-act=calibApply]');
      bind(); fillSettings(); renderMeasure(); refreshCount(); initModel();
      return root;
    }
  };
})(typeof window !== 'undefined' ? window : this);
