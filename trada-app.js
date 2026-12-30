'use strict';
/* ver 12: giọng Trà Đá chạy trên máy (WebGPU). Lỗi hoặc không phải tiếng Việt thì dùng giọng máy như ver 10. */
(() => {
  const CFG = 'https://huggingface.co/tsdocode/trada-tts/resolve/main/config.json';
  const sysSpeak = speakCurrent, sysStop = stopSpeech, sysPanel = buildAudioPanel;
  let broken = false, loading = null, voices = [], ctx = null, src = null, playing = '', queue = Promise.resolve();
  const made = new Map();
  const use = () => S.trada && !broken && String(A.lang).toLowerCase().startsWith('vi');

  async function cached(url) {
    let c = null; try { c = await caches.open('thuphong11-model'); const h = await c.match(url); if (h) return h; } catch (e) { }
    const r = await fetch(url); if (!r.ok) throw new Error('Không tải được ' + url);
    if (c) c.put(url, r.clone()).catch(() => { });
    return r;
  }
  let worker = null, seq = 0; const wait = new Map();
  function ask(text) {
    if (!worker) {
      worker = new Worker('trada/worker.js', { type: 'module' });
      worker.onmessage = ({ data }) => { const w = wait.get(data.id); wait.delete(data.id); if (w) data.error ? w[1](new Error(data.error)) : w[0](data.audio); };
      worker.onerror = () => { wait.forEach(w => w[1](new Error('không khởi động được bộ chạy CPU'))); wait.clear(); worker.terminate(); worker = null; };
    }
    return new Promise((ok, no) => { const id = ++seq; wait.set(id, [ok, no]); worker.postMessage({ id, text, voice: S.trada, speed: S.rate }); });
  }
  function load() {
    if (!navigator.gpu) { toast('Đang chuẩn bị giọng Trà Đá (lần đầu tải khoảng 35 MB)…', 6000); return ask(''); }
    return loading || (loading = (async () => {
      toast('Đang tải giọng Trà Đá (khoảng 11 MB)…', 5000);
      const [T, G, I] = await Promise.all([import('./trada/tts.js'), import('./trada/wgpu_engine.js'), import('./trada/istft.js')]);
      const [cfg, bin, v] = await Promise.all([cached('trada/model/config.json').catch(() => cached(CFG)).then(r => r.json()), cached('trada/trada-int8.bin').then(r => r.arrayBuffer()), cached('trada/voices.json').then(r => r.json())]);
      await I.initGPUistft();
      const eng = await G.GpuEngine.create(bin);
      class Tensor { constructor(type, data, dims) { Object.assign(this, { type, data, dims }); } }
      voices = v;
      const tts = new T.TradaTTS({ Tensor }, { enc: eng.enc, cfm2: eng.cfm2, dec: eng.dec }, cfg, I.istftGPU);
      return { T, tts };
    })().catch(e => { loading = null; throw e; }));
  }
  function baoLoi(e) {
    const o = openLayer(`<h3>Không tải được giọng Trà Đá</h3><p>${navigator.onLine ? 'Máy đang có mạng, nên có thể trang của tác giả đã đổi hoặc ngừng chia sẻ file, hoặc mạng chập chờn. Hãy thử lại sau; nếu vẫn lỗi, chụp màn hình này để sửa app.' : 'Máy đang mất mạng. Bật mạng rồi chọn lại giọng Trà Đá.'}</p><p class="small">Chi tiết: ${esc(e.message || String(e))}</p><p class="small">App vẫn đọc được bằng giọng máy.</p><button class="btn solid wide" data-close>Đã hiểu</button>`, { center: true });
    o.addEventListener('click', ev => { if (ev.target.closest('[data-close]')) o.close(); });
  }
  const mode = () => { const p = $('#audio'); if (p) p.classList.toggle('td', !!use()); };
  /* mỗi lần chỉ tạo một câu; giữ vài câu gần nhất để đọc trước */
  function make(text) {
    const key = [S.trada, S.rate, text].join('|');
    if (made.has(key)) return made.get(key);
    const p = !navigator.gpu ? ask(text) : queue.then(async () => {
      const { T, tts } = await load();
      const v = voices.find(x => x.id === S.trada) || voices[0];
      const parts = [];
      for (const c of T.splitSentences(T.normalize(text))) parts.push(await tts.synthChunk(c, v.emb, { fast: true, speed: S.rate }));
      const out = new Float32Array(parts.reduce((n, x) => n + x.length, 0)); let o = 0;
      for (const x of parts) { out.set(x, o); o += x.length; }
      return out;
    });
    queue = p.catch(() => { });
    made.set(key, p); p.catch(() => made.delete(key));
    if (made.size > 6) made.delete(made.keys().next().value);
    return p;
  }
  function halt() { playing = ''; if (src) { src.onended = null; try { src.stop(); } catch (e) { } src = null; } }
  function unlock() {
    try { if (navigator.audioSession) navigator.audioSession.type = 'playback'; } catch (e) { }
    if (!ctx) ctx = new (window.AudioContext || window.webkitAudioContext)();
    if (ctx.state !== 'running') ctx.resume();
  }

  stopSpeech = () => { halt(); sysStop(); };
  speakCurrent = () => {
    mode();
    if (A.hetGio && Date.now() >= A.hetGio) { A.hetGio = 0; pauseAudio(); toast('Đã hết giờ hẹn, tạm dừng đọc'); return; }
    if (!use()) { halt(); return sysSpeak(); }
    if (!A.playing) return;
    const text = A.sents[A.sent]; if (text == null) { advanceUnit(); return; }
    const spoken = cleanForSpeech(text), id = [A.unit, A.sent, S.trada, S.rate, R.b && R.b.id].join('|');
    const next = () => { A.sent++; if (A.sent >= A.sents.length) advanceUnit(); else { saveAudio(); renderAudio(); speakCurrent(); } };
    if (!/[\p{L}\p{N}]/u.test(spoken) || (S.skip && /^(trang\s*)?\d{1,4}$/i.test(spoken))) return next();
    unlock(); if (playing === id) return;
    halt(); try { speechSynthesis.cancel(); } catch (e) { }
    playing = id; const my = ++A.gen; renderAudio();
    make(spoken).then(data => {
      if (my !== A.gen || !A.playing) return;
      if (!data.length) return next();
      const buf = ctx.createBuffer(1, data.length, 24000); buf.getChannelData(0).set(data);
      src = ctx.createBufferSource(); src.buffer = buf; src.connect(ctx.destination);
      src.onended = () => { if (my === A.gen && A.playing) { playing = ''; next(); } };
      src.start();
      for (const s of A.sents.slice(A.sent + 1, A.sent + 3)) make(cleanForSpeech(s)).catch(() => { });
    }).catch(e => {
      console.warn(e); if (my !== A.gen) return;
      broken = true; playing = ''; mode();
      baoLoi(e); sysSpeak();
    });
  };
  const GROUPS = [['Trà Đá · Giọng nữ', [['tra-da-nu', 'Nữ'], ['tra-da-nu-am', 'Nữ ấm'], ['ban-tin-nu', 'Nữ bản tin']]],
    ['Trà Đá · Giọng nam', [['tra-da-nam', 'Nam'], ['tra-da-nam-tram', 'Nam trầm'], ['ke-chuyen-nam', 'Nam kể chuyện']]]];
  buildAudioPanel = () => {
    sysPanel();
    const at = $('#a-voice'); if (!at) return;
    if (!$('#a-trada')) {
      const box = document.createElement('label'); box.className = 'small'; box.style.cssText = 'display:block;margin:8px 0 0';
      box.innerHTML = 'Giọng đọc<select id="a-trada" style="width:100%;margin-top:4px">' +
        GROUPS.map(([g, l]) => `<optgroup label="${g}">${l.map(([id, n]) => `<option value="${id}">${n}</option>`).join('')}</optgroup>`).join('') +
        '<optgroup label="Giọng có sẵn trong máy"><option value="">Giọng máy</option></optgroup></select>';
      at.parentElement.insertAdjacentElement('beforebegin', box);
      const sel = $('#a-trada'); sel.value = S.trada || '';
      sel.onchange = () => {
        S.trada = sel.value; broken = false; saveS(); halt(); sysStop(); mode();
        if (S.trada) {
          unlock(); try { navigator.storage.persist(); } catch (e) { }
          load().then(() => toast('Giọng Trà Đá đã sẵn sàng')).catch(baoLoi);
        }
        if (A.playing) speakCurrent();
      };
    }
    mode();
  };
})();
