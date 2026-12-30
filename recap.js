/* ===== Khoe thành tích tháng / năm ===== */
const Recap = (() => {
  const two = n => String(n).padStart(2, '0');
  const key = t => { const d = new Date(t); return d.getFullYear() + '-' + two(d.getMonth() + 1); };

  function collect(p) {
    const T = TimeLog.data(), inP = k => k.startsWith(p), inT = t => t && inP(key(t));
    const days = Object.keys(T.days).filter(k => inP(k) && (T.days[k].r || 0) + (T.days[k].a || 0) >= 60).sort();
    const secs = Object.keys(T.days).filter(inP).reduce((s, k) => s + (T.days[k].r || 0) + (T.days[k].a || 0), 0);
    let streak = 0, run = 0, prev = 0;
    for (const k of days) { const t = Date.parse(k); run = t - prev === 864e5 ? run + 1 : 1; prev = t; streak = Math.max(streak, run); }
    const months = Object.keys(T.m || {}).filter(inP);
    const read = st.books.filter(b => months.some(m => (T.m[m][b.sig || b.id] || 0) >= 60) || inT(b.lastRead) || inT(b.pos && b.pos.doneAt));
    const done = read.filter(b => inT(b.pos && b.pos.doneAt));
    const notes = st.books.reduce((s, b) => s + (b.notes || []).filter(n => inT(n.t)).length, 0);
    const bars = [...Array(12)].map((_, i) => Object.keys(T.days).filter(k => k.startsWith(p.slice(0, 4) + '-' + two(i + 1))).reduce((s, k) => s + (T.days[k].r || 0) + (T.days[k].a || 0), 0) / 3600);
    /* cuốn đọc xong xếp trước */
    read.sort((a, b) => done.includes(b) - done.includes(a) || b.lastRead - a.lastRead);
    return { read, done, secs, days: days.length, streak, notes, bars };
  }

  const load = src => new Promise(res => { const i = new Image(); i.onload = () => res(i); i.onerror = () => res(null); i.src = src || ''; });

  async function render(mode, y, m) {
    const year = mode === 'y', d = collect(year ? y + '-' : y + '-' + two(m));
    const c = document.createElement('canvas'); c.width = 1080; c.height = 1920; const g = c.getContext('2d');
    const hand = '"Patrick Hand",cursive', serif = '"Lora",Georgia,serif', ink = '#161615', mute = '#5d5a52', red = '#b3261e';
    await Promise.all(['400 40px ' + hand, '400 40px ' + serif, '700 40px ' + serif].map(f => document.fonts.load(f, 'Tổng kết tháng đọc 0123456789').catch(() => { })));
    const text = (s, x, yy, font, color = ink) => { g.font = font; g.fillStyle = color; g.fillText(s, x, yy); };
    qFill(g, 1080, 1920, '#eeede8'); qGrain(g, 1080, 1920, mulberry(y * 100 + m), '0,0,0', 9000);
    g.strokeStyle = ink; g.lineWidth = 2; g.strokeRect(48, 48, 984, 1824);
    text(year ? 'Năm ' + y : 'Tháng ' + m + ', ' + y, 96, 170, '400 38px ' + serif, mute);
    text(year ? 'Năm đọc' : 'Tháng đọc', 96, 300, '400 130px ' + hand);
    text('của tôi', 96, 420, '400 130px ' + hand);
    g.fillStyle = red; g.fillRect(870, 130, 110, 190);
    g.textAlign = 'center'; text('書', 925, 210, '64px serif', '#fff'); text('房', 925, 290, '64px serif', '#fff'); g.textAlign = 'left';
    const hours = (d.secs / 3600).toLocaleString('vi-VN', { maximumFractionDigits: 1 });
    const stats = [[d.read.length, 'cuốn đã mở đọc'], [d.done.length, 'cuốn đọc xong'], [hours, 'giờ đọc và nghe'], [d.days, 'ngày có đọc'], [d.streak, 'ngày liên tiếp dài nhất'], [d.notes, 'ghi chú, tô sáng']];
    stats.forEach(([v, l], i) => {
      const x = 96 + (i % 2) * 468, yy = 500 + Math.floor(i / 2) * 220;
      g.fillStyle = '#b9b6ac'; g.fillRect(x, yy, 420, 2);
      text(String(v), x, yy + 120, '700 100px ' + serif, i === 1 ? red : ink);
      text(l, x, yy + 178, '400 34px ' + serif, mute);
    });
    let top = 1220;
    if (year) {
      const max = Math.max(1, ...d.bars);
      d.bars.forEach((v, i) => {
        const x = 96 + i * 75, h = v / max * 130;
        g.fillStyle = ink; g.fillRect(x, top + 140 - h, 54, h + 2);
        text('T' + (i + 1), x + 6, top + 180, '400 26px ' + serif, mute);
      });
      top += 220;
    }
    const show = d.read.slice(0, 5), imgs = await Promise.all(show.map(b => load(b.cover)));
    imgs.forEach((im, i) => {
      const x = 96 + i * 181, w = 164, h = 246;
      g.fillStyle = '#d9d6cc'; g.fillRect(x, top + 40, w, h);
      if (im) g.drawImage(im, x, top + 40, w, h);
      if (i === 4 && d.read.length > 5) { g.fillStyle = 'rgba(20,20,20,.65)'; g.fillRect(x, top + 40, w, h); text('+' + (d.read.length - 5), x + 45, top + 185, '700 58px ' + serif, '#fff'); }
    });
    if (!show.length) text('Chưa có cuốn nào trong thời gian này.', 96, top + 100, '400 34px ' + serif, mute);
    text('Thư Phòng', 96, 1820, '400 52px ' + hand);
    g.textAlign = 'right'; text(year ? 'Tổng kết năm' : 'Tổng kết tháng', 984, 1820, '400 32px ' + serif, mute);
    return new Promise(res => c.toBlob(res, 'image/png'));
  }

  function show() {
    const now = new Date(); let mode = 'm', y = now.getFullYear(), m = now.getMonth() + 1, blob, url = '', turn = 0;
    const o = openLayer(`<h3>Khoe thành tích</h3>
      <div class="seg" id="rc-mode"><button type="button" data-v="m" class="on">Tháng</button><button type="button" data-v="y">Năm</button></div>
      <div class="row2" style="margin:8px 0"><button class="btn" data-go="-1">Trước</button><button class="btn" data-go="1">Sau</button></div>
      <img id="rc-img" alt="Ảnh thành tích đọc sách" style="width:100%;max-height:52vh;object-fit:contain;display:block;margin-bottom:10px">
      <button class="btn solid wide" id="rc-share">Lưu / Gửi cho bạn bè</button>
      <button class="btn wide" data-close>Đóng</button>`);
    const draw = async () => {
      const my = ++turn, out = await render(mode, y, m); if (my !== turn) return;
      blob = out; if (url) URL.revokeObjectURL(url); url = URL.createObjectURL(blob); $('#rc-img', o).src = url;
    };
    o.addEventListener('click', async e => {
      const b = e.target.closest('button'); if (!b) return;
      if (b.dataset.v) { mode = b.dataset.v; $$('#rc-mode button', o).forEach(x => x.classList.toggle('on', x === b)); draw(); }
      else if (b.dataset.go) { if (mode === 'y') y += +b.dataset.go; else { const t = new Date(y, m - 1 + +b.dataset.go, 1); y = t.getFullYear(); m = t.getMonth() + 1; } draw(); }
      else if (b.id === 'rc-share' && blob) {
        const file = new File([blob], 'thanh-tich-doc.png', { type: 'image/png' });
        if (navigator.canShare && navigator.canShare({ files: [file] })) { try { await navigator.share({ files: [file] }); return; } catch (err) { if (err.name === 'AbortError') return; } }
        const a = document.createElement('a'); a.href = url; a.download = file.name; document.body.appendChild(a); a.click(); a.remove();
      }
    });
    draw();
  }
  return { show };
})();
