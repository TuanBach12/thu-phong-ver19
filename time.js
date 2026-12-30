/* ===== ver 10: giờ đọc sách ===== */
const TimeLog = (() => {
  const KEY = 'tp11_time', IDLE = 5 * 60000;
  const load = () => { try { const d = JSON.parse(localStorage.getItem(KEY) || '{}'); return { days: d.days || {}, books: d.books || {}, m: d.m || {} }; } catch (e) { return { days: {}, books: {}, m: {} }; } };
  let D = load(), last = Date.now(), active = Date.now(), unsaved = 0, session = 0, sid = '', praised = '';
  const dayKey = (d = new Date()) => d.getFullYear() + '-' + String(d.getMonth() + 1).padStart(2, '0') + '-' + String(d.getDate()).padStart(2, '0');
  const sum = x => x ? (x.r || 0) + (x.a || 0) : 0;
  const goal = () => S.goal || 30;
  const save = () => { try { localStorage.setItem(KEY, JSON.stringify(D)); unsaved = 0; } catch (e) { } };
  const fmt = s => { const m = Math.floor(s / 60); return m < 60 ? m + ' phút' : Math.floor(m / 60) + ' giờ ' + (m % 60 ? (m % 60) + ' phút' : ''); };
  const poke = () => { active = Date.now(); };
  ['pointerdown', 'keydown', 'scroll', 'touchstart', 'wheel', 'input'].forEach(n => document.addEventListener(n, poke, { capture: true, passive: true }));

  function tick() {
    const now = Date.now(), dt = Math.min(now - last, 2000) / 1000; last = now;
    if (!R.b || !$('#r-load').classList.contains('off')) return;
    const listening = A.playing;
    /* đọc: app đang hiện và có chạm trong 5 phút gần đây; nghe: đang phát */
    if (!listening && (document.hidden || R.audioOpen || now - active > IDLE || $('.overlay'))) return;
    if (sid !== R.b.id) { sid = R.b.id; session = 0; }
    const k = dayKey(), day = D.days[k] || (D.days[k] = { r: 0, a: 0 }), bk = R.b.sig || R.b.id;
    day[listening ? 'a' : 'r'] += dt; D.books[bk] = (D.books[bk] || 0) + dt;
    const mo = D.m[k.slice(0, 7)] || (D.m[k.slice(0, 7)] = {}); mo[bk] = (mo[bk] || 0) + dt;
    const before = Math.floor(session / 60); session += dt;
    if (Math.floor(session / 60) !== before) updateUI();
    if (sum(day) >= goal() * 60 && praised !== k && sum(day) - dt < goal() * 60) { praised = k; toast(`Đã đạt mục tiêu ${goal()} phút hôm nay`, 3500); }
    if (++unsaved >= 10) save();
  }
  setInterval(tick, 1000);
  document.addEventListener('visibilitychange', () => { if (document.hidden) save(); else { last = active = Date.now(); } });
  addEventListener('pagehide', save);

  function streak() {
    const d = new Date(); let n = 0;
    if (sum(D.days[dayKey(d)]) < 60) d.setDate(d.getDate() - 1);
    while (sum(D.days[dayKey(d)]) >= 60) { n++; d.setDate(d.getDate() - 1); }
    return n;
  }
  function show() {
    save();
    const today = sum(D.days[dayKey()]), g = goal(), pct = Math.min(100, Math.round(today / 60 / g * 100));
    const week = [...Array(7)].map((_, i) => { const d = new Date(); d.setDate(d.getDate() - 6 + i); return { s: sum(D.days[dayKey(d)]), l: ['CN', 'T2', 'T3', 'T4', 'T5', 'T6', 'T7'][d.getDay()] }; });
    const max = Math.max(g * 60, ...week.map(x => x.s));
    const all = Object.values(D.days), total = all.reduce((t, x) => t + sum(x), 0), heard = all.reduce((t, x) => t + (x.a || 0), 0);
    const top = st.books.map(b => ({ b, s: D.books[b.sig || b.id] || 0 })).filter(x => x.s >= 60).sort((a, b) => b.s - a.s).slice(0, 8);
    const o = openLayer(`<h3>Giờ đọc sách</h3>
      <p class="t-today"><b>${fmt(today)}</b> hôm nay</p>
      <div class="t-goal" role="img" aria-label="Đạt ${pct}% mục tiêu"><i style="width:${pct}%"></i></div>
      <p class="small">${today >= g * 60 ? 'Đã đạt mục tiêu ' + g + ' phút.' : 'Còn ' + Math.ceil(g - today / 60) + ' phút nữa là đạt mục tiêu ' + g + ' phút.'}</p>
      <div class="t-week">${week.map(x => `<div><small>${x.s >= 60 ? Math.floor(x.s / 60) : ''}</small><span><i style="height:${Math.round(x.s / max * 100)}%"></i></span><em>${x.l}</em></div>`).join('')}</div>
      <p class="small">Số phút trong 7 ngày gần nhất.</p>
      <div class="li"><i class="q">Đọc liên tiếp</i><span>${streak()} ngày</span></div>
      <div class="li"><i class="q">Tổng thời gian</i><span>${fmt(total)}</span></div>
      <div class="li"><i class="q">Trong đó nghe sách</i><span>${fmt(heard)}</span></div>
      ${top.length ? '<h3 style="margin-top:20px">Theo từng cuốn</h3>' + top.map(x => `<div class="li"><i class="q">${esc(x.b.title)}</i><span>${fmt(x.s)}</span></div>`).join('') : '<p class="msg">Mở một cuốn sách để bắt đầu tính giờ.</p>'}
      <div class="grp"><label>Mục tiêu mỗi ngày</label><div class="seg">${[15, 30, 45, 60].map(m => `<button type="button" data-goal="${m}" class="${m === g ? 'on' : ''}">${m} phút</button>`).join('')}</div></div>
      <button class="btn wide" data-recap>Khoe thành tích tháng / năm</button>
      <button class="btn solid wide" data-close>Xong</button>`);
    o.addEventListener('click', e => { if (e.target.closest('[data-recap]')) { o.close(); Recap.show(); return; } const b = e.target.closest('[data-goal]'); if (b) { S.goal = +b.dataset.goal; saveS(); o.close(); show(); } });
  }
  /* khôi phục: lấy số lớn hơn để không bị cộng trùng */
  function merge(x) {
    if (!x) return;
    for (const k in x.days || {}) { const a = D.days[k] || { r: 0, a: 0 }, b = x.days[k]; D.days[k] = { r: Math.max(a.r || 0, b.r || 0), a: Math.max(a.a || 0, b.a || 0) }; }
    for (const k in x.books || {}) D.books[k] = Math.max(D.books[k] || 0, x.books[k]);
    for (const mk in x.m || {}) { const a = D.m[mk] || (D.m[mk] = {}); for (const k in x.m[mk]) a[k] = Math.max(a[k] || 0, x.m[mk][k]); }
    save();
  }
  return { show, merge, poke, data: () => D, label: () => R.b && sid === R.b.id && session >= 60 ? 'đã đọc ' + fmt(session).trim() : '' };
})();
