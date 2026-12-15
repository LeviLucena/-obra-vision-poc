/* Obra Vision - painel. Tudo e calculado aqui a partir das tabelas frames/objects/zones da API. */
const $ = id => document.getElementById(id);
const API = new URLSearchParams(location.search).get('api') || '';
const PLAY_FPS = 2;                       // o video anotado toca 2 frames analisados por segundo
const PHASE_COL = {corte: '#b03a9a', escavacao: '#e67e22', vala_aberta: '#8d5524', sem_marcacao: '#b8c0cc'};
const j = u => fetch(API + u).then(r => { if (!r.ok) throw new Error(u + ' -> ' + r.status); return r.json(); });
const fmt = s => { s = Math.max(0, Math.round(s)); const h = Math.floor(s / 3600), m = Math.floor(s % 3600 / 60), x = s % 60;
  return (h ? h + ':' + String(m).padStart(2, '0') : m) + ':' + String(x).padStart(2, '0'); };
const pc = (a, b) => b ? (100 * a / b).toFixed(0) + '%' : '-';
const key = ts => ts.toFixed(3);

let VIDEOS = [], V = null, F = [], O = [], Z = [], dt = 2;
let objBy = new Map(), zoneBy = new Map(), finfo = [];
let sel = {a: 0, b: 0}, cursor = 0, selTrack = null, trkSort = {k: 'n', d: -1};
let replayTok = 0, heatTok = 0;

/* ---------- carga ---------- */
async function boot() {
  VIDEOS = (await j('/videos')).filter(v => v.n_objects > 0);
  const s = $('videoSel');
  if (!VIDEOS.length) { s.innerHTML = '<option>sem dados</option>'; return; }
  s.innerHTML = VIDEOS.map(v => `<option value="${v.id}">#${v.id} ${v.source.split(/[\\/]/).pop()} (${v.n_frames} frames)</option>`).join('');
  s.onchange = () => load(+s.value);
  await load(VIDEOS[0].id);
  setInterval(health, 10000);
}

async function load(id) {
  V = VIDEOS.find(v => v.id === id);
  [F, O, Z] = await Promise.all([j(`/videos/${id}/frames?limit=200000`), j(`/videos/${id}/objects?limit=2000000`), j(`/videos/${id}/zones`)]);
  const d = F.slice(1).map((f, i) => f.ts - F[i].ts).sort((a, b) => a - b);
  dt = d.length ? d[Math.floor(d.length / 2)] : V.step_s;
  objBy = new Map(); zoneBy = new Map();
  for (const o of O) { const k = key(o.ts); (objBy.get(k) || objBy.set(k, []).get(k)).push(o); }
  for (const z of Z) { const k = key(z.ts); (zoneBy.get(k) || zoneBy.set(k, []).get(k)).push(z); }
  finfo = F.map(f => {                    // resumo por frame: maquinas por tipo
    const types = {};
    for (const o of objBy.get(key(f.ts)) || []) if (o.cls === 'maquina') {
      const t = types[o.machine_type || '?'] || (types[o.machine_type || '?'] = {n: 0, mov: 0});
      t.n++; t.mov += o.moving;
    }
    return {types};
  });
  sel = {a: 0, b: F.length - 1}; cursor = 0; selTrack = null;
  $('vid').src = `${API}/videos/${id}/annotated`;
  $('vidInfo').textContent = `${F.length} frames analisados, 1 a cada ${dt.toFixed(1)} s - ${fmt(F[0].ts)} a ${fmt(F[F.length - 1].ts)} do video original`;
  $('csvFrames').href = `${API}/videos/${id}/export.csv?table=frames`;
  $('csvObjs').href = `${API}/videos/${id}/export.csv?table=objects`;
  health(); renderAll();
}

async function health() {
  try {
    const h = await j('/health'), f = h.fontes.find(x => x.id === V.id), b = $('health');
    b.textContent = f ? `fonte: ${f.estado}` : '-';
    b.className = 'badge ' + (f && f.estado === 'concluido' ? 'ok' : f && f.estado === 'processando' ? 'warn' : 'bad');
  } catch (e) { $('health').textContent = 'API offline'; $('health').className = 'badge bad'; }
}

/* ---------- agregacoes sobre o trecho selecionado ---------- */
const range = () => { const r = []; for (let i = sel.a; i <= sel.b; i++) r.push(i); return r; };

function personsIn() {                    // linhas de objects (pessoa) no trecho
  const out = [];
  for (let i = sel.a; i <= sel.b; i++) for (const o of objBy.get(key(F[i].ts)) || []) if (o.cls === 'pessoa') out.push(o);
  return out;
}

function renderKpis() {
  const fr = F.slice(sel.a, sel.b + 1), n = fr.length, T = n * dt;
  const act = fr.filter(f => f.status === 'TRABALHANDO').length;
  const P = personsIn();
  let hOk = 0, hBad = 0, vOk = 0, vBad = 0, pTr = 0;
  for (const o of P) { if (o.helmet === 'ok') hOk++; else if (o.helmet === 'faltando') hBad++;
    if (o.vest === 'ok') vOk++; else if (o.vest === 'faltando') vBad++; }
  const viol = fr.filter(f => f.no_helmet > 0 || f.no_vest > 0).length;
  const withTr = fr.filter(f => f.persons_in_trench > 0).length;
  const open = fr.filter(f => f.trench_area_pct > 0.3);
  const bhMov = finfo.slice(sel.a, sel.b + 1).filter(x => x.types.retroescavadeira && x.types.retroescavadeira.mov > 0).length;
  const max = (k) => Math.max(0, ...fr.map(f => f[k] || 0));
  const K = [
    ['ok', fmt(act * dt), 'tempo ativo', pc(act, n) + ' do trecho (' + fmt(T) + ')'],
    ['', fmt((n - act) * dt), 'tempo parado', 'sem pessoa/retroescavadeira em movimento'],
    [hBad ? 'bad' : '', hOk + hBad ? pc(hOk, hOk + hBad) : '-', 'capacete ok (avaliados)', `${hOk} ok / ${hBad} faltando; ${P.length - hOk - hBad} nao avaliados`],
    [vBad ? 'bad' : '', vOk + vBad ? pc(vOk, vOk + vBad) : '-', 'colete ok (avaliados)', `${vOk} ok / ${vBad} faltando; ${P.length - vOk - vBad} nao avaliados`],
    [viol ? 'bad' : '', viol, 'frames com EPI faltando', pc(viol, n) + ' dos frames'],
    ['', max('persons'), 'pico de pessoas', 'media ' + (fr.reduce((s, f) => s + (f.persons || 0), 0) / (n || 1)).toFixed(1) + ' por frame'],
    ['', fmt(withTr * dt), 'tempo c/ pessoa na vala', 'pico ' + max('persons_in_trench') + ' (estimativa por sobreposicao)'],
    ['', max('trench_area_pct').toFixed(2) + '%', 'area max. da vala', 'do quadro; media aberta ' + (open.length ? (open.reduce((s, f) => s + f.trench_area_pct, 0) / open.length).toFixed(2) : '0') + '%'],
    ['', fmt(open.length * dt), 'tempo c/ vala aberta', 'area > 0,3% do quadro'],
    ['', fmt(bhMov * dt), 'retroescavadeira em mov.', 'tempo com ao menos uma em movimento'],
    ['', n, 'frames no trecho', fmt(F[sel.a].ts) + ' a ' + fmt(F[sel.b].ts)],
  ];
  $('kpis').innerHTML = K.map(([c, b, s, e]) => `<div class="kpi ${c}"><b>${b}</b><span>${s}</span><em>${e}</em></div>`).join('');
  $('rangeLabel').innerHTML = (sel.a === 0 && sel.b === F.length - 1)
    ? 'Trecho: video inteiro (arraste na linha do tempo para filtrar todos os numeros abaixo)'
    : `Trecho selecionado: <b>${fmt(F[sel.a].ts)}</b> a <b>${fmt(F[sel.b].ts)}</b> (${n} frames) &mdash; duplo clique na linha do tempo para limpar`;
}

function renderMachines() {
  const agg = {};
  for (let i = sel.a; i <= sel.b; i++) for (const [t, v] of Object.entries(finfo[i].types)) {
    const a = agg[t] || (agg[t] = {pres: 0, mov: 0, peak: 0});
    a.pres++; if (v.mov) a.mov++; a.peak = Math.max(a.peak, v.n);
  }
  const rows = Object.entries(agg).sort((x, y) => y[1].pres - x[1].pres);
  $('machTbl').innerHTML = '<tr><th>Tipo</th><th>Em cena</th><th>Em movimento</th><th>Pico simult.</th></tr>' +
    rows.map(([t, a]) => `<tr><td>${t.replace(/_/g, ' ')}</td><td>${fmt(a.pres * dt)}</td><td>${fmt(a.mov * dt)}</td><td>${a.peak}</td></tr>`).join('');
}

function renderPhases() {
  const c = {}; for (let i = sel.a; i <= sel.b; i++) c[F[i].phase] = (c[F[i].phase] || 0) + 1;
  const tot = sel.b - sel.a + 1;
  let segs = [], cur = null;
  for (let i = sel.a; i <= sel.b; i++) { if (cur && cur.p === F[i].phase) cur.n++; else segs.push(cur = {p: F[i].phase, n: 1}); }
  $('phaseBar').innerHTML = segs.map(s => `<div style="width:${100 * s.n / tot}%;background:${PHASE_COL[s.p] || '#777'}" title="${s.p}">${s.n / tot > .08 ? s.p : ''}</div>`).join('');
  $('phaseTbl').innerHTML = '<tr><th>Fase</th><th>Tempo</th><th>%</th></tr>' + Object.entries(c).sort((a, b) => b[1] - a[1])
    .map(([p, n]) => `<tr><td><i style="display:inline-block;width:10px;height:10px;background:${PHASE_COL[p] || '#777'};border-radius:2px"></i> ${p}</td><td>${fmt(n * dt)}</td><td>${pc(n, tot)}</td></tr>`).join('');
}

function trackRows() {
  const m = new Map();
  for (let i = sel.a; i <= sel.b; i++) for (const o of objBy.get(key(F[i].ts)) || []) if (o.cls === 'pessoa' && o.track_id >= 0) {
    const t = m.get(o.track_id) || m.set(o.track_id, {id: o.track_id, n: 0, mov: 0, tr: 0, hb: 0, ho: 0, vb: 0, vo: 0, first: i}).get(o.track_id);
    t.n++; t.mov += o.moving; t.tr += o.in_trench;
    if (o.helmet === 'faltando') t.hb++; else if (o.helmet === 'ok') t.ho++;
    if (o.vest === 'faltando') t.vb++; else if (o.vest === 'ok') t.vo++;
  }
  return [...m.values()];
}

function renderTracks() {
  let rows = trackRows();
  const total = rows.length;
  if ($('onlyViol').checked) rows = rows.filter(t => t.hb || t.vb);
  if ($('onlyTrench').checked) rows = rows.filter(t => t.tr);
  rows.sort((a, b) => (a[trkSort.k] - b[trkSort.k]) * trkSort.d);
  const st = (b, o) => b ? '<span class="bad">faltando</span>' : o ? '<span class="okc">ok</span>' : '?';
  const th = (k, l) => `<th data-k="${k}">${l}${trkSort.k === k ? (trkSort.d < 0 ? ' &#9660;' : ' &#9650;') : ''}</th>`;
  $('trkNote').textContent = `${rows.length} de ${total} IDs no trecho`;
  $('trkTbl').innerHTML = '<tr>' + th('id', 'ID') + th('n', 'Em cena') + th('mov', 'Em mov.') + th('tr', 'Na vala') + th('hb', 'Capacete') + th('vb', 'Colete') + th('first', '1a vez') + '</tr>' +
    rows.slice(0, 200).map(t => `<tr class="click ${t.id === selTrack ? 'sel' : ''}" data-id="${t.id}" data-first="${t.first}"><td>#${t.id}</td><td>${fmt(t.n * dt)}</td><td>${fmt(t.mov * dt)}</td><td>${fmt(t.tr * dt)}</td><td>${st(t.hb, t.ho)}</td><td>${st(t.vb, t.vo)}</td><td>${fmt(F[t.first].ts)}</td></tr>`).join('');
  document.querySelectorAll('#trkTbl th').forEach(h => h.onclick = () => { const k = h.dataset.k; trkSort = {k, d: trkSort.k === k ? -trkSort.d : -1}; renderTracks(); });
  document.querySelectorAll('#trkTbl tr.click').forEach(r => r.onclick = () => { selTrack = +r.dataset.id; seek(+r.dataset.first); renderTracks(); });
}

function renderEvidence() {
  const cand = [];
  for (let i = sel.a; i <= sel.b; i++) { const f = F[i], s = (f.no_helmet || 0) + (f.no_vest || 0); if (s) cand.push({i, s}); }
  cand.sort((a, b) => b.s - a.s || a.i - b.i);
  const pick = [];
  for (const c of cand) if (pick.length < 12 && pick.every(p => Math.abs(F[p.i].ts - F[c.i].ts) >= 20)) pick.push(c);
  pick.sort((a, b) => a.i - b.i);
  $('evNote').textContent = `${cand.length} frames com violacao no trecho; mostrando ${pick.length} (espacados >= 20 s, os de mais pessoas sem EPI primeiro)`;
  $('evidence').innerHTML = pick.map(p => { const f = F[p.i];
    return `<figure data-i="${p.i}"><img loading="lazy" src="${API}/videos/${V.id}/frame?ts=${f.ts}&raw=0&w=480"><figcaption>${fmt(f.ts)} &middot; sem capacete: ${f.no_helmet || 0} &middot; sem colete: ${f.no_vest || 0}</figcaption></figure>`; }).join('');
  document.querySelectorAll('#evidence figure').forEach(e => e.onclick = () => seek(+e.dataset.i));
}

/* ---------- linha do tempo ---------- */
const TL = {w: 1200, h: 372, x0: 62, x1: 1192};
const tx = i => TL.x0 + (F.length > 1 ? i / (F.length - 1) : 0) * (TL.x1 - TL.x0);
const ix = x => Math.max(0, Math.min(F.length - 1, Math.round((x - TL.x0) / (TL.x1 - TL.x0) * (F.length - 1))));

function line(key2, y0, y1, max, col, w = 1.6, step = false) {
  let p = '';
  F.forEach((f, i) => { const y = y1 - (f[key2] || 0) / (max || 1) * (y1 - y0); p += (i ? ' ' : '') + tx(i).toFixed(1) + ',' + y.toFixed(1);
    if (step && i < F.length - 1) p += ' ' + tx(i + 1).toFixed(1) + ',' + y.toFixed(1); });
  return `<polyline fill="none" stroke="${col}" stroke-width="${w}" stroke-linejoin="round" points="${p}"/>`;
}
function strip(fn, y0, h) {
  let s = '', i = 0;
  while (i < F.length) { let j2 = i; const c = fn(F[i]); while (j2 + 1 < F.length && fn(F[j2 + 1]) === c) j2++;
    s += `<rect x="${tx(i).toFixed(1)}" y="${y0}" width="${Math.max(1, tx(j2 + 1 > F.length - 1 ? F.length - 1 : j2 + 1) - tx(i)).toFixed(1)}" height="${h}" fill="${c}"/>`; i = j2 + 1; }
  return s;
}
function drawStatic() {
  const mxP = Math.max(1, ...F.map(f => f.persons || 0)), mxA = Math.max(1, ...F.map(f => Math.max(f.trench_area_pct || 0, f.cut_area_pct || 0))),
        mxM = Math.max(1, ...F.map(f => f.machines_moving || 0));
  let s = '';
  const lab = (y, t) => `<text x="4" y="${y}" font-size="11" fill="#6b7686">${t}</text>`;
  s += lab(14, 'status') + strip(f => f.status === 'TRABALHANDO' ? '#27ae60' : '#c9d0da', 4, 14);
  s += lab(36, 'fase') + strip(f => PHASE_COL[f.phase] || '#777', 26, 14);
  for (const [y0, y1, t, mx] of [[56, 156, 'pessoas', mxP], [172, 262, 'area %', mxA], [278, 340, 'mov.', mxM]]) {
    s += `<rect x="${TL.x0}" y="${y0}" width="${TL.x1 - TL.x0}" height="${y1 - y0}" fill="#fff" stroke="#e4e8ee"/>` +
         lab(y0 + 11, t) + `<text x="${TL.x0 - 4}" y="${y0 + 10}" font-size="10" fill="#98a2b3" text-anchor="end">${mx % 1 ? mx.toFixed(1) : mx}</text>` +
         `<text x="${TL.x0 - 4}" y="${y1}" font-size="10" fill="#98a2b3" text-anchor="end">0</text>`;
  }
  s += line('persons', 56, 156, mxP, '#2471a3') + line('persons_in_trench', 56, 156, mxP, '#c0392b');
  s += line('trench_area_pct', 172, 262, mxA, '#d4ac0d', 2) + line('cut_area_pct', 172, 262, mxA, '#b03a9a', 2);
  s += line('machines_moving', 278, 340, mxM, '#566573', 1.4, true) + line('backhoes', 278, 340, mxM, '#e67e22', 1.2, true);
  for (let k = 0; k <= 8; k++) { const i = Math.round(k / 8 * (F.length - 1)); s += `<text x="${tx(i)}" y="364" font-size="11" fill="#6b7686" text-anchor="${k === 8 ? 'end' : k === 0 ? 'start' : 'middle'}">${fmt(F[i].ts)}</text>`; }
  $('tlStatic').innerHTML = s;
}
function drawDyn(drag) {
  const a = drag ? Math.min(drag.a, drag.b) : sel.a, b = drag ? Math.max(drag.a, drag.b) : sel.b, full = a === 0 && b === F.length - 1;
  let s = '';
  if (!full || drag) s += `<rect x="${TL.x0}" y="0" width="${tx(a) - TL.x0}" height="344" fill="#18202c" opacity=".13"/><rect x="${tx(b)}" y="0" width="${TL.x1 - tx(b)}" height="344" fill="#18202c" opacity=".13"/>` +
    `<rect x="${tx(a)}" y="0" width="${tx(b) - tx(a)}" height="344" fill="none" stroke="#2471a3" stroke-width="1.5"/>`;
  s += `<line x1="${tx(cursor)}" x2="${tx(cursor)}" y1="0" y2="344" stroke="#e74c3c" stroke-width="1.5"/>`;
  $('tlDyn').innerHTML = s;
}
function setupTimeline() {
  $('tlSvg').setAttribute('viewBox', `0 0 ${TL.w} ${TL.h}`);
  $('tlSvg').innerHTML = '<g id="tlStatic"></g><g id="tlDyn"></g>';
  $('tlLegend').innerHTML = [['#27ae60', 'trabalhando'], ['#c9d0da', 'parado'], ['#2471a3', 'pessoas'], ['#c0392b', 'pessoas na vala'], ['#d4ac0d', 'area da vala %'],
    ['#b03a9a', 'area do corte %'], ['#566573', 'maquinas em movimento'], ['#e67e22', 'retroescavadeiras']].map(([c, t]) => `<span><i style="background:${c}"></i>${t}</span>`).join('');
  const svg = $('tlSvg'), tip = $('tlTip'); let drag = null;
  const pos = e => { const r = svg.getBoundingClientRect(); return ix((e.clientX - r.left) / r.width * TL.w); };
  svg.onmousedown = e => { drag = {a: pos(e), b: pos(e), x: e.clientX}; };
  svg.onmousemove = e => {
    const i = pos(e), f = F[i], r = svg.getBoundingClientRect();
    if (drag) { drag.b = i; drawDyn(drag); }
    tip.style.display = 'block'; tip.style.left = Math.min(e.clientX - r.left + 14, r.width - 230) + 'px'; tip.style.top = '8px';
    const mm = Object.entries(finfo[i].types).map(([t, v]) => `${t.replace(/_/g, ' ')} x${v.n}${v.mov ? ' (mov)' : ''}`).join(', ') || '-';
    tip.textContent = `${fmt(f.ts)}  ${f.status}\nfase: ${f.phase}\npessoas: ${f.persons} (na vala: ${f.persons_in_trench})\nvala: ${(f.trench_area_pct || 0).toFixed(2)}%  corte: ${(f.cut_area_pct || 0).toFixed(2)}%\nmaquinas: ${mm}`;
  };
  svg.onmouseleave = () => { tip.style.display = 'none'; if (drag) { drag = null; drawDyn(); } };
  svg.onmouseup = e => {
    if (!drag) return;
    if (Math.abs(e.clientX - drag.x) > 4 && drag.a !== drag.b) { sel = {a: Math.min(drag.a, drag.b), b: Math.max(drag.a, drag.b)}; drag = null; renderDetails(); }
    else { const i = drag.b; drag = null; seek(i); }
  };
  svg.ondblclick = () => { sel = {a: 0, b: F.length - 1}; renderDetails(); };
}

/* ---------- reconstrucao (canvas) ---------- */
function epiColor(o) { return (o.helmet === 'faltando' || o.vest === 'faltando') ? '#e74c3c' : (o.helmet === 'ok' && o.vest === 'ok') ? '#2ecc71' : '#f39c12'; }
const polyCache = new WeakMap();
const poly = z => polyCache.get(z) || (polyCache.set(z, JSON.parse(z.polygon)), polyCache.get(z));

function drawReplay() {
  const tok = ++replayTok, f = F[cursor], cv = $('replay'), ctx = cv.getContext('2d'), W = cv.width, H = cv.height;
  const img = new Image();
  img.onload = () => {
    if (tok !== replayTok) return;
    ctx.drawImage(img, 0, 0, W, H);
    const objs = objBy.get(key(f.ts)) || [], zs = zoneBy.get(key(f.ts)) || [];
    for (const z of zs) {
      const on = z.cls === 'escavacao' ? $('lyVala').checked : $('lyCorte').checked; if (!on) continue;
      const col = z.cls === 'escavacao' ? '255,215,0' : '230,60,200';
      ctx.beginPath(); poly(z).forEach(([x, y], k) => k ? ctx.lineTo(x * W, y * H) : ctx.moveTo(x * W, y * H)); ctx.closePath();
      ctx.fillStyle = `rgba(${col},.35)`; ctx.fill(); ctx.strokeStyle = `rgb(${col})`; ctx.lineWidth = 2; ctx.stroke();
      ctx.fillStyle = `rgb(${col})`; ctx.font = 'bold 14px sans-serif';
      ctx.fillText((z.cls === 'escavacao' ? 'VALA ' : 'CORTE ') + z.area_pct.toFixed(1) + '%', poly(z)[0][0] * W, poly(z)[0][1] * H - 6);
    }
    for (const o of objs) {
      const maq = o.cls === 'maquina'; if (maq ? !$('lyMaq').checked : !$('lyPessoas').checked) continue;
      const x = o.x1 * W, y = o.y1 * H, w = (o.x2 - o.x1) * W, h = (o.y2 - o.y1) * H;
      ctx.strokeStyle = maq ? '#3498db' : epiColor(o); ctx.lineWidth = o.track_id === selTrack && !maq ? 4 : 2; ctx.strokeRect(x, y, w, h);
      ctx.fillStyle = ctx.strokeStyle; ctx.font = '12px sans-serif';
      ctx.fillText(maq ? `#${o.track_id} ${(o.machine_type || '').replace(/_/g, ' ')}${o.moving ? ' *' : ''}`
                       : `#${o.track_id} C:${o.helmet[0]} V:${o.vest[0]}${o.in_trench ? ' [vala]' : ''}`, x, Math.max(12, y - 4));
    }
    if ($('lyTrilha').checked && selTrack !== null) {
      ctx.beginPath(); let first = true;
      for (let i = sel.a; i <= sel.b; i++) for (const o of objBy.get(key(F[i].ts)) || []) if (o.cls === 'pessoa' && o.track_id === selTrack) {
        const px = (o.x1 + o.x2) / 2 * W, py = o.y2 * H; first ? ctx.moveTo(px, py) : ctx.lineTo(px, py); first = false; }
      ctx.strokeStyle = '#fff'; ctx.lineWidth = 3; ctx.setLineDash([6, 4]); ctx.stroke(); ctx.setLineDash([]);
    }
    $('replayInfo').textContent = `${fmt(f.ts)} - ${objs.filter(o => o.cls === 'pessoa').length} pessoas, ${objs.filter(o => o.cls === 'maquina').length} maquinas, ${zs.length} zonas (linhas do banco)`;
  };
  img.src = `${API}/videos/${V.id}/frame?ts=${f.ts}&raw=1&w=960`;
}

/* ---------- mapa de calor ---------- */
function drawHeat() {
  const tok = ++heatTok, mode = $('heatSel').value, gw = 160, gh = 90, dens = new Float32Array(gw * gh);
  const mask = document.createElement('canvas'); mask.width = gw; mask.height = gh; const mc = mask.getContext('2d', {willReadFrequently: true});
  const sigma = mode === 'pessoa' ? 2.2 : 4, R = Math.ceil(sigma * 2.5);
  const addPoint = (cx, cy) => { const x0 = Math.round(cx), y0 = Math.round(cy);
    for (let y = Math.max(0, y0 - R); y <= Math.min(gh - 1, y0 + R); y++) for (let x = Math.max(0, x0 - R); x <= Math.min(gw - 1, x0 + R); x++)
      dens[y * gw + x] += Math.exp(-((x - cx) ** 2 + (y - cy) ** 2) / (2 * sigma * sigma)); };
  for (let i = sel.a; i <= sel.b; i++) {
    if (mode === 'vala') {
      const zs = (zoneBy.get(key(F[i].ts)) || []).filter(z => z.cls === 'escavacao'); if (!zs.length) continue;
      mc.clearRect(0, 0, gw, gh); mc.fillStyle = '#fff';
      for (const z of zs) { mc.beginPath(); poly(z).forEach(([x, y], k) => k ? mc.lineTo(x * gw, y * gh) : mc.moveTo(x * gw, y * gh)); mc.closePath(); mc.fill(); }
      const d = mc.getImageData(0, 0, gw, gh).data; for (let k = 0; k < gw * gh; k++) dens[k] += d[k * 4 + 3] / 255;
    } else for (const o of objBy.get(key(F[i].ts)) || []) if (o.cls === mode)
      addPoint((o.x1 + o.x2) / 2 * gw, (mode === 'pessoa' ? o.y2 : (o.y1 + o.y2) / 2) * gh);
  }
  const nz = Array.from(dens).filter(v => v > 0).sort((a, b) => a - b), top = nz.length ? nz[Math.floor(nz.length * 0.95)] : 1;
  const out = new ImageData(gw, gh);
  for (let k = 0; k < gw * gh; k++) { const t = Math.min(1, dens[k] / (top || 1)), a = t < .05 ? 0 : Math.min(1, t * 1.2);
    out.data[k * 4] = 255; out.data[k * 4 + 1] = Math.round(255 * (1 - t)); out.data[k * 4 + 2] = t > .7 ? 0 : 60; out.data[k * 4 + 3] = Math.round(a * 210); }
  const o2 = document.createElement('canvas'); o2.width = gw; o2.height = gh; o2.getContext('2d').putImageData(out, 0, 0);
  const cv = $('heat'), ctx = cv.getContext('2d'), img = new Image();
  img.onload = () => { if (tok !== heatTok) return; ctx.drawImage(img, 0, 0, cv.width, cv.height);
    ctx.fillStyle = 'rgba(0,0,0,.35)'; ctx.fillRect(0, 0, cv.width, cv.height); ctx.imageSmoothingEnabled = true; ctx.drawImage(o2, 0, 0, cv.width, cv.height); };
  img.src = `${API}/videos/${V.id}/frame?ts=${F[Math.round((sel.a + sel.b) / 2)].ts}&raw=1&w=960`;
}

/* ---------- controle ---------- */
function seek(i) { cursor = Math.max(0, Math.min(F.length - 1, i)); $('vid').currentTime = cursor / PLAY_FPS + 0.01; drawDyn(); drawReplay(); }
function renderDetails() { drawDyn(); renderKpis(); renderMachines(); renderPhases(); renderTracks(); renderEvidence(); drawHeat(); }
function renderAll() { setupTimeline(); drawStatic(); renderDetails(); drawReplay(); }

function init() {
  const vid = $('vid');
  vid.ontimeupdate = () => {
    const i = Math.min(F.length - 1, Math.floor(vid.currentTime * PLAY_FPS));
    if (i !== cursor && F.length) { cursor = i; drawDyn(); drawReplay(); }
    if (vid._stopAt && vid.currentTime >= vid._stopAt) { vid.pause(); vid._stopAt = null; }
  };
  $('playRange').onclick = () => { vid.currentTime = sel.a / PLAY_FPS; vid._stopAt = (sel.b + 1) / PLAY_FPS; vid.play(); };
  $('rate').onchange = e => vid.playbackRate = +e.target.value;
  ['lyPessoas', 'lyMaq', 'lyVala', 'lyCorte', 'lyTrilha'].forEach(id => $(id).onchange = drawReplay);
  ['onlyViol', 'onlyTrench'].forEach(id => $(id).onchange = renderTracks);
  $('heatSel').onchange = drawHeat;
  $('replay').onclick = e => {
    const r = e.target.getBoundingClientRect(), x = (e.clientX - r.left) / r.width, y = (e.clientY - r.top) / r.height;
    const hit = (objBy.get(key(F[cursor].ts)) || []).filter(o => o.cls === 'pessoa' && x >= o.x1 && x <= o.x2 && y >= o.y1 && y <= o.y2)
      .sort((a, b) => (a.x2 - a.x1) * (a.y2 - a.y1) - (b.x2 - b.x1) * (b.y2 - b.y1))[0];
    selTrack = hit ? hit.track_id : null; drawReplay(); renderTracks();
  };
  boot().catch(e => { document.body.insertAdjacentHTML('afterbegin', `<div style="background:#c0392b;color:#fff;padding:1rem">Erro ao carregar: ${e.message}</div>`); console.error(e); });
}
init();
