/* MIDDoE documentation: interactive figures.
 *
 * A figure is a <div class="mdw" data-widget="NAME"></div> in the .rst source (raw-HTML block).
 * Plain SVG + JavaScript, no libraries. Elements are created once and updated in place; drags are
 * continuous and snap to the grid on release; every handle can also be moved with the arrow keys
 * (Shift = larger steps); animations respect "prefers-reduced-motion".
 *
 *   loop         the study round
 *   sampling     where to sample: sensitivities, Fisher information, D/A/E/ME/ORB/SEM, 95 % ellipse
 *   spectrum     ill-conditioned schematic: what D, E, ORB, SEM act on, and a scoreboard
 *   discrim      two rival models, Hunter-Reiner divergence, a design that separates them
 *   noise        absolute vs relative error, sigma_floor, weights 1/sigma^2
 *   designspace  the design space a `system` dictionary defines, with MIDDoE's constraints
 *   flow         which function reads which dictionary and writes which file
 *   quickstart   the getting-started results, round by round
 *   datafile     the layout of data.xlsx, column by column
 *   residuals    how to read weighted residuals and the fit statistic
 *   hero         the front page: a study in four rounds
 *   study        study builder and advisor: all the dictionaries and run.py, settings recommended from the problem
 *   desopt       settings builder: the des_opt dictionary and the design call, written as you pick
 *   tut          one looping animation per hands-on tutorial (data-kind: fit, recipes, discrim, calib, design)
 */
(function () {
  'use strict';

  var NS = 'http://www.w3.org/2000/svg';
  var REDUCED = !!(window.matchMedia && window.matchMedia('(prefers-reduced-motion: reduce)').matches);
  var CHI2_95 = [0, 3.841, 5.991, 7.815, 9.488, 11.070, 12.592, 14.067, 15.507, 16.919, 18.307,
                 19.675, 21.026, 22.362, 23.685, 24.996, 26.296, 27.587, 28.869, 30.144, 31.410];

  // ================================================================ DOM helpers
  function el(tag, attrs, parent) {
    var e = document.createElementNS(NS, tag);
    if (attrs) set(e, attrs);
    if (parent) parent.appendChild(e);
    return e;
  }
  function set(e, attrs) { for (var k in attrs) e.setAttribute(k, attrs[k]); return e; }
  function txt(e, s) { if (e.textContent !== s) e.textContent = s; return e; }
  function h(tag, attrs, parent, html) {
    var e = document.createElement(tag);
    if (attrs) for (var k in attrs) e.setAttribute(k, attrs[k]);
    if (html !== undefined) e.innerHTML = html;
    if (parent) parent.appendChild(e);
    return e;
  }
  function clear(g) { while (g.firstChild) g.removeChild(g.firstChild); }
  function scale(d0, d1, r0, r1) {
    var s = function (v) { return s.r0 + (v - s.d0) / (s.d1 - s.d0) * (s.r1 - s.r0); };
    s.d0 = d0; s.d1 = d1; s.r0 = r0; s.r1 = r1;
    s.inv = function (p) { return s.d0 + (p - s.r0) / (s.r1 - s.r0) * (s.d1 - s.d0); };
    return s;
  }
  function pathD(pts) {
    var out = '';
    for (var i = 0; i < pts.length; i++) out += (i ? 'L' : 'M') + pts[i][0].toFixed(1) + ',' + pts[i][1].toFixed(1);
    return out;
  }
  function fmt(v, d) {
    if (v === Infinity) return '∞';
    if (!isFinite(v)) return '–';
    var a = Math.abs(v);
    if (a !== 0 && (a < 1e-3 || a >= 1e5)) return v.toExponential(d === undefined ? 2 : d).replace('e+', 'e');
    return v.toFixed(d === undefined ? 2 : d);
  }
  function clamp(v, lo, hi) { return Math.max(lo, Math.min(hi, v)); }
  function niceStep(span, n) {
    var raw = span / n, p = Math.pow(10, Math.floor(Math.log10(raw))), m = raw / p;
    return (m < 1.5 ? 1 : m < 3 ? 2 : m < 7 ? 5 : 10) * p;
  }
  function ticks(lo, hi, n) {
    var st = niceStep(hi - lo, n || 4), out = [];
    for (var v = Math.ceil(lo / st - 1e-9) * st; v <= hi + 1e-9 * st; v += st) out.push(Math.abs(v) < st * 1e-9 ? 0 : v);
    return out;
  }
  function niceUp(v) {
    var p = Math.pow(10, Math.floor(Math.log10(v))), m = v / p;
    return (m <= 1 ? 1 : m <= 2 ? 2 : m <= 2.5 ? 2.5 : m <= 5 ? 5 : 10) * p;
  }
  function rng(seed) {                       // mulberry32 + Box-Muller: reproducible noise
    var a = seed >>> 0;
    function u() {
      a |= 0; a = a + 0x6D2B79F5 | 0;
      var t = Math.imul(a ^ a >>> 15, 1 | a);
      t = t + Math.imul(t ^ t >>> 7, 61 | t) ^ t;
      return ((t ^ t >>> 14) >>> 0) / 4294967296;
    }
    return { u: u, n: function () { return Math.sqrt(-2 * Math.log(u() + 1e-12)) * Math.cos(2 * Math.PI * u()); } };
  }
  function sortedUniform(n, r) {             // n sorted values, uniform on the ordered simplex
    var c = new Array(n), nxt = 1;
    for (var k = n; k >= 1; k--) { nxt *= Math.pow(r.u(), 1 / k); c[k - 1] = nxt; }
    return c;
  }

  // one animation channel per owner: a new request cancels the running one
  function channel() {
    var id = null;
    var run = function (from, to, ms, step, done) {
      if (id !== null) cancelAnimationFrame(id);
      id = null;
      if (REDUCED || !ms || document.hidden) { step(to); if (done) done(); return; }
      var t0 = null;
      var f = function (ts) {
        if (t0 === null) t0 = ts;
        var a = Math.min(1, (ts - t0) / ms);
        var e = a < 0.5 ? 4 * a * a * a : 1 - Math.pow(-2 * a + 2, 3) / 2;
        step(from.map(function (v, i) { return v + (to[i] - v) * e; }));
        if (a < 1) id = requestAnimationFrame(f); else { id = null; if (done) done(); }
      };
      id = requestAnimationFrame(f);
    };
    run.cancel = function () { if (id !== null) cancelAnimationFrame(id); id = null; };
    return run;
  }

  // ================================================================ chart pieces
  function svgBox(parent, w, hgt, label) {
    return el('svg', { viewBox: '0 0 ' + w + ' ' + hgt, 'class': 'mdw-svg', role: 'img', 'aria-label': label }, parent);
  }
  function drawAxes(g, sx, sy, o) {
    clear(g);
    var xt = o.xt || ticks(sx.d0, sx.d1, o.nx || 5), yt = o.yt || ticks(sy.d0, sy.d1, o.ny || 4);
    yt.forEach(function (v) {
      el('line', { x1: sx.r0, x2: sx.r1, y1: sy(v), y2: sy(v), 'class': v === 0 && o.zero ? 'mdw-zero' : 'mdw-grid' }, g);
      txt(el('text', { x: sx.r0 - 6, y: sy(v) + 3.5, 'text-anchor': 'end', 'class': 'mdw-tick' }, g), o.fy ? o.fy(v) : String(+v.toPrecision(6)));
    });
    xt.forEach(function (v) {
      if (o.zero && v === 0) el('line', { x1: sx(0), x2: sx(0), y1: sy.r0, y2: sy.r1, 'class': 'mdw-zero' }, g);
      txt(el('text', { x: sx(v), y: sy.r0 + 15, 'text-anchor': 'middle', 'class': 'mdw-tick' }, g), o.fx ? o.fx(v) : String(+v.toPrecision(6)));
    });
    el('line', { x1: sx.r0, x2: sx.r1, y1: sy.r0, y2: sy.r0, 'class': 'mdw-axis' }, g);
    if (o.xl) txt(el('text', { x: sx.r1, y: sy.r0 + 30, 'text-anchor': 'end', 'class': 'mdw-label' }, g), o.xl);
    if (o.yl) txt(el('text', { x: sx.r0 - 6, y: sy.r1 - 9, 'class': 'mdw-label' }, g), o.yl);
  }
  function bubble(parent) {
    var g = el('g', { 'class': 'mdw-bubble', opacity: 0 }, parent);
    var r = el('rect', { rx: 5, ry: 5, height: 20 }, g), t = el('text', { y: 14, x: 7 }, g);
    var svg = parent.ownerSVGElement || parent;
    return {
      show: function (x, y, s, below) {
        txt(t, s);
        var w = 14 + (t.getComputedTextLength ? t.getComputedTextLength() : s.length * 6.4);
        if (!w || w < 30) w = s.length * 6.4 + 14;
        r.setAttribute('width', w.toFixed(1));
        var vb = svg.viewBox && svg.viewBox.baseVal, W = vb && vb.width ? vb.width : 640;
        var bx = clamp(x - w / 2, 2, W - w - 2), by = below ? y + 12 : y - 32;
        set(g, { transform: 'translate(' + bx.toFixed(1) + ',' + by.toFixed(1) + ')', opacity: 1 });
      },
      hide: function () { g.setAttribute('opacity', 0); }
    };
  }
  function svgPoint(svg, evt) {
    var p = svg.createSVGPoint(); p.x = evt.clientX; p.y = evt.clientY;
    var m = svg.getScreenCTM();
    return m ? p.matrixTransform(m.inverse()) : { x: 0, y: 0 };
  }
  // hover line + readout; the hit area sits under everything else
  function crosshair(svg, layer, area, sx, read) {
    var g = el('g', { 'class': 'mdw-cross', opacity: 0 }, layer);
    var line = el('line', { y1: area.y0, y2: area.y1 }, g);
    var b = bubble(layer);
    var hit = el('rect', { x: area.x0, y: area.y1, width: area.x1 - area.x0, height: area.y0 - area.y1, 'class': 'mdw-overlay' });
    svg.insertBefore(hit, svg.firstChild);
    hit.addEventListener('pointermove', function (e) {
      if (svg.classList.contains('mdw-dragging')) return;
      var v = clamp(sx.inv(svgPoint(svg, e).x), sx.d0, sx.d1);
      set(line, { x1: sx(v), x2: sx(v) }); g.setAttribute('opacity', 1);
      b.show(sx(v), area.y1 - 6, read(v), true);
    });
    hit.addEventListener('pointerleave', function () { g.setAttribute('opacity', 0); b.hide(); });
  }
  // drag + keyboard for every element carrying data-h inside svg
  function interact(svg, o) {
    var active = null;
    svg.addEventListener('pointerdown', function (e) {
      var t = e.target.closest ? e.target.closest('[data-h]') : null;
      if (!t || !svg.contains(t)) return;
      e.preventDefault();
      active = t.getAttribute('data-h');
      try { t.focus({ preventScroll: true }); } catch (err) { /* ignore */ }
      try { svg.setPointerCapture(e.pointerId); } catch (err) { /* ignore */ }
      svg.classList.add('mdw-dragging');
      if (o.start) o.start(active);
      o.drag(active, svgPoint(svg, e));
    });
    svg.addEventListener('pointermove', function (e) { if (active !== null) o.drag(active, svgPoint(svg, e)); });
    var end = function () {
      if (active === null) return;
      var a = active; active = null; svg.classList.remove('mdw-dragging');
      if (o.drop) o.drop(a);
    };
    svg.addEventListener('pointerup', end);
    svg.addEventListener('pointercancel', end);
    svg.addEventListener('lostpointercapture', end);
    svg.addEventListener('keydown', function (e) {
      var t = e.target.closest ? e.target.closest('[data-h]') : null;
      if (!t || !o.key) return;
      var d = { ArrowRight: 1, ArrowUp: 1, ArrowLeft: -1, ArrowDown: -1 }[e.key];
      if (!d) return;
      e.preventDefault();
      o.key(t.getAttribute('data-h'), d, e.shiftKey);
    });
    svg.addEventListener('focusin', function (e) {
      var t = e.target.closest ? e.target.closest('[data-h]') : null;
      if (t && o.focus && active === null) o.focus(t.getAttribute('data-h'));
    });
    svg.addEventListener('focusout', function () { if (o.blur && active === null) o.blur(); });
  }
  function handle(parent, id, label, shape) {
    var g = el('g', { 'class': 'mdw-h', 'data-h': id, tabindex: 0, role: 'slider', 'aria-label': label }, parent);
    el('circle', { r: 15, 'class': 'mdw-hit' }, g);
    if (shape === 'diamond') el('path', { d: 'M0,-7 L7,0 L0,7 L-7,0 Z', 'class': 'mdw-pt' }, g);
    else if (shape === 'bar') el('rect', { x: -10, y: -4, width: 20, height: 8, rx: 3, 'class': 'mdw-pt' }, g);
    else el('circle', { r: 6.5, 'class': 'mdw-pt' }, g);
    g.at = function (x, y) { g.setAttribute('transform', 'translate(' + x.toFixed(1) + ',' + y.toFixed(1) + ')'); return g; };
    return g;
  }

  // ================================================================ controls
  function bar(parent, cls) { return h('div', { 'class': 'mdw-bar' + (cls ? ' ' + cls : '') }, parent); }
  function slider(parent, label, min, max, step, val, onInput, show) {
    var w = h('label', { 'class': 'mdw-ctl' }, parent);
    h('span', { 'class': 'mdw-ctl-l' }, w, label);
    var i = h('input', { type: 'range', min: min, max: max, step: step, value: val }, w);
    var o = h('output', null, w);
    var paint = function () { o.textContent = show ? show(+i.value) : i.value; };
    i.addEventListener('input', function () { paint(); onInput(+i.value); });
    paint();
    return { set: function (v) { i.value = v; paint(); }, get: function () { return +i.value; },
             range: function (mn, mx, st) { i.min = mn; i.max = mx; i.step = st; paint(); } };
  }
  function button(parent, label, onClick, cls, title) {
    var b = h('button', { type: 'button', 'class': 'mdw-btn' + (cls ? ' ' + cls : '') }, parent, label);
    if (title) { b.title = title; b.setAttribute('aria-label', title); }
    b.addEventListener('click', onClick);
    return b;
  }
  function seg(parent, options, value, onChange, label) {
    var w = h('div', { 'class': 'mdw-seg', role: 'radiogroup' }, parent);
    if (label) { w.setAttribute('aria-label', label); h('span', { 'class': 'mdw-seg-l' }, w, label); }
    var bs = options.map(function (o) {
      var b = h('button', { type: 'button', role: 'radio' }, w, o[1]);
      b.dataset.v = o[0];
      b.addEventListener('click', function () { api.set(o[0]); onChange(o[0]); });
      return b;
    });
    var api = { set: function (v) { bs.forEach(function (b) { var on = b.dataset.v === String(v); b.classList.toggle('md-on', on); b.setAttribute('aria-checked', on); }); } };
    api.set(value);
    return api;
  }
  function toggle(parent, label, value, onChange) {
    var w = h('label', { 'class': 'mdw-switch' }, parent);
    var i = h('input', { type: 'checkbox' }, w); i.checked = value;
    h('span', { 'class': 'mdw-switch-ui', 'aria-hidden': 'true' }, w);
    h('span', null, w, label);
    i.addEventListener('change', function () { onChange(i.checked); });
    return { set: function (v) { i.checked = v; } };
  }
  function stats(parent, rows) {
    var g = h('div', { 'class': 'mdw-stats' }, parent), cells = {};
    rows.forEach(function (r) {
      var d = h('div', { 'class': 'mdw-stat' + (r.wide ? ' mdw-wide' : '') }, g);
      h('span', { 'class': 'mdw-stat-l' }, d, r.label);
      cells[r.key] = { v: h('span', { 'class': 'mdw-stat-v' }, d), box: d };
      if (r.note) h('span', { 'class': 'mdw-stat-n' }, d, r.note);
    });
    return { set: function (k, html, hl) { var c = cells[k]; if (c.v.innerHTML !== html) c.v.innerHTML = html; c.box.classList.toggle('mdw-hl', !!hl); } };
  }
  function meter(parent, label) {
    var w = h('div', { 'class': 'mdw-meter' }, parent);
    h('div', { 'class': 'mdw-meter-l' }, w, label);
    var track = h('div', { 'class': 'mdw-meter-t' }, w);
    var fill = h('div', { 'class': 'mdw-meter-f' }, track), mark = h('div', { 'class': 'mdw-meter-m' }, track);
    var cap = h('div', { 'class': 'mdw-meter-c' }, w);
    return function (val, thr, max, caption, good) {
      fill.style.width = (100 * clamp(val / max, 0, 1)).toFixed(1) + '%';
      mark.style.left = (100 * clamp(thr / max, 0, 1)).toFixed(1) + '%';
      w.classList.toggle('mdw-ok', !!good);
      if (cap.innerHTML !== caption) cap.innerHTML = caption;
    };
  }
  function status(parent) {
    var s = h('div', { 'class': 'mdw-status', 'aria-live': 'polite' }, parent);
    var timer = null;
    return function (html, kind, sticky) {
      if (timer) { clearTimeout(timer); timer = null; }
      if (!html) { s.classList.remove('mdw-on'); return; }
      s.innerHTML = html;
      s.className = 'mdw-status mdw-on' + (kind ? ' mdw-' + kind : '');
      if (!sticky) timer = setTimeout(function () { s.classList.remove('mdw-on'); }, 2600);
    };
  }
  function eig2(a, b, c) {                   // symmetric [[a,b],[b,c]]
    var tr = a + c, det = a * c - b * b, d = Math.sqrt(Math.max(0, tr * tr / 4 - det));
    var l1 = tr / 2 + d, l2 = tr / 2 - d;
    var ang = Math.abs(b) < 1e-300 ? (a >= c ? 0 : Math.PI / 2) : Math.atan2(l1 - a, b);
    return { l1: l1, l2: l2, ang: ang };
  }

  // ======================================================================= 1. study round
  function loopWidget(root) {
    var steps = [
      { n: 'Design', call: 'mbdoe_pp(…) · mbdoe_md(…)', opt: 'optional',
        what: 'Choose the next experiment: inputs, their profiles and the sampling times.',
        idea: 'max<sub>φ</sub> ψ[<b>M</b>(φ, θ̂)] for precision (D, A, E, ME), or the divergence between rival models (HR, BFF) for discrimination.',
        out: '<code>design/</code>', link: 'ug_setup.html#setup-design' },
      { n: 'Experiment', call: 'lab → data.xlsx · expera(…)', opt: 'required',
        what: 'Run it in the lab, or in silico with known parameters and noise.',
        idea: 'y = f(φ, θ) + ε, &nbsp;ε ~ N(0, σ²), σ from <code>unc</code> and <code>errt</code>.',
        out: '<code>data.xlsx</code>, <code>data_plots/</code>', link: 'ug_setup.html#setup-data' },
      { n: 'Estimate', call: 'parmest(system, models, iden_opt)', opt: 'required',
        what: 'Fit every candidate model to all the data so far.',
        idea: 'θ̂ = arg min Σ [(y − ŷ)/σ]² (or the full likelihood, <code>ob=\'MLE\'</code>).',
        out: 'results in memory', link: 'ug_settings.html' },
      { n: 'Uncertainty', call: 'uncert(resultpr, system, models, iden_opt)', opt: 'required',
        what: 'How precise is each parameter? Confidence intervals, t-values, fit statistic.',
        idea: '<b>V</b> ≈ <b>M</b><sup>−1</sup> = (<b>S</b><sup>T</sup><b>Σ</b><sup>−1</sup><b>S</b>)<sup>−1</sup> (or Hessian, bootstrap); CI<sub>i</sub> = t<sub>0.975</sub>√V<sub>ii</sub>.',
        out: 'results in memory', link: 'ug_settings.html' },
      { n: 'Estimability', call: 'estima(resultun, system, models, iden_opt, k)', opt: 'optional',
        what: 'Rank the parameters and keep only those the data can support.',
        idea: 'Orthogonalised sensitivities rank θ; the rCC criterion picks how many to estimate; the rest are fixed.',
        out: '<code>estimability/</code>', link: 'ug_reference.html#practical-workflow' },
      { n: 'Decide', call: 'save_rounds(k, …)', opt: 'required',
        what: 'Store the round. Precise enough, and one model clearly ahead? Then report; otherwise design the next experiment.',
        idea: 'Stop when every t<sub>i</sub> = θ̂<sub>i</sub>/CI<sub>i</sub> &gt; t<sub>ref</sub> and, with rival models, one P<sub>m</sub> dominates.',
        out: '<code>modelling/</code>, <code>confidence/</code>', link: 'ug_results.html' }
    ];
    var rounds = [{ ci: 42, t: 0.9 }, { ci: 19, t: 1.6 }, { ci: 8.5, t: 3.4 }], tref = 1.98;

    var wrap = h('div', { 'class': 'mdw-loopgrid' }, root);
    var svg = svgBox(wrap, 360, 330, 'The MIDDoE study round');
    svg.classList.add('mdw-loop');
    var panel = h('div', { 'class': 'mdw-panel', 'aria-live': 'polite' }, wrap);
    var cx = 180, cy = 165, R = 120, n = steps.length;
    el('circle', { cx: cx, cy: cy, r: R, 'class': 'mdw-ring' }, svg);
    var ang = function (i) { return -Math.PI / 2 + i * 2 * Math.PI / n; };
    var P = function (a) { return [cx + R * Math.cos(a), cy + R * Math.sin(a)]; };
    for (var i = 0; i < n; i++) {
      var a = ang(i) + Math.PI / n, p = P(a);
      el('path', { d: 'M-5,-4.5 L3,0 L-5,4.5', 'class': 'mdw-arrow',
                   transform: 'translate(' + p[0].toFixed(1) + ',' + p[1].toFixed(1) + ') rotate(' + ((a + Math.PI / 2) * 180 / Math.PI).toFixed(1) + ')' }, svg);
    }
    var trail = el('path', { 'class': 'mdw-trail' }, svg);
    var dot = el('circle', { r: 5.5, 'class': 'mdw-dot' }, svg);
    var cur = 0, timer = null, round = 0;
    var nodes = steps.map(function (s, i) {
      var p = P(ang(i));
      var g = el('g', { 'class': 'mdw-node' + (s.opt === 'optional' ? ' mdw-opt' : ''), tabindex: 0, role: 'button',
                        'aria-label': 'Step ' + (i + 1) + ': ' + s.n, transform: 'translate(' + p[0].toFixed(1) + ',' + p[1].toFixed(1) + ')' }, svg);
      el('circle', { r: 31 }, g);
      txt(el('text', { y: 3.5, 'text-anchor': 'middle' }, g), s.n);
      txt(el('text', { y: -37, 'text-anchor': 'middle', 'class': 'mdw-num' }, g), String(i + 1));
      g.addEventListener('click', function () { stop(); go(i, true); });
      g.addEventListener('keydown', function (e) {
        var k = { Enter: 0, ' ': 0, ArrowRight: 1, ArrowDown: 1, ArrowLeft: -1, ArrowUp: -1 }[e.key];
        if (k === undefined) return;
        e.preventDefault(); stop();
        var to = (i + k + n) % n; go(to, true); if (k) nodes[to].focus();
      });
      return g;
    });
    el('circle', { cx: cx, cy: cy, r: 48, 'class': 'mdw-gauge-bg' }, svg);
    var arc = el('path', { 'class': 'mdw-gauge' }, svg);
    var c1 = el('text', { x: cx, y: cy - 8, 'text-anchor': 'middle', 'class': 'mdw-centre' }, svg);
    var c2 = el('text', { x: cx, y: cy + 10, 'text-anchor': 'middle', 'class': 'mdw-centre-sm' }, svg);
    var c3 = el('text', { x: cx, y: cy + 25, 'text-anchor': 'middle', 'class': 'mdw-centre-sm' }, svg);
    var anim = channel(), ganim = channel(), gaugeFrac = 0;

    function gauge(frac) {
      var a0 = -Math.PI / 2, a1 = a0 + Math.max(1e-4, frac) * 2 * Math.PI * 0.9999, r = 48;
      arc.setAttribute('d', 'M' + (cx + r * Math.cos(a0)).toFixed(2) + ',' + (cy + r * Math.sin(a0)).toFixed(2) +
        ' A' + r + ',' + r + ' 0 ' + (frac > 0.5 ? 1 : 0) + ' 1 ' + (cx + r * Math.cos(a1)).toFixed(2) + ',' + (cy + r * Math.sin(a1)).toFixed(2));
    }
    function setRound(k) {
      var rd = rounds[k];
      txt(c1, 'round ' + (k + 1));
      txt(c2, 'CI ±' + rd.ci + ' %');
      txt(c3, 'min t ' + rd.t + (rd.t > tref ? ' ✓' : ' < t_ref'));
      c3.classList.toggle('mdw-good-t', rd.t > tref);
      ganim([gaugeFrac], [1 - rd.ci / 50], 700, function (v) { gaugeFrac = v[0]; gauge(gaugeFrac); });
    }
    function placeDot(a) { var p = P(a); set(dot, { cx: p[0].toFixed(1), cy: p[1].toFixed(1) }); }
    function show(html) { panel.classList.remove('mdw-in'); panel.innerHTML = html; void panel.offsetWidth; panel.classList.add('mdw-in'); }
    function render(i) {
      var s = steps[i];
      show('<div class="mdw-kicker">Step ' + (i + 1) + ' of ' + n + ' <span class="mdw-tag mdw-' + s.opt + '">' + s.opt + '</span></div>' +
        '<h4>' + s.n + '</h4><p>' + s.what + '</p>' +
        '<div class="mdw-kv"><span>Call</span><code>' + s.call + '</code></div>' +
        '<div class="mdw-kv"><span>Idea</span><div>' + s.idea + '</div></div>' +
        '<div class="mdw-kv"><span>Writes</span><div>' + s.out + '</div></div>' +
        '<a class="mdw-more" href="' + s.link + '">Read more →</a>');
    }
    function go(i, jump, done) {
      nodes.forEach(function (g, j) { g.classList.toggle('mdw-active', j === i); });
      var a0 = ang(cur), a1 = ang(i);
      if (a1 < a0 - 1e-9) a1 += 2 * Math.PI;
      if (jump) a0 = a1 - Math.min(a1 - a0, 2 * Math.PI / n);
      cur = i; render(i);
      anim([a0], [a1], jump ? 380 : 650, function (v) {
        placeDot(v[0]);
        var p0 = P(a0), p1 = P(v[0]);
        trail.setAttribute('d', v[0] - a0 > 1e-3 ? 'M' + p0[0].toFixed(1) + ',' + p0[1].toFixed(1) + ' A' + R + ',' + R + ' 0 0 1 ' + p1[0].toFixed(1) + ',' + p1[1].toFixed(1) : '');
      }, function () { trail.setAttribute('d', ''); if (done) done(); });
    }
    var ctl = bar(root);
    var playB = button(ctl, '▶&nbsp; Play three rounds', play, 'mdw-primary mdw-fixed');
    h('span', { 'class': 'mdw-hint' }, ctl, 'or click a step (arrow keys work too). Dashed steps are optional.');
    function stop() { if (timer !== null) { clearTimeout(timer); timer = null; } playB.innerHTML = '▶&nbsp; Play three rounds'; }
    function tick() {
      var nxt = (cur + 1) % n;
      if (nxt === 0) {
        if (round === rounds.length - 1) {
          stop();
          nodes.forEach(function (g) { g.classList.remove('mdw-active'); });
          show('<div class="mdw-kicker">Round ' + (round + 1) + ' done</div><h4>Report</h4>' +
            '<p>Every t-value is above t<sub>ref</sub> = ' + tref + ' and the intervals are narrow enough: stop designing, ' +
            'save the study with <code>save_to_jac(…)</code> and run <code>run_postprocessing(…)</code>.</p>' +
            '<a class="mdw-more" href="ug_results.html">Read the results →</a>');
          return;
        }
        round += 1; setRound(round);
      }
      go(nxt, false, function () { if (timer !== null) timer = setTimeout(tick, 1500); });
    }
    function play() {
      if (timer !== null) { stop(); return; }
      round = 0; setRound(0); cur = 0; go(0, true);
      playB.innerHTML = '■&nbsp; Stop';
      timer = setTimeout(tick, 1300);
    }
    placeDot(ang(0)); setRound(0); go(0, true);
  }

  // ======================================================================= 2. where to sample
  function samplingWidget(root) {
    // y = A(1 - e^{-kt}); scaled sensitivities S_A = A(1 - e^{-kt}), S_k = k A t e^{-kt}.
    // M = sum s s^T / sigma^2 in relative parameter units (as MIDDoE scales theta), V = M^-1,
    // 95 % joint region: d^T M d <= chi2_0.95(2). Semi-axes a_i = sqrt(chi2 / lambda_i(M)).
    var A = 1, k = 0.5, T1 = 10, TMIN = 0.2, GRID = 0.05, GAP = 0.5, Q = CHI2_95[2];
    var START = [1, 4, 8];
    var st = { t: START.slice(), sigma: 0.03, gap: true, crit: null, zoom: 30, hover: null };
    var W = 640, H = 214, m = { l: 46, r: 16, t: 24, b: 40 }, SH = 70;

    h('p', { 'class': 'mdw-lead' }, root, 'Drag a sampling point (●) along time, or focus it and use the arrow keys. Then let a criterion place them all, and watch how each one reshapes the confidence region.');
    var svg = svgBox(root, W, H + SH + 30, 'Response and sensitivities with draggable sampling times');
    var x = scale(0, T1, m.l, W - m.r), y = scale(0, 1.1, H - m.b, m.t);
    var sy0 = H + SH + 10, sy = scale(0, 1, sy0, H + 30);
    drawAxes(el('g', null, svg), x, y, { yt: [0, 0.5, 1], xl: 'time t', yl: 'response y = A(1 − e^(−kt))' });
    var curve = [], sA = [], sK = [], maxK = A * Math.exp(-1);
    for (var i = 0; i <= 240; i++) {
      var t = T1 * i / 240, e = Math.exp(-k * t);
      curve.push([x(t), y(A * (1 - e))]); sA.push([x(t), sy(1 - e)]); sK.push([x(t), sy(k * A * t * e / maxK)]);
    }
    el('path', { d: pathD(curve), 'class': 'mdw-l1' }, svg);
    txt(el('text', { x: m.l, y: H + 12, 'class': 'mdw-label' }, svg), 'information carried by one sample (scaled sensitivity, max = 1)');
    el('line', { x1: x(0), x2: x(T1), y1: sy0, y2: sy0, 'class': 'mdw-axis' }, svg);
    el('path', { d: pathD(sA), 'class': 'mdw-l2' }, svg);
    el('path', { d: pathD(sK), 'class': 'mdw-l3' }, svg);
    txt(el('text', { x: x(T1) - 2, y: sy(1) - 5, 'text-anchor': 'end', 'class': 'mdw-tick mdw-c2' }, svg), 'about A');
    txt(el('text', { x: x(6), y: sy(0.5 * 6 * Math.exp(-3) / maxK) - 7, 'text-anchor': 'middle', 'class': 'mdw-tick mdw-c3' }, svg), 'about k (peak at t = 1/k)');
    var layer = el('g', null, svg), drops = el('g', null, layer), hs = el('g', null, layer);
    crosshair(svg, layer, { x0: x(0), x1: x(T1), y0: sy0, y1: m.t }, x, function (v) {
      var e = Math.exp(-k * v);
      return 't = ' + v.toFixed(2) + '   y = ' + (A * (1 - e)).toFixed(3) + '   info: A ' + Math.round(100 * (1 - e)) + ' %, k ' + Math.round(100 * k * A * v * e / maxK) + ' %';
    });
    var bub = bubble(layer);

    // ---- confidence region: square plot, fixed scale chosen by the reader, clipped (not clamped)
    var row = h('div', { 'class': 'mdw-row' }, root);
    var ebox = h('div', { 'class': 'mdw-ellbox' }, row);
    var EW = 310, EH = 310, em = { l: 46, r: 16, t: 16, b: 46 };          // plot area 248 x 248
    var esvg = svgBox(ebox, EW, EH, '95 % joint confidence region of A and k');
    var ex = scale(-50, 50, em.l, EW - em.r), ey = scale(-50, 50, EH - em.b, em.t);
    var clipId = 'mdwclip' + Math.random().toString(36).slice(2, 8);
    var defs = el('defs', null, esvg), cp = el('clipPath', { id: clipId }, defs);
    el('rect', { x: em.l, y: em.t, width: EW - em.l - em.r, height: EH - em.t - em.b }, cp);
    var eAx = el('g', null, esvg);
    var gE = el('g', { 'clip-path': 'url(#' + clipId + ')', 'class': 'mdw-egeo' }, esvg);
    var refEll = el('path', { 'class': 'mdw-ellref' }, gE);
    var box = el('path', { 'class': 'mdw-box' }, gE);
    var ell = el('path', { 'class': 'mdw-ell' }, gE);
    var major = el('line', { 'class': 'mdw-major' }, gE), minor = el('line', { 'class': 'mdw-minor' }, gE);
    var centre = el('circle', { r: 3, 'class': 'mdw-true' }, esvg);
    var offView = el('text', { x: (EW + em.l - em.r) / 2, y: em.t + 14, 'text-anchor': 'middle', 'class': 'mdw-tick mdw-offview' }, esvg);
    var sing = el('g', { 'class': 'mdw-sing', opacity: 0 }, esvg);
    el('rect', { x: em.l + 8, y: EH / 2 - 40, width: EW - em.l - em.r - 16, height: 52, rx: 8 }, sing);
    txt(el('text', { x: (EW + em.l - em.r) / 2, y: EH / 2 - 18, 'text-anchor': 'middle' }, sing), 'One sampling time cannot fix');
    txt(el('text', { x: (EW + em.l - em.r) / 2, y: EH / 2, 'text-anchor': 'middle' }, sing), 'two parameters: M is singular.');
    var zbar = h('div', { 'class': 'mdw-bar mdw-tight' }, ebox);
    seg(zbar, [['15', '±15'], ['30', '±30'], ['60', '±60'], ['120', '±120']], String(st.zoom), function (v) {
      var from = [st.zoom]; st.zoom = +v; zanim(from, [st.zoom], 350, function (q) { setZoom(q[0]); drawEllipse(); });
    }, 'scale %');
    h('div', { 'class': 'mdw-legend mdw-small' }, ebox,
      '<span><i class="mdw-sw mdw-c1"></i>now</span><span><i class="mdw-sw mdw-dash1"></i>reference</span>' +
      '<span><i class="mdw-sw mdw-dot1"></i>projections</span>');

    var right = h('div', { 'class': 'mdw-col' }, row);
    var S = stats(right, [
      { key: 'ciA', label: '95 % CI of A' }, { key: 'ciK', label: '95 % CI of k' },
      { key: 'rho', label: 'correlation ρ' }, { key: 'axes', label: 'semi-axes a ≥ b' },
      { key: 'D', label: 'D · det M ↑', note: 'area π·a·b ∝ 1/√det M', wide: true },
      { key: 'A', label: 'A · tr M⁻¹ ↓', note: 'a² + b² = χ²·tr M⁻¹', wide: true },
      { key: 'E', label: 'E · λ<sub>min</sub>(M) ↑', note: 'longest semi-axis a = √(χ²/λ<sub>min</sub>)', wide: true },
      { key: 'ME', label: 'ME · cond M ↓', note: 'elongation a/b = √cond M', wide: true },
      { key: 'ORB', label: 'ORB · ψ<sub>ORB</sub> ↑', note: 'harmonic mean of the orthogonal contributions s₁, s₂', wide: true },
      { key: 'SEM', label: 'SEM · ψ<sub>SEM</sub> ↑', note: 'entropy of the eigenvalue shares / log 2', wide: true }
    ]);
    var note = h('p', { 'class': 'mdw-note' }, right);

    var ctl = bar(root);
    var bMinus = button(ctl, '−', function () { if (st.t.length > 1) { anim.cancel(); st.t.pop(); st.crit = null; build(); update(); } }, 'mdw-round', 'Remove a sample');
    var nLab = h('span', { 'class': 'mdw-count' }, ctl);
    var bPlus = button(ctl, '+', function () { var c = freeSpot(); if (c === null) return; anim.cancel(); st.t.push(c); st.crit = null; build(); update(); }, 'mdw-round', 'Add a sample');
    slider(ctl, 'σ', 0.005, 0.1, 0.005, st.sigma, function (v) { st.sigma = v; update(); }, function (v) { return v.toFixed(3); });
    toggle(ctl, 'minimum gap ' + GAP + ' (like <code>offt</code>)', st.gap, function (v) { anim.cancel(); st.gap = v; if (v) spread(); st.crit = null; update(); });
    var ctl2 = bar(root);
    h('span', { 'class': 'mdw-hint' }, ctl2, 'Place them by');
    var cb = {};
    ['D', 'A', 'E', 'ME', 'ORB', 'SEM'].forEach(function (c) {
      var b = cb[c] = button(ctl2, c + '-optimal', function () { optimise(c); }, 'mdw-primary');
      b.addEventListener('mouseenter', function () { st.hover = c; paintCrit(); });
      b.addEventListener('mouseleave', function () { st.hover = null; paintCrit(); });
      b.addEventListener('focus', function () { st.hover = c; paintCrit(); });
      b.addEventListener('blur', function () { st.hover = null; paintCrit(); });
    });
    button(ctl2, 'Reset', function () { anim.cancel(); st.t = START.slice(); st.crit = null; build(); refCov = covOf(st.t); update(); });
    button(ctl2, 'Keep as reference', function () { refCov = cov ? cov.slice() : null; update(); }, null, 'Use the current region as the dashed reference');

    var anim = channel(), zanim = channel(), handles = [], dropLines = [], cov = null, refCov = null;
    var CAPTION = {
      D: '<b>D</b> maximises det M: it shrinks the <b>area</b> of the region (its volume with more parameters), whatever its shape.',
      A: '<b>A</b> minimises tr M⁻¹, the sum of the variances: it shrinks the <b>box</b> around the region (the dotted projections), i.e. a² + b².',
      E: '<b>E</b> maximises the smallest eigenvalue of M: it shortens the <b>longest axis</b>, the worst-determined direction.',
      ME: '<b>ME</b> minimises the condition number of M: it makes the region as <b>round</b> as possible (a/b → 1), not necessarily small.',
      ORB: '<b>ORB</b> maximises the harmonic mean of s₁ (the larger sensitivity column) and s₂ (what the other adds <b>independently</b>): it fights the <b>tilt</b> of the region.',
      SEM: '<b>SEM</b> maximises the entropy of the eigenvalue shares: information spread <b>evenly</b>. With two parameters that is a round region, as ME.'
    };

    function fim(ts) {
      var a = 0, b = 0, c = 0, w = 1 / (st.sigma * st.sigma);
      for (var i = 0; i < ts.length; i++) {
        var e = Math.exp(-k * ts[i]), SA = A * (1 - e), SK = k * A * ts[i] * e;
        a += SA * SA; b += SA * SK; c += SK * SK;
      }
      return [a * w, b * w, c * w];
    }
    function singular(M) { return M[0] * M[2] - M[1] * M[1] <= 1e-9 * (M[0] * M[2] + 1e-300); }
    function covOf(ts) { var M = fim(ts); if (singular(M)) return null; var d = M[0] * M[2] - M[1] * M[1]; return [M[2] / d, -M[1] / d, M[0] / d]; }
    function crit(ts, which) {
      var M = fim(ts), det = M[0] * M[2] - M[1] * M[1];
      if (singular(M)) return -Infinity;
      var ev = eig2(M[0], M[1], M[2]);
      if (which === 'D') return Math.log(det);
      if (which === 'A') return -(M[0] + M[2]) / det;
      if (which === 'E') return ev.l2;
      if (which === 'ORB') return orbOf(M).psi;
      if (which === 'SEM') return semOf(ev);
      return -ev.l1 / ev.l2;                                            // ME
    }
    // ORB (paper eqs. 6-13) for two columns of the scaled sensitivity matrix: their squared norms are
    // M[0], M[2] and their inner product M[1]. s1 = the larger norm; s2 = the norm of the other column's
    // residual after projection on the first. psi = (1/s1 + 1/s2)^-1.
    function orbOf(M) {
      var big = Math.max(M[0], M[2]), sml = Math.min(M[0], M[2]);
      var s1 = Math.sqrt(big), s2 = Math.sqrt(Math.max(0, sml - M[1] * M[1] / big));
      return { s1: s1, s2: s2, psi: s2 > 0 ? 1 / (1 / s1 + 1 / s2) : 0 };
    }
    // SEM (paper eqs. 14-18): normalised Shannon entropy of the eigenvalue shares
    function semOf(ev) {
      var l = [ev.l1, ev.l2].filter(function (v) { return v > 1e-12; }), sum = l[0] + (l[1] || 0);
      if (l.length < 2) return 0;
      var H = 0; l.forEach(function (v) { var r = v / sum; H -= r * Math.log(r + 1e-15); });
      return H / Math.log(2);
    }
    function feasible(t, j, ts) {
      if (t < TMIN - 1e-9 || t > T1 + 1e-9) return false;
      if (!st.gap) return true;
      for (var i = 0; i < ts.length; i++) if (i !== j && Math.abs(ts[i] - t) < GAP - 1e-9) return false;
      return true;
    }
    function nearestFeasible(want, j) {
      want = clamp(want, TMIN, T1);
      if (feasible(want, j, st.t)) return want;
      var cands = [TMIN, T1];
      st.t.forEach(function (u, i) { if (i !== j) cands.push(u - GAP, u + GAP); });
      var best = st.t[j], bd = Infinity;
      cands.forEach(function (c) { if (feasible(c, j, st.t) && Math.abs(c - want) < bd) { bd = Math.abs(c - want); best = c; } });
      return best;
    }
    function freeSpot() {
      for (var q = Math.round(T1 / GRID); q >= Math.round(TMIN / GRID); q--) { var t = q * GRID; if (feasible(t, -1, st.t)) return t; }
      return null;
    }
    function spread() {
      var ts = st.t.slice().sort(function (a, b) { return a - b; });
      for (var i = 1; i < ts.length; i++) if (ts[i] - ts[i - 1] < GAP) ts[i] = ts[i - 1] + GAP;
      var over = ts[ts.length - 1] - T1; if (over > 0) ts = ts.map(function (t) { return t - over; });
      st.t = ts;
    }
    function optimise(which) {
      var grid = []; for (var q = Math.round(TMIN / GRID); q <= Math.round(T1 / GRID); q++) grid.push(q * GRID);
      var r = rng(11), starts = [st.t.slice()];
      for (var s = 0; s < 10; s++) {
        var ts = [];
        for (var j = 0; j < st.t.length; j++)
          for (var tries = 0; tries < 300; tries++) { var c = grid[Math.floor(r.u() * grid.length)]; if (feasible(c, -1, ts)) { ts.push(c); break; } }
        if (ts.length === st.t.length) starts.push(ts);
      }
      var best = null, bv = -Infinity;
      starts.forEach(function (ts0) {
        var ts = ts0.slice(), v = crit(ts, which), it = 0, imp = true;
        while (imp && it++ < 60) {
          imp = false;
          for (var j = 0; j < ts.length; j++) {
            var keep = ts[j];
            for (var q = 0; q < grid.length; q++) {
              if (!feasible(grid[q], j, ts)) continue;
              ts[j] = grid[q]; var w = crit(ts, which);
              if (w > v + 1e-12 * Math.abs(v)) { v = w; keep = grid[q]; imp = true; }
            }
            ts[j] = keep;
          }
        }
        if (v > bv) { bv = v; best = ts.slice(); }
      });
      if (!best) return;
      var from = st.t.slice().sort(function (a, b) { return a - b; }), to = best.sort(function (a, b) { return a - b; });
      st.crit = which;
      anim(from, to, 900, function (v) { st.t = v; update(); }, function () { st.t = to; update(); });
    }
    function build() {
      clear(hs); clear(drops);
      handles = st.t.map(function (t, j) { return handle(hs, j, 'sampling time ' + (j + 1)); });
      dropLines = st.t.map(function () { return el('line', { 'class': 'mdw-drop' }, drops); });
      txt(nLab, st.t.length + (st.t.length === 1 ? ' sample' : ' samples'));
      bMinus.disabled = st.t.length <= 1; bPlus.disabled = st.t.length >= 8;
    }
    function setZoom(R) { ex.d0 = -R; ex.d1 = R; ey.d0 = -R; ey.d1 = R; }
    function geom(c) {                       // semi-axes (in %) and orientation of the 95 % region
      var ev = eig2(c[0], c[1], c[2]);
      return { a: Math.sqrt(Q * ev.l1) * 100, b: Math.sqrt(Q * Math.max(ev.l2, 0)) * 100, ang: ev.ang,
               bx: Math.sqrt(Q * c[0]) * 100, by: Math.sqrt(Q * c[2]) * 100 };
    }
    function ellipsePath(g) {
      var ca = Math.cos(g.ang), sa = Math.sin(g.ang), pts = [];
      for (var i = 0; i <= 120; i++) {
        var th = 2 * Math.PI * i / 120, u = g.a * Math.cos(th), w = g.b * Math.sin(th);
        pts.push([ex(u * ca - w * sa), ey(u * sa + w * ca)]);
      }
      return pathD(pts) + 'Z';
    }
    function drawEllipse() {
      var R = ex.d1;
      drawAxes(eAx, ex, ey, { xt: [-R, -R / 2, 0, R / 2, R], yt: [-R, -R / 2, 0, R / 2, R], zero: true,
                              xl: 'error in A [%]', yl: 'error in k [%]' });
      set(centre, { cx: ex(0), cy: ey(0) });
      refEll.setAttribute('d', refCov ? ellipsePath(geom(refCov)) : '');
      if (!cov) { ell.setAttribute('d', ''); box.setAttribute('d', ''); set(major, { x1: 0, x2: 0, y1: 0, y2: 0 }); set(minor, { x1: 0, x2: 0, y1: 0, y2: 0 }); txt(offView, ''); return; }
      var g = geom(cov), ca = Math.cos(g.ang), sa = Math.sin(g.ang);
      ell.setAttribute('d', ellipsePath(g));
      box.setAttribute('d', 'M' + ex(-g.bx) + ',' + ey(-g.by) + 'H' + ex(g.bx) + 'V' + ey(g.by) + 'H' + ex(-g.bx) + 'Z');
      set(major, { x1: ex(-g.a * ca), y1: ey(-g.a * sa), x2: ex(g.a * ca), y2: ey(g.a * sa) });
      set(minor, { x1: ex(g.b * sa), y1: ey(-g.b * ca), x2: ex(-g.b * sa), y2: ey(g.b * ca) });
      txt(offView, Math.max(g.bx, g.by) > R ? 'region extends beyond this scale: zoom out' : '');
    }
    function paintCrit() { gE.setAttribute('data-crit', st.hover || st.crit || ''); var c = st.hover || st.crit; note.innerHTML = c ? CAPTION[c] : rhoNote; }
    // Reserve the height of the tallest caption, so hovering a button never moves the buttons under the
    // mouse (a taller caption would push them away, end the hover and loop: a flicker).
    var NOTES = ['<span class="mdw-bad">|ρ| &gt; 0.9:</span> the data fix a combination of A and k, not each one (a thin, tilted region).',
                 'Hover a criterion button to see which feature of the region it acts on.', 'Add a second sampling time at a different moment.'];
    function reserveNote() {
      var keep = note.innerHTML, mh = 0;
      note.style.minHeight = '';
      NOTES.concat(Object.keys(CAPTION).map(function (c) { return CAPTION[c]; })).forEach(function (t) { note.innerHTML = t; mh = Math.max(mh, note.offsetHeight); });
      note.innerHTML = keep;
      if (mh) note.style.minHeight = mh + 'px';
    }
    var rsT = null;
    window.addEventListener('resize', function () { clearTimeout(rsT); rsT = setTimeout(reserveNote, 150); });
    var rhoNote = '';
    function update() {
      st.t.forEach(function (t, j) {
        var yy = y(A * (1 - Math.exp(-k * t)));
        handles[j].at(x(t), yy);
        set(dropLines[j], { x1: x(t).toFixed(1), x2: x(t).toFixed(1), y1: (yy + 7).toFixed(1), y2: sy0 });
      });
      Object.keys(cb).forEach(function (c) { cb[c].classList.toggle('md-on', st.crit === c); });
      var M = fim(st.t);
      cov = covOf(st.t);
      if (!cov) {
        sing.setAttribute('opacity', 1);
        ['ciA', 'ciK', 'rho', 'axes', 'D', 'A', 'E', 'ME', 'ORB', 'SEM'].forEach(function (kk) { S.set(kk, '–'); });
        rhoNote = 'Add a second sampling time at a different moment.';
        drawEllipse(); paintCrit(); return;
      }
      sing.setAttribute('opacity', 0);
      drawEllipse();
      var det = M[0] * M[2] - M[1] * M[1], ev = eig2(M[0], M[1], M[2]), g = geom(cov);
      var rho = cov[1] / Math.sqrt(cov[0] * cov[2]);
      S.set('ciA', '± ' + fmt(1.96 * Math.sqrt(cov[0]) * 100, 1) + ' %');
      S.set('ciK', '± ' + fmt(1.96 * Math.sqrt(cov[2]) * 100, 1) + ' %');
      S.set('rho', fmt(rho, 2), Math.abs(rho) > 0.9);
      S.set('axes', fmt(g.a, 1) + ' %, ' + fmt(g.b, 1) + ' %');
      S.set('D', fmt(det, 3) + ' <span class="mdw-mute">· area ' + fmt(Math.PI * g.a * g.b, 0) + ' %²</span>', st.crit === 'D');
      S.set('A', fmt(cov[0] + cov[2], 4) + ' <span class="mdw-mute">· a² + b² = ' + fmt(g.a * g.a + g.b * g.b, 0) + ' %²</span>', st.crit === 'A');
      S.set('E', fmt(ev.l2, 3) + ' <span class="mdw-mute">· a = ' + fmt(g.a, 1) + ' %</span>', st.crit === 'E');
      S.set('ME', fmt(ev.l1 / ev.l2, 1) + ' <span class="mdw-mute">· a/b = ' + fmt(g.a / g.b, 2) + '</span>', st.crit === 'ME');
      var ob = orbOf(M);
      S.set('ORB', fmt(ob.psi, 1) + ' <span class="mdw-mute">· s₁ = ' + fmt(ob.s1, 0) + ', s₂ = ' + fmt(ob.s2, 0) + '</span>', st.crit === 'ORB');
      S.set('SEM', fmt(semOf(ev), 3) + ' <span class="mdw-mute">· shares ' + Math.round(100 * ev.l1 / (ev.l1 + ev.l2)) + ' / ' + Math.round(100 * ev.l2 / (ev.l1 + ev.l2)) + ' %</span>', st.crit === 'SEM');
      rhoNote = Math.abs(rho) > 0.9
        ? '<span class="mdw-bad">|ρ| &gt; 0.9:</span> the data fix a combination of A and k, not each one (a thin, tilted region).'
        : 'Hover a criterion button to see which feature of the region it acts on.';
      paintCrit();
    }
    var at = function (j) { return [x(st.t[j]), y(A * (1 - Math.exp(-k * st.t[j])))]; };
    interact(svg, {
      start: function () { anim.cancel(); st.crit = null; },
      drag: function (id, p) { var j = +id; st.t[j] = nearestFeasible(x.inv(p.x), j); update(); var q = at(j); bub.show(q[0], q[1], 't = ' + st.t[j].toFixed(2)); },
      drop: function (id) { var j = +id, s = Math.round(st.t[j] / GRID) * GRID; if (feasible(s, j, st.t)) st.t[j] = s; update(); bub.hide(); },
      key: function (id, d, big) {
        var j = +id; anim.cancel(); st.crit = null;
        st.t[j] = nearestFeasible(Math.round((st.t[j] + d * (big ? 0.5 : GRID)) / GRID) * GRID, j); update();
        var q = at(j); bub.show(q[0], q[1], 't = ' + st.t[j].toFixed(2));
      },
      focus: function (id) { var q = at(+id); bub.show(q[0], q[1], 't = ' + st.t[+id].toFixed(2)); },
      blur: function () { bub.hide(); }
    });
    setZoom(st.zoom); build(); refCov = covOf(st.t); update(); reserveNote();
  }

  // ======================================================================= 3b. ill-conditioned: a schematic
  // Illustrative numbers, shaped after case study 1 of the ORB/SEM paper: five parameter directions, the
  // eigenvalues of the Fisher matrix (log10) and the orthogonal contributions s_k^2 of ORB's deflation
  // (log10) for the start and for D-, E-, ORB- and SEM-optimal designs. Every derived value (log det,
  // lambda_min, kappa, psi_ORB, psi_SEM) is computed from them with the paper's formulas, and each design
  // wins on its own criterion.
  function spectrumWidget(root) {
    var CR = ['D', 'E', 'ORB', 'SEM'], N = 5;
    var DATA = {             // log10 eigenvalues (descending) · log10 s_k^2 (deflation order)
      start: { l: [6.0, 4.5, 3.0, 1.5, 0.0], s: [6.0, 4.0, 2.6, 1.2, 0.0] },
      D:     { l: [7.6, 6.2, 4.6, 2.5, 1.0], s: [7.5, 5.5, 3.5, 2.0, 0.8] },
      E:     { l: [6.0, 5.0, 3.9, 3.1, 2.8], s: [6.0, 4.6, 3.6, 3.0, 2.4] },
      ORB:   { l: [6.0, 5.3, 4.4, 3.3, 2.6], s: [6.0, 5.0, 4.2, 3.6, 3.2] },
      SEM:   { l: [6.0, 5.9, 5.6, 3.0, 0.5], s: [6.0, 5.6, 5.0, 2.6, 0.6] }
    };
    var Q = [['logdet', 'log₁₀ det M', 'D'], ['lmin', 'log₁₀ λmin', 'E'], ['orb', 'ψORB', 'ORB'], ['sem', 'ψSEM', 'SEM']];
    Object.keys(DATA).forEach(function (k) {
      var d = DATA[k], lam = d.l.map(function (v) { return Math.pow(10, v); }), sum = lam.reduce(function (a, b) { return a + b; }, 0);
      d.shares = lam.map(function (v) { return v / sum; });
      d.logdet = d.l.reduce(function (a, b) { return a + b; }, 0);
      d.lmin = d.l[N - 1];
      d.kappa = d.l[0] - d.l[N - 1];
      d.orb = 1 / d.s.reduce(function (a, v) { return a + 1 / Math.pow(10, v / 2); }, 0);            // (sum 1/s_k)^-1
      d.sem = -d.shares.reduce(function (a, r) { return a + r * Math.log(r + 1e-15); }, 0) / Math.log(N); // H / log n
    });

    var st = { c: 'start' };
    h('p', { 'class': 'mdw-lead' }, root, 'A schematic of an ill-conditioned problem with five parameter directions. Pick a design: the panels show what each criterion looks at, and the scoreboard shows that every design is the best on its own criterion and not on the others.');
    var top = bar(root);
    var segApi = seg(top, [['start', 'start']].concat(CR.map(function (c) { return [c, c]; })), st.c, function (v) { show(v); }, 'design');
    var W = 640, H = 330;
    var svg = svgBox(root, W, H, 'Schematic: scoreboard of four design criteria, eigenvalues, ORB contributions and SEM shares');

    // scoreboard: rows = criteria, one bar per design
    var sbx = 150, sbw = 380;
    txt(el('text', { x: 20, y: 16, 'class': 'mdw-colhead' }, svg), 'Scoreboard: each design measured by each criterion (longest bar = best)');
    var rows = Q.map(function (q, r) {
      var yy = 28 + r * 30, g = el('g', null, svg);
      txt(el('text', { x: sbx - 8, y: yy + 14, 'text-anchor': 'end', 'class': 'mdw-tick' }, g), q[1] + ' (' + q[2] + ')');
      var bars = CR.map(function (c, k) { return el('rect', { x: sbx, y: yy + k * 6.5, height: 5, rx: 2, 'class': 'mdw-sb mdw-sb' + k }, g); });
      return { bars: bars, val: el('text', { x: sbx + sbw + 8, y: yy + 14, 'class': 'mdw-tick' }, g), key: q[0], owner: q[2] };
    });
    CR.forEach(function (c, k) {
      el('rect', { x: sbx + k * 92, y: 152, width: 12, height: 6, rx: 2, 'class': 'mdw-sb mdw-sb' + k }, svg);
      txt(el('text', { x: sbx + k * 92 + 16, y: 158, 'class': 'mdw-tick' }, svg), c + '-optimal');
    });

    // three panels
    var py0 = 182, py1 = 312, lo = 0, hi = 8, yP = scale(lo, hi, py1, py0 + 18);
    var fy = function (v) { return '10' + '⁰¹²³⁴⁵⁶⁷⁸⁹'.charAt(v); };
    function panel(x0, x1, title) {
      var g = el('g', { 'class': 'mdw-cpanel' }, svg);
      el('rect', { x: x0 - 36, y: py0 - 10, width: x1 - x0 + 44, height: py1 - py0 + 26, rx: 10, 'class': 'mdw-panelbg' }, g);
      txt(el('text', { x: x0 - 28, y: py0 + 6, 'class': 'mdw-colhead' }, g), title);
      return g;
    }
    var gA = panel(54, 194, 'D, E: eigenvalues λᵢ'), xA = scale(0, N, 54, 194);
    drawAxes(el('g', null, gA), xA, yP, { xt: [], yt: [0, 4, 8], fy: fy });
    var barsA = [0, 1, 2, 3, 4].map(function (k) { return el('rect', { x: xA(k) + 5, width: 18, rx: 3, 'class': 'mdw-sobol' }, gA); });
    var kapT = el('text', { x: 194, y: py0 + 6, 'text-anchor': 'end', 'class': 'mdw-tick' }, gA);
    var gB = panel(272, 412, 'ORB: contributions sₖ²'), xB = scale(0, N, 272, 412);
    drawAxes(el('g', null, gB), xB, yP, { xt: [], yt: [0, 4, 8], fy: fy });
    var barsB = [0, 1, 2, 3, 4].map(function (k) { return el('rect', { x: xB(k) + 5, width: 18, rx: 3, 'class': 'mdw-orbbar' }, gB); });
    var hmB = el('line', { x1: xB(0), x2: xB(N), 'class': 'mdw-hmean' }, gB);
    var gC = panel(488, 600, 'SEM: shares λᵢ/Σλ');
    var shares = [0, 1, 2, 3, 4].map(function (k) { return el('rect', { x: 488, width: 40, 'class': 'mdw-share mdw-share' + k }, gC); });
    el('rect', { x: 488, y: py0 + 18, width: 40, height: py1 - py0 - 18, rx: 3, 'class': 'mdw-sharebox' }, gC);
    var shT = el('text', { x: 536, y: py0 + 40, 'class': 'mdw-tick' }, gC), entT = el('text', { x: 536, y: py0 + 58, 'class': 'mdw-label' }, gC);

    var note = h('p', { 'class': 'mdw-note' }, root);
    var CAP = {
      start: 'Before the design the eigenvalues span six orders of magnitude (κ = 10⁶): one direction holds almost all the information, the last one almost none. Pick a design.',
      D: '<b>D</b> maximises log det M = Σ log λᵢ and wins the first row; the largest eigenvalues grow most, κ stays large and the weakest directions gain little.',
      E: '<b>E</b> maximises λmin, the smallest bar on the left, and wins the second row, at some cost in total information.',
      ORB: '<b>ORB</b> maximises the harmonic mean of the orthogonal contributions sₖ (dashed line), so the weakest independent contribution drives it; it wins the third row, keeps log det close to D and κ low.',
      SEM: '<b>SEM</b> maximises the entropy of the shares and wins the last row: the large shares even out, but one direction can stay weakly informed (κ grows).'
    };
    var mh = 0; Object.keys(CAP).forEach(function (k) { note.innerHTML = CAP[k]; mh = Math.max(mh, note.offsetHeight); }); if (mh) note.style.minHeight = mh + 'px';

    var anim = channel(), shown = null;
    function vec(c) { var d = DATA[c]; return d.l.concat(d.s, d.shares, [Math.log10(d.orb * d.orb)]); }
    function draw(v, c) {
      var d = DATA[c];
      for (var k = 0; k < N; k++) {
        var a = yP(clamp(v[k], lo, hi)); set(barsA[k], { y: a.toFixed(1), height: Math.max(1, yP(lo) - a).toFixed(1) });
        var b = yP(clamp(v[N + k], lo, hi)); set(barsB[k], { y: b.toFixed(1), height: Math.max(1, yP(lo) - b).toFixed(1) });
      }
      var hm = yP(clamp(v[3 * N], lo, hi)); set(hmB, { y1: hm.toFixed(1), y2: hm.toFixed(1) });
      var y0 = py1, sh = v.slice(2 * N, 3 * N), tot = sh.reduce(function (a, s) { return a + Math.max(s, 0); }, 0) || 1;
      sh.forEach(function (s, i) { var hh = (py1 - py0 - 18) * Math.max(s, 0) / tot; set(shares[i], { y: (y0 - hh).toFixed(1), height: hh.toFixed(1) }); y0 -= hh; });
      txt(shT, 'largest ' + Math.round(100 * d.shares[0]) + ' %'); txt(entT, 'ψSEM = ' + d.sem.toFixed(2));
      txt(kapT, 'κ = 10^' + d.kappa.toFixed(1));
    }
    function board() {
      rows.forEach(function (r) {
        var vals = CR.map(function (c) { return DATA[c][r.key]; }), base = DATA.start[r.key], mx = Math.max.apply(null, vals);
        r.bars.forEach(function (b, k) {
          var w = r.key === 'logdet' || r.key === 'lmin' ? (vals[k] - base) / (mx - base) : vals[k] / mx;
          set(b, { width: (sbw * clamp(w, 0.02, 1)).toFixed(1) });
          b.classList.toggle('mdw-win', vals[k] === mx);
          b.classList.toggle('mdw-dim', st.c !== 'start' && CR[k] !== st.c);
        });
        txt(r.val, st.c === 'start' ? '' : fmt(DATA[st.c][r.key], r.key === 'sem' ? 2 : 1));
      });
    }
    function show(c) {
      st.c = c; segApi.set(c);
      [gA, gB, gC].forEach(function (g, i) { g.classList.toggle('mdw-on', (i === 0 && (c === 'D' || c === 'E')) || (i === 1 && c === 'ORB') || (i === 2 && c === 'SEM')); });
      barsA.forEach(function (b, k) { b.classList.toggle('mdw-hot', c === 'E' && k === N - 1); });
      note.innerHTML = CAP[c];
      board();
      var to = vec(c), from = shown || to; shown = to;
      anim(from, to, 800, function (v) { draw(v, c); }, function () { draw(to, c); });
    }
    show('start');
  }

  // ======================================================================= 3. rival models
  function discrimWidget(root) {
    var k1 = 0.5, T1 = 10, TMIN = 0.2, GRID = 0.1, GAP = 0.5, prelim = [1, 2, 4, 8];
    var k2 = (function () {
      var lo = 0.05, hi = 5, g = (Math.sqrt(5) - 1) / 2;
      var sse = function (kk) { return prelim.reduce(function (s, t) { var d = (1 - Math.exp(-k1 * t)) - kk * t / (1 + kk * t); return s + d * d; }, 0); };
      for (var i = 0; i < 90; i++) { var a = hi - g * (hi - lo), b = lo + g * (hi - lo); if (sse(a) < sse(b)) hi = b; else lo = a; }
      return (lo + hi) / 2;
    })();
    function x1(t) { return 1 - Math.exp(-k1 * t); }
    function x2(t, c0) { return c0 * k2 * t / (1 + c0 * k2 * t); }
    var st = { c0: 1, t: [1, 3, 6, 9], sigma: 0.03 };

    h('p', { 'class': 'mdw-lead' }, root, 'Both models fit the first experiment (■, c<sub>0</sub> = 1). Change the design until they disagree by more than the noise.');
    var W = 640, H = 250, m = { l: 46, r: 16, t: 24, b: 38 };
    var svg = svgBox(root, W, H + 62, 'Predictions of two rival models and the sampling times');
    var x = scale(0, T1, m.l, W - m.r), y = scale(0, 1.05, H - m.b, m.t);
    drawAxes(el('g', null, svg), x, y, { yt: [0, 0.25, 0.5, 0.75, 1], xl: 'time t [h]', yl: 'conversion x' });
    var band = el('path', { 'class': 'mdw-bandfill' }, svg), ghost = el('path', { 'class': 'mdw-ghost' }, svg);
    var p1 = [];
    for (var i = 0; i <= 200; i++) p1.push([x(T1 * i / 200), y(x1(T1 * i / 200))]);
    el('path', { d: pathD(p1), 'class': 'mdw-l1' }, svg);
    var m2 = el('path', { 'class': 'mdw-l2' }, svg);
    prelim.forEach(function (t) { el('rect', { x: x(t) - 3.5, y: y(x1(t)) - 3.5, width: 7, height: 7, 'class': 'mdw-prelim' }, svg); });
    var layer = el('g', null, svg), gaps = el('g', null, layer), rugY = y(0) + 44;
    el('line', { x1: x(0), x2: x(T1), y1: rugY, y2: rugY, 'class': 'mdw-rug' }, layer);
    txt(el('text', { x: x(0), y: rugY + 20, 'class': 'mdw-tick' }, layer), 'sampling times (drag ● or use the arrow keys)');
    var hs = el('g', null, layer);
    var gapLines = st.t.map(function () { return el('line', { 'class': 'mdw-gapline' }, gaps); });
    var handles = st.t.map(function (t, j) { return handle(hs, j, 'sampling time ' + (j + 1)); });
    crosshair(svg, layer, { x0: x(0), x1: x(T1), y0: y(0), y1: m.t }, x, function (v) {
      var d = Math.abs(x1(v) - x2(v, st.c0));
      return 't = ' + v.toFixed(1) + ' h   x₁ = ' + x1(v).toFixed(3) + '   x₂ = ' + x2(v, st.c0).toFixed(3) + '   |Δ|/σ = ' + (d / st.sigma).toFixed(1);
    });
    var bub = bubble(layer);
    h('div', { 'class': 'mdw-legend' }, root,
      '<span><i class="mdw-sw mdw-c1"></i>model 1, first order: x = 1 − e<sup>−k₁t</sup></span>' +
      '<span><i class="mdw-sw mdw-c2"></i>model 2, second order: x = c₀k₂t / (1 + c₀k₂t)</span>' +
      '<span><i class="mdw-sw mdw-band"></i>±2σ around model 1</span>' +
      '<span><i class="mdw-sw mdw-dash"></i>model 2 at c₀ = 1</span>');
    var S = stats(root, [{ key: 'hr', label: 'HR = Σ(x₁ − x₂)²/σ²' }, { key: 'n', label: 'samples n' }]);
    var Mt = meter(root, 'expected χ² of the wrong model (n + HR) against its 95 % limit (the tick)');
    var ctl = bar(root);
    var cS = slider(ctl, 'initial concentration c₀', 0.2, 3, 0.05, st.c0, function (v) { anim.cancel(); st.c0 = v; update(); }, function (v) { return v.toFixed(2) + ' mol/L'; });
    slider(ctl, 'σ', 0.005, 0.08, 0.005, st.sigma, function (v) { st.sigma = v; update(); }, function (v) { return v.toFixed(3); });
    var ctl2 = bar(root);
    button(ctl2, 'Design to discriminate (max HR)', optimise, 'mdw-primary');
    button(ctl2, 'Back to the first experiment', function () {
      var from = [st.c0].concat(st.t.slice().sort(function (a, b) { return a - b; })), to = [1, 1, 3, 6, 9];
      anim(from, to, 600, function (v) { st.c0 = v[0]; st.t = v.slice(1); cS.set(st.c0); update(); });
    });
    var anim = channel();

    function HR(c0, ts) { var s = 0; ts.forEach(function (t) { var d = x1(t) - x2(t, c0); s += d * d; }); return s / (st.sigma * st.sigma); }
    function ok(t, j) { return t >= TMIN - 1e-9 && t <= T1 + 1e-9 && !st.t.some(function (u, i) { return i !== j && Math.abs(u - t) < GAP - 1e-9; }); }
    function nearest(want, j) {
      want = clamp(want, TMIN, T1); if (ok(want, j)) return want;
      var c = [TMIN, T1]; st.t.forEach(function (u, i) { if (i !== j) c.push(u - GAP, u + GAP); });
      var best = st.t[j], bd = Infinity;
      c.forEach(function (v) { if (ok(v, j) && Math.abs(v - want) < bd) { bd = Math.abs(v - want); best = v; } });
      return best;
    }
    function optimise() {
      var best = null, bv = -1;
      for (var ci = 4; ci <= 60; ci++) {
        var c = ci * 0.05, cand = [];
        for (var q = Math.round(TMIN / GRID); q <= Math.round(T1 / GRID); q++) { var t = q * GRID; cand.push([t, Math.abs(x1(t) - x2(t, c))]); }
        cand.sort(function (a, b) { return b[1] - a[1]; });
        var ts = [];
        for (var i = 0; i < cand.length && ts.length < st.t.length; i++)
          if (ts.every(function (u) { return Math.abs(u - cand[i][0]) >= GAP - 1e-9; })) ts.push(cand[i][0]);
        var v = HR(c, ts); if (v > bv) { bv = v; best = [c, ts.sort(function (a, b) { return a - b; })]; }
      }
      var from = [st.c0].concat(st.t.slice().sort(function (a, b) { return a - b; }));
      anim(from, [best[0]].concat(best[1]), 800, function (v) { st.c0 = v[0]; st.t = v.slice(1); cS.set(st.c0); update(); });
    }
    function update() {
      var pm = [], up = [], dn = [], gh = [];
      for (var i = 0; i <= 200; i++) {
        var t = T1 * i / 200;
        pm.push([x(t), y(x2(t, st.c0))]); gh.push([x(t), y(x2(t, 1))]);
        up.push([x(t), y(Math.min(1.05, x1(t) + 2 * st.sigma))]); dn.push([x(t), y(Math.max(0, x1(t) - 2 * st.sigma))]);
      }
      band.setAttribute('d', pathD(up.concat(dn.reverse())) + 'Z');
      m2.setAttribute('d', pathD(pm));
      set(ghost, { d: pathD(gh), opacity: Math.abs(st.c0 - 1) > 0.02 ? 0.55 : 0 });
      st.t.forEach(function (t, j) {
        handles[j].at(x(t), rugY);
        set(gapLines[j], { x1: x(t).toFixed(1), x2: x(t).toFixed(1), y1: y(x1(t)).toFixed(1), y2: y(x2(t, st.c0)).toFixed(1) });
      });
      var n = st.t.length, hr = HR(st.c0, st.t), lim = CHI2_95[n], val = n + hr;
      S.set('hr', fmt(hr, 1)); S.set('n', String(n));
      Mt(val, lim, Math.max(lim * 3, val * 1.05),
        (val > lim ? '<span class="mdw-good">✓ expected to reject the wrong model</span>' : '<span class="mdw-bad">✗ the models cannot be told apart yet</span>') +
        ' &nbsp;<span class="mdw-mute">n + HR = ' + fmt(val, 1) + ' vs χ²<sub>0.95</sub>(' + n + ') = ' + lim.toFixed(2) + ' · if model 1 is true, refitting ignored</span>', val > lim);
    }
    interact(svg, {
      start: function () { anim.cancel(); },
      drag: function (id, p) { var j = +id; st.t[j] = nearest(x.inv(p.x), j); update(); bub.show(x(st.t[j]), rugY, 't = ' + st.t[j].toFixed(1) + ' h'); },
      drop: function (id) { var j = +id, s = Math.round(st.t[j] / GRID) * GRID; if (ok(s, j)) st.t[j] = s; update(); bub.hide(); },
      key: function (id, d, big) { var j = +id; anim.cancel(); st.t[j] = nearest(Math.round((st.t[j] + d * (big ? 1 : GRID)) / GRID) * GRID, j); update(); bub.show(x(st.t[j]), rugY, 't = ' + st.t[j].toFixed(1) + ' h'); },
      focus: function (id) { var j = +id; bub.show(x(st.t[j]), rugY, 't = ' + st.t[j].toFixed(1) + ' h'); },
      blur: function () { bub.hide(); }
    });
    update();
  }

  // ======================================================================= 4. measurement error
  function noiseWidget(root) {
    var N = 21, T1 = 10;
    var st = { errt: 'rel', unc: 0.05, lfloor: -6, seed: 3 };
    var f = function (t) { return 1 - Math.exp(-0.5 * t); };
    var ts = []; for (var i = 0; i < N; i++) ts.push(T1 * i / (N - 1));
    var z = (function () { var r = rng(st.seed), o = []; for (var i = 0; i < N; i++) o.push(r.n()); return o; })();
    var W = 640, H = 224, m = { l: 46, r: 16, t: 24, b: 36 }, WH = 64;
    var anim = channel();

    var topBar = bar(root);
    seg(topBar, [['abs', "'abs'"], ['rel', "'rel'"]], st.errt, function (v) {
      var from = [st.unc], to = [v === 'abs' ? 0.03 : 0.05];
      st.errt = v;
      uS.range(v === 'abs' ? 0.005 : 0.01, v === 'abs' ? 0.1 : 0.2, 0.005);
      flBox.classList.toggle('mdw-dim', v === 'abs');
      anim(from, to, 350, function (q) { st.unc = q[0]; uS.set(st.unc); update(); });
    }, 'errt');
    var svg = svgBox(root, W, H + WH + 26, 'Measurements with absolute or relative noise and their weights');
    var x = scale(0, T1, m.l, W - m.r), y = scale(-0.15, 1.25, H - m.b, m.t);
    drawAxes(el('g', null, svg), x, y, { yt: [0, 0.5, 1], xl: 'time t', yl: 'y' });
    var band = el('path', { 'class': 'mdw-bandfill' }, svg);
    var cpts = []; for (i = 0; i <= 200; i++) cpts.push([x(T1 * i / 200), y(f(T1 * i / 200))]);
    el('path', { d: pathD(cpts), 'class': 'mdw-l1' }, svg);
    var obs = ts.map(function () { return el('circle', { r: 3.6, 'class': 'mdw-obs' }, svg); });
    var wy0 = H + WH + 6, wy = scale(0, 1, wy0, H + 14);
    txt(el('text', { x: m.l, y: H + 4, 'class': 'mdw-label' }, svg), 'weight of each point in the fit, 1/σ² (largest = full height; hover a bar)');
    el('line', { x1: x(0), x2: x(T1), y1: wy0, y2: wy0, 'class': 'mdw-axis' }, svg);
    var bars = ts.map(function () { var b = el('rect', { width: 12, rx: 2, 'class': 'mdw-wbar' }, svg); b.ttl = el('title', null, b); return b; });
    var Mt = meter(root, 'share of the total weight carried by the point at t = 0, where y = 0 (the tick is an even share)');
    var read = h('p', { 'class': 'mdw-note' }, root);
    var ctl = bar(root);
    var uS = slider(ctl, 'unc', 0.01, 0.2, 0.005, st.unc, function (v) { st.unc = v; update(); },
      function (v) { return st.errt === 'abs' ? v.toFixed(3) : (v * 100).toFixed(1) + ' %'; });
    var flBox = h('span', { 'class': 'mdw-inline' }, ctl);
    slider(flBox, 'sigma_floor', -6, -1, 0.25, st.lfloor, function (v) { st.lfloor = v; update(); }, function (v) { return '1e' + v; });
    button(ctl, 'New noise', function () {
      st.seed += 1; var r = rng(st.seed), to = z.map(function () { return r.n(); });
      anim(z.slice(), to, 450, function (v) { z = v; update(); });
    });
    function sig(v) { return st.errt === 'abs' ? st.unc : Math.max(st.unc * Math.abs(v), Math.pow(10, st.lfloor)); }
    function update() {
      var up = [], dn = [];
      for (var i = 0; i <= 200; i++) {
        var t = T1 * i / 200, v = f(t), s = sig(v);
        up.push([x(t), y(Math.min(1.25, v + 2 * s))]); dn.push([x(t), y(Math.max(-0.15, v - 2 * s))]);
      }
      band.setAttribute('d', pathD(up.concat(dn.reverse())) + 'Z');
      var ws = ts.map(function (t) { var s = sig(f(t)); return 1 / (s * s); });
      var wmax = Math.max.apply(null, ws), tot = ws.reduce(function (a, b) { return a + b; }, 0);
      ts.forEach(function (t, i) {
        var s = sig(f(t)), o = f(t) + s * z[i];
        set(obs[i], { cx: x(t).toFixed(1), cy: y(clamp(o, -0.15, 1.25)).toFixed(1) });
        var hh = Math.max(0.6, wy0 - wy(ws[i] / wmax));
        set(bars[i], { x: (x(t) - 6).toFixed(1), y: (wy0 - hh).toFixed(1), height: hh.toFixed(1) });
        txt(bars[i].ttl, 't = ' + t.toFixed(1) + ': σ = ' + fmt(s, 2) + ', ' + (100 * ws[i] / tot).toFixed(1) + ' % of the weight');
      });
      var share = 100 * ws[0] / tot;
      Mt(share, 100 / N, 100, fmt(share, share < 10 ? 1 : 0) + ' % &nbsp;<span class="mdw-mute">(even share ' + (100 / N).toFixed(1) + ' %)</span>', share < 3 * 100 / N);
      var msg;
      if (st.errt === 'abs') msg = 'Absolute error: σ = <code>unc</code> everywhere, so every point counts the same.';
      else if (share > 50) msg = '<span class="mdw-bad">The point at y = 0 has σ = sigma_floor and dominates the fit.</span> Set the floor to about the smallest σ you can really measure: <code>insilicos[\'sigma_floor\']</code> for generated <code>MES_E</code>, <code>system[\'sigma_floor\']</code> for the design.';
      else msg = 'Relative error: σ = unc·|y|, floored at <code>sigma_floor</code>. Small values are trusted more; the floor limits that near zero.';
      if (read.innerHTML !== msg) read.innerHTML = msg;
    }
    update();
  }

  // ======================================================================= 5. design space of `system`
  function designspaceWidget(root) {
    var TF = 16, TR = 0.1, U = { min: 296.15, max: 306.15 };
    var cfg = { stps: 5, cvp: 'CPF', cst: 'inc', offl: 0.5, offt: 1.0, td: 0.5, sp: 9, sofft: 0.5, forced: true };
    var des = null, r = rng(5), anim = channel();
    var W = 660, m = { l: 52, r: 16 }, H1 = 210, top1 = 30;

    h('p', { 'class': 'mdw-lead' }, root, 'Set the keys and drag the levels (▬), switching times (◆) and samples (●), or focus one and use the arrow keys. Every move obeys the rules MIDDoE\'s design optimiser obeys; when a rule stops you, it is named.');
    var grid = h('div', { 'class': 'mdw-dsgrid' }, root);
    var left = h('div', { 'class': 'mdw-dsmain' }, grid);
    var sTop = top1 + H1 + 6, sy = sTop + 40;
    var svg = svgBox(left, W, sy + 36, 'Design space of the system dictionary');
    var x = scale(0, TF, m.l, W - m.r), y = scale(U.min - 0.6, U.max + 0.6, top1 + H1 - 34, top1 + 14);
    var dz = el('g', null, svg);
    var bandU = el('rect', { 'class': 'mdw-range' }, svg);
    drawAxes(el('g', null, svg), x, y, { yt: [296, 298, 300, 302, 304, 306], xt: [0, 2, 4, 6, 8, 10, 12, 14, 16], xl: 'time [h]', yl: "u1(t) [K] · tvi['u1']" });
    var swLines = el('g', null, svg), gapMarks = el('g', null, svg);
    var prof = el('path', { 'class': 'mdw-l1 mdw-thick' }, svg);
    var layer = el('g', null, svg);
    txt(el('text', { x: m.l - 6, y: sTop + 8, 'class': 'mdw-label' }, svg), "samples of y1 · tvo['y1']");
    el('line', { x1: x(0), x2: x(TF), y1: sy, y2: sy, 'class': 'mdw-rug' }, svg);
    var sGaps = el('g', null, svg), sLayer = el('g', null, svg), bub = bubble(svg);
    var say = status(left);

    var g1 = h('fieldset', { 'class': 'mdw-group' }, root); h('legend', null, g1, "<code>system['tvi']['u1']</code> · the input profile");
    var c1 = bar(g1);
    slider(c1, 'stps', 2, 8, 1, cfg.stps, function (v) { cfg.stps = v; fresh(); }, function (v) { return v + ' segments'; });
    seg(c1, [['CPF', 'CPF'], ['LPF', 'LPF']], cfg.cvp, function (v) { cfg.cvp = v; render(); }, 'cvp');
    seg(c1, [['inc', 'inc'], ['dec', 'dec'], ['rel', 'rel']], cfg.cst, function (v) { cfg.cst = v; fresh(); }, 'const');
    var c1b = bar(g1);
    slider(c1b, 'offt', 0.2, 3, 0.1, cfg.offt, function (v) { cfg.offt = v; fresh(); }, function (v) { return v.toFixed(1) + ' h'; });
    slider(c1b, 'offl', 0, 2, 0.1, cfg.offl, function (v) { cfg.offl = v; fresh(); }, function (v) { return v.toFixed(1) + ' K'; });
    var g2 = h('fieldset', { 'class': 'mdw-group' }, root); h('legend', null, g2, "<code>system['tvo']['y1']</code> · sampling, and <code>t_d</code>");
    var c2 = bar(g2);
    slider(c2, 'sp', 2, 20, 1, cfg.sp, function (v) { cfg.sp = v; fresh(); }, function (v) { return v + ' samples'; });
    slider(c2, 'offt', 0.1, 2, 0.1, cfg.sofft, function (v) { cfg.sofft = v; fresh(); }, function (v) { return v.toFixed(1) + ' h'; });
    var c2b = bar(g2);
    toggle(c2b, '<code>samp_f</code> = [0, 16]', cfg.forced, function (v) { cfg.forced = v; fresh(); });
    slider(c2b, 't_d', 0, 3, 0.1, cfg.td, function (v) { cfg.td = v; fresh(); }, function (v) { return v.toFixed(1) + ' h'; });
    var c3 = bar(root);
    var bRnd = button(c3, '⟳&nbsp; Another feasible design', function () { fresh(true); }, 'mdw-primary');
    h('span', { 'class': 'mdw-hint' }, c3, 'drawn at random from the design space');
    var side = h('div', { 'class': 'mdw-dsside' }, root);
    var chip = h('div', { 'class': 'mdw-chip' }, side);
    var code = h('pre', { 'class': 'mdw-code' }, side);

    var gapS = function () { return Math.max(cfg.sofft, TR); };
    var snapT = function (t) { return Math.round(t / TR) * TR; };
    var lo = function () { return cfg.td; }, hi = function () { return TF - cfg.td; };
    var forcedList = function () { return cfg.forced ? [0, TF] : []; };
    var nFree = function () { return cfg.sp - forcedList().length; };
    function sampleWindow() {
      var a = lo(), b = hi(), g = gapS();
      if (cfg.forced) { a = Math.max(a, g); b = Math.min(b, TF - g); }
      return [a, b];
    }
    function feasibility() {
      var msgs = [], ns = cfg.stps - 1;
      if (ns > 1 && (ns - 1) * cfg.offt > hi() - lo() + 1e-9)
        msgs.push(ns + ' switching times ' + cfg.offt.toFixed(1) + ' h apart do not fit between t_d and t_f − t_d');
      if (cfg.cst !== 'rel' && (cfg.stps - 1) * cfg.offl > U.max - U.min + 1e-9)
        msgs.push(cfg.stps + ' levels changing by at least offl = ' + cfg.offl.toFixed(1) + ' K do not fit in [min, max]');
      var nf = nFree(), g = gapS(), w = sampleWindow();
      if (nf < 0) msgs.push('sp is smaller than the number of forced samples');
      else if (nf > 0 && (nf - 1) * g > w[1] - w[0] + 1e-9) msgs.push(nf + ' free samples ' + g.toFixed(1) + ' h apart do not fit in the sampling window');
      return msgs;
    }
    function randomDesign() {
      var d = { lev: [], sw: [], smp: [] }, ns = cfg.stps - 1, i;
      if (cfg.cst === 'rel') for (i = 0; i < cfg.stps; i++) d.lev.push(U.min + r.u() * (U.max - U.min));
      else {
        var R = U.max - U.min - (cfg.stps - 1) * cfg.offl, c = sortedUniform(cfg.stps, r);
        for (i = 0; i < cfg.stps; i++) d.lev.push(U.min + i * cfg.offl + R * c[i]);
        if (cfg.cst === 'dec') d.lev.reverse();
      }
      var Rs = hi() - lo() - Math.max(0, ns - 1) * cfg.offt, cs = sortedUniform(ns, r);
      for (i = 0; i < ns; i++) d.sw.push(snapT(lo() + i * cfg.offt + Rs * cs[i]));
      var g = gapS(), w = sampleWindow(), nf = nFree(), Rq = w[1] - w[0] - Math.max(0, nf - 1) * g, cq = sortedUniform(Math.max(nf, 0), r);
      for (i = 0; i < nf; i++) d.smp.push(snapT(w[0] + i * g + Rq * cq[i]));
      return d;
    }
    function fresh(animate) {
      var msgs = feasibility();
      bRnd.disabled = msgs.length > 0;
      if (msgs.length) {
        say('<b>No feasible design:</b> ' + msgs.join('; ') + '. MIDDoE would stop with "found no feasible design".', 'bad', true);
        des = null; render(); return;
      }
      say('');
      var nd = randomDesign();
      if (animate && des && des.lev.length === nd.lev.length && des.sw.length === nd.sw.length && des.smp.length === nd.smp.length) {
        var from = des.lev.concat(des.sw, des.smp), to = nd.lev.concat(nd.sw, nd.smp), L = nd.lev.length, Sw = nd.sw.length;
        anim(from, to, 600, function (v) { des = { lev: v.slice(0, L), sw: v.slice(L, L + Sw), smp: v.slice(L + Sw) }; render(); }, function () { des = nd; render(); });
      } else { anim.cancel(); des = nd; render(); }
    }
    // clamp a move and name the rule that held it
    function holdLevel(i, want) {
      var a = U.min, b = U.max, rule = null;
      if (cfg.cst === 'inc') {
        if (i > 0) a = Math.max(a, des.lev[i - 1] + cfg.offl);
        if (i < des.lev.length - 1) b = Math.min(b, des.lev[i + 1] - cfg.offl);
      } else if (cfg.cst === 'dec') {
        if (i > 0) b = Math.min(b, des.lev[i - 1] - cfg.offl);
        if (i < des.lev.length - 1) a = Math.max(a, des.lev[i + 1] + cfg.offl);
      }
      var v = clamp(want, a, b);
      if (Math.abs(v - want) > 1e-6) {
        rule = (v <= U.min + 1e-9 || v >= U.max - 1e-9) ? "the input range <code>min</code>–<code>max</code>"
          : "<code>const = '" + cfg.cst + "'</code>: consecutive levels differ by at least <code>offl</code> = " + cfg.offl.toFixed(1) + ' K';
      }
      return [v, rule];
    }
    function holdSwitch(i, want) {
      var a = lo(), b = hi();
      if (i > 0) a = Math.max(a, des.sw[i - 1] + cfg.offt);
      if (i < des.sw.length - 1) b = Math.min(b, des.sw[i + 1] - cfg.offt);
      var v = clamp(want, a, b), rule = null;
      if (Math.abs(v - want) > 1e-6) rule = (v <= lo() + 1e-9 || v >= hi() - 1e-9) ? 'the dead time <code>t_d</code> = ' + cfg.td.toFixed(1) + ' h'
        : '<code>offt</code> = ' + cfg.offt.toFixed(1) + ' h between switching times';
      return [v, rule];
    }
    function holdSample(i, want) {
      var g = gapS(), others = des.smp.filter(function (u, j) { return j !== i; }).concat(forcedList()), a = lo(), b = hi();
      var okp = function (t) { return t >= a - 1e-9 && t <= b + 1e-9 && others.every(function (u) { return Math.abs(u - t) >= g - 1e-9; }); };
      var c = clamp(want, a, b);
      if (okp(c)) return [c, Math.abs(c - want) > 1e-6 ? 'the dead time <code>t_d</code> = ' + cfg.td.toFixed(1) + ' h' : null];
      var cands = [a, b]; others.forEach(function (u) { cands.push(u - g, u + g); });
      var best = des.smp[i], bd = Infinity;
      cands.forEach(function (t) { if (okp(t) && Math.abs(t - want) < bd) { bd = Math.abs(t - want); best = t; } });
      return [best, 'the sampling gap max(<code>offt</code>, <code>t_r</code>) = ' + g.toFixed(1) + ' h'];
    }
    var lvH = [], swH = [], smH = [], fH = [];
    function ensure(arr, n, mk) {
      while (arr.length > n) { var e = arr.pop(); e.parentNode.removeChild(e); }
      while (arr.length < n) arr.push(mk(arr.length));
    }
    function nodesOf() {
      return { ts: [0].concat(des.sw, [TF]), ls: des.lev.concat([des.lev[des.lev.length - 1]]) };
    }
    function levelX(j, P) { return cfg.cvp === 'CPF' ? (P.ts[j] + P.ts[j + 1]) / 2 : P.ts[j]; }
    function render() {
      clear(dz);
      if (cfg.td > 0) [[0, cfg.td], [TF - cfg.td, TF]].forEach(function (zz) {
        el('rect', { x: x(zz[0]), y: top1 - 10, width: x(zz[1]) - x(zz[0]), height: sy + 16 - top1, 'class': 'mdw-dead' }, dz);
      });
      if (cfg.td > 0.35) txt(el('text', { x: x(cfg.td / 2), y: top1 - 14, 'text-anchor': 'middle', 'class': 'mdw-tick' }, dz), 't_d');
      set(bandU, { x: x(0), width: x(TF) - x(0), y: y(U.max), height: y(U.min) - y(U.max) });
      clear(swLines); clear(gapMarks); clear(sGaps);
      if (!des) {
        prof.setAttribute('d', '');
        ensure(lvH, 0); ensure(swH, 0); ensure(smH, 0); ensure(fH, 0);
        chip.innerHTML = '<b>No feasible design</b> with these settings.';
        writeCode(); return;
      }
      var P = nodesOf(), pts = [];
      if (cfg.cvp === 'CPF') for (var i = 0; i < P.ts.length - 1; i++) { pts.push([x(P.ts[i]), y(P.ls[i])]); pts.push([x(P.ts[i + 1]), y(P.ls[i])]); }
      else for (i = 0; i < P.ts.length; i++) pts.push([x(P.ts[i]), y(P.ls[i])]);
      prof.setAttribute('d', pathD(pts));
      des.sw.forEach(function (t) { el('line', { x1: x(t), x2: x(t), y1: top1, y2: y(U.min - 0.6), 'class': 'mdw-swline' }, swLines); });
      for (i = 1; i < des.sw.length; i++) {
        var a = des.sw[i - 1], b = des.sw[i];
        if (b - a <= cfg.offt * 1.3 + 1e-9) {
          var yy = top1 + 8;
          el('path', { d: 'M' + x(a) + ',' + (yy + 5) + 'V' + yy + 'H' + x(b) + 'V' + (yy + 5), 'class': 'mdw-brk' + (b - a <= cfg.offt + 1e-6 ? ' mdw-tight' : '') }, gapMarks);
        }
      }
      var all = des.smp.concat(forcedList()).sort(function (p, q) { return p - q; }), g = gapS();
      for (i = 1; i < all.length; i++) if (all[i] - all[i - 1] <= g + 1e-6)
        el('path', { d: 'M' + x(all[i - 1]) + ',' + (sy + 12) + 'V' + (sy + 16) + 'H' + x(all[i]) + 'V' + (sy + 12), 'class': 'mdw-brk mdw-tight' }, sGaps);
      ensure(lvH, des.lev.length, function (j) { return handle(layer, 'L' + j, 'level ' + (j + 1), 'bar'); });
      des.lev.forEach(function (l, j) { lvH[j].at(x(levelX(j, P)), y(l)); });
      ensure(swH, des.sw.length, function (j) { return handle(layer, 'S' + j, 'switching time ' + (j + 1), 'diamond'); });
      des.sw.forEach(function (t, j) { swH[j].at(x(t), top1); });
      ensure(smH, des.smp.length, function (j) { return handle(sLayer, 'P' + j, 'sample ' + (j + 1)); });
      des.smp.forEach(function (t, j) { smH[j].at(x(t), sy); });
      ensure(fH, forcedList().length, function () { return el('rect', { width: 11, height: 11, x: -5.5, y: -5.5, rx: 2, 'class': 'mdw-forced' }, sLayer); });
      forcedList().forEach(function (t, j) { fH[j].setAttribute('transform', 'translate(' + x(t).toFixed(1) + ',' + sy + ')'); });
      var nl = des.lev.length, ns = des.sw.length, nsmp = des.smp.length;
      chip.innerHTML = '<span class="mdw-chip-n">' + (1 + nl + ns + nsmp) + '</span> decision variables for the optimiser: ' +
        '1 <code>tii</code> + ' + nl + ' levels + ' + ns + ' switching times + ' + nsmp + ' sampling times' +
        (cfg.forced ? ' (forced samples are fixed)' : '') + (cfg.cvp === 'LPF' ? '. With LPF the last segment is flat.' : '.');
      writeCode();
    }
    function writeCode() {
      var q = function (s) { return '<span class="mdw-s">' + s + '</span>'; }, n = function (v) { return '<span class="mdw-n">' + v + '</span>'; };
      var html =
        'system = {\n' +
        '  ' + q("'t_s'") + ': [' + n(0) + ', ' + n(TF) + '], ' + q("'t_r'") + ': ' + n(TR) + ', ' + q("'t_d'") + ': ' + n(cfg.td.toFixed(1)) + ',\n' +
        '  ' + q("'tvi'") + ': {' + q("'u1'") + ': {\n' +
        '      ' + q("'min'") + ': ' + n(U.min) + ', ' + q("'max'") + ': ' + n(U.max) + ',\n' +
        '      ' + q("'stps'") + ': ' + n(cfg.stps) + ', ' + q("'cvp'") + ': ' + q("'" + cfg.cvp + "'") + ',\n' +
        '      ' + q("'const'") + ': ' + q("'" + cfg.cst + "'") + ',\n' +
        '      ' + q("'offt'") + ': ' + n(cfg.offt.toFixed(1)) + ', ' + q("'offl'") + ': ' + n(cfg.offl.toFixed(1)) + '}},\n' +
        '  ' + q("'tii'") + ': {' + q("'y10'") + ': {' + q("'min'") + ': ' + n(0.3) + ', ' + q("'max'") + ': ' + n(1) + '}},\n' +
        '  ' + q("'tvo'") + ': {' + q("'y1'") + ': {\n' +
        '      ' + q("'meas'") + ': ' + n('True') + ', ' + q("'unc'") + ': ' + n(0.01) + ', ' + q("'init'") + ': ' + n(0) + ',\n' +
        '      ' + q("'sp'") + ': ' + n(cfg.sp) + ', ' + q("'offt'") + ': ' + n(cfg.sofft.toFixed(1)) + ',\n' +
        '      ' + q("'samp_s'") + ': ' + n(1) + ', ' + q("'samp_f'") + ': ' + (cfg.forced ? '[' + n(0) + ', ' + n(TF) + ']' : '[]') + '}},\n' +
        '  ' + q("'tio'") + ': {},\n}';
      if (code.innerHTML !== html) code.innerHTML = html;
    }
    function label(id) {
      var kind = id[0], j = +id.slice(1);
      if (kind === 'L') return 'level ' + (j + 1) + ': ' + des.lev[j].toFixed(2) + ' K';
      if (kind === 'S') return 'switch ' + (j + 1) + ': ' + des.sw[j].toFixed(1) + ' h';
      return 'sample: ' + des.smp[j].toFixed(1) + ' h';
    }
    function where(id) {
      var kind = id[0], j = +id.slice(1);
      if (kind === 'L') return [x(levelX(j, nodesOf())), y(des.lev[j])];
      if (kind === 'S') return [x(des.sw[j]), top1];
      return [x(des.smp[j]), sy];
    }
    function move(id, want) {
      var kind = id[0], j = +id.slice(1), res;
      if (kind === 'L') { res = holdLevel(j, want); des.lev[j] = res[0]; }
      else if (kind === 'S') { res = holdSwitch(j, want); des.sw[j] = res[0]; }
      else { res = holdSample(j, want); des.smp[j] = res[0]; }
      render();
      if (res[1]) say('Held by ' + res[1] + '.', 'warn');
      var p = where(id); bub.show(p[0], p[1], label(id), kind === 'S');
    }
    interact(svg, {
      start: function () { anim.cancel(); },
      drag: function (id, p) { if (des) move(id, id[0] === 'L' ? y.inv(p.y) : x.inv(p.x)); },
      drop: function (id) {
        if (!des) return;
        var kind = id[0], j = +id.slice(1);
        if (kind === 'S') { var s = snapT(des.sw[j]); if (holdSwitch(j, s)[1] === null) des.sw[j] = s; }
        if (kind === 'P') { var t = snapT(des.smp[j]); if (holdSample(j, t)[1] === null) des.smp[j] = t; }
        render(); bub.hide();
      },
      key: function (id, d, big) {
        if (!des) return;
        var kind = id[0], j = +id.slice(1);
        if (kind === 'L') move(id, des.lev[j] + d * (big ? 1 : 0.1));
        else if (kind === 'S') move(id, snapT(des.sw[j] + d * (big ? 1 : TR)));
        else move(id, snapT(des.smp[j] + d * (big ? 1 : TR)));
      },
      focus: function (id) { if (des) { var p = where(id); bub.show(p[0], p[1], label(id), id[0] === 'S'); } },
      blur: function () { bub.hide(); }
    });
    fresh();
  }


  // ======================================================================= 6. package map
  function flowWidget(root) {
    var D = [['system', 'the experiment: inputs, outputs, time, σ'], ['models', 'the candidate models, parameters, bounds'],
             ['insilicos', 'the virtual lab: true model, noise, preliminary runs'], ['iden_opt', 'fitting and uncertainty options'],
             ['des_opt', 'design criterion and optimiser'], ['gsa', 'sensitivity-analysis options']];
    var F = [
      { n: 'sensa', call: 'sensa(gsa, models, system)', what: 'Which parameters influence the outputs at all (Sobol indices), before any data.', r: ['gsa', 'models', 'system'], w: [] },
      { n: 'expera', call: 'expera(system, models, insilicos, design, expr=k)', what: 'Runs experiment k in the virtual lab and adds it to the data file.', r: ['system', 'models', 'insilicos'], w: ['data.xlsx', 'data_plots/'] },
      { n: 'parmest', call: 'resultpr = parmest(system, models, iden_opt)', what: 'Fits every candidate model to all the data so far.', r: ['system', 'models', 'iden_opt'], w: [], i: ['data.xlsx'] },
      { n: 'uncert', call: 'unc = uncert(resultpr, system, models, iden_opt)', what: 'Confidence intervals, t-values, correlations, model probabilities P.', r: ['system', 'models', 'iden_opt'], w: [], i: ['data.xlsx'] },
      { n: 'estima', call: "estima(unc['results'], system, models, iden_opt, k)", what: 'Ranks the parameters and keeps the subset the data can support.', r: ['system', 'models', 'iden_opt'], w: ['estimability/'] },
      { n: 'save_rounds', call: "save_rounds(k, unc['results'], label, round_data, …)", what: 'Stores the round; draws the fit and confidence plots.', r: ['system', 'models', 'iden_opt'], w: ['modelling/ · confidence/'] },
      { n: 'mbdoe_pp · _md', call: 'design = mbdoe_pp(des_opt, system, models, round=k)', what: 'Designs the most informative next experiment (precision or discrimination).', r: ['des_opt', 'system', 'models'], w: ['design/'] },
      { n: 'validation', call: 'validation(system, models, iden_opt, round_data)', what: 'Leave-one-experiment-out cross-validation.', r: ['system', 'models', 'iden_opt'], w: ['validation/'], i: ['data.xlsx'] },
      { n: 'save_to_jac', call: "save_to_jac(round_data, purpose='iden')", what: 'Saves every round in one file; reload with load_from_jac().', r: [], w: ['iden_results.jac'] },
      { n: 'run_postprocessing', call: "run_postprocessing(round_data, ['M'], rounds)", what: 'The final report: plots and Excel across the rounds.', r: [], w: ['post_processing/'] }
    ];
    var FILES = ['data.xlsx', 'data_plots/', 'estimability/', 'modelling/ · confidence/', 'design/', 'validation/', 'iden_results.jac', 'post_processing/'];
    var W = 780, H = 372, top = 22, xD = 18, wD = 116, xF = 290, wF = 168, xO = 600, wO = 178, hN = 26;
    var yOf = function (i, n) { return top + i * (H - top - 20 - hN) / (n - 1); };
    var scroll = h('div', { 'class': 'mdw-scroll' }, root);
    var svg = svgBox(scroll, W, H, 'Which function reads which dictionary and writes which file');
    svg.classList.add('mdw-flow');
    [['Dictionaries', xD], ['Functions, in workflow order', xF], ['Files written', xO]].forEach(function (c) {
      txt(el('text', { x: c[1], y: 10, 'class': 'mdw-colhead' }, svg), c[0]);
    });
    var edges = el('g', null, svg), nodesG = el('g', null, svg), nodes = {}, E = [];
    function node(key, label, x, y, w, kind) {
      var g = el('g', { 'class': 'mdw-fnode mdw-' + kind, tabindex: 0, role: 'button', 'aria-label': label,
                        transform: 'translate(' + x + ',' + y.toFixed(1) + ')' }, nodesG);
      el('rect', { width: w, height: hN, rx: 8 }, g);
      txt(el('text', { x: 10, y: 17 }, g), label);
      nodes[key] = { g: g, x: x, y: y, w: w };
      return g;
    }
    D.forEach(function (d, i) { node('d:' + d[0], d[0], xD, yOf(i, D.length), wD, 'dict'); });
    F.forEach(function (f, i) {
      var g = node('f:' + f.n, f.n, xF, yOf(i, F.length), wF, 'fn');
      txt(el('text', { x: -8, y: 17, 'text-anchor': 'end', 'class': 'mdw-fnum' }, g), String(i + 1));
    });
    FILES.forEach(function (o, i) { node('o:' + o, o, xO, yOf(i, FILES.length), wO, 'file'); });
    function link(a, b, cls) {
      var A = nodes[a], B = nodes[b], x1 = A.x + A.w, y1 = A.y + hN / 2, x2 = B.x, y2 = B.y + hN / 2, m = (x1 + x2) / 2;
      var p = el('path', { d: 'M' + x1 + ',' + y1.toFixed(1) + ' C' + m + ',' + y1.toFixed(1) + ' ' + m + ',' + y2.toFixed(1) + ' ' + x2 + ',' + y2.toFixed(1),
                           'class': 'mdw-edge ' + cls }, edges);
      E.push({ p: p, a: a, b: b });
    }
    F.forEach(function (f) {
      f.r.forEach(function (d) { link('d:' + d, 'f:' + f.n, 'mdw-in'); });
      f.w.forEach(function (o) { link('f:' + f.n, 'o:' + o, 'mdw-out'); });
      (f.i || []).forEach(function (o) { link('f:' + f.n, 'o:' + o, 'mdw-out mdw-rev'); });
    });
    var panel = h('div', { 'class': 'mdw-fpanel', 'aria-live': 'polite' }, root);
    var idle = '<span class="mdw-mute">Point at (or tab to) a dictionary, a function or a file to see its connections, ' +
               'or press ▶ to walk through a study in order.</span>';
    panel.innerHTML = idle;
    function focus(key) {
      var on = {}; on[key] = 1;
      E.forEach(function (e) { var hit = e.a === key || e.b === key; e.p.classList.toggle('mdw-hot', hit); if (hit) { on[e.a] = 1; on[e.b] = 1; } });
      Object.keys(nodes).forEach(function (k) { nodes[k].g.classList.toggle('mdw-dimmed', !on[k]); nodes[k].g.classList.toggle('mdw-sel', k === key); });
      svg.classList.add('mdw-focus');
      var kind = key.slice(0, 1), name = key.slice(2), html;
      var codes = function (arr) { return arr.map(function (x) { return '<code>' + x.n + '</code>'; }).join(', '); };
      if (kind === 'f') {
        var f = F.filter(function (x) { return x.n === name; })[0];
        html = '<code>' + f.call + '</code><div>' + f.what + '</div>';
      } else if (kind === 'd') {
        var d = D.filter(function (x) { return x[0] === name; })[0];
        html = '<b><code>' + name + '</code></b>: ' + d[1] + '.<div>Read by ' + codes(F.filter(function (x) { return x.r.indexOf(name) >= 0; })) + '.</div>';
      } else {
        var rd = F.filter(function (x) { return (x.i || []).indexOf(name) >= 0; });
        html = '<b><code>' + name + '</code></b><div>Written by ' + codes(F.filter(function (x) { return x.w.indexOf(name) >= 0; })) +
               (rd.length ? '; read by ' + codes(rd) : '') + '.</div>';
      }
      panel.innerHTML = html;
    }
    function unfocus() {
      E.forEach(function (e) { e.p.classList.remove('mdw-hot'); });
      Object.keys(nodes).forEach(function (k) { nodes[k].g.classList.remove('mdw-dimmed', 'mdw-sel'); });
      svg.classList.remove('mdw-focus'); panel.innerHTML = idle;
    }
    Object.keys(nodes).forEach(function (k) {
      var g = nodes[k].g;
      g.addEventListener('pointerenter', function () { stop(); focus(k); });
      g.addEventListener('focus', function () { stop(); focus(k); });
      g.addEventListener('click', function () { stop(); focus(k); });
      g.addEventListener('pointerleave', function () { if (timer === null) unfocus(); });
      g.addEventListener('blur', function () { if (timer === null) unfocus(); });
    });
    var ctl = bar(root), timer = null, step = 0;
    var playB = button(ctl, '▶&nbsp; Walk through a study', function () { if (timer !== null) { stop(); unfocus(); } else { step = 0; tick(); } }, 'mdw-primary mdw-fixed');
    h('span', { 'class': 'mdw-hint' }, ctl, 'Blue: reads a dictionary. Orange: writes (or reads) a file.');
    function tick() {
      if (step >= F.length) { stop(); unfocus(); return; }
      playB.innerHTML = '■&nbsp; Stop';
      focus('f:' + F[step].n); step += 1;
      timer = setTimeout(tick, 2000);
    }
    function stop() { if (timer !== null) clearTimeout(timer); timer = null; playB.innerHTML = '▶&nbsp; Walk through a study'; }
  }

  // ======================================================================= 7. quickstart results
  function quickstartWidget(root) {
    var P = [{ n: 'k_ref', est: [0.3099, 0.3074], ci: [0.0146, 0.00652], t: [44.0, 95.8], f: function (v) { return v.toPrecision(3); } },
             { n: 'Ea', est: [57730, 54270], ci: [5800, 2280], t: [20.6, 48.4], f: function (v) { return Math.round(v).toLocaleString('en'); } }];
    var tref = 2.0;
    h('p', { 'class': 'mdw-lead' }, root, 'Each bar is a 95 % confidence interval, as ± % of its estimate. ' +
      'Switch the round, or press ▶, to watch the designed experiment shrink them.');
    var svg = svgBox(root, 640, 150, 'Confidence intervals of k_ref and Ea after each round');
    var x = scale(-12, 12, 130, 470);
    el('line', { x1: x(0), x2: x(0), y1: 14, y2: 132, 'class': 'mdw-zero' }, svg);
    [-10, -5, 5, 10].forEach(function (v) {
      el('line', { x1: x(v), x2: x(v), y1: 14, y2: 128, 'class': 'mdw-grid' }, svg);
      txt(el('text', { x: x(v), y: 146, 'text-anchor': 'middle', 'class': 'mdw-tick' }, svg), (v > 0 ? '+' : '') + v + ' %');
    });
    txt(el('text', { x: 520, y: 10, 'class': 'mdw-colhead' }, svg), 't-value  (line: t_ref ≈ 2)');
    var rows = P.map(function (p, i) {
      var y = 46 + i * 56;
      txt(el('text', { x: 6, y: y + 2, 'class': 'mdw-label mdw-mono' }, svg), p.n);
      var val = el('text', { x: 6, y: y + 18, 'class': 'mdw-tick' }, svg);
      var band = el('rect', { y: y - 9, height: 18, rx: 9, 'class': 'mdw-cibar' }, svg);
      el('circle', { cx: x(0), cy: y, r: 4, 'class': 'mdw-true' }, svg);
      var lab = el('text', { x: x(0), y: y - 14, 'text-anchor': 'middle', 'class': 'mdw-label' }, svg);
      el('rect', { x: 520, y: y - 7, width: 110, height: 14, rx: 7, 'class': 'mdw-tbg' }, svg);
      var tb = el('rect', { x: 520, y: y - 7, height: 14, rx: 7, 'class': 'mdw-tbar' }, svg);
      el('line', { x1: 520 + 110 * tref / 100, x2: 520 + 110 * tref / 100, y1: y - 11, y2: y + 11, 'class': 'mdw-axis' }, svg);
      var tl = el('text', { x: 630, y: y + 22, 'text-anchor': 'end', 'class': 'mdw-tick' }, svg);
      return { val: val, band: band, lab: lab, tb: tb, tl: tl, p: p };
    });
    var target = function (j) { return [P[0].ci[j] / P[0].est[j] * 100, P[1].ci[j] / P[1].est[j] * 100, P[0].t[j], P[1].t[j]]; };
    var ctl = bar(root), anim = channel(), now = target(0);
    var note = h('div', { 'class': 'mdw-note mdw-fixnote' }, root);
    function draw(v) {
      rows.forEach(function (r, i) {
        var hw = v[i], t = v[2 + i];
        set(r.band, { x: x(-hw).toFixed(1), width: (x(hw) - x(-hw)).toFixed(1) });
        txt(r.lab, '± ' + hw.toFixed(1) + ' %');
        set(r.tb, { width: (110 * Math.min(100, t) / 100).toFixed(1) }); txt(r.tl, 't = ' + t.toFixed(1));
      });
    }
    function go(j, ms) {
      sg.set(j);
      rows.forEach(function (r) { txt(r.val, r.p.f(r.p.est[j]) + ' ± ' + r.p.f(r.p.ci[j])); });
      anim(now, target(j), ms, function (v) { now = v; draw(v); });
      note.innerHTML = j ? 'One designed experiment <b>halved both intervals</b> and doubled the t-values.' :
        'Both parameters pass the t-test (t &gt; 2), but the intervals are wide, Ea\'s especially.';
    }
    var sg = seg(ctl, [[0, '2 starting'], [1, '+ 1 designed']], 0, function (v) { go(+v, 900); }, 'experiments');
    button(ctl, '▶&nbsp; Replay', function () { go(0, 0); setTimeout(function () { go(1, 1400); }, 500); }, 'mdw-primary');
    draw(now); go(0, 0);
    if (window.IntersectionObserver) {
      var io = new IntersectionObserver(function (es) {
        if (es[0].isIntersecting) { io.disconnect(); setTimeout(function () { go(1, 1400); }, 700); }
      }, { threshold: 0.6 });
      io.observe(root);
    }
  }

  // ======================================================================= 8. data.xlsx
  function datafileWidget(root) {
    var cols = [
      ['MES_X:y1', 'sampling times of <code>y1</code>', 'm'],
      ['MES_Y:y1', 'measured values of <code>y1</code>; the name after the colon is a key of <code>system[\'tvo\']</code>', 'm'],
      ['MES_E:y1', 'σ of each <code>y1</code> value (absolute); it weights the fit', 'm'],
      ['MES_X:y2', 'sampling times of <code>y2</code>: each output has its own', 'm'],
      ['MES_Y:y2', 'measured values of <code>y2</code>', 'm'],
      ['MES_E:y2', 'σ of each <code>y2</code> value', 'm'],
      ['X:all', 'the time grid, step <code>system[\'t_r\']</code>, on which the inputs are tabulated', 'g'],
      ['y10', 'a time-invariant input (<code>tii</code>): the same value on every row', 'g'],
      ['u1', 'a time-variant input (<code>tvi</code>), its value at each grid time', 'g']];
    var ts = [0.5, 2.3, 4.1, 5.9, 7.7, 9.5], rows = 7, sheet = 1;
    h('p', { 'class': 'mdw-lead' }, root, 'One sheet per experiment. Point at a column header to see what it holds.');
    var tabs = h('div', { 'class': 'mdw-sheets' }, root);
    var wrapT = h('div', { 'class': 'mdw-scroll' }, root);
    var tbl = h('table', { 'class': 'mdw-xl' }, wrapT);
    var cap = h('div', { 'class': 'mdw-fpanel', 'aria-live': 'polite' }, root);
    var capIdle = '<span class="mdw-mute">Measurements (left, blue) have their own number of rows; ' +
                  'the time grid and the inputs (right, green) cover the whole run.</span>';
    function data(s) {
      var y10 = [1.0, 1.5, 2.0][s - 1], k = [0.30, 0.55, 0.42][s - 1], r = rng(11 + s), out = [];
      for (var i = 0; i < rows; i++) {
        var row = [];
        if (i < ts.length) {
          var a = y10 * Math.exp(-k * ts[i]);
          row.push(ts[i].toFixed(1), (a + 0.02 * r.n()).toFixed(3), '0.02', ts[i].toFixed(1), (y10 - a + 0.02 * r.n()).toFixed(3), '0.02');
        } else row.push('', '', '', '', '', '');
        row.push((i * 0.05).toFixed(2), y10.toFixed(1), (s === 3 && i >= 3 ? 343.15 : s === 2 ? 333.15 : 323.15).toFixed(2));
        out.push(row);
      }
      return out;
    }
    function render() {
      tbl.innerHTML = '';
      var hr = h('tr', null, h('thead', null, tbl));
      h('th', { 'class': 'mdw-rn' }, hr, '');
      cols.forEach(function (c, j) {
        var th = h('th', { tabindex: 0, 'class': 'mdw-' + c[2], 'data-c': j }, hr, c[0]);
        var on = function () { hl(j); }, off = function () { hl(-1); };
        th.addEventListener('pointerenter', on); th.addEventListener('focus', on); th.addEventListener('click', on);
        th.addEventListener('pointerleave', off); th.addEventListener('blur', off);
      });
      var tb = h('tbody', null, tbl);
      data(sheet).forEach(function (row, i) {
        var tr = h('tr', null, tb); h('td', { 'class': 'mdw-rn' }, tr, String(i + 2));
        row.forEach(function (v, j) { h('td', { 'data-c': j, 'class': 'mdw-' + cols[j][2] }, tr, v); });
      });
      var tr = h('tr', null, tb); h('td', { 'class': 'mdw-rn' }, tr, '');
      cols.forEach(function (c, j) { h('td', { 'data-c': j, 'class': 'mdw-' + c[2] + ' mdw-mute' }, tr, j < 6 ? '' : '⋮'); });
    }
    function hl(j) {
      tbl.querySelectorAll('[data-c]').forEach(function (c) { c.classList.toggle('mdw-col-on', +c.getAttribute('data-c') === j); });
      cap.innerHTML = j < 0 ? capIdle : '<code>' + cols[j][0] + '</code>: ' + cols[j][1] + '.';
    }
    var tabB = [1, 2, 3].map(function (s) {
      var b = h('button', { type: 'button', 'class': 'mdw-sheet' }, tabs, 'sheet ' + s);
      b.addEventListener('click', function () { sheet = s; tabB.forEach(function (x, i) { x.classList.toggle('md-on', i === s - 1); }); render(); hl(-1); });
      return b;
    });
    h('span', { 'class': 'mdw-hint' }, tabs, 'sheet name = experiment number');
    tabB[0].classList.add('md-on'); render(); hl(-1);
  }

  // ======================================================================= 9. reading the residuals
  function residualsWidget(root) {
    var N = 24, p = 2, r0 = rng(7), base = [], i;
    for (i = 0; i < N; i++) base.push(r0.n());
    var mean = base.reduce(function (a, b) { return a + b; }, 0) / N;
    base = base.map(function (v) { return v - mean; });
    var stat = function (v) { return v.reduce(function (a, b) { return a + b * b; }, 0) / (N - p); };
    var scaled = function (v, target) { var s = stat(v); return v.map(function (z) { return z * Math.sqrt(target / s); }); };
    var trend = base.map(function (v, j) { return 2.4 * Math.cos(Math.PI * j / (N - 1)) - 0.2 + 0.45 * v; });
    var S = {
      good: { r: scaled(base, 1.08), msg: 'Residuals scatter around 0, mostly within ±2, with no pattern, and the fit statistic is inside its range: <b>model and σ agree with the data.</b>' },
      model: { r: scaled(trend, 3.6), msg: 'A <b>trend</b> in time: the model misses part of the behaviour. Fix the model or try a rival one; changing σ will not help.' },
      small: { r: scaled(base, 6.2), msg: 'No pattern, but too spread: the σ you gave (<code>unc</code>, <code>MES_E</code>) is <b>smaller than the real error</b>, so the intervals are too optimistic.' },
      large: { r: scaled(base, 0.16), msg: 'Squeezed near 0: σ is <b>larger than the real error</b>. The fit is fine, but the intervals are wider than they need to be.' }
    };
    var lo = 0.499, hi = 1.672;      // chi2(22) 2.5 % and 97.5 % quantiles, divided by 22
    var svg = svgBox(root, 640, 220, 'Weighted residuals over time');
    var x = scale(0, 10, 50, 620), y = scale(-5, 5, 196, 14);
    drawAxes(el('g', null, svg), x, y, { yt: [-4, -2, 0, 2, 4], zero: true, xl: 'time', yl: '(y − ŷ)/σ' });
    el('rect', { x: x(0), width: x(10) - x(0), y: y(2), height: y(-2) - y(2), 'class': 'mdw-range' }, svg);
    var trendL = el('path', { 'class': 'mdw-l2', opacity: 0 }, svg);
    var dots = [];
    for (i = 0; i < N; i++) dots.push(el('circle', { r: 4.5, cx: x(10 * (i + 0.5) / N), cy: y(0), 'class': 'mdw-obs' }, svg));
    var ctl = bar(root), anim = channel(), cur = base.map(function () { return 0; });
    var m = meter(root, 'Fit statistic Σ[(y − ŷ)/σ]² / (N − p) and its 95 % range (marker = 1)');
    var note = h('div', { 'class': 'mdw-note mdw-fixnote' }, root);
    function draw(v) {
      v.forEach(function (r, j) { dots[j].setAttribute('cy', y(clamp(r, -4.9, 4.9)).toFixed(1)); });
      var s = stat(v), ok = s >= lo && s <= hi;
      m(s, 1, 7, 'value <b>' + s.toFixed(2) + '</b> · range ' + lo.toFixed(2) + ' – ' + hi.toFixed(2) + ' · ' +
        (ok ? '<span class="mdw-good">inside</span>' : '<span class="mdw-bad">' + (s > hi ? 'above' : 'below') + '</span>'), ok);
    }
    function go(k) {
      sg.set(k);
      anim(cur, S[k].r, 800, function (v) { cur = v; draw(v); });
      trendL.setAttribute('opacity', k === 'model' ? 0.8 : 0);
      if (k === 'model') trendL.setAttribute('d', pathD(S.model.r.map(function (r, j) { return [x(10 * (j + 0.5) / N), y(r)]; })));
      note.innerHTML = S[k].msg;
    }
    var sg = seg(ctl, [['good', 'good fit'], ['model', 'model error'], ['small', 'σ too small'], ['large', 'σ too large']], 'good', go, 'case');
    draw(cur); go('good');
  }


  // ======================================================================= 10. tutorial animations
  // One looping animation per tutorial (data-kind): it plays while visible, restarts on click and
  // shows its final frame when the reader prefers reduced motion.
  function tutWidget(root) {
    var kind = root.getAttribute('data-kind'), W = 340, H = 210;
    var svg = svgBox(root, W, H, 'Animation: ' + kind);
    svg.classList.add('mdw-tutsvg');
    var ui = h('div', { 'class': 'mdw-tutui' }, root);
    ui.addEventListener('click', function (e) { e.stopPropagation(); });
    var cap = h('div', { 'class': 'mdw-tutcap', 'aria-live': 'off' }, root);
    var ease = function (a) { a = clamp(a, 0, 1); return a < 0.5 ? 4 * a * a * a : 1 - Math.pow(-2 * a + 2, 3) / 2; };
    var seg = function (t, a, b) { return ease((t - a) / (b - a)); };          // 0 -> 1 between a and b
    var say = function (s) { if (cap.textContent !== s) cap.textContent = s; };
    var t0 = null, frame = (KINDS[kind] || KINDS.fit)(svg, W, H, seg, say, ui, function () { t0 = null; if (REDUCED) frame(0.92); else play(); });
    var dur = 9000, id = null, on = false;
    function step(ts) {
      if (t0 === null) t0 = ts;
      frame(((ts - t0) % dur) / dur);
      id = on ? requestAnimationFrame(step) : null;
    }
    function play() { if (REDUCED) { frame(0.92); return; } if (!on) { on = true; id = requestAnimationFrame(step); } }
    function pause() { on = false; if (id !== null) cancelAnimationFrame(id); id = null; }
    root.addEventListener('click', function () { t0 = null; play(); });
    root.title = 'Click to replay';
    frame(REDUCED ? 0.92 : 0);
    if (window.IntersectionObserver) {
      new IntersectionObserver(function (es) { if (es[0].isIntersecting) play(); else pause(); }, { threshold: 0.3 }).observe(root);
    } else play();
  }

  var KINDS = {
    // ---- fit a model to data and shrink the confidence band
    fit: function (svg, W, H, seg, say) {
      var x = scale(0, 10, 34, W - 10), y = scale(0, 5.5, H - 28, 12);
      drawAxes(el('g', null, svg), x, y, { xt: [0, 5, 10], yt: [0, 2.5, 5], xl: 'time [h]', yl: 'biomass' });
      var f = function (p, t) { return p[0] / (1 + Math.exp(-p[1] * (t - p[2]))); };
      var truth = [5, 1.1, 4.5], guess = [3.2, 0.6, 6.2], r = rng(4), ts = [0.5, 1.5, 2.5, 3.5, 4.5, 5.5, 6.5, 7.5, 8.5, 9.5];
      var obs = ts.map(function (t) { return f(truth, t) + 0.18 * r.n(); });
      var band = el('path', { 'class': 'mdw-bandfill' }, svg), line = el('path', { 'class': 'mdw-l1 mdw-thick' }, svg);
      var dots = ts.map(function (t, i) { return el('circle', { cx: x(t), cy: y(obs[i]), r: 4, 'class': 'mdw-obs' }, svg); });
      var lab = el('text', { x: W - 12, y: H - 40, 'text-anchor': 'end', 'class': 'mdw-label' }, svg);
      return function (t) {
        var nIn = Math.floor(clamp(t / 0.3, 0, 1) * ts.length + 1e-9), a = seg(t, 0.33, 0.6), b = seg(t, 0.62, 0.85);
        dots.forEach(function (d, i) { d.setAttribute('opacity', i < nIn ? 1 : 0); });
        var p = guess.map(function (g, i) { return g + (truth[i] - g) * a; }), wid = 0.9 * (1 - 0.8 * b) * (a > 0 ? 1 : 0);
        var up = [], lo = [], cv = [];
        for (var k = 0; k <= 60; k++) { var tt = k / 6, v = f(p, tt), w = wid * (0.4 + 0.6 * Math.exp(-Math.pow(tt - p[2], 2) / 6)); cv.push([x(tt), y(v)]); up.push([x(tt), y(v + w)]); lo.unshift([x(tt), y(v - w)]); }
        line.setAttribute('d', pathD(cv)); band.setAttribute('d', wid > 0 ? pathD(up.concat(lo)) + 'Z' : '');
        txt(lab, t < 0.33 ? '' : t < 0.62 ? 'parmest: fitting…' : 'uncert: ± ' + (12 * (1 - 0.8 * b) + 2).toFixed(0) + ' %');
        say(t < 0.33 ? '1 · in-silico data arrive (expera)' : t < 0.62 ? '2 · the model is fitted (parmest)' : '3 · the confidence band shrinks to the data (uncert)');
      };
    },
    // ---- five recipes on the same data: different settings, different intervals
    recipes: function (svg, W, H, seg, say) {
      var R = [['A', 'relative σ · Fisher · fast', 0.62], ['B', 'relative σ · Fisher · multi-start', 0.55], ['B2', 'relative σ · bootstrap', 0.78],
               ['C', 'absolute σ · Hessian · estimability', 0.42], ['D', 'absolute σ · bootstrap · likelihood', 0.5]];
      var x0 = 150, cx = 255, half = 70, rows = R.map(function (r, i) {
        var yy = 26 + i * 37, g = el('g', { 'class': 'mdw-recipe' }, svg);
        el('rect', { x: 4, y: yy - 15, width: W - 8, height: 32, rx: 9, 'class': 'mdw-recbg' }, g);
        txt(el('text', { x: 14, y: yy + 5, 'class': 'mdw-reckey' }, g), r[0]);
        txt(el('text', { x: 40, y: yy + 4, 'class': 'mdw-tick' }, g), r[1]);
        el('line', { x1: cx, x2: cx, y1: yy - 9, y2: yy + 9, 'class': 'mdw-zero' }, g);
        var bar = el('rect', { y: yy - 5, height: 10, rx: 5, 'class': 'mdw-cibar' }, g);
        el('circle', { cx: cx, cy: yy, r: 3, 'class': 'mdw-true' }, g);
        return { g: g, bar: bar, w: r[2] };
      });
      void x0;
      return function (t) {
        var k = Math.min(4, Math.floor(t * 5.6));
        rows.forEach(function (r, i) {
          var a = seg(t, i * 0.12, i * 0.12 + 0.2), w = half * r.w * (0.15 + 0.85 * a);
          set(r.bar, { x: (cx - w).toFixed(1), width: (2 * w).toFixed(1) });
          r.g.classList.toggle('mdw-on', i === k);
        });
        say('Recipe ' + R[k][0] + ': ' + R[k][1] + ' → its own 95 % interval');
      };
    },
    // ---- four rival models, data decide: P-test before and after the designed experiment
    discrim: function (svg, W, H, seg, say) {
      var x = scale(0, 40, 30, 214), y = scale(0, 1, H - 26, 14);
      drawAxes(el('g', null, svg), x, y, { xt: [0, 20, 40], yt: [0, 1], xl: 'time [h]', yl: 'y' });
      var M = [function (t) { return 1 - Math.exp(-t / 9); }, function (t) { return 1 - Math.exp(-t / 9) + 0.12 * Math.max(0, t - 18) / 22; },
               function (t) { return 0.6 * (1 - Math.exp(-t / 5)); }, function (t) { return t / (t + 9); }];
      var cls = ['mdw-l1', 'mdw-l2', 'mdw-l3', 'mdw-l4'], names = ['MI', 'MII', 'MIII', 'MIV'];
      var P1 = [75.6, 10.9, 0.1, 13.5], P2 = [92.0, 8.0, 0, 0];
      var hi = el('rect', { x: x(24), y: 12, width: x(40) - x(24), height: H - 38, 'class': 'mdw-range mdw-desreg' }, svg);
      var lines = M.map(function (f, i) { var pts = []; for (var k = 0; k <= 40; k++) pts.push([x(k), y(clamp(f(k), 0, 1))]); return el('path', { d: pathD(pts), 'class': cls[i] }, svg); });
      var r = rng(9), d1 = [3, 7, 11, 15, 19].map(function (t) { return [t, M[0](t) + 0.03 * r.n()]; }), d2 = [26, 30, 34, 38].map(function (t) { return [t, M[0](t) + 0.03 * r.n()]; });
      var dots = d1.concat(d2).map(function (p) { return el('circle', { cx: x(p[0]), cy: y(p[1]), r: 3.6, 'class': 'mdw-obs' }, svg); });
      var bars = names.map(function (n, i) {
        var yy = 34 + i * 36;
        txt(el('text', { x: 232, y: yy + 4, 'class': 'mdw-tick mdw-mono' }, svg), n);
        el('rect', { x: 268, y: yy - 6, width: 64, height: 12, rx: 6, 'class': 'mdw-tbg' }, svg);
        var b = el('rect', { x: 268, y: yy - 6, height: 12, rx: 6, 'class': 'mdw-pbar ' + cls[i].replace('mdw-l', 'mdw-c') }, svg);
        var v = el('text', { x: 332, y: yy + 20, 'text-anchor': 'end', 'class': 'mdw-tick' }, svg);
        return { b: b, v: v };
      });
      txt(el('text', { x: 232, y: 14, 'class': 'mdw-colhead' }, svg), 'P-test');
      return function (t) {
        var a = seg(t, 0.08, 0.3), b = seg(t, 0.55, 0.8);
        dots.forEach(function (d, i) { d.setAttribute('opacity', i < 5 ? (t > 0.05 + i * 0.03 ? 1 : 0) : (t > 0.5 + (i - 5) * 0.04 ? 1 : 0)); });
        hi.setAttribute('opacity', t > 0.42 ? 1 : 0);
        lines.forEach(function (l, i) { l.setAttribute('opacity', (i === 2 || i === 3) && t > 0.4 ? 0.12 : 1); });
        bars.forEach(function (o, i) { var p = P1[i] * a + (P2[i] - P1[i]) * b; set(o.b, { width: Math.max(0.5, 0.64 * p).toFixed(1) }); txt(o.v, p.toFixed(p < 1 ? 1 : 0) + ' %'); });
        say(t < 0.4 ? '1 · two preliminary runs: all four models fit; P-test ranks them' : t < 0.55 ? '2 · MIII and MIV dropped; mbdoe_md designs where MI and MII diverge' : '3 · the designed experiment decides: MI wins');
      };
    },
    // ---- existing experiments, added one by one: which parameters can the data support?
    calib: function (svg, W, H, seg, say) {
      var rank = [2, 3, 4, 5, 0, 1], kopt = [2, 3, 3, 3], names = ['θ1', 'θ2', 'θ3', 'θ4', 'θ5', 'θ6'];
      txt(el('text', { x: 10, y: 14, 'class': 'mdw-colhead' }, svg), 'experiments');
      var exps = [0, 1, 2, 3].map(function (i) {
        var g = el('g', null, svg);
        el('rect', { x: 10 + i * 34, y: 22, width: 28, height: 36, rx: 6, 'class': 'mdw-expbox' }, g);
        var pts = []; for (var k = 0; k <= 8; k++) pts.push([14 + i * 34 + k * 2.5, 52 - 26 * (1 - Math.exp(-k / (2 + i)))]);
        el('path', { d: pathD(pts), 'class': 'mdw-l1' }, g);
        txt(el('text', { x: 24 + i * 34, y: 72, 'text-anchor': 'middle', 'class': 'mdw-tick' }, g), String(i + 1));
        return g;
      });
      txt(el('text', { x: 160, y: 14, 'class': 'mdw-colhead' }, svg), 'estimability rank');
      var bars = rank.map(function (p, j) {
        var yy = 30 + j * 26, g = el('g', null, svg);
        txt(el('text', { x: 160, y: yy + 4, 'class': 'mdw-tick mdw-mono' }, g), names[p]);
        el('rect', { x: 186, y: yy - 6, width: 96, height: 12, rx: 6, 'class': 'mdw-tbg' }, g);
        var b = el('rect', { x: 186, y: yy - 6, height: 12, rx: 6, 'class': 'mdw-tbar' }, g);
        var st = el('text', { x: 288, y: yy + 4, 'class': 'mdw-tick mdw-state' }, g);
        return { g: g, b: b, st: st, w: 96 * (1 - j * 0.15) };
      });
      var rcc = el('line', { x1: 156, x2: 336, 'class': 'mdw-cut' }, svg);
      txt(el('text', { x: 10, y: 100, 'class': 'mdw-label' }, svg), 'rCC picks how');
      txt(el('text', { x: 10, y: 114, 'class': 'mdw-label' }, svg), 'many to estimate;');
      txt(el('text', { x: 10, y: 128, 'class': 'mdw-label' }, svg), 'the rest stay fixed');
      return function (t) {
        var n = Math.min(4, 1 + Math.floor(t / 0.2)), k = kopt[n - 1], grow = seg(t, 0, 0.12);
        exps.forEach(function (g, i) { g.setAttribute('opacity', i < n ? 1 : 0.15); });
        bars.forEach(function (o, j) {
          set(o.b, { width: (o.w * grow).toFixed(1) });
          var est = j < k; o.g.setAttribute('opacity', est ? 1 : 0.4); txt(o.st, est ? 'estimated' : 'fixed');
        });
        var cy = 30 + (k - 0.5) * 26; set(rcc, { y1: cy, y2: cy });
        say('Round ' + n + ': ' + n + ' experiment' + (n > 1 ? 's' : '') + ' → estimate ' + k + ' of 6 parameters');
      };
    },
    // ---- sensitivity first, then designed experiments shrink the confidence region
    design: function (svg, W, H, seg, say) {
      var S = [0.05, 0.02, 0.55, 0.28, 0.4, 0.33], names = ['θ1', 'θ2', 'θ3', 'θ4', 'θ5', 'θ6'];
      txt(el('text', { x: 10, y: 14, 'class': 'mdw-colhead' }, svg), 'Sobol index');
      var sb = S.map(function (s, i) {
        var xx = 14 + i * 24, g = el('g', null, svg);
        var b = el('rect', { x: xx, width: 16, rx: 4, 'class': 'mdw-sobol' }, g);
        txt(el('text', { x: xx + 8, y: 104, 'text-anchor': 'middle', 'class': 'mdw-tick' }, g), names[i]);
        return { g: g, b: b, s: s };
      });
      txt(el('text', { x: 10, y: 130, 'class': 'mdw-colhead' }, svg), 'designed temperature u1(t)');
      var tx = scale(0, 16, 14, 150), ty = scale(296, 306, 200, 140), lv = [296.5, 298, 300.5, 302, 304.5, 305.8];
      var prof = el('path', { 'class': 'mdw-l2 mdw-thick' }, svg);
      var smp = [1.5, 4, 6.5, 9, 11.5, 14].map(function (tt) { return el('circle', { cx: tx(tt), cy: 200, r: 3.2, 'class': 'mdw-obs' }, svg); });
      txt(el('text', { x: 200, y: 14, 'class': 'mdw-colhead' }, svg), 'joint confidence region');
      var ex = 266, ey = 110;
      el('line', { x1: 196, x2: 336, y1: ey, y2: ey, 'class': 'mdw-grid' }, svg);
      el('line', { x1: ex, x2: ex, y1: 24, y2: 196, 'class': 'mdw-grid' }, svg);
      var ell = el('ellipse', { cx: ex, cy: ey, 'class': 'mdw-ell' }, svg);
      el('circle', { cx: ex, cy: ey, r: 3, 'class': 'mdw-true' }, svg);
      var rl = el('text', { x: 336, y: 204, 'text-anchor': 'end', 'class': 'mdw-label' }, svg);
      return function (t) {
        var a = seg(t, 0, 0.18), fixedOut = t > 0.2;
        sb.forEach(function (o) { var hgt = 80 * o.s * a; set(o.b, { y: (94 - hgt).toFixed(1), height: hgt.toFixed(1) }); o.g.setAttribute('opacity', fixedOut && o.s < 0.1 ? 0.3 : 1); });
        var p = seg(t, 0.22, 0.45), pts = [], n = 6, L = 16 / n;
        for (var i = 0; i < n; i++) { pts.push([tx(i * L), ty(lv[i])]); pts.push([tx((i + 1) * L), ty(lv[i])]); }
        var keep = Math.max(2, Math.round(pts.length * p)); prof.setAttribute('d', pathD(pts.slice(0, keep)));
        smp.forEach(function (c, i) { c.setAttribute('opacity', p > (i + 1) / 7 ? 1 : 0); });
        var rd = clamp(Math.floor((t - 0.45) / 0.12) + 1, 0, 4), sc = [1, 0.62, 0.42, 0.3, 0.22][rd];
        var shrink = seg(t, 0.45, 0.95);
        set(ell, { rx: (62 * (1 - 0.75 * shrink)).toFixed(1), ry: (24 * (1 - 0.55 * shrink)).toFixed(1), transform: 'rotate(-28 ' + ex + ' ' + ey + ')' });
        void sc;
        txt(rl, rd ? 'round ' + rd + ' of 4' : '');
        say(t < 0.2 ? '1 · sensa: which parameters matter at all' : t < 0.45 ? '2 · mbdoe_pp: a rising temperature profile and sampling times' : '3 · each designed round shrinks the confidence region');
      };
    }
  };



  // ----------------------------------------------------------------------- interactive tutorial kinds
  // Same contract as the kinds above, plus `ui` (a row for buttons under the figure) and `replay`.
  var BARCLS = ['mdw-c1', 'mdw-c2', 'mdw-c3', 'mdw-c4'];

  // ---- Sobol indices of the parameters: pick the output and the temperature
  KINDS.sobol = function (svg, W, H, sg, say, ui, replay) {
    var names = ['kf', 'Ef', 'kfs', 'Efs', 'K', 'ΔH'];
    var ST = {
      '296': { y1: [0.58, 0.02, 0.06, 0.01, 0.36, 0.01], y2: [0.47, 0.02, 0.16, 0.01, 0.41, 0.01], y3: [0.10, 0.01, 0.72, 0.02, 0.21, 0.01] },
      '306': { y1: [0.42, 0.31, 0.05, 0.04, 0.21, 0.11], y2: [0.31, 0.22, 0.14, 0.19, 0.26, 0.16], y3: [0.08, 0.05, 0.41, 0.46, 0.10, 0.06] }
    };
    var st = { y: 'y3', T: '296' };
    var x0 = 44, bw = 38, y = scale(0, 1, H - 30, 18);
    drawAxes(el('g', null, svg), scale(0, 6, x0, x0 + 6 * 48), y, { xt: [], yt: [0, 0.5, 1], yl: 'ST' });
    var cut = el('line', { x1: x0, x2: W - 6, y1: y(0.05), y2: y(0.05), 'class': 'mdw-cut' }, svg);
    txt(el('text', { x: W - 6, y: 26, 'text-anchor': 'end', 'class': 'mdw-tick' }, svg), 'dashed: ST = 0.05');
    var r = rng(3), bars = names.map(function (n, i) {
      var xx = x0 + 6 + i * 48, g = el('g', null, svg);
      var b = el('rect', { x: xx, width: bw, rx: 4, 'class': 'mdw-sobol' }, g);
      txt(el('text', { x: xx + bw / 2, y: H - 14, 'text-anchor': 'middle', 'class': 'mdw-tick mdw-mono' }, g), n);
      var v = el('text', { x: xx + bw / 2, 'text-anchor': 'middle', 'class': 'mdw-tick' }, g);
      return { g: g, b: b, v: v, jit: [r.n(), r.n(), r.n(), r.n()] };
    });
    var nl = el('text', { x: W - 6, y: 12, 'text-anchor': 'end', 'class': 'mdw-label' }, svg);
    void cut;
    seg(ui, [['y1', 'SM'], ['y2', 'product'], ['y3', 'impurity']], st.y, function (v) { st.y = v; replay(); }, 'output');
    seg(ui, [['296', '296 K'], ['306', '306 K']], st.T, function (v) { st.T = v; replay(); }, 'T');
    return function (t) {
      var a = sg(t, 0, 0.18), k = Math.min(3, Math.floor(t / 0.16)), noise = [0.18, 0.09, 0.04, 0.01][k], N = [32, 128, 512, 2048][k];
      var vals = ST[st.T][st.y], fade = t > 0.7;
      bars.forEach(function (o, i) {
        var v = clamp(vals[i] + noise * o.jit[k] * (vals[i] + 0.05), 0, 1) * a, top = y(v);
        set(o.b, { y: top.toFixed(1), height: (y(0) - top).toFixed(1) });
        set(o.v, { y: (top - 4).toFixed(1) }); txt(o.v, a > 0.5 ? v.toFixed(2) : '');
        o.g.setAttribute('opacity', fade && vals[i] < 0.05 ? 0.3 : 1);
      });
      txt(nl, 'Sobol sample N = ' + N);
      say(t < 0.66 ? 'More samples, steadier indices: ' + (st.y === 'y3' ? 'impurity' : st.y === 'y2' ? 'product' : 'starting material') + ' at ' + st.T + ' K'
        : st.T === '296' ? 'At the reference temperature the energies barely matter: fix them' : 'At 306 K the energies matter: vary the temperature to estimate them');
    };
  };

  // ---- Sobol indices of the inputs along the batch
  KINDS.sobolin = function (svg, W, H, sg, say, ui, replay) {
    var st = { y: 'y3', w: 'wide' };
    var x = scale(0, 16, 34, W - 70), y = scale(0, 1, H - 28, 14);
    drawAxes(el('g', null, svg), x, y, { xt: [0, 8, 16], yt: [0, 0.5, 1], xl: 'time [h]', yl: 'ST' });
    var F = {
      wide: { y2: [function (t) { return 0.15 + 0.1 * Math.exp(-t / 3); }, function (t) { return 0.55 - 0.1 * Math.exp(-t / 3); }, function (t) { return 0.3; }],
              y3: [function (t) { return 0.2 + 0.35 * (1 - Math.exp(-t / 5)); }, function (t) { return 0.45 - 0.15 * (1 - Math.exp(-t / 5)); }, function (t) { return 0.2; }] },
      narrow: { y2: [function (t) { return 0.55 + 0.2 * (1 - Math.exp(-t / 4)); }, function (t) { return 0.2 - 0.08 * (1 - Math.exp(-t / 4)); }, function (t) { return 0.12; }],
                y3: [function (t) { return 0.7 + 0.2 * (1 - Math.exp(-t / 4)); }, function (t) { return 0.15 - 0.08 * (1 - Math.exp(-t / 4)); }, function (t) { return 0.06; }] }
    };
    var lab = ['T(t)', 'SM₀', 'TMA₀'], cls = ['mdw-l2', 'mdw-l1', 'mdw-l3'];
    var lines = cls.map(function (c) { return el('path', { 'class': c + ' mdw-thick' }, svg); });
    var tags = lab.map(function (s, i) { return txt(el('text', { x: W - 64, 'class': 'mdw-tick' }, svg), s); });
    seg(ui, [['y2', 'product'], ['y3', 'impurity']], st.y, function (v) { st.y = v; replay(); }, 'output');
    seg(ui, [['wide', 'whole window'], ['narrow', '±2 %']], st.w, function (v) { st.w = v; replay(); }, 'inputs');
    return function (t) {
      var p = sg(t, 0.02, 0.6), tend = 16 * p, fs = F[st.w][st.y];
      lines.forEach(function (l, i) {
        var pts = []; for (var k = 0; k <= 64; k++) { var tt = 0.25 + k / 64 * Math.max(0.01, tend - 0.25); pts.push([x(tt), y(fs[i](tt))]); }
        l.setAttribute('d', p > 0 ? pathD(pts) : '');
        set(tags[i], { y: (y(fs[i](16)) + 4).toFixed(1), opacity: p > 0.98 ? 1 : 0 });
      });
      var top = fs.map(function (f) { return f(16); }), i0 = top.indexOf(Math.max.apply(null, top));
      say(t < 0.62 ? 'Sobol indices of the inputs, along the batch' : 'Here ' + lab[i0] + ' matters most: design it, keep the others fixed');
    };
  };

  // ---- estimability: rCC against k, for 1 to 4 batches
  KINDS.estima = function (svg, W, H, sg, say, ui, replay) {
    var st = { n: '2' }, KOPT = { 1: 2, 2: 3, 3: 4, 4: 4 };
    var x = scale(1, 6, 44, 186), y = scale(0, 1, H - 30, 18);
    drawAxes(el('g', null, svg), x, y, { xt: [1, 2, 3, 4, 5, 6], yt: [0, 1], xl: 'parameters estimated k', yl: 'rCC' });
    var line = el('path', { 'class': 'mdw-l1 mdw-thick' }, svg);
    var dots = [1, 2, 3, 4, 5, 6].map(function () { return el('circle', { r: 4, 'class': 'mdw-obs' }, svg); });
    var best = el('circle', { r: 8, 'class': 'mdw-ellref' }, svg);
    var rank = ['Efs', 'kfs', 'K', 'kf', 'ΔH', 'Ef'];
    txt(el('text', { x: 214, y: 14, 'class': 'mdw-colhead' }, svg), 'ranking');
    var rows = rank.map(function (n, j) {
      var yy = 30 + j * 27, g = el('g', null, svg);
      el('rect', { x: 208, y: yy - 10, width: 126, height: 20, rx: 6, 'class': 'mdw-recbg' }, g);
      txt(el('text', { x: 216, y: yy + 4, 'class': 'mdw-tick mdw-mono' }, g), (j + 1) + '  ' + n);
      var s = el('text', { x: 328, y: yy + 4, 'text-anchor': 'end', 'class': 'mdw-tick mdw-state' }, g);
      return { g: g, s: s };
    });
    function rcc(k, n) { var ko = KOPT[n]; return clamp(0.18 + 0.12 * Math.pow(k - ko, 2) / (1 + 0.25 * n) + (k > ko ? 0.06 * (k - ko) : 0), 0, 1); }
    seg(ui, [['1', '1 batch'], ['2', '2'], ['3', '3'], ['4', '4 batches']], st.n, function (v) { st.n = v; replay(); }, 'data');
    return function (t) {
      var n = +st.n, ko = KOPT[n], p = sg(t, 0, 0.45), shown = 1 + Math.floor(p * 5.999);
      var pts = [];
      dots.forEach(function (d, i) { var k = i + 1, v = rcc(k, n); set(d, { cx: x(k), cy: y(v), opacity: k <= shown ? 1 : 0 }); if (k <= shown) pts.push([x(k), y(v)]); });
      line.setAttribute('d', pts.length > 1 ? pathD(pts) : '');
      set(best, { cx: x(ko), cy: y(rcc(ko, n)), opacity: t > 0.5 ? 1 : 0 });
      rows.forEach(function (o, j) { var on = t > 0.5 && j < ko; o.g.setAttribute('opacity', t > 0.5 ? (on ? 1 : 0.4) : 1); txt(o.s, t > 0.5 ? (on ? 'estimate' : 'fix') : ''); });
      say(t < 0.5 ? 'rCC for every subset size k, with ' + n + ' batch' + (n > 1 ? 'es' : '') : 'Smallest rCC at k = ' + ko + ': estimate ' + ko + ', fix ' + (6 - ko));
    };
  };

  // ---- design criteria: the shape each criterion gives the confidence region
  KINDS.criteria = function (svg, W, H, sg, say, ui, replay) {
    var st = { c: 'D' };
    var C = { D: { rx: 30, ry: 9, rot: -30, lv: [0.9, 0.3, 0.75, 0.2, 0.6], txt: 'D: smallest area' },
              A: { rx: 24, ry: 12, rot: -24, lv: [0.8, 0.45, 0.7, 0.3, 0.5], txt: 'A: smallest average variance' },
              E: { rx: 20, ry: 15, rot: -12, lv: [1, 0.2, 0.2, 0.9, 0.4], txt: 'E: shortest longest axis' },
              ME: { rx: 17, ry: 16, rot: 0, lv: [0.6, 0.6, 1, 0.1, 0.8], txt: 'ME: roundest region' } };
    txt(el('text', { x: 12, y: 14, 'class': 'mdw-colhead' }, svg), 'designed feed u2(t)');
    var tx = scale(0, 40, 14, 150), ty = scale(0, 1, 112, 34);
    el('line', { x1: 14, x2: 150, y1: 112, y2: 112, 'class': 'mdw-axis' }, svg);
    var prof = el('path', { 'class': 'mdw-l2 mdw-thick' }, svg);
    var smp = [3, 8, 12, 17, 21, 25, 29, 33, 36, 39].map(function (s) { return el('circle', { cx: tx(s), cy: 140, r: 3, 'class': 'mdw-obs' }, svg); });
    txt(el('text', { x: 14, y: 160, 'class': 'mdw-tick' }, svg), 'sampling times');
    txt(el('text', { x: 196, y: 14, 'class': 'mdw-colhead' }, svg), 'confidence region');
    var ex = 266, ey = 104;
    el('line', { x1: 192, x2: 338, y1: ey, y2: ey, 'class': 'mdw-grid' }, svg);
    el('line', { x1: ex, x2: ex, y1: 24, y2: 186, 'class': 'mdw-grid' }, svg);
    el('ellipse', { cx: ex, cy: ey, rx: 64, ry: 22, transform: 'rotate(-30 ' + ex + ' ' + ey + ')', 'class': 'mdw-ellref' }, svg);
    var ell = el('ellipse', { cx: ex, cy: ey, 'class': 'mdw-ell' }, svg);
    el('circle', { cx: ex, cy: ey, r: 3, 'class': 'mdw-true' }, svg);
    txt(el('text', { x: 338, y: 200, 'text-anchor': 'end', 'class': 'mdw-tick' }, svg), 'dashed: before the design');
    seg(ui, [['D', 'D'], ['A', 'A'], ['E', 'E'], ['ME', 'ME']], st.c, function (v) { st.c = v; replay(); }, 'criterion');
    return function (t) {
      var c = C[st.c], p = sg(t, 0.02, 0.4), q = sg(t, 0.45, 0.8), pts = [], L = 8;
      for (var i = 0; i < 5; i++) { pts.push([tx(i * L), ty(c.lv[i])]); pts.push([tx((i + 1) * L), ty(c.lv[i])]); }
      prof.setAttribute('d', pathD(pts.slice(0, Math.max(2, Math.round(pts.length * p)))));
      smp.forEach(function (s, i) { s.setAttribute('opacity', p > (i + 1) / 11 ? 1 : 0); });
      var rx = 64 + (c.rx - 64) * q, ry = 22 + (c.ry - 22) * q, rot = -30 + (c.rot + 30) * q;
      set(ell, { rx: rx.toFixed(1), ry: ry.toFixed(1), transform: 'rotate(' + rot.toFixed(1) + ' ' + ex + ' ' + ey + ')' });
      say(t < 0.45 ? 'mbdoe_pp (' + st.c + '): choosing the feed and the sampling times' : c.txt + ' after the designed run');
    };
  };

  // ---- ill-conditioned problems: the eigenvalue spectrum of the Fisher matrix
  KINDS.illcond = function (svg, W, H, sg, say, ui, replay) {
    var st = { c: 'SEM' }, prior = [4, 3, 2, 0.6, -0.8, -2];
    var POST = { D: [5.2, 4.3, 3, 1, -0.5, -1.8], ORB: [4.3, 3.4, 2.6, 1.8, 1.2, 0.9], SEM: [4, 3.3, 2.7, 2.1, 1.6, 1.2] };
    var x0 = 46, y = scale(-2.5, 6, H - 30, 18);
    drawAxes(el('g', null, svg), scale(0, 6, x0, x0 + 6 * 44), y, { xt: [], yt: [-2, 0, 2, 4, 6], yl: 'log₁₀ λ' });
    var ghosts = [], bars = [];
    for (var i = 0; i < 6; i++) {
      var xx = x0 + 8 + i * 44;
      ghosts.push(el('rect', { x: xx, width: 28, rx: 4, 'class': 'mdw-tbg' }, svg));
      bars.push(el('rect', { x: xx + 6, width: 16, rx: 4, 'class': 'mdw-sobol' }, svg));
      txt(el('text', { x: xx + 14, y: H - 14, 'text-anchor': 'middle', 'class': 'mdw-tick' }, svg), 'λ' + (i + 1));
    }
    var cn = el('text', { x: W - 8, y: 14, 'text-anchor': 'end', 'class': 'mdw-label' }, svg);
    function rect(r, v) { var a = y(Math.max(v, 0)), b = y(Math.min(v, 0)); set(r, { y: a.toFixed(1), height: Math.max(1, b - a).toFixed(1) }); }
    seg(ui, [['D', 'D'], ['ORB', 'ORB'], ['SEM', 'SEM']], st.c, function (v) { st.c = v; replay(); }, 'criterion');
    return function (t) {
      var q = sg(t, 0.3, 0.75), post = POST[st.c], v = prior.map(function (p, i) { return p + (post[i] - p) * q; });
      prior.forEach(function (p, i) { rect(ghosts[i], p); rect(bars[i], v[i]); });
      var c = Math.max.apply(null, v) - Math.min.apply(null, v);
      txt(cn, 'condition number 10^' + c.toFixed(1));
      say(t < 0.3 ? 'Two isothermal batches: information spans six orders of magnitude' :
        st.c === 'D' ? 'D adds most where there is already plenty' : st.c === 'ORB' ? 'ORB lifts the weakest directions' : 'SEM spreads the information evenly');
    };
  };

  // powers of ten with superscript exponents, for log axes: 3 -> '10³', -1 -> '10⁻¹'
  function pow10(v) { return '10' + String(v).split('').map(function (c) { return '⁰¹²³⁴⁵⁶⁷⁸⁹'.charAt('0123456789'.indexOf(c)) || (c === '-' ? '⁻' : c); }).join(''); }

  // ---- 1.1.0: the run-time log of a design search (des_opt['conv_rep'])
  KINDS.convrep = function (svg, W, H, sg, say, ui, replay) {
    var st = { m: 'k' };
    // illustrative curves over 12 iterations (log10 kappa, log det), the shape of the paper's Figs. 2 and 5
    var K = { D: [5.1, 6.4, 7.2, 7.4, 7.6, 7.7, 7.7, 7.8, 7.8, 7.8, 7.8, 7.8],
              ORB: [5.1, 4.6, 4.1, 3.8, 3.5, 3.4, 3.3, 3.2, 3.2, 3.2, 3.2, 3.2],
              SEM: [5.1, 5.6, 5.2, 5.0, 4.9, 4.9, 4.8, 4.8, 4.8, 4.8, 4.8, 4.8] };
    var L = { D: [37, 52, 60, 64, 66, 67, 68, 68, 68, 68, 68, 68],
              ORB: [37, 48, 55, 60, 62, 63, 64, 64, 64, 64, 64, 64],
              SEM: [37, 44, 50, 53, 55, 56, 56, 57, 57, 57, 57, 57] };
    var x = scale(1, 12, 44, W - 54), ax = el('g', null, svg), y;
    var lines = { D: el('path', { 'class': 'mdw-l1 mdw-thick' }, svg), ORB: el('path', { 'class': 'mdw-l2 mdw-thick' }, svg),
                  SEM: el('path', { 'class': 'mdw-l3 mdw-thick' }, svg) };
    var tags = {}; ['D', 'ORB', 'SEM'].forEach(function (c) { tags[c] = el('text', { 'class': 'mdw-tick' }, svg); txt(tags[c], c); });
    function axes() {
      y = st.m === 'k' ? scale(2, 9, H - 30, 18) : scale(30, 72, H - 30, 18);
      drawAxes(ax, x, y, st.m === 'k' ? { xt: [1, 6, 12], yt: [3, 5, 7, 9], fy: pow10, xl: 'iteration', yl: 'condition number κ' }
                                    : { xt: [1, 6, 12], yt: [40, 55, 70], xl: 'iteration', yl: 'log det FIM' });
    }
    axes();
    seg(ui, [['k', 'κ'], ['l', 'log det']], st.m, function (v) { st.m = v; axes(); replay(); }, 'logged');
    return function (t) {
      var n = 1 + Math.floor(clamp(sg(t, 0.05, 0.8), 0, 1) * 11 + 1e-9), D = st.m === 'k' ? K : L;
      ['D', 'ORB', 'SEM'].forEach(function (c) {
        var p = D[c].slice(0, n).map(function (v, i) { return [x(i + 1), y(v)]; });
        lines[c].setAttribute('d', pathD(p));
        set(tags[c], { x: (p[p.length - 1][0] + 5).toFixed(1), y: (p[p.length - 1][1] + 4).toFixed(1) });
      });
      say(t < 0.8 ? 'conv_rep=True: the FIM of the best design is logged at every iteration'
        : st.m === 'k' ? 'ORB ends best conditioned, D worst' : 'D holds the most information; ORB stays close');
    };
  };

  // ---- 1.1.0: ill-conditioned paper, case study 1 (t-values of Tables 3 and 4, log scale)
  KINDS.sloppy = function (svg, W, H, sg, say, ui, replay) {
    var st = { c: 'ORB', n: '0.5' }, TREF = 2.23;
    var T = { '0.5': { D: [3786, 344, 418, 5.77, 0.65], E: [8441, 149, 178, 5.95, 1.11], ORB: [237, 204, 4.37, 5.27, 3.96], SEM: [132, 177, 8.96, 4.74, 5.16] },
              '5': { D: [6.82, 7.46, 0.86, 1.70, 0.18], E: [13.2, 11.0, 117, 1.15, 0.21], ORB: [12.9, 9.75, 17.1, 1.41, 0.48], SEM: [178, 45.5, 49.4, 2.29, 659] } };
    var x0 = 50, y = scale(-1, 4, H - 30, 20);
    drawAxes(el('g', null, svg), scale(0, 5, x0, x0 + 5 * 54), y, { xt: [], yt: [-1, 0, 1, 2, 3, 4], fy: pow10, yl: 't-value' });
    var ly = y(Math.log10(TREF));
    el('line', { x1: x0, x2: x0 + 270, y1: ly, y2: ly, 'class': 'mdw-zero' }, svg);
    txt(el('text', { x: x0 + 270, y: ly - 4, 'text-anchor': 'end', 'class': 'mdw-tick' }, svg), 't ref 2.23');
    var bars = [0, 1, 2, 3, 4].map(function (i) {
      var xx = x0 + 12 + i * 54;
      txt(el('text', { x: xx + 15, y: H - 14, 'text-anchor': 'middle', 'class': 'mdw-tick' }, svg), 'θ' + (i + 1));
      return el('rect', { x: xx + 5, width: 20, rx: 4, 'class': 'mdw-sobol' }, svg);
    });
    var lab = el('text', { x: W - 8, y: 14, 'text-anchor': 'end', 'class': 'mdw-label' }, svg);
    seg(ui, [['D', 'D'], ['E', 'E'], ['ORB', 'ORB'], ['SEM', 'SEM']], st.c, function (v) { st.c = v; replay(); }, 'criterion');
    seg(ui, [['0.5', '0.5 %'], ['5', '5 %']], st.n, function (v) { st.n = v; replay(); }, 'noise');
    return function (t) {
      var q = sg(t, 0.1, 0.6), v = T[st.n][st.c], ok = 0;
      bars.forEach(function (b, i) {
        var lv = -1 + (Math.log10(v[i]) + 1) * q, a = y(Math.max(lv, -1)), bot = y(-1);
        set(b, { y: a.toFixed(1), height: Math.max(1, bot - a).toFixed(1), opacity: v[i] >= TREF || q < 1 ? 1 : 0.35 });
        if (v[i] >= TREF) ok++;
      });
      txt(lab, q < 1 ? 'one designed experiment…' : ok + ' of 5 significant');
      say(t < 0.6 ? 'mbdoe_pp (' + st.c + '), one experiment, ' + st.n + ' % noise, then the fit'
        : ok === 5 ? st.c + ' estimates all five parameters' : st.c + ' leaves ' + (5 - ok) + ' below the reference t-value (faded)');
    };
  };

  // ---- 1.1.0: ill-conditioned paper, case study 2 (two stages, then estimability; Table 7)
  KINDS.twostage = function (svg, W, H, sg, say, ui, replay) {
    var st = { p: 'ORB+ORB' };
    // per parameter theta3..theta6: 2 = significant, 1 = estimable but not significant, 0 = not estimable
    var R = { 'D+D': [2, 0, 1, 0], 'D+ME': [2, 0, 2, 0], 'ORB+ORB': [2, 2, 2, 0], 'SEM+SEM': [2, 2, 2, 0] };
    txt(el('text', { x: 12, y: 16, 'class': 'mdw-colhead' }, svg), 'stages');
    var stg = [0, 1].map(function (i) {
      var g = el('g', null, svg), yy = 28 + i * 44;
      var r = el('rect', { x: 12, y: yy, width: 112, height: 34, rx: 8, 'class': 'mdw-expbox' }, g);
      var s = el('text', { x: 24, y: yy + 21, 'class': 'mdw-tick' }, g);
      return { r: r, s: s };
    });
    txt(el('text', { x: 12, y: 140, 'class': 'mdw-tick' }, svg), 'design → run → fit');
    txt(el('text', { x: 12, y: 156, 'class': 'mdw-tick' }, svg), '→ estimability');
    txt(el('text', { x: 150, y: 16, 'class': 'mdw-colhead' }, svg), 'parameters after stage 2');
    var chips = [0, 1, 2, 3, 4, 5].map(function (i) {
      var g = el('g', null, svg), xx = 150 + (i % 3) * 62, yy = 32 + Math.floor(i / 3) * 56;
      var r = el('rect', { x: xx, y: yy, width: 54, height: 40, rx: 9, 'class': 'mdw-expbox' }, g);
      txt(el('text', { x: xx + 27, y: yy + 17, 'text-anchor': 'middle', 'class': 'mdw-tick' }, g), 'θ' + (i + 1));
      var s = el('text', { x: xx + 27, y: yy + 32, 'text-anchor': 'middle', 'class': 'mdw-tick mdw-state' }, g);
      return { r: r, s: s };
    });
    var lab = el('text', { x: 150, y: 160, 'class': 'mdw-label' }, svg);
    seg(ui, [['D+D', 'D+D'], ['D+ME', 'D+ME'], ['ORB+ORB', 'ORB+ORB'], ['SEM+SEM', 'SEM+SEM']], st.p, function (v) { st.p = v; replay(); });
    return function (t) {
      var cr = st.p.split('+'), s = t < 0.3 ? 0 : t < 0.6 ? 1 : 2, res = R[st.p], n = 0;
      stg.forEach(function (c, i) { c.r.classList.toggle('mdw-on', s === i); txt(c.s, 'stage ' + (i + 1) + ': ' + cr[i]); });
      chips.forEach(function (c, i) {
        var v = i < 2 ? -1 : (s < 2 ? null : res[i - 2]);
        c.r.classList.toggle('mdw-on', v === 2);
        c.r.setAttribute('opacity', v === -1 ? 0.45 : v === 0 ? 0.55 : 1);
        txt(c.s, v === -1 ? 'fixed' : v === null ? '…' : v === 2 ? 'significant' : v === 1 ? 'not sig.' : 'not est.');
        if (v === 2) n++;
      });
      txt(lab, s < 2 ? '' : n + ' parameters estimated');
      say(s === 0 ? 'θ1, θ2 have no effect (GSA): fixed. Stage 1: ' + cr[0] + '-optimal design'
        : s === 1 ? 'Stage 2: ' + cr[1] + '-optimal design on what the data support'
        : cr[1] === 'ORB' || cr[1] === 'SEM' ? cr[1] + ' lifts θ4 as well: three parameters' : 'Classical pairings stop at θ3 and θ5');
    };
  };

  // ---- the design space: profile types, monotone feeds, fewer samples
  KINDS.profiles = function (svg, W, H, sg, say, ui, replay) {
    var st = { v: 'free' };
    var V = { free: { cvp: 'CPF', lv: [0.9, 0.2, 0.7, 0.35, 0.6], n: 10, f: false, info: 1 },
              ramps: { cvp: 'LPF', lv: [0.9, 0.2, 0.7, 0.35, 0.6], n: 10, f: false, info: 0.93 },
              monotone: { cvp: 'CPF', lv: [0.15, 0.35, 0.55, 0.7, 0.95], n: 10, f: false, info: 0.86 },
              constant: { cvp: 'C', lv: [0.6], n: 10, f: false, info: 0.45 },
              few: { cvp: 'CPF', lv: [0.9, 0.2, 0.7, 0.35, 0.6], n: 5, f: true, info: 0.62 } };
    var tx = scale(0, 40, 34, W - 12), ty = scale(0, 1, 120, 26);
    drawAxes(el('g', null, svg), tx, ty, { xt: [0, 20, 40], yt: [0, 1], yl: 'u1' });
    var prof = el('path', { 'class': 'mdw-l2 mdw-thick' }, svg);
    var smp = []; for (var i = 0; i < 10; i++) smp.push(el('circle', { cy: 150, r: 3.6, 'class': 'mdw-obs' }, svg));
    var forced = el('circle', { cx: tx(40), cy: 150, r: 7, 'class': 'mdw-ellref' }, svg);
    txt(el('text', { x: 34, y: 168, 'class': 'mdw-tick' }, svg), 'samples');
    txt(el('text', { x: 34, y: 192, 'class': 'mdw-tick' }, svg), 'information');
    el('rect', { x: 110, y: 183, width: 180, height: 12, rx: 6, 'class': 'mdw-tbg' }, svg);
    var info = el('rect', { x: 110, y: 183, height: 12, rx: 6, 'class': 'mdw-tbar' }, svg);
    var iv = el('text', { x: W - 6, y: 193, 'text-anchor': 'end', 'class': 'mdw-tick' }, svg);
    seg(ui, [['free', 'free'], ['ramps', 'ramps'], ['monotone', 'monotone'], ['constant', 'constant'], ['few', '5 samples']], st.v, function (v) { st.v = v; replay(); });
    return function (t) {
      var c = V[st.v], p = sg(t, 0.02, 0.45), n = c.lv.length, L = 40 / n, pts = [];
      for (var i = 0; i < n; i++) {
        if (c.cvp === 'LPF') pts.push([tx(i * L), ty(i ? c.lv[i - 1] : c.lv[0])], [tx((i + 1) * L), ty(c.lv[i])]);
        else pts.push([tx(i * L), ty(c.lv[i])], [tx((i + 1) * L), ty(c.lv[i])]);
      }
      prof.setAttribute('d', pathD(pts.slice(0, Math.max(2, Math.round(pts.length * p)))));
      var gap = 40 / (c.n + 0.5);
      smp.forEach(function (s, i) { var on = i < c.n; set(s, { cx: tx(c.f ? 40 - (c.n - 1 - i) * 8 : (i + 0.75) * gap), opacity: on && p > (i + 1) / (c.n + 1) ? 1 : 0 }); });
      forced.setAttribute('opacity', c.f && p > 0.9 ? 1 : 0);
      var q = sg(t, 0.5, 0.75); set(info, { width: (180 * c.info * q).toFixed(1) }); txt(iv, q > 0 ? Math.round(100 * c.info * q) + ' %' : '');
      say(t < 0.5 ? 'The rules in system[’tvi’] and [’tvo’] shape what mbdoe_pp may choose' : 'Information relative to the free design: every rule has a price');
    };
  };

  // ---- Hunter-Reiner: find where two growth laws disagree
  KINDS.hr = function (svg, W, H, sg, say) {
    var x = scale(0, 40, 34, 222), y = scale(0, 6, H - 28, 14);
    drawAxes(el('g', null, svg), x, y, { xt: [0, 20, 40], yt: [0, 3, 6], xl: 'time [h]', yl: 'biomass' });
    var mon = function (t, d) { return d ? 1.2 + 4.2 * (1 - Math.exp(-t / 11)) : 5.5 - 1.2 * (1 - Math.exp(-t / 14)); };
    var con = function (t, d) { return d ? 1.2 + 2.6 * (1 - Math.exp(-t / 15)) : 5.5 - 1.25 * (1 - Math.exp(-t / 14)); };
    var gap = el('path', { 'class': 'mdw-bandfill' }, svg);
    var l1 = el('path', { 'class': 'mdw-l1 mdw-thick' }, svg), l2 = el('path', { 'class': 'mdw-l2 mdw-thick' }, svg);
    txt(el('text', { x: 236, y: 14, 'class': 'mdw-colhead' }, svg), 'P-test');
    var P = [[52, 48], [97, 3]], nm = ['Monod', 'Contois'];
    var bars = nm.map(function (n, i) {
      var yy = 44 + i * 44;
      txt(el('text', { x: 236, y: yy - 8, 'class': 'mdw-tick' }, svg), n);
      el('rect', { x: 236, y: yy - 4, width: 96, height: 12, rx: 6, 'class': 'mdw-tbg' }, svg);
      return { b: el('rect', { x: 236, y: yy - 4, height: 12, rx: 6, 'class': 'mdw-pbar ' + BARCLS[i] }, svg),
               v: el('text', { x: 332, y: yy + 22, 'text-anchor': 'end', 'class': 'mdw-tick' }, svg) };
    });
    return function (t) {
      var d = t > 0.35 ? 1 : 0, a = d ? sg(t, 0.38, 0.65) : 1, A = [], B = [], G1 = [], G2 = [];
      for (var k = 0; k <= 50; k++) {
        var tt = k * 0.8, m = mon(tt, d), c = con(tt, d); c = m + (c - m) * a;
        A.push([x(tt), y(m)]); B.push([x(tt), y(c)]); G1.push([x(tt), y(m)]); G2.unshift([x(tt), y(c)]);
      }
      l1.setAttribute('d', pathD(A)); l2.setAttribute('d', pathD(B)); gap.setAttribute('d', d ? pathD(G1.concat(G2)) + 'Z' : '');
      var b = sg(t, 0.7, 0.9);
      bars.forEach(function (o, i) { var p = P[0][i] + (P[1][i] - P[0][i]) * b; set(o.b, { width: (0.96 * p).toFixed(1) }); txt(o.v, p.toFixed(0) + ' %'); });
      say(t < 0.35 ? '1 · preliminary run: the two laws predict the same biomass' : t < 0.7 ? '2 · mbdoe_md (HR): start with little biomass, where they disagree' : '3 · the designed run decides: Monod');
    };
  };

  // ---- HR versus BFF: difference alone, or difference over uncertainty
  KINDS.bff = function (svg, W, H, sg, say, ui, replay) {
    var st = { c: 'BFF' };
    var x = scale(0, 40, 34, W - 10), y = scale(0, 1, H - 30, 14);
    drawAxes(el('g', null, svg), x, y, { xt: [0, 20, 40], yt: [0, 1], xl: 'time [h]', yl: 'substrate' });
    var m1 = function (t) { return 0.15 + 0.6 * Math.exp(-Math.pow(t - 10, 2) / 40) + 0.1 * t / 40; };
    var m2 = function (t) { return 0.15 + 0.45 * Math.exp(-Math.pow(t - 10, 2) / 40) + 0.35 * Math.pow(t / 40, 2); };
    var s1 = function (t) { return 0.03 + 0.22 * Math.pow(t / 40, 3); };
    var b1 = el('path', { 'class': 'mdw-bandfill' }, svg), b2 = el('path', { 'class': 'mdw-bandfill' }, svg);
    var l1 = el('path', { 'class': 'mdw-l1 mdw-thick' }, svg), l2 = el('path', { 'class': 'mdw-l4 mdw-thick' }, svg);
    var win = el('rect', { y: 14, height: H - 44, rx: 6, 'class': 'mdw-range mdw-desreg' }, svg);
    var wl = el('text', { y: 28, 'text-anchor': 'middle', 'class': 'mdw-label' }, svg);
    seg(ui, [['HR', 'HR'], ['BFF', 'BFF']], st.c, function (v) { st.c = v; replay(); }, 'criterion');
    return function (t) {
      var a = sg(t, 0.02, 0.4), A = [], B = [], U1 = [], L1 = [], U2 = [], L2 = [];
      for (var k = 0; k <= 50; k++) {
        var tt = k * 0.8 * a, s = s1(tt);
        A.push([x(tt), y(m1(tt))]); B.push([x(tt), y(m2(tt))]);
        U1.push([x(tt), y(m1(tt) + s)]); L1.unshift([x(tt), y(m1(tt) - s)]); U2.push([x(tt), y(m2(tt) + s)]); L2.unshift([x(tt), y(m2(tt) - s)]);
      }
      l1.setAttribute('d', pathD(A)); l2.setAttribute('d', pathD(B));
      var showU = t > 0.42; b1.setAttribute('d', showU ? pathD(U1.concat(L1)) + 'Z' : ''); b2.setAttribute('d', showU ? pathD(U2.concat(L2)) + 'Z' : '');
      var c = st.c === 'HR' ? [30, 40] : [6, 16], on = t > 0.55;
      set(win, { x: x(c[0]), width: x(c[1]) - x(c[0]), opacity: on ? 1 : 0 }); set(wl, { x: (x(c[0]) + x(c[1])) / 2, opacity: on ? 1 : 0 }); txt(wl, st.c);
      say(t < 0.42 ? 'MI (maintenance) and MIV (none) predict different substrate' : t < 0.55 ? 'Their parameters are uncertain: the bands widen late in the run'
        : st.c === 'HR' ? 'HR samples where the means differ most, even inside the bands' : 'BFF samples where the difference beats the uncertainty');
    };
  };

  // ---- leave-one-out cross-validation
  KINDS.valid = function (svg, W, H, sg, say, ui, replay) {
    var st = { m: 'MI' }, R2 = { MI: [0.99, 0.98], MIV: [0.97, 0.81] };
    txt(el('text', { x: 12, y: 14, 'class': 'mdw-colhead' }, svg), 'batches');
    var chips = [0, 1, 2, 3].map(function (i) {
      var g = el('g', null, svg), yy = 26 + i * 40;
      var r = el('rect', { x: 12, y: yy, width: 92, height: 30, rx: 8, 'class': 'mdw-expbox' }, g);
      txt(el('text', { x: 24, y: yy + 19, 'class': 'mdw-tick' }, g), 'batch ' + (i + 1));
      var s = el('text', { x: 98, y: yy + 19, 'text-anchor': 'end', 'class': 'mdw-tick mdw-state' }, g);
      return { r: r, s: s };
    });
    var x = scale(0, 6, 140, 300), y = scale(0, 6, 186, 26);
    drawAxes(el('g', null, svg), x, y, { xt: [0, 6], yt: [0, 6], xl: 'measured', yl: 'predicted' });
    el('line', { x1: x(0), y1: y(0), x2: x(6), y2: y(6), 'class': 'mdw-zero' }, svg);
    var r = rng(5), base = []; for (var i = 0; i < 4; i++) for (var j = 0; j < 7; j++) base.push({ b: i, v: 0.6 + j * 0.75 + 0.2 * r.n(), e: r.n() });
    var pts = base.map(function () { return el('circle', { r: 3.4, 'class': 'mdw-obs' }, svg); });
    var lab = el('text', { x: 148, y: 40, 'class': 'mdw-label' }, svg);
    seg(ui, [['MI', 'MI (maintenance)'], ['MIV', 'MIV (none)']], st.m, function (v) { st.m = v; replay(); }, 'model');
    return function (t) {
      var out = Math.min(3, Math.floor(t / 0.22)), sp = st.m === 'MI' ? 0.12 : 0.7, bias = st.m === 'MI' ? 0 : 0.5;
      chips.forEach(function (c, i) { c.r.classList.toggle('mdw-on', i === out && t < 0.88); txt(c.s, t < 0.88 ? (i === out ? 'left out' : 'fit') : ''); c.r.setAttribute('opacity', t < 0.88 && i !== out ? 0.6 : 1); });
      pts.forEach(function (c, k) {
        var o = base[k], held = o.b === out || t >= 0.88, pred = o.v + (held ? sp * o.e + bias * Math.sin(o.v) : 0.1 * o.e);
        set(c, { cx: x(o.v).toFixed(1), cy: y(clamp(pred, 0, 6)).toFixed(1), opacity: held ? 1 : 0.25 });
      });
      txt(lab, t < 0.88 ? 'R² fit ' + R2[st.m][0].toFixed(2) : 'R² unseen ' + R2[st.m][1].toFixed(2));
      say(t < 0.88 ? 'Fit three batches, predict batch ' + (out + 1) : st.m === 'MI' ? 'MI predicts unseen batches almost as well as it fits' : 'MIV fits, but fails on batches it has not seen');
    };
  };

  // ======================================================================= 11. front-page hero
  // A study in four rounds: design an input profile, run it, refit, and watch the confidence region
  // shrink. Plays while visible; reduced motion shows the last round.
  function heroWidget(root) {
    var W = 440, H = 318;
    var svg = svgBox(root, W, H, 'A MIDDoE study: design, run, fit and check, round after round');
    svg.classList.add('md-hero-svg');
    var px = scale(0, 10, 34, 270);
    // panel A: designed input
    txt(el('text', { x: 34, y: 16, 'class': 'mdw-colhead' }, svg), 'designed input u(t)');
    var uy = scale(0, 1, 92, 30);
    el('line', { x1: 34, x2: 270, y1: 92, y2: 92, 'class': 'mdw-axis' }, svg);
    var prof = el('path', { 'class': 'mdw-l2 mdw-thick' }, svg);
    // panel B: data and model
    txt(el('text', { x: 34, y: 120, 'class': 'mdw-colhead' }, svg), 'measurements and model');
    var yy = scale(0, 1.1, 250, 130);
    el('line', { x1: 34, x2: 270, y1: 250, y2: 250, 'class': 'mdw-axis' }, svg);
    var band = el('path', { 'class': 'mdw-bandfill' }, svg);
    var curve = el('path', { 'class': 'mdw-l1 mdw-thick' }, svg);
    var LV = [[0.3, 0.7, 0.5], [0.9, 0.2, 0.6], [0.5, 1.0, 0.15], [0.8, 0.4, 0.95]];
    var TS = [[1.5, 4, 7.5], [1, 3, 6, 9], [2, 3.5, 5, 8.5], [0.8, 2.6, 4.4, 6.8, 9.2]];
    var truth = [1, 0.55, 4], guess = [0.7, 0.25, 6.5], f = function (p, t) { return p[0] / (1 + Math.exp(-p[1] * 2 * (t - p[2]))); };
    var r0 = rng(21), dots = [];
    TS.forEach(function (ts, r) { ts.forEach(function (t) { dots.push({ r: r, c: el('circle', { cx: px(t), cy: yy(f(truth, t) + 0.035 * r0.n()), r: 4, 'class': 'mdw-obs' }, svg) }); }); });
    // panel C: confidence region
    var ex = 362, ey = 150;
    txt(el('text', { x: 296, y: 16, 'class': 'mdw-colhead' }, svg), 'parameter confidence');
    el('rect', { x: 296, y: 26, width: 134, height: 224, rx: 12, 'class': 'md-hero-panel' }, svg);
    el('line', { x1: 306, x2: 420, y1: ey, y2: ey, 'class': 'mdw-grid' }, svg);
    el('line', { x1: ex, x2: ex, y1: 36, y2: 240, 'class': 'mdw-grid' }, svg);
    var ghost = el('ellipse', { cx: ex, cy: ey, rx: 52, ry: 22, transform: 'rotate(-32 ' + ex + ' ' + ey + ')', 'class': 'mdw-ellref' }, svg);
    var ell = el('ellipse', { cx: ex, cy: ey, transform: 'rotate(-32 ' + ex + ' ' + ey + ')', 'class': 'mdw-ell' }, svg);
    el('circle', { cx: ex, cy: ey, r: 3, 'class': 'mdw-true' }, svg);
    var rl = el('text', { x: ex, y: 236, 'text-anchor': 'middle', 'class': 'mdw-label' }, svg);
    void ghost;
    // stepper
    var ST = ['Design', 'Run', 'Fit', 'Check'], CALL = ['mbdoe_pp', 'expera', 'parmest', 'uncert'];
    var pills = ST.map(function (s, i) {
      var g = el('g', { 'class': 'md-hero-step', transform: 'translate(' + (34 + i * 101) + ',272)' }, svg);
      el('rect', { width: 94, height: 38, rx: 19 }, g);
      txt(el('text', { x: 47, y: 16, 'text-anchor': 'middle', 'class': 'md-hero-st' }, g), (i + 1) + ' · ' + s);
      txt(el('text', { x: 47, y: 30, 'text-anchor': 'middle', 'class': 'md-hero-call' }, g), CALL[i]);
      if (i < 3) el('path', { d: 'M96,19 l5,0', 'class': 'mdw-arrow' }, g);
      return g;
    });
    var SIZE = [1, 0.64, 0.42, 0.28, 0.2];
    function frame(t) {
      var R = 4, r = Math.min(R - 1, Math.floor(t * R)), u = t * R - r, stage = Math.min(3, Math.floor(u * 4)), su = u * 4 - stage;
      pills.forEach(function (g, i) { g.classList.toggle('md-on', i === stage); });
      // input profile of this round, drawn during "Design"
      var lv = LV[r], pts = [], n = lv.length, L = 10 / n;
      for (var i = 0; i < n; i++) { pts.push([px(i * L), uy(lv[i])]); pts.push([px((i + 1) * L), uy(lv[i])]); }
      var keep = stage === 0 ? Math.max(2, Math.round(pts.length * su)) : pts.length;
      prof.setAttribute('d', pathD(pts.slice(0, keep)));
      // data: earlier rounds stay (faded), this round's appear during "Run"
      dots.forEach(function (d) {
        var k = TS[d.r].length, idx = dots.filter(function (o) { return o.r === d.r; }).indexOf(d);
        var op = d.r < r ? 0.45 : d.r > r ? 0 : stage === 0 ? 0 : stage === 1 ? (su > idx / k ? 1 : 0) : 1;
        d.c.setAttribute('opacity', op);
      });
      // model: converges a little more in every round's "Fit"
      var prog = (r + (stage < 2 ? 0 : stage === 2 ? su : 1)) / R, e = 1 - Math.pow(1 - prog, 2);
      var p = guess.map(function (g, j) { return g + (truth[j] - g) * e; }), w = 0.16 * (1 - 0.8 * e);
      var cv = [], up = [], lo = [];
      for (var k2 = 0; k2 <= 50; k2++) { var tt = k2 / 5, v = f(p, tt); cv.push([px(tt), yy(v)]); up.push([px(tt), yy(v + w)]); lo.unshift([px(tt), yy(v - w)]); }
      curve.setAttribute('d', pathD(cv)); band.setAttribute('d', pathD(up.concat(lo)) + 'Z');
      // confidence region shrinks in "Check"
      var s = SIZE[r] + (SIZE[r + 1] - SIZE[r]) * (stage === 3 ? 1 - Math.pow(1 - su, 3) : 0);
      set(ell, { rx: (52 * s).toFixed(1), ry: (22 * Math.sqrt(s)).toFixed(1) });
      txt(rl, 'round ' + (r + 1) + ' · ±' + Math.round(40 * s) + ' %');
    }
    var dur = 16000, t0 = null, id = null, on = false;
    function step(ts) { if (t0 === null) t0 = ts; frame(((ts - t0) % dur) / dur); id = on ? requestAnimationFrame(step) : null; }
    function play() { if (REDUCED) { frame(0.999); return; } if (!on) { on = true; id = requestAnimationFrame(step); } }
    function pause() { on = false; if (id !== null) cancelAnimationFrame(id); id = null; }
    frame(REDUCED ? 0.999 : 0);
    if (window.IntersectionObserver) new IntersectionObserver(function (es) { if (es[0].isIntersecting) play(); else pause(); }, { threshold: 0.2 }).observe(root);
    else play();
  }

  // ======================================================================= study builder and advisor
  // Describe the problem once; every dictionary gets its own tab, its own advice and its own checks.
  // The advice is computed from the design space (its size, how tight the process constraints make
  // it, how rugged the design criterion is likely to be), the parameter space (width, position of the
  // guess, chance of several minima), the model structure (coupled parameters, measured states,
  // smoothness), the conditioning and the cost of one simulation.
  function studyWidget(root) {
    var S = {
      sys: { t0: 0, t1: 40, tr: 0.16, td: 0,
        tvi: [{ name: 'u1', min: 0.05, max: 0.2, cvp: 'CPF', stps: 5, cst: 'rel', offl: 0.01, offt: 0.5 }],
        tii: [{ name: 'y10', min: 1, max: 5.5 }],
        tvo: [{ name: 'y1', meas: true, unc: 0.08, init: '0', sp: 10, offt: 0.5, grp: 1, forced: '' }] },
      mod: [{ name: 'M', krt: 'pys', src: 'model.py', p: [
        { n: 'k1', g: 0.3, lo: 0.1, hi: 0.4, t: 0.25, est: true }, { n: 'k2', g: 0.3, lo: 0.1, hi: 0.4, t: 0.25, est: true },
        { n: 'k3', g: 1.0, lo: 0.4, hi: 1.3, t: 0.88, est: true }, { n: 'k4', g: 0.1, lo: 0.04, hi: 0.14, t: 0.09, est: true }] }],
      ins: { tr: 'M', nprel: 2, insilico: true },
      prof: { err: 'abs', mese: 'yes', start: 'good', smooth: 'smooth', simt: 0.05, kappa: 'unknown', struct: 'plain',
              states: 'all', jump: 'yes', samples: 'cheap', budget: 6, goal: 'accuracy', cores: 4 },
      ovr: {}
    };
    var TABS = [['prof', '1 · your problem'], ['sys', '2 · system'], ['mod', '3 · models'], ['ins', '4 · insilicos'],
                ['iden', '5 · iden_opt'], ['gsa', '6 · gsa'], ['des', '7 · des_opt'], ['run', '8 · run.py']];
    var tab = 'prof';

    // ------------------------------------------------------------------ small helpers
    function num(v) { var x = parseFloat(v); return isFinite(x) ? x : 0; }
    function py(v) {
      if (v === null || v === undefined) return 'None';
      if (v === true) return 'True'; if (v === false) return 'False';
      if (typeof v === 'number') return String(+v.toPrecision(10));
      if (Array.isArray(v)) return '[' + v.map(py).join(', ') + ']';
      if (typeof v === 'object' && v.__raw) return v.__raw;
      return "'" + String(v).replace(/\\/g, '\\\\').replace(/'/g, "\\'") + "'";
    }
    function raw(s) { return { __raw: s }; }
    function lst(s) { return String(s || '').split(/[,\s]+/).filter(Boolean).map(Number).filter(isFinite); }
    function esc(s) { return String(s).replace(/&/g, '&amp;').replace(/</g, '&lt;').replace(/>/g, '&gt;').replace(/"/g, '&quot;'); }
    function nice(v) {                         // a round number not above v: 1, 2, 2.5, 5 × 10^k
      if (!(v > 0)) return v;
      var e = Math.pow(10, Math.floor(Math.log10(v))), m = v / e;
      return +((m >= 5 ? 5 : m >= 2.5 ? 2.5 : m >= 2 ? 2 : 1) * e).toPrecision(6);
    }
    function dur(s) {
      if (!isFinite(s)) return '—';
      if (s < 90) return Math.max(1, Math.round(s)) + ' s';
      if (s < 5400) return Math.round(s / 60) + ' min';
      if (s < 172800) return (s / 3600).toFixed(s < 36000 ? 1 : 0) + ' h';
      return Math.round(s / 86400) + ' days';
    }
    function pct(x) { return Math.round(100 * x) + ' %'; }
    function halton(i, b) { var f = 1, r = 0; while (i > 0) { f /= b; r += f * (i % b); i = Math.floor(i / b); } return r; }
    var PRIMES = [2, 3, 5, 7, 11, 13, 17, 19, 23, 29];
    function colour(src) {
      var RX = /(#[^\n]*)|('(?:[^'\\\n]|\\.)*')|\b(True|False|None|for|in|if|else|import|from|def|and|not)\b|\b(\d+(?:\.\d+)?(?:e-?\d+)?)\b|\b(expera|parmest|uncert|save_rounds|sensa|mbdoe_pp|mbdoe_md|estima|range|max|len)\b/g;
      var o = '', last = 0, m;
      while ((m = RX.exec(src))) {
        o += esc(src.slice(last, m.index));
        var c = m[1] ? 'c1' : m[2] ? 's1' : m[3] ? 'kc' : m[4] ? 'mi' : 'nf';
        o += '<span class="' + c + '">' + esc(m[0]) + '</span>';
        last = m.index + m[0].length;
      }
      return o + esc(src.slice(last));
    }
    function dict(name, rows, ind) {   // rows: [key, value, comment]
      ind = ind || '    ';
      var w = 0; rows.forEach(function (r) { var s = py(r[0]) + ': ' + py(r[1]) + ','; if (s.indexOf('\n') < 0 && s.length > w) w = s.length; });
      w = Math.min(w, 46);
      return (name ? name + ' = ' : '') + '{\n' + rows.map(function (r) {
        var s = py(r[0]) + ': ' + py(r[1]) + ',';
        if (s.indexOf('\n') >= 0) {                     // a nested block: the comment goes on its first line
          var cut = s.indexOf('\n');
          return ind + s.slice(0, cut) + (r[2] ? '  # ' + r[2] : '') + s.slice(cut);
        }
        return ind + s + (r[2] ? new Array(Math.max(1, w - s.length + 2)).join(' ') + '# ' + r[2] : '');
      }).join('\n') + '\n' + ind.slice(4) + '}';
    }
    function inline(obj) { return raw('{' + Object.keys(obj).map(function (k) { return py(k) + ': ' + py(obj[k]); }).join(', ') + '}'); }
    function P() { return S.prof; }

    // ------------------------------------------------------------------ what the builder sees
    function facts() {
      var s = S.sys, p = P(), T = num(s.t1) - num(s.t0), Teff = T - 2 * num(s.td), F = { checks: [], T: T, Teff: Teff };
      function chk(d, l, t) { F.checks.push([d, l, t]); }
      if (!(T > 0)) chk('sys', 'err', 'The batch time t_s must end after it starts.');
      if (num(s.tr) <= 0) chk('sys', 'err', 't_r must be positive.');
      F.grid = T / Math.max(num(s.tr), 1e-12);
      if (num(s.td) * 2 >= T) chk('sys', 'err', 'The dead time t_d leaves no time to switch or sample (2·t_d ≥ batch time).');
      // ---- design space and process constraints
      var nl = 0, ns = 0, nt = s.tii.length, nsm = 0, groups = {}, minOfft = Infinity;
      F.tight = []; F.inp = [];
      s.tvi.forEach(function (u) {
        var st = u.cvp === 'no_CVP' ? 1 : Math.max(1, Math.round(num(u.stps))), lo = num(u.min), hi = num(u.max), ot = num(u.offt);
        nl += st; ns += st - 1;
        var info = { name: u.name, st: st, cvp: u.cvp, fit: u.cvp === 'no_CVP' ? 1 : Math.max(1, Math.floor(Teff / Math.max(ot, 1e-12))) };
        if (!(hi > lo)) chk('sys', 'err', 'Input ' + u.name + ': max must be larger than min.');
        if (hi <= 0) chk('sys', 'err', 'Input ' + u.name + ': max must be positive (the design works on values divided by max).');
        if (u.cvp !== 'no_CVP') {
          minOfft = Math.min(minOfft, ot);
          if (ot < num(s.tr) - 1e-12) chk('sys', 'warn', 'Input ' + u.name + ': offt is shorter than t_r; it is rounded up to one grid step.');
          info.tslack = Teff > 0 ? 1 - st * ot / Teff : 0;
          if (st * ot > Teff + 1e-9) chk('sys', 'err', 'Input ' + u.name + ': ' + (st - 1) + ' switches at least ' + u.offt + ' apart (and from both ends) do not fit in the batch: lower stps or offt.');
          else if (st > 1 && info.tslack < 0.2) F.tight.push(u.name + ': the switches fill ' + pct(1 - info.tslack) + ' of the batch, so the switching times are almost fixed');
          if (u.cst !== 'rel' && st > 1) {
            info.lslack = 1 - (st - 1) * num(u.offl) / Math.max(hi - lo, 1e-12);
            if (info.lslack < 0) chk('sys', 'err', 'Input ' + u.name + ': ' + st + ' ' + (u.cst === 'inc' ? 'rising' : 'falling') + ' levels at least offl = ' + u.offl + ' apart do not fit between min and max.');
            else if (info.lslack < 0.2) F.tight.push(u.name + ': ' + (u.cst === 'inc' ? 'rising' : 'falling') + ' levels use ' + pct(1 - info.lslack) + ' of the range, so the levels are almost fixed');
          }
        }
        F.inp.push(info);
      });
      s.tii.forEach(function (w) { if (!(num(w.max) > num(w.min))) chk('sys', 'err', 'Input ' + w.name + ': max must be larger than min.'); if (num(w.max) <= 0) chk('sys', 'err', 'Input ' + w.name + ': max must be positive.'); });
      var meas = s.tvo.filter(function (y) { return y.meas; });
      if (!meas.length) chk('sys', 'err', 'No measured output: nothing to fit.');
      F.out = [];
      meas.forEach(function (y) {
        var forced = lst(y.forced), sp = Math.round(num(y.sp)), free = Math.max(0, sp - forced.length), g = y.grp, ot = num(y.offt);
        minOfft = Math.min(minOfft, ot);
        if (!(num(y.unc) > 0)) chk('sys', 'warn', 'Output ' + y.name + ': give a positive unc (σ); a design without it assumes σ = 1.');
        if (groups[g] === undefined) { groups[g] = 1; nsm += free; }
        var used = (Math.max(free - 1, 0) + forced.length) * ot, slack = Teff > 0 ? 1 - used / Teff : 0;
        if (free > 1 && slack < -1e-9) chk('sys', 'err', 'Output ' + y.name + ': ' + free + ' free samples at least ' + y.offt + ' apart (and from forced samples) do not fit in the batch: lower sp or offt.');
        else if (free > 2 && slack < 0.2) F.tight.push(y.name + ': ' + free + ' free samples fill ' + pct(1 - slack) + ' of the batch, so the sampling times are almost fixed');
        forced.forEach(function (f) { if (f < num(s.t0) || f > num(s.t1)) chk('sys', 'err', 'Output ' + y.name + ': forced sample ' + f + ' lies outside t_s.'); });
        F.out.push({ name: y.name, sp: sp, free: free, forced: forced, init: y.init, fit: Math.floor(Teff / Math.max(ot, 1e-12)) + 1 + forced.length });
      });
      F.nmeas = meas.length;
      F.minOfft = minOfft;
      F.dims = nt + nl + ns + nsm; F.nl = nl; F.ns = ns; F.nt = nt; F.nsm = nsm;
      F.ranges = s.tvi.concat(s.tii).filter(function (u) { return num(u.min) > 0 && num(u.max) / num(u.min) >= 100; }).map(function (u) { return u.name; });
      // ---- parameter space
      var m0 = S.mod[0] || { p: [] };
      F.p = m0.p.length; F.pest = m0.p.filter(function (q) { return q.est; }).length;
      F.pmax = Math.max.apply(null, S.mod.map(function (m) { return m.p.filter(function (q) { return q.est; }).length; }).concat([0]));
      F.maxdec = 0; F.edge = []; F.narrow = []; F.zeroG = [];
      S.mod.forEach(function (m) {
        m.p.forEach(function (q) {
          var lo = num(q.lo), hi = num(q.hi), g = num(q.g);
          if (!(hi > lo)) chk('mod', 'err', m.name + ', ' + q.n + ': the upper bound must be above the lower one.');
          else if (g < lo || g > hi) chk('mod', 'err', m.name + ', ' + q.n + ': the starting guess lies outside its bounds.');
          else if (q.est && (g - lo < 0.02 * (hi - lo) || hi - g < 0.02 * (hi - lo))) F.edge.push(m.name + '.' + q.n);
          if (g === 0) F.zeroG.push(m.name + '.' + q.n);
          if (S.ins.insilico && m.name === S.ins.tr && (num(q.t) < lo || num(q.t) > hi)) chk('ins', 'warn', m.name + ', ' + q.n + ': the true value lies outside the bounds: the fit can never reach it.');
          if (lo > 0 && hi > 0) { F.maxdec = Math.max(F.maxdec, Math.log10(hi / lo)); if (q.est && hi / lo < 1.1) F.narrow.push(m.name + '.' + q.n); }
        });
      });
      if (F.zeroG.length) chk('mod', 'err', 'A starting guess of 0 (' + F.zeroG.join(', ') + '): MIDDoE scales every parameter by its guess (θ = θ_norm · θ_c), so a zero guess cannot move. Start from a small non-zero value.');
      F.nmod = S.mod.length;
      F.perRun = meas.reduce(function (a, y) { return a + Math.round(num(y.sp)); }, 0);
      F.nobs = (S.ins.insilico ? Math.round(num(S.ins.nprel)) : 1) * F.perRun;
      F.ratio = F.pest ? F.nobs / F.pest : Infinity;
      if (F.pest && F.nobs <= F.pest) chk('ins', 'err', F.nobs + ' measurements for ' + F.pest + ' free parameters: the first fit is not determined. Add preliminary runs, outputs or samples.');
      else if (F.ratio < 3) chk('ins', 'warn', 'Only ' + F.ratio.toFixed(1) + ' measurements per free parameter in the first round: expect wide intervals.');
      // ---- several minima in the fit (non-convexity of the parameter space)
      var risk = 0, why = [];
      if (p.start === 'rough') { risk += 1; why.push('a rough starting guess'); }
      if (p.start === 'none') { risk += 2; why.push('no starting guess'); }
      if (F.maxdec >= 2) { risk += 1; why.push('bounds over ' + F.maxdec.toFixed(1) + ' decades'); }
      if (F.pest >= 6) { risk += 1; why.push(F.pest + ' free parameters'); }
      if (p.struct === 'coupled') { risk += 1; why.push('parameters that act together'); }
      if (p.states === 'few') { risk += 1; why.push('few states measured'); }
      F.risk = risk; F.riskWhy = why;
      // ---- identifiability and conditioning
      var ill = 0, illWhy = [];
      if (p.kappa === 'ill') { ill += 2; illWhy.push('cond(M) ≥ 10³'); }
      if (p.struct === 'coupled') { ill += 1; illWhy.push('coupled parameters (e.g. k₀ and Eₐ)'); }
      if (p.states === 'few') { ill += 1; illWhy.push('few states measured'); }
      if (F.pest > 2 * Math.max(1, F.nmeas) + 2) { ill += 1; illWhy.push(F.pest + ' parameters from ' + F.nmeas + ' measured output' + (F.nmeas === 1 ? '' : 's')); }
      if (p.kappa === 'well') ill = Math.min(ill, 1);
      F.ill = ill; F.illWhy = illWhy;
      // ---- how rugged the design criterion is (non-convexity of the design space)
      var dr = 0, dwhy = [];
      if (ns >= 2) { dr += 1; dwhy.push(ns + ' switching times'); }
      if (nsm >= 4) { dr += 1; dwhy.push(nsm + ' interchangeable sampling times'); }
      if (F.nmod >= 2) { dr += 1; dwhy.push('rival models (discrimination criteria are multimodal)'); }
      if (ill >= 2) { dr += 1; dwhy.push('an ill-conditioned Fisher matrix (flat directions)'); }
      if (F.dims > 15) { dr += 1; dwhy.push(F.dims + ' decision variables'); }
      F.drisk = dr; F.dwhy = dwhy;
      // ---- cost
      F.simt = Math.max(num(p.simt), 1e-4);
      F.heavy = F.simt >= 1;
      if (!F.checks.some(function (c) { return c[1] === 'err' && c[0] === 'sys'; })) chk('sys', 'ok', 'The design space is feasible: ' + F.dims + ' decision variables (' + nt + ' tii, ' + nl + ' levels, ' + ns + ' switching times, ' + nsm + ' sampling times).');
      return F;
    }

    // ------------------------------------------------------------------ the advice
    // A: recommended values of the settings keys (overridable); W: why; T: advice items per tab,
    // each { lvl: 'do' | 'tip', text, fix (optional function), label }.
    function advise(F) {
      var p = P(), s = S.sys, A = {}, W = {}, T = { prof: [], sys: [], mod: [], ins: [], iden: [], gsa: [], des: [], run: [] };
      function set(k, v, why) { A[k] = v; W[k] = why; }
      function tip(t, lvl, text, fix, label) { T[t].push({ lvl: lvl, text: text, fix: fix, label: label }); }

      // ---------------- system
      if (isFinite(F.minOfft) && F.minOfft > 0) {
        var trMax = nice(F.minOfft / 2), trCheap = nice(Math.max(F.T / 2000, 1e-9));
        var want = Math.min(trMax, Math.max(trCheap, nice(F.T / 400)));
        if (num(s.tr) > trMax * 1.0001) tip('sys', 'do', 't_r = ' + s.tr + ' is coarser than half the smallest offt (' + F.minOfft + '): switches and samples cannot land on distinct grid points. Use t_r = ' + want + '.', function () { s.tr = want; }, 't_r = ' + want);
        else if (F.grid > 5000) tip('sys', 'do', 'The time grid has ' + Math.round(F.grid) + ' points; every simulation integrates to all of them. t_r = ' + want + ' (' + Math.round(F.T / want) + ' points) is still fine enough for the smallest offt (' + F.minOfft + ').', function () { s.tr = want; }, 't_r = ' + want);
      }
      tip('sys', 'tip', 'With real data, t_r must match the time grid of the X:all column of data.xlsx.');
      var perInput = Math.ceil((F.pest + 1) / (2 * Math.max(1, s.tvi.filter(function (u) { return u.cvp !== 'no_CVP'; }).length))) + 1;
      s.tvi.forEach(function (u, i) {
        var inf = F.inp[i]; if (!inf || u.cvp === 'no_CVP') return;
        var L = Math.max(2, Math.min(6, inf.fit, perInput));
        if (Math.abs(inf.st - L) >= 2 || inf.st > inf.fit) tip('sys', 'do', u.name + ': ' + L + ' levels instead of ' + inf.st + '. Each level adds two decision variables (a level and a switch); about (p + 1)/2 per varying input (p = ' + F.pest + ') gives the design room to excite every parameter without making the criterion rugged, and ' + L + ' levels fit the batch with offt = ' + u.offt + '.', function () { u.stps = L; }, 'stps = ' + L);
        if (p.jump === 'no' && u.cvp === 'CPF') tip('sys', 'do', u.name + ' cannot jump in your process: use ramps (LPF) so the design only asks for profiles the equipment can follow.', function () { u.cvp = 'LPF'; }, 'cvp = LPF');
      });
      if (p.struct === 'coupled') tip('sys', 'tip', 'Coupled parameters (k₀ and Eₐ of an Arrhenius term, a product or a ratio) are told apart only by changing the input they depend on, such as temperature. Give that input a wide range and at least 3 levels, or make it a tii.');
      if (F.tight.length) F.tight.forEach(function (t) { tip('sys', 'do', t + ': the optimiser has little room. Lower stps, sp or offt, or lengthen the batch.'); });
      var target = p.samples === 'costly' ? F.pest + 1 : Math.max(3 * F.pest, 8);
      var perOut = Math.max(3, Math.ceil(target / Math.max(1, F.nmeas)));
      s.tvo.forEach(function (y, i) {
        if (!y.meas) return;
        var o = F.out.filter(function (q) { return q.name === y.name; })[0]; if (!o) return;
        var spw = Math.min(perOut, o.fit);
        if (o.sp < 0.7 * spw || (p.samples === 'costly' && o.sp > 2 * spw)) tip('sys', 'do', y.name + ': ' + spw + ' samples per run instead of ' + o.sp + '. ' + (p.samples === 'costly' ? 'Samples are costly: about (p + 1) = ' + (F.pest + 1) + ' measurements per run' : 'Samples are cheap: about 3 × p = ' + target + ' measurements per run') + ', shared by ' + F.nmeas + ' measured output' + (F.nmeas === 1 ? '' : 's') + '.', function () { y.sp = spw; }, 'sp = ' + spw);
        if (o.init !== 'variable' && o.forced.indexOf(num(s.t0)) >= 0) tip('sys', 'tip', y.name + ': the forced sample at the start carries no parameter information when the initial value is known (init = ' + o.init + '); it only checks the data. A sample at the end of the run is usually worth more.');
        void i;
      });
      if (F.ranges.length) tip('sys', 'tip', F.ranges.join(', ') + ': the range spans two decades or more. The design works on values divided by max, so the low end gets little resolution; if the effect is logarithmic, design log10 of the input and convert it in the model.');
      if (p.err === 'unknown') tip('sys', 'do', 'σ is unknown, but the designs need unc. Give an estimate, from replicates or the instrument datasheet. A wrong σ that is the same for every output does not change the design, but the ratios between outputs do.');

      // ---------------- models
      if (F.edge.length) tip('mod', 'do', 'Starting guess on a bound (' + F.edge.join(', ') + '): bounded optimisers can stick there. Move the guess inside, or widen the bound if the physics allows.');
      if (F.narrow.length) tip('mod', 'do', F.narrow.join(', ') + ': the bounds are within 10 % of each other, so these parameters are fixed in effect. Fix them (estimate off) and the fit and the design lose a flat direction.', function () { S.mod.forEach(function (m) { m.p.forEach(function (q) { if (F.narrow.indexOf(m.name + '.' + q.n) >= 0) q.est = false; }); }); }, 'fix them');
      if (F.maxdec >= 3) tip('mod', 'tip', 'Bounds over ' + F.maxdec.toFixed(1) + ' decades. Narrow them where the physics allows, or estimate log10 of the parameter inside the model. Random starts (ms) and par_d in gsa are set for it.');
      if (p.struct === 'coupled') tip('mod', 'do', 'Write Arrhenius terms at a reference temperature: k = k_ref · exp(−Eₐ/R · (1/T − 1/T_ref)), with T_ref in the middle of the temperature range. Estimate k_ref and Eₐ. The k₀–Eₐ correlation drops from about 1 to a small value, and so does cond(M).');
      if (p.states === 'few') tip('mod', 'tip', 'Few states are measured, so some parameters may not be identifiable from the outputs at all. sensa (gsa) and estima (run.py) are switched on to find them; fix the ones estima leaves out.');
      if (F.nmod >= 2) tip('mod', 'tip', F.nmod + ' rival models: the first designs tell them apart (mbdoe_md). run.py keeps a model once its P-test passes 95 %. The P-test compares χ² only and does not penalise extra parameters, so a rival with more parameters can win on fit alone: check its t-values too.');
      if (S.mod.some(function (m) { return m.krt === 'callable'; })) tip('mod', 'tip', 'A Python function: MIDDoE integrates it with solve_ivp (LSODA) and names the outputs y1…yN in state order, so the tvo keys must be y1…yN.');

      // ---------------- insilicos
      if (S.ins.insilico) {
        var needObs = p.samples === 'costly' ? 2 * F.pmax : 3 * F.pmax;
        var n = Math.max(2, Math.min(Math.max(2, Math.round(num(p.budget)) - 1), Math.ceil(needObs / Math.max(1, F.perRun))));
        if (Math.round(num(S.ins.nprel)) !== n) tip('ins', 'do', n + ' preliminary runs: they give ' + n * F.perRun + ' measurements for ' + F.pmax + ' free parameters (' + (p.samples === 'costly' ? 'about 2' : 'about 3') + ' per parameter), enough for a first fit that the design can start from' + (Math.round(num(p.budget)) - n >= 1 ? ', and leave ' + (Math.round(num(p.budget)) - n) + ' of the ' + p.budget + ' runs for designed experiments.' : '.'), function () { S.ins.nprel = n; }, 'prels: ' + n);
        var tm = S.mod.filter(function (m) { return m.name === S.ins.tr; })[0];
        if (tm && tm.p.every(function (q) { return num(q.t) === num(q.g); })) tip('ins', 'do', 'The true parameters equal the starting guess: the study cannot show the fit moving towards the truth. Set them apart (as in your problem: ' + (p.start === 'good' ? 'within about 2×' : 'up to an order of magnitude') + ').');
        tip('ins', 'tip', 'The preliminary runs are spread over the input ranges with a space-filling (Halton) sequence, not at the corners, so the first fit sees the whole design space.');
      }

      // ---------------- iden_opt
      if (p.err === 'unknown') {
        set('i.ob', 'LS', 'σ unknown: plain least squares; the minimum does not need σ.');
        set('i.var-cov', 'H', 'with LS, the Hessian of the objective gives the covariance (Fisher needs σ).');
      } else if (p.err === 'rel' && p.mese === 'no') {
        set('i.ob', 'Chi', 'relative error without a σ for every point: Chi weights each point by its own size.');
        set('i.var-cov', 'H', 'Chi is not a likelihood with known σ: use the Hessian.');
      } else {
        set('i.ob', 'WLS', (p.err === 'rel' ? 'relative error with a σ for every point (MES_E)' : 'the same σ for every point') + ': weighted least squares (MLE gives the same estimates).');
        if (F.ratio < 5 && !F.heavy) set('i.var-cov', 'B', 'few data per parameter (' + F.ratio.toFixed(1) + ') and a fast model: the bootstrap shows the non-linear uncertainty that the Fisher matrix would miss.');
        else set('i.var-cov', 'M', 'σ is known: the Fisher information is fast and the usual choice' + (F.ratio < 5 ? ' (a bootstrap would suit so few data better, but the model is slow)' : '') + '.');
      }
      set('i.nboot', 50, A['i.var-cov'] === 'B' ? '20–50 to check, 100–500 to report.' : 'used only with var-cov = B.');
      if (p.smooth === 'rough') { set('i.meth', 'NMS', 'a noisy or non-smooth model: Nelder–Mead needs no gradient.'); set('i.ms', F.risk >= 2, F.risk >= 2 ? 'several minima are likely (' + F.riskWhy.join(', ') + '): random starts.' : 'one start is enough.'); }
      else if (p.start === 'none' && !F.heavy) { set('i.meth', 'DE', 'no idea of the values and a fast model: a global search over the bounds.'); set('i.ms', false, 'DE is global already.'); }
      else if (F.risk >= 2) { set('i.meth', 'LMBFGS', 'several minima are possible (' + F.riskWhy.join(', ') + '): L-BFGS-B from random starts inside the bounds.'); set('i.ms', true, 'random starts inside the bounds; the best is kept.'); }
      else { set('i.meth', 'SLSQP', 'a smooth model and a reasonable start: fast and accurate.'); set('i.ms', F.risk >= 1, F.risk >= 1 ? 'one reason for caution (' + F.riskWhy.join(', ') + '): a few random starts cost little.' : 'one start is enough: the parameter space looks convex around the guess.'); }
      set('i.tol', 1e-8, 'keep it tight (1e-6 to 1e-9): a loose tolerance stops early and still reports success.');
      set('i.maxit', F.heavy ? 300 : 1000, F.heavy ? 'a slow model: cap the iterations.' : 'the default; rarely reached.');
      if (p.smooth === 'stiff') set('i.eps', null, 'a stiff model has solver noise: let the first uncert call test 50 steps and keep one above that noise (figure in meshindep_plots).');
      else set('i.eps', F.heavy ? 1e-5 : null, F.heavy ? 'a fixed step: the automatic test costs 50 extra evaluations of the sensitivities.' : 'None: the first uncert call tests 50 steps and keeps the best one.');
      set('i.sens_m', 'central', 'central differences: second-order accurate.');
      set('i.boot_start', 'mixed', 'each bootstrap refit starts from the estimate and, with ms, from 4 random starts; the best is kept.');
      if (F.nobs <= F.pest) tip('iden', 'do', 'The first fit is not determined (' + F.nobs + ' measurements, ' + F.pest + ' parameters): add preliminary runs in insilicos.');
      if (A['i.ms'] && F.heavy) tip('iden', 'tip', 'Random starts with a slow model: about 0.7 × ' + p.cores + ' cores of starts run in parallel, so one fit takes about as long as a single start.');

      // ---------------- gsa
      var nvar = F.pest, base = 13, evals = function (b) { return (2 * nvar + 2) * Math.pow(2, b); };
      var cpu = Math.max(1, Math.floor(0.7 * p.cores));
      while (base > 8 && evals(base) * F.simt / cpu > 1800) base--;
      set('g.samp', base, '(2·' + nvar + ' + 2) × 2^' + base + ' = ' + evals(base).toLocaleString('en') + ' runs ≈ ' + dur(evals(base) * F.simt / cpu) + ' on ' + cpu + ' cores' + (base < 13 ? ' (cut to stay near 30 min)' : '') + '.');
      set('g.par_d', F.maxdec >= 3 ? 10 : false, F.maxdec >= 3 ? 'the bounds span ' + F.maxdec.toFixed(1) + ' decades: sample [θ/10, θ·10] around the guess instead of the whole box.' : 'sample inside the bounds t_l, t_u.');
      var nin = s.tvi.length + s.tii.length;
      set('g.var_s', nin >= 3, nin >= 3 ? nin + ' inputs: also rank the inputs, to see which ones are worth designing.' : 'few inputs: design them all.');
      set('g.multi', p.cores > 1 ? 0.7 : false, p.cores > 1 ? '70 % of the cores.' : 'one core.');
      set('r.sensa', F.pest >= 4 || p.start === 'none' || p.states === 'few', (F.pest >= 4 || p.start === 'none' || p.states === 'few') ? 'run sensa first: ' + [F.pest >= 4 ? F.pest + ' parameters' : '', p.start === 'none' ? 'no starting guess' : '', p.states === 'few' ? 'few states measured' : ''].filter(Boolean).join(', ') + '. Parameters with a total index ST below about 0.01 can be fixed.' : 'optional with so few parameters.');
      if (evals(8) * F.simt / cpu > 7200) tip('gsa', 'do', 'Even 2^8 base samples take ' + dur(evals(8) * F.simt / cpu) + ': skip sensa and rely on estima, or use a faster surrogate of the model.');

      // ---------------- des_opt
      if (F.nmod >= 2) set('d.mode', 'md', F.nmod + ' rival models: first design to tell them apart (mbdoe_md), then for precision.');
      else set('d.mode', 'pp', 'one model: design for parameter precision (mbdoe_pp).');
      set('d.md_ob', 'BFF', 'weights each difference by the uncertainty of the predictions (recommended; HR ignores it).');
      if (F.ill >= 2 || F.pest >= 8) {
        var why = F.ill >= 2 ? F.illWhy.join(', ') : F.pest + ' parameters';
        if (p.goal === 'many') set('d.pp_ob', 'SEM', why + ', and the goal is as many significant parameters as possible: SEM spreads the information and never inverts the Fisher matrix.');
        else set('d.pp_ob', 'ORB', why + ', and the goal is accuracy: ORB lifts the weakest independent direction and never inverts the Fisher matrix.');
      } else if (p.kappa === 'well') set('d.pp_ob', 'D', 'κ < 10³: D-optimality is the first choice (E or ME to even out the precision).');
      else set('d.pp_ob', 'D', 'conditioning not known yet' + (F.ill ? ' (' + F.illWhy.join(', ') + ')' : '') + ': D for the first design. uncert prints cond(M) after the first fit; switch to ORB if it is 10³ or more.');
      var dims = F.dims;
      if (dims > 15 || F.drisk >= 2) set('d.meth', 'DEPS', dims + ' decision variables' + (F.drisk >= 2 ? ' and a rugged criterion (' + F.dwhy.join(', ') + ')' : '') + ': a global search (DE), refined by pattern search.');
      else set('d.meth', 'PS', dims + ' decision variables and a criterion that should be smooth: pattern search is fast and enough.');
      set('d.pps', Math.min(200, Math.max(20, 5 * dims)), 'about 5 × the ' + dims + ' decision variables (read by DE only).');
      // time of one design: evaluations × (p + 1) simulations for the sensitivities, one search per core
      var perEval = (F.pmax + 1) * F.simt * (F.nmod >= 2 ? F.nmod : 1);
      function tDesign(maxpp) { var ev = A['d.meth'] === 'PS' ? maxpp * 2 * dims : A['d.pps'] * maxpp; return ev * perEval; }
      var maxpp = F.heavy ? 40 : 100;
      while (maxpp > 30 && tDesign(maxpp) > 3600) maxpp -= 10;
      set('d.maxpp', maxpp, 'about ' + dur(tDesign(maxpp)) + ' per search (' + (F.pmax + 1) + ' simulations per evaluation)' + (maxpp < 100 ? '; cut to keep a design near one hour.' : '.'));
      set('d.maxmd', F.heavy ? 20 : 40, 'iterations of the discrimination search.');
      var par = Math.max(1, Math.min(p.cores, F.drisk >= 1 || dims > 10 ? 8 : 4));
      set('d.par', par, 'independent searches from different random designs; the best is kept' + (F.drisk >= 1 ? ': more of them, since the criterion may have several optima' : '') + (par < (F.drisk >= 1 || dims > 10 ? 8 : 4) ? ' (limited by your ' + p.cores + ' cores).' : '.'));
      set('d.conv_rep', F.ill >= 2, F.ill >= 2 ? 'records log κ, the eigenvalues and ψ at every iteration: worth it on an ill-conditioned problem.' : 'off: it about doubles the design time.');
      set('d.eps', p.smooth === 'smooth' ? 1e-5 : 1e-3, p.smooth === 'smooth' ? 'finite-difference step of the design sensitivities (normalised units).' : 'a larger step keeps the design sensitivities above the solver noise.');
      set('d.priors', false, 'False, as in eq. 4 of the paper; True adds the information of the earlier rounds (V_matrix).');
      if (tDesign(maxpp) * Math.ceil(par / Math.max(1, p.cores)) > 4 * 3600) tip('des', 'do', 'One design will take about ' + dur(tDesign(maxpp) * Math.ceil(par / p.cores)) + '. Fewer samples or levels (fewer decision variables), PS instead of DE, or a faster model would help.');
      if (F.tight.length) tip('des', 'tip', 'Tight process constraints (' + F.tight.length + ') leave the optimiser little room, which makes the search easier but limits what a design can gain.');
      if (F.ill >= 2 && A['d.pp_ob'] === 'D') tip('des', 'tip', 'D on an ill-conditioned problem keeps improving the large eigenvalues and leaves the weak direction alone.');

      // ---------------- run.py
      set('r.rounds', Math.max(2, Math.round(num(p.budget)) - (S.ins.insilico ? Math.round(num(S.ins.nprel)) : 1) + 1), 'round 1 fits the preliminary runs; each later round adds one designed experiment, ' + p.budget + ' experiments in all.');
      set('r.estima', F.pest >= 4 || F.ill >= 1 || p.states === 'few', (F.pest >= 4 || F.ill >= 1 || p.states === 'few') ? 'rank the parameters every round and estimate only those the data support (' + [F.pest >= 4 ? F.pest + ' parameters' : '', F.ill ? F.illWhy.join(', ') : ''].filter(Boolean).join('; ') + ').' : 'few parameters, well conditioned: estimate them all.');
      return { v: A, why: W, tips: T };
    }
    function val(k, adv) { return Object.prototype.hasOwnProperty.call(S.ovr, k) ? S.ovr[k] : adv.v[k]; }

    // ------------------------------------------------------------------ the dictionaries
    function code(which, F, adv) {
      var s = S.sys, out = [];
      function sys() {
        var tvi = {}, tii = {}, tvo = {};
        s.tvi.forEach(function (u) { tvi[u.name] = inline({ min: num(u.min), max: num(u.max), stps: Math.round(num(u.stps)), cvp: u.cvp, const: u.cst, offl: num(u.offl), offt: num(u.offt) }); });
        s.tii.forEach(function (w) { tii[w.name] = inline({ min: num(w.min), max: num(w.max) }); });
        s.tvo.forEach(function (y) { tvo[y.name] = inline({ init: y.init === 'variable' ? 'variable' : num(y.init), meas: y.meas, sp: Math.round(num(y.sp)), unc: num(y.unc), offt: num(y.offt), samp_s: Math.round(num(y.grp)), samp_f: lst(y.forced) }); });
        function block(o) { var k = Object.keys(o); return raw(k.length ? '{\n' + k.map(function (n) { return '        ' + py(n) + ': ' + o[n].__raw + ','; }).join('\n') + '\n    }' : '{}'); }
        return dict('system', [
          ['t_s', [num(s.t0), num(s.t1)], 'batch time: start, end'],
          ['t_r', num(s.tr), 'time grid (' + Math.round(F.grid) + ' points)'],
          ['t_d', num(s.td), 'dead time at both ends'],
          ['errt', P().err === 'rel' ? 'rel' : 'abs', P().err === 'rel' ? 'unc is relative' : 'unc is an absolute σ'],
          ['tvi', block(tvi), 'inputs u(t)'], ['tii', block(tii), 'inputs fixed per run'],
          ['tvo', block(tvo), 'outputs y(t)'], ['tio', raw('{}'), '']]);
      }
      function mods() {
        function per(f) { var o = {}; S.mod.forEach(function (m) { o[m.name] = f(m); }); return inline(o); }
        var rows = [['can_m', S.mod.map(function (m) { return m.name; }), 'candidate models']];
        var anyCall = S.mod.some(function (m) { return m.krt === 'callable'; });
        rows.push(['krt', raw('{' + S.mod.map(function (m) { return py(m.name) + ': ' + (m.krt === 'callable' ? (m.src || 'rhs').replace(/\W/g, '_') : py(m.krt)); }).join(', ') + '}'), anyCall ? 'a function object is passed itself' : 'how each model is coupled']);
        var files = S.mod.filter(function (m) { return m.krt === 'pys' || m.krt === 'gpr'; });
        if (files.length) { var o = {}; files.forEach(function (m) { o[m.name] = m.src; }); rows.push(['src', inline(o), 'path of the model file']); }
        rows.push(['theta', per(function (m) { return m.p.map(function (q) { return num(q.g); }); }), 'starting guess'],
          ['t_l', per(function (m) { return m.p.map(function (q) { return num(q.lo); }); }), 'lower bounds'],
          ['t_u', per(function (m) { return m.p.map(function (q) { return num(q.hi); }); }), 'upper bounds'],
          ['mutation', per(function (m) { return m.p.map(function (q) { return !!q.est; }); }), 'True = estimate'],
          ['theta_names', per(function (m) { return m.p.map(function (q) { return q.n; }); }), 'labels in the plots']);
        return dict('models', rows);
      }
      function ins() {
        var tm = S.mod.filter(function (m) { return m.name === S.ins.tr; })[0] || S.mod[0], pre = {};
        var inputs = s.tvi.concat(s.tii), n = Math.max(1, Math.round(num(S.ins.nprel)));
        for (var e = 1; e <= n; e++) {
          var o = {}; inputs.forEach(function (u, j) {
            var f = n === 1 ? 0.5 : 0.1 + 0.8 * halton(e, PRIMES[j % PRIMES.length]);   // space-filling, away from the edges
            o[u.name] = +(num(u.min) + f * (num(u.max) - num(u.min))).toPrecision(4);
          });
          pre[String(e)] = inline(o);
        }
        return dict('insilicos', [
          ['tr_m', tm.name, 'the "true" model'],
          ['theta', tm.p.map(function (q) { return num(q.t); }), 'its "true" parameters'],
          ['errt', P().err === 'rel' ? 'rel' : 'abs', 'noise added to the data'],
          ['sigma_floor', 1e-6, ''],
          ['plt', true, 'preview of each data set'],
          ['prels', raw('{\n' + Object.keys(pre).map(function (k) { return '        ' + py(k) + ': ' + pre[k].__raw + ','; }).join('\n') + '\n    }'), 'preliminary runs (space-filling)']]);
      }
      function iden() {
        var vc = val('i.var-cov', adv);
        var r = [['meth', val('i.meth', adv), 'optimiser'], ['ms', val('i.ms', adv), 'random starts'],
          ['maxit', val('i.maxit', adv), ''], ['tol', val('i.tol', adv), 'keep tight'],
          ['sens_m', val('i.sens_m', adv), ''], ['eps', val('i.eps', adv), val('i.eps', adv) === null ? 'automatic step test' : 'fixed step'],
          ['ob', val('i.ob', adv), 'objective'], ['var-cov', vc, vc === 'M' ? 'Fisher' : vc === 'H' ? 'Hessian' : 'bootstrap']];
        if (vc === 'B') r.push(['nboot', val('i.nboot', adv), 'bootstrap refits'], ['boot_start', val('i.boot_start', adv), 'start of each refit']);
        r.push(['c_plt', true, 'confidence plots'], ['f_plt', true, 'fit plots'], ['plt_s', true, 'also show them']);
        return dict('iden_opt', r);
      }
      function gsa() {
        var tvn = s.tvi.map(function (u) { return +((num(u.min) + num(u.max)) / 2).toPrecision(4); });
        var tin = s.tii.map(function (w) { return +((num(w.min) + num(w.max)) / 2).toPrecision(4); });
        return dict('gsa', [['par_s', true, 'w.r.t. the parameters'], ['var_s', val('g.var_s', adv), 'w.r.t. the inputs'],
          ['par_d', val('g.par_d', adv), val('g.par_d', adv) === false ? 'inside t_l, t_u' : '[θ/par_d, θ·par_d]'], ['var_d', false, 'inputs inside min, max'],
          ['samp', raw('2**' + val('g.samp', adv)), 'base samples'], ['multi', val('g.multi', adv), 'share of the cores'],
          ['tii_n', tin, 'nominal tii (mid-range)'], ['tvi_n', tvn, 'nominal tvi (mid-range)'], ['plt', true, '']]);
      }
      function des() {
        return dict('des_opt', [['eps', val('d.eps', adv), 'design sensitivities'], ['md_ob', val('d.md_ob', adv), 'discrimination'],
          ['pp_ob', val('d.pp_ob', adv), 'precision'], ['priors', val('d.priors', adv), ''], ['conv_rep', val('d.conv_rep', adv), 'run-time log'],
          ['meth', val('d.meth', adv), ''],
          ['itr', inline({ pps: val('d.pps', adv), maxpp: val('d.maxpp', adv), tolpp: 1, maxmd: val('d.maxmd', adv), tolmd: 1 }), ''],
          ['plt', true, '']]);
      }
      if (which === 'sys') return sys();
      if (which === 'mod') return mods();
      if (which === 'ins') return S.ins.insilico ? ins() : '# real data: no insilicos needed; your measurements go in data.xlsx';
      if (which === 'iden') return iden();
      if (which === 'gsa') return gsa();
      if (which === 'des') return des();
      // the whole script
      var md = val('d.mode', adv) === 'md', n = S.ins.insilico ? Math.max(1, Math.round(num(S.ins.nprel))) : 1, useg = !!val('r.sensa', adv);
      var est = !!val('r.estima', adv), R = Math.max(2, Math.round(num(val('r.rounds', adv)))), par = val('d.par', adv);
      var calls = S.mod.filter(function (m) { return m.krt === 'callable'; });
      out.push('"""A MIDDoE study, written by the study builder of the documentation."""');
      out.push('from middoe.krnl_expera import expera');
      out.push('from middoe.iden_parmest import parmest');
      out.push('from middoe.iden_uncert import uncert');
      if (est) out.push('from middoe.sc_estima import estima');
      out.push('from middoe.log_utils import save_rounds');
      if (useg) out.push('from middoe.sc_sensa import sensa');
      if (md) out.push('from middoe.des_md import mbdoe_md');
      out.push('from middoe.des_pp import mbdoe_pp');
      calls.forEach(function (m) { var f = (m.src || 'rhs').replace(/\W/g, '_'); out.push('from my_models import ' + f + '                        # f(t, y, phi, phit, theta, te) -> dy/dt'); });
      out.push('', sys(), '', mods(), '');
      if (S.ins.insilico) out.push(ins(), '');
      out.push(iden(), '');
      if (useg) out.push(gsa(), '');
      out.push(des(), '');
      var ek = est ? ',\n                ranking=ranking, k_optimal_value=k_opt, rCC_values=rcc, J_k_values=jk, best_uncert_result=best)' : ')';
      out.push('',
        'def fit_and_save(rnd, kind, round_data, case=None):',
        '    result = parmest(system, models, iden_opt, case=case)',
        '    unc = uncert(result, system, models, iden_opt)        # intervals, t-values, cond(M)',
        "    resultun, obs = unc['results'], unc['obs']");
      if (est) out.push('    ranking, k_opt, rcc, jk, best = estima(resultun, system, models, iden_opt, rnd)   # which parameters the data support');
      out.push('    save_rounds(rnd, resultun, kind, round_data, models, iden_opt, obs, system' + ek,
        '    return resultun', '');
      out.push('', "if __name__ == '__main__':                       # needed for the parallel runs");
      if (useg) out.push('    sobol = sensa(gsa, models, system)            # which parameters matter, before any experiment');
      if (S.ins.insilico) out.push('    for expr in range(1, ' + (n + 1) + '):                 # preliminary runs (in silico)', '        expera(system, models, insilicos, {}, expr=expr)');
      else out.push('    # your measurements are in data.xlsx, one sheet per experiment');
      out.push('    round_data = {}',
        "    fit_and_save(1, 'preliminary', round_data)",
        '    for rnd in range(2, ' + (R + 1) + '):                  # one designed experiment per round');
      if (md) {
        out.push("        if len(models['can_m']) > 1:            # rivals left: tell them apart",
          '            design = mbdoe_md(des_opt, system, models, round=rnd, num_parallel_runs=' + par + ')',
          "            kind = 'MBDOE_MD'",
          '        else:                                   # one model left: precision',
          '            design = mbdoe_pp(des_opt, system, models, round=rnd, num_parallel_runs=' + par + ')',
          "            kind = 'MBDOE_PP'");
      } else out.push('        design = mbdoe_pp(des_opt, system, models, round=rnd, num_parallel_runs=' + par + ')', "        kind = 'MBDOE_PP'");
      if (S.ins.insilico) out.push("        expera(system, models, insilicos, design, expr=" + n + " + rnd - 1, swps=design['swps'])");
      else out.push('        # run the designed experiment (design holds the profiles and sampling times) and add its sheet to data.xlsx');
      out.push("        resultun = fit_and_save(rnd, kind, round_data, case='strov')");
      if (md) out.push("        if len(models['can_m']) > 1:            # keep a model once its P-test passes 95 %",
        "            P = {m: resultun[m]['P'] for m in models['can_m']}",
        '            best_m = max(P, key=P.get)',
        "            if P[best_m] > 95:",
        "                models['can_m'] = [best_m]");
      return out.join('\n');
    }

    // ------------------------------------------------------------------ the page
    h('p', { 'class': 'mdw-lead' }, root, 'Describe your problem in tab 1, then go through the dictionaries. Each tab writes its dictionary, gives the advice that follows from your problem (with a button to apply it) and checks what you type. Settings in tabs 5 to 8 are pre-filled with the advice; change any of them to override it.');
    var nav = h('div', { 'class': 'msb-tabs', role: 'tablist' }, root);
    var btns = TABS.map(function (t) {
      var b = h('button', { type: 'button', role: 'tab', 'class': 'msb-tab' }, nav);
      h('span', null, b, t[1]);
      var badge = h('span', { 'class': 'msb-badge', 'aria-hidden': 'true' }, b);
      b.addEventListener('click', function () { tab = t[0]; paint(true); });
      return { b: b, badge: badge };
    });
    var top = h('div', { 'class': 'msb-top' }, root);
    var grid = h('div', { 'class': 'msb-grid' }, root);
    var form = h('div', { 'class': 'msb-form' }, grid);
    var side = h('div', { 'class': 'msb-side' }, grid);
    var advBox = h('div', { 'class': 'msb-advice' }, side);
    var checksBox = h('div', { 'class': 'msb-checks' }, side);
    var outBox = h('div', { 'class': 'highlight-python notranslate mdw-code msb-code' }, side);
    var hl = h('div', { 'class': 'highlight' }, outBox), pre = h('pre', null, hl);
    var cp = h('button', { type: 'button', 'class': 'md-codecopy' }, hl, 'Copy'), current = '';
    cp.addEventListener('click', function () {
      if (navigator.clipboard) navigator.clipboard.writeText(current).then(function () { cp.textContent = 'Copied'; setTimeout(function () { cp.textContent = 'Copy'; }, 1400); });
    });
    var nextB = h('div', { 'class': 'msb-next' }, root);

    function field(parent, label, get, setv, opt) {
      opt = opt || {};
      var w = h('label', { 'class': 'msb-f' + (opt.wide ? ' msb-wide' : '') }, parent);
      h('span', { 'class': 'msb-l' }, w, label);
      var c;
      if (opt.choices) {
        c = h('select', null, w);
        opt.choices.forEach(function (o) { var e = h('option', { value: o[0] }, c, esc(o[1])); if (String(get()) === String(o[0])) e.selected = true; });
        c.addEventListener('change', function () { setv(c.value); refresh(opt.rebuild); });
      } else if (opt.bool) {
        c = h('input', { type: 'checkbox' }, w); c.checked = !!get();
        c.addEventListener('change', function () { setv(c.checked); refresh(opt.rebuild); });
      } else {
        c = h('input', { type: opt.text ? 'text' : 'number', step: 'any' }, w); c.value = get();
        c.addEventListener('input', function () { setv(c.value); refresh(opt.rebuild); });
      }
      if (opt.hint) h('span', { 'class': 'msb-h' }, w, opt.hint);
      return c;
    }
    function seg2(parent, label, key, options, hint) {
      var w = h('div', { 'class': 'msb-q' }, parent);
      h('div', { 'class': 'msb-ql' }, w, label);
      var s = seg(w, options, S.prof[key], function (v) { S.prof[key] = v; S.ovr = {}; refresh(true); });
      if (hint) h('div', { 'class': 'msb-h' }, w, hint);
      return s;
    }
    function group(parent, title) { var g = h('fieldset', { 'class': 'msb-grp' }, parent); h('legend', null, g, title); return g; }
    function table(parent, title, rows, cols, make, minRows) {
      var box = h('div', { 'class': 'msb-tbl' }, parent);
      h('div', { 'class': 'msb-tt' }, box, esc(title));
      var t = h('table', null, box), hd = h('tr', null, h('thead', null, t));
      cols.forEach(function (c) { h('th', { title: c[2] || '' }, hd, c[1]); }); h('th', null, hd, '');
      var tb = h('tbody', null, t);
      rows.forEach(function (r, i) {
        var tr = h('tr', null, tb);
        cols.forEach(function (c) {
          var td = h('td', null, tr), v = r[c[0]];
          if (c[3] === 'bool') { var b = h('input', { type: 'checkbox', 'aria-label': c[1] }, td); b.checked = !!v; b.addEventListener('change', function () { r[c[0]] = b.checked; refresh(false); }); }
          else if (Array.isArray(c[3])) { var s = h('select', { 'aria-label': c[1] }, td); c[3].forEach(function (o) { var e = h('option', { value: o }, s, o); if (o === v) e.selected = true; }); s.addEventListener('change', function () { r[c[0]] = s.value; refresh(false); }); }
          else { var inp = h('input', { type: c[3] === 'text' ? 'text' : 'number', step: 'any', 'aria-label': c[1] }, td); inp.value = v; inp.addEventListener('input', function () { r[c[0]] = inp.value; refresh(false); }); }
        });
        var del = h('button', { type: 'button', 'class': 'msb-x', title: 'remove' }, h('td', null, tr), '×');
        del.disabled = rows.length <= (minRows || 0);
        del.addEventListener('click', function () { rows.splice(i, 1); refresh(true); });
      });
      var add = h('button', { type: 'button', 'class': 'msb-add' }, box, '+ add');
      add.addEventListener('click', function () { rows.push(make(rows.length)); refresh(true); });
    }
    // the table of recommended settings for one dictionary (tabs 5 to 8)
    var ROWS = {
      iden: [['i.meth', 'meth', { choices: ['SLSQP', 'LMBFGS', 'DE', 'NMS', 'BFGS', 'TC'] }], ['i.ms', 'ms', { bool: true }],
        ['i.ob', 'ob', { choices: ['WLS', 'MLE', 'LS', 'Chi'] }], ['i.var-cov', 'var-cov', { choices: ['M', 'H', 'B'] }],
        ['i.nboot', 'nboot', { when: function (a) { return val('i.var-cov', a) === 'B'; } }], ['i.boot_start', 'boot_start', { choices: ['mixed', 'ref', 'multi'], when: function (a) { return val('i.var-cov', a) === 'B'; } }],
        ['i.tol', 'tol', {}], ['i.maxit', 'maxit', {}], ['i.eps', 'eps', { nullable: true }], ['i.sens_m', 'sens_m', { choices: ['central', 'forward'] }]],
      gsa: [['g.samp', 'samp = 2^', {}], ['g.par_d', 'par_d', { falsy: true }], ['g.var_s', 'var_s', { bool: true }], ['g.multi', 'multi', { falsy: true }]],
      des: [['d.mode', 'design for', { choices: ['pp', 'md'] }], ['d.pp_ob', 'pp_ob', { choices: ['D', 'A', 'E', 'ME', 'ORB', 'SEM'] }],
        ['d.md_ob', 'md_ob', { choices: ['BFF', 'HR'] }], ['d.meth', 'meth', { choices: ['PS', 'DE', 'DEPS'] }],
        ['d.pps', 'pps', {}], ['d.maxpp', 'maxpp', {}], ['d.maxmd', 'maxmd', {}], ['d.eps', 'eps', {}],
        ['d.par', 'num_parallel_runs', {}], ['d.conv_rep', 'conv_rep', { bool: true }], ['d.priors', 'priors', { bool: true }]],
      run: [['r.rounds', 'rounds', {}], ['r.sensa', 'run sensa first', { bool: true }], ['r.estima', 'estima every round', { bool: true }]]
    };
    function advTable(parent, which, adv) {
      var t = h('table', { 'class': 'msb-adv' }, parent);
      var hr = h('tr', null, h('thead', null, t)); h('th', null, hr, 'key'); h('th', null, hr, 'value'); h('th', null, hr, 'why');
      ROWS[which].forEach(function (r) {
        var k = r[0], o = r[2];
        if (o.when && !o.when(adv)) return;
        var tr = h('tr', { 'class': Object.prototype.hasOwnProperty.call(S.ovr, k) ? 'msb-ovr' : '' }, t);
        h('td', { 'class': 'msb-k' }, tr, r[1]);
        var td = h('td', null, tr), cur = val(k, adv), c;
        if (o.choices) { c = h('select', { 'aria-label': r[1] }, td); o.choices.forEach(function (x) { var e = h('option', { value: x }, c, x); if (x === cur) e.selected = true; }); c.addEventListener('change', function () { S.ovr[k] = c.value; refresh(true); }); }
        else if (o.bool) { c = h('input', { type: 'checkbox', 'aria-label': r[1] }, td); c.checked = !!cur; c.addEventListener('change', function () { S.ovr[k] = c.checked; refresh(true); }); }
        else {
          c = h('input', { type: 'text', 'aria-label': r[1] }, td); c.value = cur === null ? 'None' : cur === false ? 'False' : String(cur);
          c.addEventListener('change', function () {
            var x = c.value.trim();
            S.ovr[k] = (o.nullable && /^none$/i.test(x)) ? null : (o.falsy && /^false$/i.test(x)) ? false : num(x);
            refresh(true);
          });
        }
        var w = h('td', { 'class': 'msb-why' }, tr);
        if (Object.prototype.hasOwnProperty.call(S.ovr, k)) {
          h('span', null, w, 'your choice · advice: ' + esc(py(adv.v[k])) + ' ');
          var re = h('button', { type: 'button', 'class': 'msb-reset' }, w, '↺ use advice');
          re.addEventListener('click', function () { delete S.ovr[k]; refresh(true); });
        } else w.textContent = adv.why[k] || '';
      });
    }

    function buildForm() {
      clear(form);
      var s = S.sys, adv = advise(facts());
      if (tab === 'prof') {
        var g1 = group(form, 'Measurements');
        seg2(g1, 'Measurement error', 'err', [['abs', 'absolute (same σ)'], ['rel', 'relative (% of value)'], ['unknown', 'unknown']]);
        if (S.prof.err === 'rel') seg2(g1, 'A σ for every point (MES_E)?', 'mese', [['yes', 'yes'], ['no', 'no']]);
        seg2(g1, 'Which states can you measure?', 'states', [['all', 'all of them'], ['some', 'most'], ['few', 'only a few']], 'unmeasured states make some parameters hard or impossible to identify');
        seg2(g1, 'Samples are', 'samples', [['cheap', 'cheap (online, many)'], ['costly', 'costly (offline, few)']]);
        var g2 = group(form, 'Model structure');
        seg2(g2, 'The model output is', 'smooth', [['smooth', 'smooth (ODEs)'], ['stiff', 'stiff (solver noise)'], ['rough', 'non-smooth or noisy']], 'events, switches, interpolated data or a stochastic model make it non-smooth');
        seg2(g2, 'Do some parameters act together?', 'struct', [['plain', 'no'], ['coupled', 'yes (k₀·exp(−Eₐ/RT), products, ratios)']], 'such pairs are strongly correlated and make the problem ill-conditioned');
        var c0 = h('div', { 'class': 'msb-q' }, g2); h('div', { 'class': 'msb-ql' }, c0, 'One simulation takes (seconds)');
        field(c0, '', function () { return S.prof.simt; }, function (v) { S.prof.simt = v; }, { hint: 'the advice sizes the sensitivity analysis and the design searches from it' });
        var g3 = group(form, 'Parameter space');
        seg2(g3, 'Starting guess of the parameters', 'start', [['good', 'good (within ~2×)'], ['rough', 'order of magnitude'], ['none', 'none']]);
        seg2(g3, 'Conditioning (cond(M) from uncert)', 'kappa', [['unknown', 'not known yet'], ['well', 'κ < 10³'], ['ill', 'κ ≥ 10³ or singular']], 'signs of ill-conditioning: correlations near ±1, huge intervals, a small subset from estima');
        if (facts().ill >= 2 || facts().pest >= 8) seg2(g3, 'Design goal', 'goal', [['accuracy', 'accurate estimates'], ['many', 'as many significant parameters as possible']]);
        var g4 = group(form, 'Process and budget');
        seg2(g4, 'Can the inputs jump from one level to the next?', 'jump', [['yes', 'yes (valves, feeds)'], ['no', 'no, they ramp (temperature)']]);
        var rb = h('div', { 'class': 'msb-row' }, g4);
        field(rb, 'experiments in all', function () { return S.prof.budget; }, function (v) { S.prof.budget = Math.max(2, Math.round(num(v))) || 2; });
        field(rb, 'CPU cores', function () { return S.prof.cores; }, function (v) { S.prof.cores = Math.max(1, Math.round(num(v))) || 1; });
        h('p', { 'class': 'msb-h' }, g4, 'Input ranges, switching and sampling limits (offt, offl, monotone profiles, dead time) are set in tab 2; the advice reads them from there.');
        return;
      }
      if (tab === 'sys') {
        var g = h('div', { 'class': 'msb-row' }, form);
        field(g, 't_s start', function () { return s.t0; }, function (v) { s.t0 = v; });
        field(g, 't_s end', function () { return s.t1; }, function (v) { s.t1 = v; });
        field(g, 't_r grid', function () { return s.tr; }, function (v) { s.tr = v; });
        field(g, 't_d dead time', function () { return s.td; }, function (v) { s.td = v; });
        table(form, 'Inputs that vary in time (tvi)', s.tvi, [['name', 'name', '', 'text'], ['min', 'min'], ['max', 'max'], ['cvp', 'profile', 'CPF steps, LPF ramps, no_CVP constant', ['CPF', 'LPF', 'no_CVP']], ['stps', 'stps', 'number of levels'], ['cst', 'const', 'rel free, inc rising, dec falling', ['rel', 'inc', 'dec']], ['offl', 'offl', 'min level change'], ['offt', 'offt', 'min time between switches']],
          function (i) { return { name: 'u' + (i + 1), min: 0.1, max: 1, cvp: P().jump === 'no' ? 'LPF' : 'CPF', stps: 3, cst: 'rel', offl: 0.01, offt: 1 }; }, 0);
        table(form, 'Inputs fixed per run (tii)', s.tii, [['name', 'name', '', 'text'], ['min', 'min'], ['max', 'max']],
          function (i) { return { name: 'w' + (i + 1), min: 0.1, max: 1 }; }, 0);
        table(form, 'Outputs (tvo)', s.tvo, [['name', 'name', '', 'text'], ['meas', 'measured', '', 'bool'], ['unc', 'unc (σ)'], ['init', 'init', 'a number or variable', 'text'], ['sp', 'samples'], ['offt', 'offt', 'min time between samples'], ['grp', 'group', 'outputs in one group share sampling times'], ['forced', 'forced times', 'e.g. 0, 40', 'text']],
          function (i) { return { name: 'y' + (i + 1), meas: true, unc: 0.05, init: '0', sp: 8, offt: 1, grp: 1, forced: '' }; }, 1);
        return;
      }
      if (tab === 'mod') {
        S.mod.forEach(function (m, k) {
          var g = h('div', { 'class': 'msb-row' }, form);
          field(g, 'model name', function () { return m.name; }, function (v) { if (S.ins.tr === m.name) S.ins.tr = v; m.name = v; }, { text: true });
          field(g, 'coupling (krt)', function () { return m.krt; }, function (v) { m.krt = v; }, { choices: [['pys', 'pys: a Python file'], ['callable', 'a Python function'], ['gpr', 'gpr: gPROMS'], ['pym', 'pym: built-in']], rebuild: true });
          if (m.krt !== 'pym') field(g, m.krt === 'callable' ? 'function name' : 'file', function () { return m.src; }, function (v) { m.src = v; }, { text: true });
          if (S.mod.length > 1) { var rm = h('button', { type: 'button', 'class': 'msb-x msb-xm' }, g, 'remove model'); rm.addEventListener('click', function () { S.mod.splice(k, 1); if (!S.mod.some(function (q) { return q.name === S.ins.tr; })) S.ins.tr = S.mod[0].name; refresh(true); }); }
          table(form, 'Parameters of ' + m.name, m.p, [['n', 'name', '', 'text'], ['g', 'guess'], ['lo', 'lower'], ['hi', 'upper'], ['t', 'true (in silico)'], ['est', 'estimate', '', 'bool']],
            function (i) { return { n: 'k' + (i + 1), g: 1, lo: 0.1, hi: 10, t: 1.5, est: true }; }, 1);
        });
        var add = h('button', { type: 'button', 'class': 'msb-add' }, form, '+ add a rival model');
        add.addEventListener('click', function () {
          var b = S.mod[0];
          S.mod.push({ name: 'M' + (S.mod.length + 1), krt: b.krt, src: 'model_' + (S.mod.length + 1) + '.py', p: b.p.map(function (q) { return Object.assign({}, q); }) });
          refresh(true);
        });
        return;
      }
      if (tab === 'ins') {
        var gi = h('div', { 'class': 'msb-row' }, form);
        field(gi, 'in-silico study', function () { return S.ins.insilico; }, function (v) { S.ins.insilico = v; }, { bool: true, rebuild: true });
        if (S.ins.insilico) {
          field(gi, 'true model', function () { return S.ins.tr; }, function (v) { S.ins.tr = v; }, { choices: S.mod.map(function (m) { return [m.name, m.name]; }) });
          field(gi, 'preliminary runs', function () { return S.ins.nprel; }, function (v) { S.ins.nprel = Math.max(1, Math.round(num(v))) || 1; });
          h('p', { 'class': 'msb-h' }, form, 'The true parameters are the "true" column of tab 3; the noise follows the measurement error of tab 1 and the unc of each output.');
        } else h('p', { 'class': 'msb-h' }, form, 'Real data: put your measurements in data.xlsx, one sheet per experiment (see "Get the data"); insilicos is then not needed, and run.py leaves a place for each designed experiment.');
        return;
      }
      advTable(form, tab, adv);
      if (tab === 'run') h('p', { 'class': 'msb-h' }, form, 'run.py holds every dictionary and the whole loop: preliminary runs, a fit, then one designed experiment per round, each followed by a fit' + (val('r.estima', adv) ? ', estima' : '') + ' and save_rounds. Save it next to your model file and run it; then see "Read the results".');
    }

    function adviceList(F, adv) {
      clear(advBox);
      var items = tab === 'prof' ? [] : adv.tips[tab] || [];
      if (tab === 'prof') {
        // the diagnosis: what the builder concluded from everything you entered
        h('div', { 'class': 'msb-ch' }, advBox, 'Diagnosis');
        var rows = [
          ['Design space', F.dims + ' decision variables (' + F.nt + ' tii, ' + F.nl + ' levels, ' + F.ns + ' switches, ' + F.nsm + ' samples)' + (F.tight.length ? '; ' + F.tight.length + ' tight constraint' + (F.tight.length > 1 ? 's' : '') : '; constraints leave room')],
          ['Design criterion', F.drisk >= 2 ? 'likely rugged: ' + F.dwhy.join(', ') : F.drisk === 1 ? 'some local optima possible: ' + F.dwhy.join(', ') : 'likely smooth: a local search is enough'],
          ['Parameter space', F.pest + ' of ' + F.p + ' parameters free' + (F.maxdec ? ', bounds up to ' + F.maxdec.toFixed(1) + ' decades' : '') + (F.edge.length ? ', ' + F.edge.length + ' guess on a bound' : '')],
          ['Fit landscape', F.risk >= 2 ? 'several minima likely: ' + F.riskWhy.join(', ') : F.risk === 1 ? 'one reason for caution: ' + F.riskWhy.join(', ') : 'one minimum expected near the guess'],
          ['Identifiability', F.nobs + ' measurements in round 1, ' + (isFinite(F.ratio) ? F.ratio.toFixed(1) : '—') + ' per parameter; ' + F.nmeas + ' measured output' + (F.nmeas === 1 ? '' : 's')],
          ['Conditioning', F.ill >= 2 ? 'ill-conditioned: ' + F.illWhy.join(', ') : F.ill === 1 ? 'watch it: ' + F.illWhy.join(', ') : P().kappa === 'well' ? 'well conditioned' : 'unknown until the first fit'],
          ['Cost', 'one simulation ' + F.simt + ' s; sensa ≈ ' + adv.why['g.samp'].split('≈ ')[1].split(' on')[0] + '; a design ≈ ' + (adv.why['d.maxpp'].match(/about ([^ ]+ [^ ]+)/) || ['', '—'])[1] + ' per search']];
        var dl = h('dl', { 'class': 'msb-diag' }, advBox);
        rows.forEach(function (r) { h('dt', null, dl, r[0]); h('dd', null, dl, esc(r[1])); });
        var all = 0; Object.keys(adv.tips).forEach(function (k) { all += adv.tips[k].filter(function (t) { return t.lvl === 'do'; }).length; });
        h('p', { 'class': 'msb-h' }, advBox, all ? all + ' recommendation' + (all > 1 ? 's' : '') + ' wait in the tabs (the numbers on the tabs).' : 'No open recommendation: the set-up follows the advice.');
        return;
      }
      h('div', { 'class': 'msb-ch' }, advBox, 'Advice for ' + (TABS.filter(function (t) { return t[0] === tab; })[0][1].split('· ')[1]));
      if (!items.length) { h('div', { 'class': 'msb-c msb-ok' }, advBox, tab === 'run' ? 'The script follows the settings of tabs 5 to 7.' : 'Nothing to change: this dictionary fits your problem.'); return; }
      items.slice().sort(function (a, b) { return (a.lvl === 'do' ? 0 : 1) - (b.lvl === 'do' ? 0 : 1); }).forEach(function (t) {
        var d = h('div', { 'class': 'msb-c msb-' + (t.lvl === 'do' ? 'do' : 'tip') }, advBox);
        h('span', null, d, esc(t.text) + ' ');
        if (t.fix) { var b = h('button', { type: 'button', 'class': 'msb-apply' }, d, 'apply: ' + esc(t.label)); b.addEventListener('click', function () { t.fix(); refresh(true); }); }
      });
    }

    function paint(rebuildForm) {
      var F = facts(), adv = advise(F);
      btns.forEach(function (o, i) {
        var k = TABS[i][0], on = k === tab;
        o.b.classList.toggle('md-on', on); o.b.setAttribute('aria-selected', on);
        var n = (adv.tips[k] || []).filter(function (t) { return t.lvl === 'do'; }).length + F.checks.filter(function (c) { return c[0] === k && c[1] === 'err'; }).length;
        o.badge.textContent = n ? String(n) : '';
        o.badge.classList.toggle('msb-on', !!n);
      });
      var stack = tab !== 'prof' && tab !== 'ins';
      grid.classList.toggle('msb-stack', stack);
      top.classList.toggle('msb-on', stack);
      if (stack) { top.appendChild(advBox); top.appendChild(checksBox); }
      else { side.insertBefore(checksBox, side.firstChild); side.insertBefore(advBox, checksBox); }
      if (rebuildForm) buildForm();
      adviceList(F, adv);
      outBox.style.display = tab === 'prof' ? 'none' : '';
      current = tab === 'prof' ? '' : code(tab, F, adv);
      pre.innerHTML = colour(current);
      clear(checksBox);
      var mine = F.checks.filter(function (c) { return tab === 'prof' || tab === 'run' || c[0] === tab; });
      checksBox.style.display = mine.length ? '' : 'none';
      if (mine.length) {
        h('div', { 'class': 'msb-ch' }, checksBox, 'Checks');
        mine.forEach(function (c) { h('div', { 'class': 'msb-c msb-' + c[1] }, checksBox, esc(c[2])); });
      }
      clear(nextB);
      var i = TABS.map(function (t) { return t[0]; }).indexOf(tab);
      if (i > 0) { var pb = h('button', { type: 'button', 'class': 'msb-nav' }, nextB, '← ' + TABS[i - 1][1]); pb.addEventListener('click', function () { tab = TABS[i - 1][0]; paint(true); nav.scrollIntoView({ block: 'nearest', behavior: 'smooth' }); }); }
      if (i < TABS.length - 1) { var nb = h('button', { type: 'button', 'class': 'msb-nav msb-nav-next' }, nextB, TABS[i + 1][1] + ' →'); nb.addEventListener('click', function () { tab = TABS[i + 1][0]; paint(true); nav.scrollIntoView({ block: 'nearest', behavior: 'smooth' }); }); }
    }
    function refresh(rebuild) { paint(!!rebuild); }
    // ug_builder.html#build-<tab> opens that dictionary's builder (links from the other pages)
    function fromHash(scroll) {
      var m = /^#build-(\w+)$/.exec(window.location.hash || '');
      if (!m || !TABS.some(function (t) { return t[0] === m[1]; })) return false;
      tab = m[1];
      if (scroll) setTimeout(function () { root.scrollIntoView({ block: 'start' }); }, 60);
      return true;
    }
    fromHash(true);
    window.addEventListener('hashchange', function () { if (fromHash(true)) paint(true); });
    paint(true);
  }

  var REG = { hero: heroWidget, tut: tutWidget, flow: flowWidget, quickstart: quickstartWidget, datafile: datafileWidget, residuals: residualsWidget, loop: loopWidget, sampling: samplingWidget, spectrum: spectrumWidget, discrim: discrimWidget, noise: noiseWidget, designspace: designspaceWidget, study: studyWidget };
  function boot() {
    document.querySelectorAll('.mdw[data-widget]').forEach(function (n) {
      if (n.dataset.ready) return;
      var f = REG[n.getAttribute('data-widget')];
      if (!f) return;
      n.dataset.ready = '1';
      try { f(n); } catch (e) {
        n.innerHTML = '<p class="mdw-note">This interactive figure could not be drawn in this browser.</p>';
        if (window.console) console.error('[middoe-widgets]', e);
      }
    });
  }
  if (document.readyState === 'loading') document.addEventListener('DOMContentLoaded', boot); else boot();
})();
