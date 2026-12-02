// Highlight the workflow-ribbon step that belongs to the current page/section.
document.addEventListener('DOMContentLoaded', function () {
  var here = window.location.pathname.split('/').pop() + window.location.hash;
  var page = window.location.pathname.split('/').pop();
  document.querySelectorAll('.md-ribbon a').forEach(function (a) {
    var target = a.getAttribute('href') || '';
    if (target === here || (!window.location.hash && target.split('#')[0] === page && a.dataset.first === '1')) {
      a.classList.add('md-current');
    }
  });
});

// Reveal cards and figures as they scroll into view (opacity/transform only: the layout never moves).
document.addEventListener('DOMContentLoaded', function () {
  if (!window.IntersectionObserver || (window.matchMedia && window.matchMedia('(prefers-reduced-motion: reduce)').matches)) return;
  var items = document.querySelectorAll('.bd-article .sd-card, .bd-article .mdw');
  var io = new IntersectionObserver(function (es) {
    es.forEach(function (e) { if (e.isIntersecting) { e.target.classList.add('md-shown'); io.unobserve(e.target); } });
  }, { rootMargin: '0px 0px -8% 0px' });
  items.forEach(function (n) {
    if (n.getBoundingClientRect().top < window.innerHeight) return;   // already visible: no animation
    n.classList.add('md-reveal'); io.observe(n);
  });
});

// Copy buttons (front page install command).
document.addEventListener('click', function (e) {
  var b = e.target.closest ? e.target.closest('.md-copy') : null;
  if (!b || !navigator.clipboard) return;
  navigator.clipboard.writeText(b.getAttribute('data-copy')).then(function () {
    b.textContent = 'Copied'; setTimeout(function () { b.textContent = 'Copy'; }, 1400);
  });
});

// The MIDDoE brand: wrap "MIDDoE" and MIDDoE versions (1.1.0, v1.1.0) in the page text, in their
// styles (middoe.css: .md-brand; .md-ver with .md-ver-100 for the 1.0 line or .md-ver-110 for the 1.1 line). Code, maths, figures and form fields are left alone.
(function () {
  var SKIP = /^(CODE|PRE|KBD|SAMP|SCRIPT|STYLE|TEXTAREA|INPUT|SELECT|OPTION|SVG|MATH|TITLE|BUTTON)$/;
  var SKIP_CLASS = /(^|\s)(md-brand|md-ver|math|MathJax|mjx-|headerlink|highlight|mdw|md-install)/;
  var RX = /\bMIDDoE\b|(?<![\w.])v?\d+\.\d+\.\d+(?!\w|\.\d)/g;   // a full stop may follow a version
  function skip(el) {
    for (var n = el; n && n.nodeType === 1; n = n.parentNode) {
      if (SKIP.test(n.nodeName.toUpperCase()) || SKIP_CLASS.test(n.getAttribute('class') || '') ||
          n.tagName.toLowerCase().indexOf('mjx') === 0) return true;
    }
    return false;
  }
  // the 1.0 line (1.0.x and earlier) or the 1.1 line toward the stable 2.0.0 (1.1 and later)
  function line(v) {
    var p = v.replace(/^v/, '').split('.').map(Number);
    return (p[0] > 1 || (p[0] === 1 && p[1] >= 1)) ? 'md-ver-110' : 'md-ver-100';
  }
  function brand(root) {
    var walker = document.createTreeWalker(root, NodeFilter.SHOW_TEXT, {
      acceptNode: function (t) {
        RX.lastIndex = 0;
        return RX.test(t.nodeValue) && !skip(t.parentNode) ? NodeFilter.FILTER_ACCEPT : NodeFilter.FILTER_REJECT;
      }
    });
    var nodes = [];
    while (walker.nextNode()) nodes.push(walker.currentNode);
    nodes.forEach(function (t) {
      var s = t.nodeValue, frag = document.createDocumentFragment(), last = 0, m;
      RX.lastIndex = 0;
      while ((m = RX.exec(s))) {
        if (m.index > last) frag.appendChild(document.createTextNode(s.slice(last, m.index)));
        var span = document.createElement('span');
        span.className = m[0] === 'MIDDoE' ? 'md-brand' : 'md-ver ' + line(m[0]);
        span.textContent = m[0];
        frag.appendChild(span);
        last = m.index + m[0].length;
      }
      if (last < s.length) frag.appendChild(document.createTextNode(s.slice(last)));
      t.parentNode.replaceChild(frag, t);
    });
  }
  document.addEventListener('DOMContentLoaded', function () { brand(document.body); });
})();

// ======================================================================= finishing touches
// Reading progress, "/" to search, copy buttons on code, BibTeX for the citations, where you are on
// the onboarding path, which tutorial group is in view, and a filter for the tutorials.
(function () {
  'use strict';
  function make(tag, cls, parent, text) {
    var e = document.createElement(tag);
    if (cls) e.className = cls;
    if (text !== undefined) e.textContent = text;
    if (parent) parent.appendChild(e);
    return e;
  }
  function copy(text, btn, label) {
    if (!navigator.clipboard) return;
    navigator.clipboard.writeText(text).then(function () {
      btn.textContent = 'Copied'; btn.classList.add('md-done');
      setTimeout(function () { btn.textContent = label; btn.classList.remove('md-done'); }, 1400);
    });
  }

  // ---- reading progress: a thin bar in the colours of the logo, on top of the page
  function progress() {
    var bar = make('div', 'md-progress', document.body);
    bar.setAttribute('aria-hidden', 'true');
    var tick = false;
    function paint() {
      tick = false;
      var d = document.documentElement, max = d.scrollHeight - d.clientHeight;
      bar.style.transform = 'scaleX(' + (max > 0 ? Math.min(1, d.scrollTop / max) : 0) + ')';
    }
    window.addEventListener('scroll', function () { if (!tick) { tick = true; requestAnimationFrame(paint); } }, { passive: true });
    paint();
  }

  // ---- "/" opens the search (as Ctrl+K does)
  function slash() {
    document.addEventListener('keydown', function (e) {
      if (e.key !== '/' || e.ctrlKey || e.metaKey || e.altKey) return;
      var t = e.target, tag = (t.tagName || '').toLowerCase();
      if (tag === 'input' || tag === 'textarea' || tag === 'select' || t.isContentEditable) return;
      var b = Array.prototype.find.call(document.querySelectorAll('.search-button__button'), function (x) { return x.offsetParent !== null; });
      if (b) { e.preventDefault(); b.click(); }
    });
  }

  // ---- a copy button on every code block
  function codeCopy() {
    document.querySelectorAll('.bd-article div.highlight').forEach(function (d) {
      if (d.closest('.mdw') || d.querySelector('.md-codecopy')) return;
      var pre = d.querySelector('pre');
      if (!pre) return;
      var b = make('button', 'md-codecopy', d, 'Copy');
      b.type = 'button'; b.setAttribute('aria-label', 'Copy the code');
      b.addEventListener('click', function () { copy(pre.innerText.replace(/\n$/, ''), b, 'Copy'); });
    });
  }

  // ---- BibTeX next to each citation (found by its DOI or handle)
  var BIB = {
    '10.1016/j.dche.2025.100276': [
      '@article{tabrizi2025middoe,',
      '  author  = {Tabrizi, Zuhair and Barbera, Elena and Leal da Silva, Wilson Ricardo and Bezzo, Fabrizio},',
      '  title   = {{MIDDoE}: An {MBDoE} {Python} package for model identification, discrimination, and calibration},',
      '  journal = {Digital Chemical Engineering},',
      '  volume  = {17},',
      '  pages   = {100276},',
      '  year    = {2025},',
      '  doi     = {10.1016/j.dche.2025.100276}',
      '}'],
    '10.1016/j.compchemeng.2026.109806': [
      '@article{tabrizi2026orbsem,',
      '  author  = {Tabrizi, Zuhair and Leal da Silva, Wilson Ricardo and Bezzo, Fabrizio},',
      '  title   = {Two novel criteria for model-based design of experiments in ill-conditioned systems},',
      '  journal = {Computers \\& Chemical Engineering},',
      '  volume  = {214},',
      '  pages   = {109806},',
      '  year    = {2026},',
      '  doi     = {10.1016/j.compchemeng.2026.109806}',
      '}'],
    '10.1021/acs.iecr.5c02835': [
      '@article{tabrizi2025wet,',
      '  author  = {Tabrizi, Zuhair and Rodriguez, C. and Barbera, Elena and Leal da Silva, Wilson Ricardo and Bezzo, Fabrizio},',
      '  title   = {Wet carbonation of industrial recycled concrete fines: experimental study and reaction kinetic modeling},',
      '  journal = {Industrial \\& Engineering Chemistry Research},',
      '  volume  = {64},',
      '  number  = {45},',
      '  pages   = {21412--21425},',
      '  year    = {2025},',
      '  doi     = {10.1021/acs.iecr.5c02835}',
      '}'],
    '10.1021/acssuschemeng.6c07731': [
      '@article{tabrizi2026ionic,',
      '  author  = {Tabrizi, Zuhair and Barbera, Elena and Leal da Silva, Wilson Ricardo and Bezzo, Fabrizio},',
      '  title   = {A multiscale and multiphase ionic-state kinetic model for direct aqueous carbonation of cementitious materials},',
      '  journal = {ACS Sustainable Chemistry \\& Engineering},',
      '  year    = {2026},',
      '  doi     = {10.1021/acssuschemeng.6c07731}',
      '}'],
    '11577/3602758': [
      '@phdthesis{bolourchian2026thesis,',
      '  author = {Bolourchian Tabrizi, S. Z.},',
      '  title  = {Optimisation of the experimental information for kinetic modelling of mineral carbonation reactions},',
      '  school = {University of Padova},',
      '  type   = {Doctoral thesis},',
      '  year   = {2026},',
      '  url    = {https://hdl.handle.net/11577/3602758}',
      '}'],
    '10.69997/sct.192104': [
      '@inproceedings{tabrizi2025package,',
      '  author    = {Tabrizi, S. Z. B. and Barbera, E. and Da Silva, W. R. L. and Bezzo, F.},',
      '  title     = {A {Python}/{Numpy}-based package to support model discrimination and identification},',
      '  booktitle = {Systems and Control Transactions},',
      '  editor    = {Van Impe, J. F. M. and others},',
      '  volume    = {4},',
      '  pages     = {1282--1287},',
      '  year      = {2025},',
      '  doi       = {10.69997/sct.192104}',
      '}']
  };
  function bibtex() {
    document.querySelectorAll('.bd-article p a.reference.external').forEach(function (a) {
      var href = a.getAttribute('href') || '';
      var key = Object.keys(BIB).find(function (k) { return href.indexOf(k) >= 0; });
      var nx = a.nextElementSibling;
      if (!key || (nx && nx.classList.contains('md-bib'))) return;
      var b = document.createElement('button');
      b.type = 'button'; b.className = 'md-bib'; b.textContent = 'BibTeX';
      b.title = 'Copy the BibTeX entry';
      b.addEventListener('click', function () { copy(BIB[key].join('\n'), b, 'BibTeX'); });
      a.parentNode.insertBefore(b, a.nextSibling);
      a.parentNode.insertBefore(document.createTextNode(' '), b);
    });
  }

  // ---- onboarding path: the steps already done are filled in, up to the current one
  function path() {
    document.querySelectorAll('.md-ribbon').forEach(function (r) {
      var links = Array.prototype.slice.call(r.querySelectorAll('a')), cur = -1;
      links.forEach(function (a, i) { if (a.classList.contains('md-current')) cur = i; });
      if (cur < 0) return;
      links.forEach(function (a, i) { if (i < cur) a.classList.add('md-done'); });
      r.querySelectorAll('.md-sep').forEach(function (s, i) { if (i < cur) s.classList.add('md-done'); });
    });
  }

  // ---- a ribbon of links to sections of this page: the section in view is highlighted
  function spy() {
    if (!window.IntersectionObserver) return;
    document.querySelectorAll('.md-ribbon').forEach(function (r) {
      var links = Array.prototype.filter.call(r.querySelectorAll('a'), function (a) { return (a.getAttribute('href') || '').charAt(0) === '#'; });
      if (links.length < 3) return;
      var targets = links.map(function (a) {
        var t = document.getElementById(a.getAttribute('href').slice(1));
        return t && t.tagName.toLowerCase() === 'span' ? (t.closest('section') || t) : t;
      });
      var shown = new Map();
      var io = new IntersectionObserver(function (es) {
        es.forEach(function (e) { shown.set(e.target, e.isIntersecting); });
        var k = -1;
        targets.forEach(function (t, i) { if (k < 0 && t && shown.get(t)) k = i; });
        if (k < 0) return;
        links.forEach(function (a, i) { a.classList.toggle('md-current', i === k); });
      }, { rootMargin: '-20% 0px -60% 0px' });
      targets.forEach(function (t) { if (t) io.observe(t); });
    });
  }

  // ---- tutorials: filter by version, by function, or by words in the title
  var FUNCS = ['expera', 'parmest', 'uncert', 'sensa', 'estima', 'mbdoe_pp', 'mbdoe_md', 'validation', 'save_rounds', 'run_postprocessing'];
  function gallery() {
    var tuts = Array.prototype.slice.call(document.querySelectorAll('.bd-article section.md-v100, .bd-article section.md-v110'));
    var anchor = document.querySelector('.bd-article nav.md-ribbon');
    if (tuts.length < 4 || !anchor) return;
    var info = tuts.map(function (s) {
      var head = s.querySelector('h2, h3, h4, h5');
      var tags = Array.prototype.map.call(s.querySelectorAll('.sd-badge'), function (b) { return b.textContent.trim(); });
      var nb = s.querySelectorAll('a[href*="colab.research.google.com"]').length || 1;   // notebooks in this entry
      return { s: s, nb: nb, v: s.classList.contains('md-v110') ? '110' : '100', tags: tags,
               words: ((head ? head.textContent : '') + ' ' + tags.join(' ')).toLowerCase() };
    });
    var have = FUNCS.filter(function (f) { return info.some(function (t) { return t.tags.indexOf(f) >= 0; }); });
    var st = { v: '', f: '', q: '' };

    var box = make('div', 'md-filter');
    box.setAttribute('role', 'search');
    anchor.parentNode.insertBefore(box, anchor.nextSibling);
    var top = make('div', 'md-filter-top', box);
    var q = make('input', 'md-filter-q', top);
    q.type = 'search'; q.placeholder = 'Filter the notebooks: a word, a function, a process…';
    q.setAttribute('aria-label', 'Filter the notebooks by words');
    var count = make('span', 'md-filter-n', top);
    var reset = make('button', 'md-chip md-chip-reset', top, 'Show all');
    reset.type = 'button';
    var rowV = make('div', 'md-chips', box), rowF = make('div', 'md-chips', box);
    make('span', 'md-chips-l', rowV, 'version');
    make('span', 'md-chips-l', rowF, 'uses');
    var chips = [];
    function chip(row, label, key, val, cls) {
      var b = make('button', 'md-chip' + (cls ? ' ' + cls : ''), row, label);
      b.type = 'button'; b.dataset.k = key; b.dataset.v = val;
      b.addEventListener('click', function () { st[key] = st[key] === val ? '' : val; apply(); });
      chips.push(b);
    }
    chip(rowV, 'v1.0.0', 'v', '100', 'md-chip-100');
    chip(rowV, 'v1.1.0', 'v', '110', 'md-chip-110');
    have.forEach(function (f) { chip(rowF, f, 'f', f); });
    chip(rowF, 'ORB · SEM', 'f', 'ORB');
    reset.addEventListener('click', function () { st = { v: '', f: '', q: '' }; q.value = ''; apply(); });
    q.addEventListener('input', function () { st.q = q.value.trim().toLowerCase(); apply(); });
    var total = info.reduce(function (a, t) { return a + t.nb; }, 0);
    // every section that holds notebooks (a group, "Tutorials", "Case studies"), but not the page itself
    var groups = Array.prototype.filter.call(document.querySelectorAll('.bd-article section'), function (g) {
      return tuts.indexOf(g) < 0 && !g.contains(box) && tuts.some(function (t) { return g.contains(t); });
    });

    function apply() {
      var n = 0;
      info.forEach(function (t) {
        var ok = (!st.v || t.v === st.v) &&
                 (!st.f || t.tags.some(function (g) { return g === st.f || (st.f === 'ORB' && g.indexOf('ORB') >= 0); })) &&
                 (!st.q || st.q.split(/\s+/).every(function (w) { return t.words.indexOf(w) >= 0; }));
        t.s.hidden = !ok;
        if (ok) n += t.nb;
      });
      groups.forEach(function (g) {   // a section whose notebooks are all hidden is hidden too
        g.hidden = !tuts.some(function (t) { return !t.hidden && g.contains(t); });
      });
      chips.forEach(function (b) { b.classList.toggle('md-on', st[b.dataset.k] === b.dataset.v); });
      var any = !!(st.v || st.f || st.q);
      count.textContent = any ? (n ? n + ' of ' + total + ' notebooks' : 'no notebook matches') : total + ' notebooks';
      reset.hidden = !any;
      box.classList.toggle('md-active', any);
    }
    apply();
  }

  function boot() {
    [progress, slash, codeCopy, bibtex, path, spy, gallery].forEach(function (f) {
      try { f(); } catch (e) { if (window.console) console.error('[middoe]', e); }
    });
  }
  if (document.readyState === 'loading') document.addEventListener('DOMContentLoaded', boot); else boot();
})();

// ======================================================================= front page: motion
// The rotating answer, numbers that count up, cards that play when they come into view, the round as
// a code walkthrough (steps advance by themselves until clicked), and a slight tilt of the hero figure.
(function () {
  'use strict';
  var REDUCED = !!(window.matchMedia && window.matchMedia('(prefers-reduced-motion: reduce)').matches);

  function inView(nodes, fn, margin) {
    if (!window.IntersectionObserver) { nodes.forEach(fn); return; }
    var io = new IntersectionObserver(function (es) {
      es.forEach(function (e) { if (e.isIntersecting) { fn(e.target); io.unobserve(e.target); } });
    }, { rootMargin: margin || '0px 0px -12% 0px' });
    nodes.forEach(function (n) { io.observe(n); });
  }

  function rotate() {
    document.querySelectorAll('.md-rot').forEach(function (r) {
      var items = Array.prototype.slice.call(r.children), k = 0;
      if (items.length < 2 || REDUCED) return;
      setInterval(function () {
        if (document.hidden) return;
        var cur = items[k], nx = items[(k + 1) % items.length];
        cur.classList.remove('md-on'); cur.classList.add('md-out');
        setTimeout(function () { cur.classList.remove('md-out'); }, 500);
        nx.classList.add('md-on');
        k = (k + 1) % items.length;
      }, 2800);
    });
  }

  function counters() {
    var nodes = Array.prototype.slice.call(document.querySelectorAll('[data-count]'));
    if (REDUCED) return;
    inView(nodes, function (n) {
      var to = +n.getAttribute('data-count'), t0 = null, dur = 1100;
      function f(ts) {
        if (t0 === null) t0 = ts;
        var a = Math.min(1, (ts - t0) / dur), e = 1 - Math.pow(1 - a, 3);
        n.textContent = String(Math.round(to * e));
        if (a < 1) requestAnimationFrame(f);
      }
      n.textContent = '0';
      requestAnimationFrame(f);
    }, '0px');
  }

  function play() {
    inView(Array.prototype.slice.call(document.querySelectorAll('.md-q, .md-spot')), function (n) { n.classList.add('md-in'); });
  }

  var CAP = [
    'Fit the unknown parameters to all the data so far: weighted least squares or maximum likelihood, with a choice of optimisers.',
    'How sure is each parameter? Confidence intervals, t-tests and correlations, from the Fisher matrix, the Hessian or a bootstrap.',
    'Design the next experiment: inputs, switching times and sampling times that shrink the uncertainty the most (D, A, E, ME, ORB or SEM).',
    'Run it, in silico as here or in the lab, add the data and start the next round. Rival models? mbdoe_md designs to tell them apart.'
  ];
  function showcase() {
    document.querySelectorAll('.md-show').forEach(function (box) {
      var steps = Array.prototype.slice.call(box.querySelectorAll('.md-show-steps button'));
      var lines = Array.prototype.slice.call(box.querySelectorAll('.md-ln'));
      var cap = box.querySelector('.md-show-cap');
      var k = 0, timer = null, STEP = 4500, visible = false, held = false;
      box.style.setProperty('--md-step', STEP + 'ms');
      function go(i) {
        k = i;
        steps.forEach(function (b, j) {
          var on = j === i;
          b.classList.toggle('md-on', on); b.setAttribute('aria-selected', on);
          if (on) { var bar = b.querySelector('i'); if (bar) { bar.style.animation = 'none'; void bar.offsetWidth; bar.style.animation = ''; } }
        });
        lines.forEach(function (l) { l.classList.toggle('md-on', +l.getAttribute('data-i') === i); });
        if (cap) cap.textContent = CAP[i];
      }
      function tick() { clearTimeout(timer); if (!visible || held || REDUCED) return; timer = setTimeout(function () { go((k + 1) % steps.length); tick(); }, STEP); }
      steps.forEach(function (b, i) {
        b.addEventListener('click', function () { held = true; box.classList.add('md-paused'); go(i); clearTimeout(timer); });
      });
      box.addEventListener('mouseleave', function () { if (held) { held = false; box.classList.remove('md-paused'); go(k); tick(); } });
      if (REDUCED) box.classList.add('md-paused');
      if (window.IntersectionObserver) {
        new IntersectionObserver(function (es) { visible = es[0].isIntersecting; if (visible) { go(k); tick(); } else clearTimeout(timer); }, { threshold: .35 }).observe(box);
      }
      go(0);
    });
  }

  function tilt() {
    if (REDUCED || !(window.matchMedia && window.matchMedia('(hover: hover) and (pointer: fine)').matches)) return;
    document.querySelectorAll('.md-land').forEach(function (hero) {
      var card = hero.querySelector('.md-tilt > .mdw'), bg = hero.querySelector('.md-land-bg');
      if (!card) return;
      var raf = null;
      hero.addEventListener('mousemove', function (e) {
        if (raf) return;
        raf = requestAnimationFrame(function () {
          raf = null;
          var r = hero.getBoundingClientRect(), x = (e.clientX - r.left) / r.width - .5, y = (e.clientY - r.top) / r.height - .5;
          card.style.transform = 'rotateY(' + (x * 6).toFixed(2) + 'deg) rotateX(' + (-y * 5).toFixed(2) + 'deg) translateZ(0)';
          if (bg) bg.style.transform = 'translate(' + (x * -14).toFixed(1) + 'px,' + (y * -10).toFixed(1) + 'px)';
        });
      });
      hero.addEventListener('mouseleave', function () { card.style.transform = ''; if (bg) bg.style.transform = ''; });
    });
  }

  function boot() {
    if (!document.querySelector('.md-land')) return;
    [rotate, counters, play, showcase, tilt].forEach(function (f) {
      try { f(); } catch (e) { if (window.console) console.error('[middoe]', e); }
    });
  }
  if (document.readyState === 'loading') document.addEventListener('DOMContentLoaded', boot); else boot();
})();

// ======================================================================= the live logo (front page)
// One animation loop moves the parts of the vector logo: each orbit drifts slowly about its centre,
// leans toward the pointer and turns with the scroll; the eye looks at the pointer and blinks now
// and then; a click sends the orbits round once. The version beside it is the release of this build.
(function () {
  'use strict';
  var REDUCED = !!(window.matchMedia && window.matchMedia('(prefers-reduced-motion: reduce)').matches);

  function release() {
    var v = (window.DOCUMENTATION_OPTIONS && window.DOCUMENTATION_OPTIONS.VERSION) || '';
    if (!v) { var m = document.querySelector('meta[name="docsearch:version"]'); v = m ? m.getAttribute('content') : ''; }
    return v;
  }
  function line(v) {
    var p = v.replace(/^v/, '').split('.').map(Number);
    return (p[0] > 1 || (p[0] === 1 && p[1] >= 1)) ? 'md-ver-110' : 'md-ver-100';
  }

  function logo(root) {
    var ver = root.querySelector('[data-release]');
    if (ver) {
      var v = release();
      if (v) { ver.textContent = v; ver.classList.remove('md-ver-100', 'md-ver-110'); ver.classList.add(line(v)); }
    }
    var art = root.querySelector('.md-logo-art'), svg = root.querySelector('svg');
    var nav = root.getAttribute('data-mode') === 'nav';      // the small logo in the top bar
    if (!svg) return;
    var orbits = Array.prototype.map.call(svg.querySelectorAll('.md-lg-o'), function (g, k) {
      var c = g.getAttribute('data-c').split(' ').map(Number);
      return { g: g, cx: c[0], cy: c[1], k: k };
    });
    var eye = svg.querySelector('.md-lg-eye'), pupil = svg.querySelector('.md-lg-pupil');
    var ec = eye.getAttribute('data-c').split(' ').map(Number);
    if (REDUCED) return;

    // pointer in logo coordinates (smoothed), scroll, a spin started by a click, blinks
    var px = 0, py = 0, tx = 0, ty = 0, lean = 0, tlean = 0, spin = 0, spinV = 0, t0 = performance.now();
    var nextBlink = t0 + 2600, blinkAt = -1, visible = true;
    window.addEventListener('pointermove', function (e) {
      var r = svg.getBoundingClientRect();
      var sx = 1016 / r.width, x = (e.clientX - r.left) * sx, y = (e.clientY - r.top) * sx;
      var dx = x - ec[0], dy = y - ec[1], d = Math.hypot(dx, dy) || 1, k = Math.min(1, d / 420);
      tx = dx / d * k; ty = dy / d * k;                        // where the eye looks (unit disc)
      tlean = Math.max(-1, Math.min(1, (e.clientX - (r.left + r.width / 2)) / (window.innerWidth / 2)));
    }, { passive: true });
    document.addEventListener('pointerleave', function () { tx = 0; ty = 0; tlean = 0; });
    if (!nav) art.addEventListener('click', function () { spinV += 9; blinkAt = performance.now(); });
    art.addEventListener('pointerenter', function () { blinkAt = performance.now(); if (nav) spinV += 6; });
    if (window.IntersectionObserver) new IntersectionObserver(function (es) { visible = es[0].isIntersecting; }).observe(root);

    function frame(now) {
      requestAnimationFrame(frame);
      if (!visible || document.hidden) return;
      var t = (now - t0) / 1000;
      px += (tx - px) * 0.12; py += (ty - py) * 0.12; lean += (tlean - lean) * 0.06;
      spinV *= 0.94; spin += spinV;
      // front page: 0 at the top, 1 once the hero is gone; top bar: the orbits sway as the page is read
      var sc = nav ? 0 : Math.min(1, (window.scrollY || 0) / (window.innerHeight * 0.9));
      orbits.forEach(function (o) {
        var drift = Math.sin(t * (0.35 + 0.13 * o.k) + o.k * 2.1) * 3.2;          // slow precession
        var a = drift + lean * (4 + 2 * o.k) * (o.k % 2 ? -1 : 1) + (nav ? 10 * Math.sin((window.scrollY || 0) / 240 + o.k * 1.4) * (o.k % 2 ? -1 : 1) : sc * (o.k === 2 ? -70 : 45 + 20 * o.k)) + spin * (o.k === 1 ? -1 : 1);
        o.g.setAttribute('transform', 'rotate(' + a.toFixed(2) + ' ' + o.cx + ' ' + o.cy + ')');
      });
      // blink: a quick close and open every few seconds
      if (now > nextBlink) { blinkAt = now; nextBlink = now + 3500 + Math.random() * 4000; }
      var b = blinkAt < 0 ? 1 : (function (u) { return u > 1 ? 1 : 1 - Math.sin(Math.PI * u) * 0.92; })((now - blinkAt) / 180);
      var dx = px * 9, dy = py * 7 + (nav ? 0 : sc * 6);
      pupil.setAttribute('transform', 'translate(' + dx.toFixed(2) + ' ' + dy.toFixed(2) + ')');
      eye.setAttribute('transform', 'translate(' + ec[0] + ' ' + ec[1] + ') scale(1 ' + b.toFixed(3) + ') translate(' + (-ec[0]) + ' ' + (-ec[1]) + ')');
    }
    requestAnimationFrame(frame);
  }

  function boot() { document.querySelectorAll('.md-logo, .md-navlogo').forEach(function (n) { try { logo(n); } catch (e) { if (window.console) console.error('[middoe]', e); } }); }
  if (document.readyState === 'loading') document.addEventListener('DOMContentLoaded', boot); else boot();
})();

// ======================================================================= menus that respond
// The top bar turns to frosted glass once the page scrolls and a soft light follows the pointer over
// it; in the top bar, the left menu and "On this page", a highlight glides to the item under the
// pointer and back to the current one; "On this page" also has a marker that slides to the section in
// view and a line that fills as the page is read.
(function () {
  'use strict';
  var REDUCED = !!(window.matchMedia && window.matchMedia('(prefers-reduced-motion: reduce)').matches);
  var FINE = !!(window.matchMedia && window.matchMedia('(hover: hover) and (pointer: fine)').matches);

  function header() {
    var hd = document.querySelector('.bd-header');
    if (!hd) return;
    var tick = false;
    function paint() { tick = false; hd.classList.toggle('md-scrolled', (window.scrollY || 0) > 8); }
    window.addEventListener('scroll', function () { if (!tick) { tick = true; requestAnimationFrame(paint); } }, { passive: true });
    paint();
    if (!FINE || REDUCED) return;
    hd.addEventListener('pointermove', function (e) {
      var r = hd.getBoundingClientRect();
      hd.style.setProperty('--md-mx', (e.clientX - r.left) + 'px');
      hd.style.setProperty('--md-my', (e.clientY - r.top) + 'px');
      hd.classList.add('md-lit');
    });
    hd.addEventListener('pointerleave', function () { hd.classList.remove('md-lit'); });
  }

  // a highlight that glides between the items of a list
  function glider(box, items, isCurrent, cls) {
    if (!box || !items.length) return null;
    var g = document.createElement('span');
    g.className = 'md-glide ' + (cls || '');
    g.setAttribute('aria-hidden', 'true');
    if (getComputedStyle(box).position === 'static') box.style.position = 'relative';
    box.appendChild(g);
    function to(el, instant) {
      if (!el) { g.classList.remove('md-on'); return; }
      var b = box.getBoundingClientRect(), r = el.getBoundingClientRect();
      if (instant || REDUCED) g.classList.add('md-jump');
      g.style.transform = 'translate(' + (r.left - b.left + box.scrollLeft) + 'px,' + (r.top - b.top + box.scrollTop) + 'px)';
      g.style.width = r.width + 'px'; g.style.height = r.height + 'px';
      g.classList.add('md-on');
      if (instant || REDUCED) { void g.offsetWidth; g.classList.remove('md-jump'); }
    }
    function home(instant) { to(items.filter(isCurrent)[0] || null, instant); }
    items.forEach(function (a) {
      a.addEventListener('pointerenter', function () { to(a); });
      a.addEventListener('focus', function () { to(a); });
    });
    box.addEventListener('pointerleave', function () { home(); });
    window.addEventListener('resize', function () { home(true); });
    home(true);
    return { home: home, to: to };
  }

  function topNav() {
    var nav = document.querySelector('.bd-header .navbar-header-items__center .navbar-nav');
    if (!nav) return;
    var links = Array.prototype.slice.call(nav.querySelectorAll(':scope > li > a.nav-link'));
    glider(nav, links, function (a) { return a.parentElement.classList.contains('current') || a.parentElement.classList.contains('active'); }, 'md-glide-top');
  }

  function sideNav() {
    var nav = document.querySelector('.md-globalnav .bd-toc-item');
    if (!nav) return;
    var links = Array.prototype.slice.call(nav.querySelectorAll('li > a'));
    var cur = function (a) { return a.classList.contains('current') || (a.parentElement.classList.contains('current') && !a.parentElement.querySelector('li.current')); };
    glider(nav, links, cur, 'md-glide-side');
    var c = links.filter(cur)[0];
    if (c) {
      c.classList.add('md-here');
      var sb = document.querySelector('.bd-sidebar-primary .sidebar-primary-items__start') || document.querySelector('.bd-sidebar-primary');
      if (sb && sb.scrollHeight > sb.clientHeight) {
        var r = c.getBoundingClientRect(), s = sb.getBoundingClientRect();
        if (r.bottom > s.bottom - 40 || r.top < s.top) sb.scrollTop += r.top - s.top - sb.clientHeight / 3;
      }
    }
  }

  function pageToc() {
    var nav = document.querySelector('#pst-page-toc-nav') || document.querySelector('.bd-sidebar-secondary nav.page-toc');
    if (!nav) return;
    var ul = nav.querySelector('ul');
    var links = Array.prototype.slice.call(nav.querySelectorAll('a.nav-link'));
    if (!ul || links.length < 2) return;
    nav.classList.add('md-toc');
    var line = document.createElement('span'); line.className = 'md-toc-line'; line.setAttribute('aria-hidden', 'true');
    var fill = document.createElement('span'); fill.className = 'md-toc-fill'; line.appendChild(fill);
    if (getComputedStyle(nav).position === 'static') nav.style.position = 'relative';
    nav.appendChild(line);
    var gl = glider(nav, links, function (a) { return a.classList.contains('active'); }, 'md-glide-toc');
    var mark = document.createElement('span'); mark.className = 'md-toc-mark'; mark.setAttribute('aria-hidden', 'true');
    nav.appendChild(mark);
    function place() {
      var act = links.filter(function (a) { return a.classList.contains('active'); });
      var a = act[act.length - 1];
      if (!a) { mark.classList.remove('md-on'); return; }
      var b = nav.getBoundingClientRect(), r = a.getBoundingClientRect();
      mark.style.transform = 'translateY(' + (r.top - b.top) + 'px)'; mark.style.height = r.height + 'px';
      mark.classList.add('md-on');
    }
    // the theme marks the section in view with .active: follow it
    var mo = new MutationObserver(function () { place(); if (gl && !nav.matches(':hover')) gl.home(); });
    links.forEach(function (a) { mo.observe(a, { attributes: true, attributeFilter: ['class'] }); });
    var top = links[0].getBoundingClientRect().top - nav.getBoundingClientRect().top;
    line.style.top = top + 'px';
    line.style.height = (links[links.length - 1].getBoundingClientRect().bottom - links[0].getBoundingClientRect().top) + 'px';
    var tick = false;
    function prog() {
      tick = false;
      var d = document.documentElement, max = d.scrollHeight - d.clientHeight;
      fill.style.transform = 'scaleY(' + (max > 0 ? Math.min(1, d.scrollTop / max) : 0) + ')';
    }
    window.addEventListener('scroll', function () { if (!tick) { tick = true; requestAnimationFrame(prog); } }, { passive: true });
    prog(); place();
  }

  function boot() {
    [header, topNav, sideNav, pageToc].forEach(function (f) { try { f(); } catch (e) { if (window.console) console.error('[middoe]', e); } });
  }
  if (document.readyState === 'loading') document.addEventListener('DOMContentLoaded', boot); else boot();
  window.addEventListener('load', function () { window.dispatchEvent(new Event('resize')); });   // after the fonts: re-measure
})();
