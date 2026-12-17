/* The live MIDDoE brand of the documentation: the MIDDoE logo (its orbits drift and lean toward the pointer,
   the eye follows it and blinks, a click sends the orbits round once), and beside it "Code" over falling code,
   with a coral caret.
   Markup:  <span data-mb-lockup="code|logo" data-mb-mode="nav|hero" data-mb-version="auto"></span>
            <div data-mb-rain></div>      falling code filling its box (the front page) */
(function () {
  'use strict';
  const LOGO_SVG = "<svg class=\"md-logo-svg\" aria-hidden=\"true\" focusable=\"false\" viewBox=\"0 0 1016 671\"><defs><linearGradient id=\"mdlg-o\" gradientUnits=\"userSpaceOnUse\" x1=\"90\" y1=\"40\" x2=\"1000\" y2=\"420\"><stop offset=\"0\" style=\"stop-color:var(--lg-o0)\"/><stop offset=\".55\" style=\"stop-color:var(--lg-o1)\"/><stop offset=\"1\" style=\"stop-color:var(--lg-o2)\"/></linearGradient><linearGradient id=\"mdlg-o2\" gradientUnits=\"userSpaceOnUse\" x1=\"760\" y1=\"30\" x2=\"160\" y2=\"360\"><stop offset=\"0\" style=\"stop-color:var(--lg-o2)\"/><stop offset=\".5\" style=\"stop-color:var(--lg-o1)\"/><stop offset=\"1\" style=\"stop-color:var(--lg-o0)\"/></linearGradient><radialGradient id=\"mdlg-p\" cx=\".38\" cy=\".35\" r=\".7\"><stop offset=\"0\" stop-color=\"#ffb3b3\"/><stop offset=\".45\" stop-color=\"#d6262c\"/><stop offset=\"1\" stop-color=\"#5c0000\"/></radialGradient></defs><g class=\"md-lg-orbits\"><g class=\"md-lg-o\" data-c=\"564.5 230.3\"><ellipse class=\"md-lg-orbit\" cx=\"564.5\" cy=\"230.3\" rx=\"476\" ry=\"53.7\" transform=\"rotate(25 564.5 230.3)\" stroke=\"url(#mdlg-o)\" stroke-width=\"10\" pathLength=\"1\"/></g><g class=\"md-lg-o\" data-c=\"459 196.7\"><ellipse class=\"md-lg-orbit\" cx=\"459\" cy=\"196.7\" rx=\"305.9\" ry=\"34.5\" transform=\"rotate(-30 459 196.7)\" stroke=\"url(#mdlg-o2)\" stroke-width=\"8\" pathLength=\"1\"/></g><g class=\"md-lg-o\" data-c=\"468.5 180.3\"><ellipse class=\"md-lg-orbit\" cx=\"468.5\" cy=\"180.3\" rx=\"120.7\" ry=\"37.7\" transform=\"rotate(85.1 468.5 180.3)\" stroke=\"url(#mdlg-o)\" stroke-width=\"6\" pathLength=\"1\"/></g></g><g class=\"md-lg-eye\" data-c=\"471 190\"><path class=\"md-lg-almond\" d=\"M418 214 Q458 150 524 166 Q484 232 418 214 Z\" stroke-width=\"6\" stroke-linejoin=\"round\"/><g class=\"md-lg-pupil\"><circle cx=\"471\" cy=\"190\" r=\"17\" fill=\"url(#mdlg-p)\"/><circle cx=\"465\" cy=\"184\" r=\"4.5\" fill=\"#fff\" opacity=\".9\"/></g></g><g class=\"md-lg-letters\"><path class=\"md-lg-mid md-lg-l\" d=\"M118.5,320.0 L155.5,320.0 L156.9,320.5 L209.4,548.5 L210.5,550.1 L332.2,320.5 L333.5,320.0 L376.5,320.0 L377.2,320.5 L377.2,660.5 L376.5,661.0 L333.5,661.0 L332.2,660.5 L332.0,403.5 L331.5,402.2 L194.5,660.5 L192.2,652.5 L134.5,401.1 L133.4,402.5 L50.5,660.2 L49.5,661.0 L6.5,661.0 L5.4,660.5 L117.1,321.5Z\"/><path class=\"md-lg-mid md-lg-l\" d=\"M478.5,318.1 L528.5,318.2 L546.5,319.1 L565.5,321.1 L583.5,324.2 L602.5,329.1 L621.5,336.2 L636.5,343.2 L651.5,352.4 L668.5,365.9 L678.5,375.9 L689.0,388.5 L698.0,402.5 L704.9,416.5 L710.8,432.5 L714.9,449.5 L717.8,469.5 L718.8,488.5 L718.0,508.5 L715.9,525.5 L711.7,543.5 L707.7,556.5 L700.5,573.5 L692.5,587.5 L683.0,600.5 L677.8,606.5 L672.2,612.5 L659.5,623.9 L646.5,633.0 L632.5,640.8 L615.5,647.8 L598.5,652.7 L581.5,655.9 L565.5,657.8 L540.5,659.0 L430.5,659.0 L429.6,658.5ZM518.5,359.1 L482.0,617.5 L482.5,618.5 L522.5,618.5 L545.5,617.8 L568.5,615.7 L588.5,611.9 L598.5,608.9 L608.5,604.8 L619.3,598.5 L629.5,590.7 L638.7,581.5 L645.7,572.5 L653.8,559.5 L659.5,547.5 L663.9,534.5 L667.7,518.5 L668.7,510.5 L669.7,500.5 L669.9,482.5 L668.9,468.5 L666.9,455.5 L662.5,440.5 L658.7,431.5 L656.5,426.6 L649.1,414.5 L641.9,405.5 L636.5,400.0 L628.3,392.5 L617.5,384.3 L604.5,376.2 L592.5,370.5 L574.5,364.3 L565.5,362.1 L551.5,360.0 L534.5,359.0Z\"/><path class=\"md-lg-bar md-lg-l\" d=\"M427.5,320.0 L473.5,320.0 L474.2,320.5 L473.8,324.5 L426.3,660.5 L425.5,661.0 L380.5,661.0 L379.6,660.5 L380.2,655.5 L427.0,320.5Z\"/><path class=\"md-lg-doe md-lg-l\" d=\"M725.5,514.0 L746.5,514.0 L759.5,515.1 L773.5,518.2 L782.5,521.3 L793.5,527.4 L803.3,535.5 L810.7,544.5 L815.9,554.5 L819.7,567.5 L820.9,578.5 L820.6,591.5 L819.6,598.5 L816.8,609.5 L813.8,616.5 L810.9,621.5 L804.5,630.2 L800.2,634.5 L793.5,639.7 L781.5,645.9 L767.5,649.7 L758.5,650.8 L707.5,651.0 L705.4,650.5 L722.2,529.5 L724.4,515.5ZM741.5,531.1 L740.3,532.5 L739.3,539.5 L726.3,632.5 L727.5,633.9 L748.5,633.8 L764.5,632.1 L773.5,629.8 L782.5,625.0 L788.5,619.7 L793.9,612.5 L796.9,606.5 L799.7,598.5 L800.9,592.5 L801.2,578.5 L800.8,572.5 L799.8,567.5 L797.8,561.5 L792.6,552.5 L787.1,546.5 L778.5,540.0 L769.5,535.4 L759.5,532.4 L750.5,531.2Z\"/><path class=\"md-lg-doe md-lg-l\" d=\"M865.5,556.4 L870.5,556.3 L875.5,557.0 L884.5,560.2 L891.3,565.5 L895.9,571.5 L898.8,577.5 L900.8,584.5 L901.9,594.5 L900.8,608.5 L898.8,617.5 L894.7,627.5 L889.7,635.5 L883.0,642.5 L875.5,647.7 L870.5,649.8 L861.5,651.4 L853.5,651.2 L844.5,648.7 L839.5,645.7 L833.2,639.5 L830.1,634.5 L827.1,626.5 L825.9,620.5 L825.9,601.5 L827.2,594.5 L829.2,587.5 L832.3,580.5 L839.1,570.5 L844.5,565.1 L851.5,560.3 L857.5,557.9ZM864.5,570.3 L860.5,572.0 L857.5,574.1 L854.0,577.5 L851.2,581.5 L847.1,589.5 L845.3,594.5 L843.1,605.5 L843.0,619.5 L845.1,627.5 L848.3,632.5 L850.5,634.9 L853.5,636.8 L856.5,637.8 L861.5,637.8 L864.5,636.9 L869.5,634.1 L873.5,630.2 L876.9,625.5 L879.6,620.5 L881.8,614.5 L883.7,606.5 L883.8,587.5 L882.7,582.5 L881.0,578.5 L878.5,574.8 L874.5,571.5 L870.5,570.1Z\"/><path class=\"md-lg-doe md-lg-l\" d=\"M923.5,514.4 L925.5,514.0 L993.5,514.0 L995.4,514.5 L993.6,530.5 L992.5,531.1 L940.5,531.1 L939.5,531.2 L938.5,532.5 L933.0,572.5 L933.5,573.1 L935.5,573.1 L979.5,573.1 L980.5,573.5 L980.9,574.5 L979.0,589.5 L977.5,590.6 L931.5,590.5 L930.5,591.0 L929.2,596.5 L924.1,632.5 L924.5,633.5 L925.5,633.9 L994.5,633.9 L995.5,634.5 L993.3,649.5 L992.5,650.9 L905.5,651.0 L903.9,650.5 L907.3,624.5Z\"/></g></svg>";
  const WAVES_WORD = "";
  const CODE_WORD = "<svg class=\"mb-word-svg\" viewBox=\"0 0 1228 406\" aria-hidden=\"true\"><path transform=\"translate(81.5 375)\" d=\"M292.6,-49.5L294.9,-42.5L287.8,-25.2Q238.5,10.0 173.6,10.0Q126.0,10.0 93.1,-8.0Q60.2,-26.0 44.4,-58.6Q28.5,-91.3 28.5,-136.1Q28.5,-173.4 38.7,-205.5Q48.8,-237.6 67.2,-261.4Q85.6,-285.2 111.2,-303.5Q136.8,-321.8 162.8,-331.6Q188.8,-341.3 223.1,-341.3Q276.9,-341.3 321.4,-322.8L322.3,-320.1Q315.2,-299.4 310.4,-253.3L308.5,-251.4L298.5,-251.4L296.6,-253.3Q296.6,-284.8 295.9,-290.5Q266.2,-316.1 210.3,-316.1Q187.9,-316.1 166.8,-310.6Q145.8,-305.1 129.5,-292.7Q113.3,-280.2 100.5,-258.8Q87.8,-237.4 79.7,-208.9Q71.6,-180.5 71.6,-145.6Q71.6,-80.9 103.4,-48.3Q135.1,-15.7 189.1,-15.7Q241.9,-15.7 292.6,-49.5ZM334.2,-66.4Q334.2,-111.8 349.7,-149.1Q365.1,-186.5 396.9,-208.5Q428.7,-230.5 458.8,-230.5Q486.4,-230.5 505.2,-213.7Q524.0,-197.0 524.0,-156.3Q524.0,-116.3 506.3,-75.4Q488.6,-34.5 457.7,-13.5Q426.8,7.4 397.0,7.4Q377.3,7.4 362.5,-1.8Q347.8,-11.0 341.0,-26.7Q334.2,-42.5 334.2,-66.4ZM372.3,-69.7Q372.3,-49.2 376.3,-37.2Q380.3,-25.2 390.5,-18.0Q400.8,-10.7 415.8,-10.7Q431.5,-10.7 443.4,-19.0Q455.3,-27.3 466.0,-49.9Q476.7,-72.5 481.6,-100.5Q486.4,-128.5 486.4,-152.0Q486.4,-173.6 481.4,-186.7Q476.5,-199.8 466.6,-206.4Q456.9,-213.1 443.1,-213.1Q406.5,-213.1 389.4,-169.2Q372.3,-125.4 372.3,-69.7ZM447.9,-244.8L447.9,-244.8ZM403.9,26.0L403.9,26.0ZM771.4,-349.9L777.3,-345.4Q766.1,-298.3 751.9,-230.0L723.8,-95.8Q717.2,-61.6 715.5,-47.3Q715.0,-42.9 715.0,-38.1Q715.0,-26.6 721.7,-26.6Q730.7,-26.6 759.5,-49.5L762.1,-48.8L764.5,-43.3L763.8,-40.2Q741.6,-20.9 720.2,-7.2Q698.9,6.4 689.8,6.4Q684.8,6.4 681.6,1.1Q678.4,-4.3 678.4,-15.0Q678.4,-23.8 681.8,-41.5Q685.3,-59.2 694.6,-98.0L693.4,-98.3Q667.7,-55.0 632.1,-24.3Q596.6,6.4 576.6,6.4Q569.5,6.4 564.4,1.4Q559.5,-3.6 556.4,-16.9Q553.2,-30.2 553.2,-45.0Q553.2,-65.2 559.9,-96.5Q566.6,-128.0 576.8,-150.9Q587.0,-173.8 597.2,-185.5Q607.3,-197.2 624.2,-208.6Q641.1,-220.1 653.3,-225.0Q665.5,-230.0 678.4,-230.0Q692.2,-230.0 718.3,-224.1L730.7,-296.2Q732.6,-305.1 732.6,-311.4Q732.6,-316.6 728.9,-318.7Q725.3,-320.9 715.7,-320.9L695.7,-321.1L693.8,-323.0L694.6,-329.0L696.5,-331.1Q740.9,-338.3 771.4,-349.9ZM713.8,-196.7Q691.5,-208.4 667.7,-208.4Q653.0,-208.4 643.7,-205.1Q634.6,-201.9 630.0,-197.1Q625.3,-192.4 617.8,-176.6Q610.3,-160.8 603.2,-137.8Q596.1,-114.9 592.1,-92.6Q588.3,-70.4 588.3,-49.7Q588.3,-36.8 590.8,-31.8Q593.5,-26.9 598.9,-26.9Q608.0,-26.9 624.6,-37.4Q649.8,-53.5 669.8,-80.6Q689.8,-107.8 699.8,-138.5Q704.3,-152.5 713.8,-196.7ZM945.0,-50.9L947.7,-45.0L947.1,-41.9Q888.7,7.6 848.0,7.6Q834.6,7.6 820.9,0.3Q807.1,-6.9 800.3,-20.5Q793.5,-34.0 793.5,-55.2Q793.5,-84.9 803.4,-118.6Q813.3,-152.2 823.1,-168.3Q833.0,-184.4 852.7,-198.5Q872.5,-212.7 890.2,-221.3Q907.9,-230.0 924.6,-230.0Q942.6,-230.0 954.1,-220.5Q965.5,-211.0 965.5,-194.1Q965.5,-174.8 954.5,-158.5Q943.6,-142.3 914.6,-127.7Q885.6,-113.3 845.1,-104.0L834.0,-101.3Q829.2,-78.5 829.2,-63.3Q829.2,-41.9 838.7,-29.2Q848.2,-16.7 865.3,-16.7Q897.4,-16.7 942.4,-51.8L945.0,-50.9ZM835.6,-113.0Q860.6,-117.5 883.1,-127.1Q905.6,-136.8 917.5,-152.8Q929.6,-168.9 929.6,-185.6Q929.6,-198.4 923.1,-204.5Q916.7,-210.8 907.7,-210.8Q897.7,-210.8 884.2,-205.1Q870.8,-199.3 860.4,-184.1Q850.1,-168.9 835.6,-113.0ZM900.6,-244.8L900.6,-244.8ZM856.6,26.0L856.6,26.0Z\"/><rect class=\"mb-caret\" x=\"1081.0\" y=\"34.0\" width=\"36.5\" height=\"341.0\" rx=\"11.0\"/></svg>";

  const REDUCED = !!(window.matchMedia && window.matchMedia('(prefers-reduced-motion: reduce)').matches);
  const dark = () => document.documentElement.getAttribute('data-theme') === 'dark';
  let uid = 0;

  // one clock for everything, paused for what is out of sight
  const jobs = new Set();
  let running = false;
  function loop(now) {
    if (!jobs.size) { running = false; return; }
    requestAnimationFrame(loop);
    if (document.hidden) return;
    jobs.forEach(j => { if (!j.el.isConnected) { jobs.delete(j); return; } if (j.on) j.fn(now); });
  }
  function every(el, fn) {
    const j = { el, fn, on: true };
    jobs.add(j);
    if ('IntersectionObserver' in window) new IntersectionObserver(es => { j.on = es[0].isIntersecting; }).observe(el);
    if (!running) { running = true; requestAnimationFrame(loop); }
  }

  // ------------------------------------------------------------------ the logo
  function logo(mode) {
    const id = 'mb' + (++uid);
    const root = document.createElement('span');
    root.className = 'mb-logo mb-logo-' + mode;
    root.innerHTML = '<span class="mb-logo-art">' + LOGO_SVG.replace(/md-lg-/g, 'mb-lg-').replace(/mdlg-/g, id + '-')
      .replace('md-logo-svg', 'mb-logo-svg') + '</span>';
    const art = root.firstChild, svg = root.querySelector('svg');
    const orbits = Array.from(svg.querySelectorAll('.mb-lg-o')).map((g, k) => {
      const c = g.getAttribute('data-c').split(' ').map(Number);
      return { g, cx: c[0], cy: c[1], k };
    });
    const eye = svg.querySelector('.mb-lg-eye'), pupil = svg.querySelector('.mb-lg-pupil');
    const ec = eye.getAttribute('data-c').split(' ').map(Number);
    if (REDUCED) return root;
    const nav = mode === 'nav';
    let px = 0, py = 0, tx = 0, ty = 0, lean = 0, tlean = 0, spin = 0, spinV = 0;
    const t0 = performance.now();
    let nextBlink = t0 + 2400 + Math.random() * 1500, blinkAt = -1;
    window.addEventListener('pointermove', e => {
      const r = svg.getBoundingClientRect();
      if (!r.width) return;
      const s = 1016 / r.width, x = (e.clientX - r.left) * s, y = (e.clientY - r.top) * s;
      const dx = x - ec[0], dy = y - ec[1], d = Math.hypot(dx, dy) || 1, k = Math.min(1, d / 420);
      tx = dx / d * k; ty = dy / d * k;
      tlean = Math.max(-1, Math.min(1, (e.clientX - (r.left + r.width / 2)) / (window.innerWidth / 2)));
    }, { passive: true });
    art.addEventListener('click', () => { spinV += nav ? 6 : 9; blinkAt = performance.now(); });
    art.addEventListener('pointerenter', () => { blinkAt = performance.now(); if (nav) spinV += 6; });
    every(root, now => {
      const t = (now - t0) / 1000;
      px += (tx - px) * .12; py += (ty - py) * .12; lean += (tlean - lean) * .06;
      spinV *= .94; spin += spinV;
      for (const o of orbits) {
        const drift = Math.sin(t * (.35 + .13 * o.k) + o.k * 2.1) * 3.2;
        const a = drift + lean * (4 + 2 * o.k) * (o.k % 2 ? -1 : 1) + spin * (o.k === 1 ? -1 : 1);
        o.g.setAttribute('transform', 'rotate(' + a.toFixed(2) + ' ' + o.cx + ' ' + o.cy + ')');
      }
      if (now > nextBlink) { blinkAt = now; nextBlink = now + 3500 + Math.random() * 4000; }
      const u = blinkAt < 0 ? 2 : (now - blinkAt) / 180;
      const b = u > 1 ? 1 : 1 - Math.sin(Math.PI * u) * .92;
      pupil.setAttribute('transform', 'translate(' + (px * 9).toFixed(2) + ' ' + (py * 7).toFixed(2) + ')');
      eye.setAttribute('transform', 'translate(' + ec[0] + ' ' + ec[1] + ') scale(1 ' + b.toFixed(3) + ') translate(' + (-ec[0]) + ' ' + (-ec[1]) + ')');
    });
    return root;
  }

  // ------------------------------------------------------------------ contour lines
  function waves(panel) {
    const NS = 'http://www.w3.org/2000/svg', W = 200, H = 40, N = 6;
    const svg = document.createElementNS(NS, 'svg');
    svg.setAttribute('class', 'mb-waves'); svg.setAttribute('viewBox', `0 0 ${W} ${H}`);
    svg.setAttribute('preserveAspectRatio', 'none'); svg.setAttribute('aria-hidden', 'true');
    const gid = 'mbw' + (++uid);
    svg.innerHTML = `<defs><linearGradient id="${gid}" x1="0" y1="0" x2="1" y2="0"><stop offset="0" class="mb-s0"/>` +
      `<stop offset=".6" class="mb-s1"/><stop offset="1" class="mb-s2"/></linearGradient></defs>`;
    const paths = [];
    for (let i = 0; i < N; i++) {
      const p = document.createElementNS(NS, 'path');
      p.setAttribute('fill', 'none'); p.setAttribute('stroke', `url(#${gid})`); p.setAttribute('vector-effect', 'non-scaling-stroke');
      p.setAttribute('stroke-opacity', (.3 + .4 * Math.sin(Math.PI * (i + 1) / (N + 1))).toFixed(2));
      svg.appendChild(p); paths.push(p);
    }
    panel.appendChild(svg);
    const y = (i, x, t) => (i + .5) * H / N + 2.6 * Math.sin(x * .045 + t * 1.4 + i * .6) + 1.2 * Math.sin(x * .11 - t * .9 + i * 1.3);
    const draw = t => paths.forEach((p, i) => {
      let d = ''; for (let x = 0; x <= W; x += 8) d += (x ? 'L' : 'M') + x + ',' + y(i, x, t).toFixed(2);
      p.setAttribute('d', d);
    });
    let t = Math.random() * 6, last = 0;
    draw(t);
    if (!REDUCED) every(panel, now => { if (now - last > 45) { t += .03; draw(t); last = now; } });
  }

  // ------------------------------------------------------------------ Code: falling code
  const GLYPHS = ('θ σ ∂ ∫ ∑ ∇ λ μ ε τ φ 0 1 2 3 4 5 6 7 8 9 0 1 = + − × / ( ) [ ] { } : . _ < > ' +
                  'd t x y k f def for in np ode fit dt θ̂ ∂t').split(' ');
  // the spectrum, light on dark and deep on paper
  const SPEC_D = [[157, 180, 234], [224, 68, 74], [255, 176, 160]], SPEC_L = [[36, 60, 108], [156, 12, 12], [252, 108, 108]];
  function specAt(u, d) {
    const S = d ? SPEC_D : SPEC_L, k = u < .6 ? 0 : 1, f = k ? (u - .6) / .4 : u / .6;
    return S[k].map((c, i) => Math.round(c + (S[k + 1][i] - c) * f));
  }
  function rain(host, o) {
    o = o || {};
    const cv = document.createElement('canvas');
    cv.className = 'mb-rain-canvas'; cv.setAttribute('aria-hidden', 'true');
    host.appendChild(cv);
    const X = cv.getContext('2d');
    let W = 0, H = 0, fs = 10, cols = [], dpr = 1;
    const rnd = Math.random;
    const glyph = () => GLYPHS[(rnd() * GLYPHS.length) | 0];
    function setup() {
      const r = host.getBoundingClientRect();
      dpr = Math.min(2, window.devicePixelRatio || 1);
      W = Math.max(1, r.width); H = Math.max(1, r.height);
      cv.width = Math.round(W * dpr); cv.height = Math.round(H * dpr);
      fs = o.size || Math.max(6, Math.min(15, H / 5.2));
      const step = fs * (o.spread || 1.05), n = Math.ceil(W / step);
      cols = [];
      for (let i = 0; i < n; i++) cols.push(column(i * step + step / 2, true));
    }
    function column(x, first) {
      const len = 4 + ((rnd() * (o.trail || 9)) | 0);
      return { x, y: first ? rnd() * (H + len * fs) - len * fs : -rnd() * H * .8,
               v: (o.speed || 1) * fs * (1.2 + rnd() * 2.2), len, g: Array.from({ length: len }, glyph),
               gone: Array.from({ length: len }, () => rnd() < .18), pause: 0 };
    }
    setup();
    if ('ResizeObserver' in window) new ResizeObserver(setup).observe(host);
    let last = performance.now();
    function draw(now) {
      const dt = Math.min(.08, (now - last) / 1000); last = now;
      X.setTransform(dpr, 0, 0, dpr, 0, 0);
      X.clearRect(0, 0, W, H);
      X.font = `${fs}px "JetBrains Mono", "Cascadia Code", Consolas, monospace`;
      X.textAlign = 'center'; X.textBaseline = 'middle';
      const d = dark();
      for (let i = 0; i < cols.length; i++) {
        const c = cols[i];
        if (c.pause > 0) { c.pause -= dt; continue; }
        c.y += c.v * dt;
        if (rnd() < .06) { const k = (rnd() * c.len) | 0; c.g[k] = glyph(); }          // glyphs change
        if (rnd() < .03) { const k = (rnd() * c.len) | 0; c.gone[k] = !c.gone[k]; }    // and drop out, now and then
        const rgb = specAt(c.x / W, d);
        for (let k = 0; k < c.len; k++) {
          const yy = c.y - k * fs * 1.05;
          if (yy < -fs || yy > H + fs || c.gone[k]) continue;
          const a = k === 0 ? 1 : Math.pow(1 - k / c.len, 1.4) * .8;
          X.fillStyle = k === 0 ? (d ? `rgba(255,236,230,${.95 * (o.alpha || 1)})` : `rgba(${rgb},${o.alpha || 1})`)
                                : `rgba(${rgb},${a * (o.alpha || 1)})`;
          X.fillText(c.g[k], c.x, yy);
        }
        if (c.y - c.len * fs > H) { cols[i] = column(c.x, false); cols[i].pause = rnd() * 1.2; }
      }
    }
    draw(last);
    if (!REDUCED) every(host, draw);
  }

  // ------------------------------------------------------------------ the lockup
  function lockup(el) {
    if (el.__mb) return;
    el.__mb = 1;
    const kind = el.getAttribute('data-mb-lockup') || 'logo', mode = el.getAttribute('data-mb-mode') || 'nav';
    let ver = el.getAttribute('data-mb-version');
    if (ver === 'auto') {                                   // a Sphinx build's release
      let o = window.DOCUMENTATION_OPTIONS;
      try { if (!o) o = DOCUMENTATION_OPTIONS; } catch (e) { /* not a Sphinx page */ }   // a global const is not on window
      const m = document.querySelector('meta[name="docsearch:version"]');
      ver = ((o && o.VERSION) || (m && m.getAttribute('content')) || '').replace(/^v/, '');
    }
    el.innerHTML = '';
    el.classList.add('mb-lockup', 'mb-' + mode, 'mb-k-' + kind);
    el.appendChild(logo(mode));
    if (kind === 'waves' || kind === 'code') {
      const panel = document.createElement('span');
      panel.className = 'mb-panel mb-panel-' + kind;
      const bg = document.createElement('span'); bg.className = 'mb-panel-bg';
      panel.appendChild(bg);
      if (kind === 'waves') waves(bg); else rain(bg, { size: mode === 'hero' ? 11 : 7, trail: mode === 'hero' ? 7 : 5, speed: .7, spread: .95 });
      const w = document.createElement('span');
      w.className = 'mb-word'; w.innerHTML = kind === 'waves' ? WAVES_WORD : CODE_WORD;
      // the word keeps to the left of its box whatever size a browser gives the box (older iPhone Safari made it 300 px)
      const ws = w.querySelector('svg'); if (ws) ws.setAttribute('preserveAspectRatio', 'xMinYMid meet');
      panel.appendChild(w);
      el.appendChild(panel);
    }
    if (ver) {
      const v = document.createElement('span');
      v.className = 'mb-ver'; v.textContent = ver;
      el.appendChild(v);
    }
  }

  function boot() {
    document.querySelectorAll('[data-mb-lockup]').forEach(el => { try { lockup(el); } catch (e) { console.error('[md-brand]', e); } });
    document.querySelectorAll('[data-mb-rain]').forEach(el => {
      if (el.__mb) return; el.__mb = 1;
      try { rain(el, { size: +el.getAttribute('data-mb-size') || 15, trail: 14, alpha: +el.getAttribute('data-mb-alpha') || .55, spread: 1.6, speed: .55 }); }
      catch (e) { console.error('[md-brand]', e); }
    });
  }
  window.mdBrand = { lockup, rain, boot };
  if (document.readyState === 'loading') document.addEventListener('DOMContentLoaded', boot); else boot();
})();
