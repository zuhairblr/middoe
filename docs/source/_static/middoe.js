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
