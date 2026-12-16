# Configuration file for the Sphinx documentation builder.

import os
import sys
sys.path.insert(0, os.path.abspath('../..'))

# -- Project information -----------------------------------------------------
project = 'MIDDoE'
copyright = '2025, Zuhair Tabrizi, CAPE-Lab University of Padova'
author = 'Zuhair Tabrizi, Elena Barbera, Wilson Ricardo Leal Da Silva, Fabrizio Bezzo'
# Shown version = the version in pyproject.toml (the one being released), so the docs never claim
# another one; the installed package's metadata is the fallback.
def _project_version():
    import re
    try:
        with open(os.path.join(os.path.dirname(os.path.abspath(__file__)), '..', '..', 'pyproject.toml'),
                  encoding='utf-8') as f:
            m = re.search(r'^version\s*=\s*"([^"]+)"', f.read(), re.M)
        if m:
            return m.group(1)
    except OSError:
        pass
    try:
        from importlib.metadata import version as _pkg_version
        return _pkg_version('middoe')
    except Exception:
        return ''


release = _project_version()
version = release

# Version badge on the front page, written from the version above: a badge that asks PyPI is
# cached by the badge service for hours and shows the previous release after a new one.
rst_epilog = f"""
.. |pypi| image:: https://img.shields.io/badge/PyPI-v{release}-blue
   :target: https://pypi.org/project/middoe/
   :alt: PyPI version {release}
"""

# The brand by hand: :md-brand:`MIDDoE`, versions of the 1.0 line :md-ver:`1.0`, of the 1.1 line
# toward 2.0 :md-ver110:`2.0` (middoe.css)
rst_prolog = """
.. role:: md-brand
   :class: md-brand
.. role:: md-ver
   :class: md-ver md-ver-100
.. role:: md-ver110
   :class: md-ver md-ver-110
"""

# -- General configuration ---------------------------------------------------
extensions = [
    'sphinx.ext.autodoc',
    'sphinx.ext.napoleon',
    'sphinx.ext.viewcode',
    'sphinx.ext.intersphinx',
    'sphinx.ext.mathjax',
    'sphinx_design',
]

# Autodoc settings
autodoc_default_options = {
    'members': True,
    'undoc-members': True,
    'show-inheritance': True,
}

# Napoleon settings (NumPy docstring style)
napoleon_google_docstring = False
napoleon_numpy_docstring = True
napoleon_include_init_with_doc = True
napoleon_include_private_with_doc = False
napoleon_include_special_with_doc = True
napoleon_use_admonition_for_examples = True
napoleon_use_admonition_for_notes = True
napoleon_use_admonition_for_references = True
napoleon_use_ivar = False
napoleon_use_param = True
napoleon_use_rtype = True
napoleon_preprocess_types = False
napoleon_attr_annotations = True


# HTML theme
html_theme = 'pydata_sphinx_theme'
html_static_path = ['_static']
html_extra_path = ['_extra']                    # llms.txt at the site root
templates_path = ['_templates']
html_css_files = ['https://fonts.googleapis.com/css2?family=Inter:wght@400;500;600;700;800&family=JetBrains+Mono:wght@400;500;700;800&display=swap',
                  'middoe.css', 'middoe-widgets.css', 'md-brand.css', 'md-paper.css']   # the last two: the live
html_js_files = ['middoe.js', 'middoe-widgets.js', 'md-brand.js']                  # MIDDoE Code mark and the paper look
html_title = 'MIDDoE'
html_logo = '_static/middoe-logo.png'        # top bar, next to the name
html_favicon = '_static/middoe-logo.png'
html_sidebars = {'index': [], '**': ['md-globalnav']}   # the full tree on every page; the front page is a wide landing
html_theme_options = {
    'icon_links': [{'name': 'GitHub', 'url': 'https://github.com/zuhairblr/middoe',
                    'icon': 'fa-brands fa-github'},
                   {'name': 'PyPI', 'url': 'https://pypi.org/project/middoe/',
                    'icon': 'fa-solid fa-box'}],
    'navbar_align': 'left',
    'logo': {'alt_text': 'MIDDoE'},
    'navbar_persistent': ['search-button'],       # search as an icon (Ctrl+K): the top bar stays one row
    'show_toc_level': 2,
    'secondary_sidebar_items': ['page-toc', 'md-help'],
    'footer_start': ['copyright'],
    'show_prev_next': True,
    'navbar_end': ['classic-toggle', 'theme-switcher', 'navbar-icon-links'],
}

# Intersphinx
intersphinx_mapping = {
    'python': ('https://docs.python.org/3/', None),
    'numpy': ('https://numpy.org/doc/stable/', None),
    'scipy': ('https://docs.scipy.org/doc/scipy/', None),
}

master_doc = 'index'


# -- Render the LaTeX written in docstrings ---------------------------------
# Many docstrings write maths as \( ... \) (inline) and \[ ... \] (display, delimiters on their own
# lines). In reStructuredText these are just escaped brackets, so the formulas would appear as raw
# text. This hook converts them to :math:`...` roles and ``.. math::`` blocks when the docs are built;
# the source code is not changed.
import re as _re

_BS = chr(92)                                  # a single backslash
_OPEN_D, _CLOSE_D = _BS + '[', _BS + ']'       # display-math delimiters
_INLINE = _re.compile(_re.escape(_BS + '(') + '(.+?)' + _re.escape(_BS + ')'))
_OK_BEFORE = set(' \t([{<"\'-/:')
_OK_AFTER = set(' \t)]}>"\'-/:.,;!?')


def _inline_math(line):
    out, pos = [], 0
    for m in _INLINE.finditer(line):
        start, end = m.span()
        role = ':math:`' + m.group(1).strip() + '`'
        if start > 0 and line[start - 1] not in _OK_BEFORE:
            role = _BS + ' ' + role
        if end < len(line) and line[end] not in _OK_AFTER:
            role += _BS + ' '
        out.append(line[pos:start] + role)
        pos = end
    out.append(line[pos:])
    return ''.join(out)


def _latex_to_rst(app, what, name, obj, options, lines):
    new, i = [], 0
    while i < len(lines):
        line = lines[i]
        if line.strip() == _OPEN_D:
            indent = line[:len(line) - len(line.lstrip())]
            body, i = [], i + 1
            while i < len(lines) and lines[i].strip() != _CLOSE_D:
                body.append(lines[i].strip())
                i += 1
            new += ['', indent + '.. math::', ''] + [indent + '   ' + b for b in body if b] + ['']
            i += 1  # skip the closing \]
            continue
        new.append(_inline_math(line))
        i += 1
    lines[:] = new


def setup(app):
    app.connect('autodoc-process-docstring', _latex_to_rst, priority=400)
    app.connect('build-finished', _build_classic)

exclude_patterns = ['_ribbon.rst']


# -- Classic documentation ---------------------------------------------------
# The documentation as it was before the redesign lives in docs/classic and is built into
# <html>/classic/, so the 'Classic docs' button in the top bar switches the whole site back.
def _build_classic(app, exception):
    if exception is not None or app.builder.format != 'html':
        return
    import subprocess
    src = os.path.abspath(os.path.join(os.path.dirname(__file__), '..', 'classic'))
    out = os.path.join(app.outdir, 'classic')
    subprocess.run([sys.executable, '-m', 'sphinx', '-q', '-b', 'html', src, out], check=False)

