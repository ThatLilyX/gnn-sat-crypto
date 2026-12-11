"""Step 2 of the Medium export: WORKDIR/raw_main.html (from render.js) -> WORKDIR/site/index.html.

Builds a static page that Medium's "Import a story" (medium.com/p/import) takes in cleanly:
every figure/table/display equation is a PNG <img>, inline math is Unicode, captions are
separate italic paragraphs, and "Terms used here" boxes are bold-lead paragraphs.

    python3 build.py out https://gnn-sat-crypto-blog.vercel.app   # BASE_URL makes <img src> absolute
    cd out/site && vercel deploy --prod                            # then import BASE_URL/post.html
    MEDIUM_TITLE="..." python3 build.py out BASE_URL              # optional title override

Medium's importer quirks this works around: it caches by URL (import a new path after a
change, e.g. post.html), drops <figcaption> and sometimes the whole figure, can drop long
<li> lists, adds an empty heading after every heading (delete them in the editor), and
appends "Originally published at <url>" with a canonical link back to the page.
"""
import os, re, sys, html, shutil
from bs4 import BeautifulSoup, NavigableString

if len(sys.argv) < 2:
    sys.exit('usage: python3 build.py <workdir> [BASE_URL]')
WORK = sys.argv[1]
BASE = (sys.argv[2].rstrip('/') + '/') if len(sys.argv) > 2 else ''
SRC = os.path.join(WORK, 'raw_main.html')
OUT = os.path.join(WORK, 'site', 'index.html')

SUB = dict(zip('0123456789aehijklmnoprstuvx+-=()', '₀₁₂₃₄₅₆₇₈₉ₐₑₕᵢⱼₖₗₘₙₒₚᵣₛₜᵤᵥₓ₊₋₌₍₎'))
SUP = dict(zip('0123456789+-=()nit/', '⁰¹²³⁴⁵⁶⁷⁸⁹⁺⁻⁼⁽⁾ⁿⁱᵗᐟ'))

SPECIAL = {
    r'[h_{\neg x} \| h_x]': '[h(¬x) ‖ h(x)]',
    r'\{\!\{\cdot\}\!\}': '{{·}}',
    r'h_c, h_\ell': 'h_c, h_ℓ',
    r'L = I - D^{-1/2} A D^{-1/2}': 'L = I − D⁻¹ᐟ² A D⁻¹ᐟ²',
}
MACROS = [
    (r'\mathbb{F}', '𝔽'), (r'\mathit{inc}', 'inc'), (r'\neg ', '¬'), (r'\neg', '¬'),
    (r'\lor', '∨'), (r'\land', '∧'), (r'\oplus', '⊕'), (r'\varphi', 'φ'), (r'\alpha', 'α'),
    (r'\sigma', 'σ'), (r'\chi', 'χ'), (r'\varepsilon', 'ε'), (r'\times', '×'), (r'\log', 'log'),
    (r'\deg', 'deg'), (r'\ell', 'ℓ'), (r'\cdot', '·'), (r'\|', '‖'), (r'\{', '{'), (r'\}', '}'),
    (r'\,', ' '), (r'\!', ''),
]


def script(m, table):
    body = m.group(1) if m.group(1) is not None else m.group(2)
    if all(ch in table for ch in body):
        return ''.join(table[ch] for ch in body)
    return ('_' if table is SUB else '^') + (body if len(body) == 1 else '(' + body + ')')


def tex2uni(t):
    t = html.unescape(t.strip())
    if t in SPECIAL:
        return SPECIAL[t]
    for a, b in MACROS:
        t = t.replace(a, b)
    t = re.sub(r'_\{([^{}]*)\}|_(.)', lambda m: script(m, SUB), t)
    t = re.sub(r'\^\{([^{}]*)\}|\^(.)', lambda m: script(m, SUP), t)
    t = t.replace(' - ', ' − ').replace('-v', '−v')
    if '\\' in t:
        print('  !! leftover TeX:', t, file=sys.stderr)
    return t


raw = open(SRC, encoding='utf-8').read()
raw = re.sub(r'\\\((.*?)\\\)', lambda m: html.escape(tex2uni(m.group(1)), quote=False), raw, flags=re.S)
raw = raw.replace('Walk through ψ with the lab above.', 'Walk through ψ step by step.')
soup = BeautifulSoup(raw, 'html.parser')
from bs4 import Comment
for c in soup.find_all(string=lambda t: isinstance(t, Comment)):
    c.extract()
for m in soup.select('.meta, footer'):
    m.name = 'p'
for eb in soup.select('.eyebrow'):
    if eb.get_text(strip=True) == 'Part 0':
        eb.decompose()

# Header: pipeline chips -> one line of text.
for pl in soup.select('.pipeline'):
    parts = [s.get_text(' ', strip=True) for s in pl.select('span.st')]
    p = soup.new_tag('p'); em = soup.new_tag('em'); em.string = ' → '.join(parts); p.append(em)
    pl.replace_with(p)
# TL;DR eyebrow in header -> bold paragraph; section eyebrows -> prefix of the h2.
for eb in soup.select('.eyebrow'):
    h2 = eb.find_next_sibling('h2')
    label = eb.get_text(' ', strip=True)
    if h2 is not None and eb.find_parent('header') is None:
        h2.insert(0, NavigableString(label + ' · '))
        eb.decompose()
    else:
        p = soup.new_tag('p'); b = soup.new_tag('strong'); b.string = label; p.append(b); eb.replace_with(p)
# "Terms used here" boxes -> heading line + bullet list.
for box in soup.select('.terms'):
    tt = box.select_one('.tt')
    new = []
    if tt:
        p = soup.new_tag('p'); b = soup.new_tag('strong'); b.string = tt.get_text(strip=True); p.append(b); new.append(p)
    for dt in box.select('dt'):
        dd = dt.find_next_sibling('dd')
        li = soup.new_tag('p'); b = soup.new_tag('strong'); b.string = dt.get_text(' ', strip=True); li.append(b)
        li.append(NavigableString(' — '))
        if dd:
            for c in list(dd.contents):
                li.append(c)
        new.append(li)
    for n in reversed(new):
        box.insert_after(n)
    box.decompose()
# Key callouts -> blockquote.
for k in soup.select('.key'):
    k.name = 'blockquote'
# Worked examples -> "Example." label + content.
for ex in soup.select('.ex'):
    p = soup.new_tag('p'); b = soup.new_tag('strong'); b.string = 'Example.'; p.append(b)
    ex.insert(0, p)
    ex.unwrap()
# Sub-sub headings -> bold paragraph.
for h in soup.select('h4'):
    h.name = 'p'; inner = soup.new_tag('strong')
    for c in list(h.contents):
        inner.append(c)
    h.append(inner)
for d in soup.select('dfn'):
    d.name = 'strong'
# In-page links (citations, cross-refs) -> plain text; external links kept.
for a in soup.select('a[href]'):
    if a['href'].startswith('#'):
        a.unwrap()
for s in soup.select('span'):
    s.unwrap()
for img in soup.select('img'):
    img['src'] = BASE + img['src']
# Captions as a separate italic paragraph after a bare <figure><img></figure>
# (Medium's importer drops <figcaption> and sometimes the whole figure with it).
for fc in soup.select('figcaption'):
    fig = fc.find_parent('figure')
    p = soup.new_tag('p'); em = soup.new_tag('em')
    for c in list(fc.contents):
        em.append(c)
    p.append(em)
    fc.decompose()
    fig.insert_after(p)
    img = fig.find('img')
    m = re.match(r'(Figure \d+)', p.get_text(strip=True))
    img['alt'] = m.group(1) if m else 'figure'
# Drop whitespace-only text between/inside blocks (it became empty Medium paragraphs).
for t in list(soup.find_all(string=True)):
    if not t.strip() and t.parent is not None and t.parent.name in ('blockquote', 'ul', 'ol', 'figure', '[document]', 'header', 'section', 'div', 'h2', 'h3'):
        t.extract()
for tag in soup.find_all(True):
    for attr in ('class', 'id', 'style', 'data-mid', 'aria-label', 'aria-hidden', 'role'):
        tag.attrs.pop(attr, None)
for div in soup.select('div, section, header'):
    div.unwrap()

# Medium's own heading levels are h3 (large) / h4 (small); its importer adds a blank
# heading after h2/h3. Callouts: inline the single <p> so the blockquote has no empty lines.
for h in soup.select('h3'):
    h.name = 'h4'
for h in soup.select('h2'):
    h.name = 'h3'
for bq in soup.select('blockquote'):
    ps = bq.find_all('p', recursive=False)
    for i, p in enumerate(ps):
        if i:
            bq.insert(list(bq.contents).index(p), soup.new_tag('br'))
        p.unwrap()

title = os.environ.get('MEDIUM_TITLE') or soup.find('h1').get_text(' ', strip=True)
soup.find('h1').string = title
body = str(soup)
body = re.sub(r'\n\s*\n+', '\n', body)
page = f"""<!doctype html>
<html lang="en"><head>
<meta charset="utf-8">
<meta name="viewport" content="width=device-width,initial-scale=1">
<meta name="author" content="Lily Xiong">
<title>{html.escape(title)}</title>
<style>
body{{max-width:700px;margin:40px auto;padding:0 18px;font:18px/1.6 Georgia,serif;color:#1a1a1a}}
h1,h2,h3{{font-family:system-ui,sans-serif;line-height:1.2}} img{{max-width:100%;height:auto}}
figure{{margin:28px 0}} figcaption{{font-size:14px;color:#555;margin-top:6px}}
pre{{background:#f3f3f3;padding:12px;overflow-x:auto;font-size:14px}} blockquote{{border-left:3px solid #0d6b70;margin:16px 0;padding:4px 14px;background:#eef6f6}}
</style>
</head><body>
<article>
{body}
</article>
</body></html>
"""
open(OUT, 'w', encoding='utf-8').write(page)
shutil.copyfile(OUT, os.path.join(WORK, 'site', 'post.html'))  # fresh path for Medium's import cache
print('wrote', OUT, len(page), 'bytes;', len(soup.select('img')), 'images; base =', BASE or '(relative)')
