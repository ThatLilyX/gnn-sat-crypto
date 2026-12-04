"""Render blog/draft.md to a Medium-like HTML preview (blog/preview/index.html, figures copied alongside).

Placeholders written as [[...]] are highlighted so they are easy to find. Missing figures show a box.
Usage (from the repo root, any Python with `markdown` installed):  python blog/render_preview.py
"""
import html
import os
import re
import shutil

import markdown

ROOT = os.path.dirname(os.path.abspath(__file__))
OUT = os.path.join(ROOT, "preview")

CSS = """
:root{color-scheme:light dark;--bg:light-dark(#fff,#121212);--ink:light-dark(#242424,#e6e6e6);--mute:light-dark(#6b6b6b,#a8a8a8);
--rule:light-dark(#e6e6e6,#2e2e2e);--code:light-dark(#f2f2f2,#1e1e1e);--mark:light-dark(#fff1a8,#4a4000);--miss:light-dark(#fafafa,#1a1a1a)}
:root[data-theme=light]{color-scheme:light}:root[data-theme=dark]{color-scheme:dark}
*{box-sizing:border-box;min-width:0}
body{margin:0;background:var(--bg);color:var(--ink);font:20px/1.6 Charter,'Bitstream Charter','Sitka Text',Cambria,Georgia,serif;overflow-x:clip}
.bar{position:sticky;top:0;z-index:5;background:var(--bg);border-bottom:1px solid var(--rule);font:14px/1.4 system-ui,sans-serif;padding:10px max(16px,4vw);display:flex;gap:6px 16px;flex-wrap:wrap;align-items:center;color:var(--mute)}
.bar b{color:var(--ink)}.bar mark{padding:1px 6px}
.bar button{font:inherit;padding:8px 12px;min-height:36px;border:1px solid var(--rule);background:var(--bg);color:var(--ink);border-radius:18px;cursor:pointer}
article{max-width:700px;margin:0 auto;padding:32px 16px 80px}
h1{font:700 clamp(30px,5vw,42px)/1.15 system-ui,-apple-system,'Helvetica Neue',sans-serif;letter-spacing:-.02em;margin:.6em 0 .3em;text-wrap:balance}
h2{font:700 26px/1.25 system-ui,-apple-system,'Helvetica Neue',sans-serif;margin:1.8em 0 .4em;letter-spacing:-.01em}
h3{font:700 21px/1.3 system-ui,-apple-system,'Helvetica Neue',sans-serif;margin:1.4em 0 .3em}
p,li{margin:0 0 .9em}a{color:inherit}
img{max-width:100%;height:auto;display:block;margin:28px auto 8px}
p:has(>img)+p>em:only-child,p>em:only-child{display:block;font-size:15px;color:var(--mute);text-align:center;line-height:1.45}
pre{background:var(--code);padding:16px;overflow-x:auto;font-size:14px;line-height:1.5;border-radius:4px}
code{font:.82em/1.5 Menlo,Consolas,monospace;background:var(--code);padding:1px 4px;border-radius:3px;overflow-wrap:anywhere}
pre code{background:none;padding:0;overflow-wrap:normal}
.tw{overflow-x:auto;margin:20px 0}table{border-collapse:collapse;font:15px/1.45 system-ui,sans-serif;width:100%}
th,td{border-bottom:1px solid var(--rule);padding:8px 10px 8px 0;text-align:left;vertical-align:top}th{border-bottom:2px solid var(--ink)}
blockquote{margin:0;padding-left:20px;border-left:3px solid var(--ink);font-style:italic}
hr{border:0;text-align:center;margin:36px 0}hr::before{content:"...";letter-spacing:.6em;color:var(--mute)}
mark{background:var(--mark);color:inherit;padding:0 3px;border-radius:2px;font:15px/1.5 system-ui,sans-serif}
.missing{border:2px dashed var(--rule);background:var(--miss);padding:28px;text-align:center;font:15px system-ui,sans-serif;color:var(--mute);margin:28px 0 8px}
.note{font:14px system-ui,sans-serif;color:var(--mute);border-top:1px solid var(--rule);margin-top:48px;padding-top:12px}
"""


def main() -> None:
    src = open(os.path.join(ROOT, "draft.md")).read()
    src = re.sub(r"<!--.*?-->", "", src, flags=re.S)  # Medium notes to self
    n_ph = len(re.findall(r"\[\[", src))
    words = len(re.sub(r"```.*?```", "", src, flags=re.S).split())
    body = markdown.markdown(src, extensions=["tables", "fenced_code", "sane_lists"])

    def missing(m):  # figure not generated yet
        path = os.path.join(ROOT, m.group(1))
        return m.group(0) if os.path.exists(path) else f'<div class="missing">Figure pending: {html.escape(m.group(1))}</div>'
    body = re.sub(r'<img alt="[^"]*" src="([^"]+)" ?/?>', missing, body)
    body = re.sub(r"\[\[(.*?)\]\]", lambda m: f"<mark>[[{m.group(1)}]]</mark>", body, flags=re.S)
    body = re.sub(r"(<table>.*?</table>)", r'<div class="tw">\1</div>', body, flags=re.S)

    page = f"""<!DOCTYPE html><html lang="en"><head><meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1"><title>Blog Draft Preview</title>
<style>{CSS}</style></head><body>
<div class="bar"><b>Draft preview</b><span>{words:,} words, about {round(words / 265)} min</span>
<span><mark>{n_ph} placeholders</mark></span><button id="next" type="button">Next placeholder</button></div>
<article>{body}<p class="note">Preview of <code>blog/draft.md</code> rendered for review; not the Medium post. Yellow marks are placeholders for pending results or checks.</p></article>
<script>{{const ms=[...document.querySelectorAll('article mark')];let i=-1;
document.getElementById('next').addEventListener('click',()=>{{if(!ms.length)return;i=(i+1)%ms.length;
ms[i].scrollIntoView({{behavior:'smooth',block:'center'}});}});}}</script></body></html>"""
    os.makedirs(os.path.join(OUT, "figures"), exist_ok=True)
    for f in os.listdir(os.path.join(ROOT, "figures")):
        if f.endswith((".png", ".gif")):
            shutil.copy(os.path.join(ROOT, "figures", f), os.path.join(OUT, "figures", f))
    open(os.path.join(OUT, "index.html"), "w").write(page)
    print(f"wrote {OUT}/index.html: {words} words, {n_ph} placeholders")


if __name__ == "__main__":
    main()
