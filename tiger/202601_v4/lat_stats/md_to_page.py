#!/usr/bin/env python3
"""Render a Confluence Markdown export (or a page written in the same style) as a CONFLUENCE_PASTE html page.

One block per output line (headings, paragraphs, figure placeholders) and tables/lists kept whole, which is the
layout confluence_changes.py diffs by section. "[FIGURE: name] caption" lines become figure placeholders.

Usage: md_to_page.py IN.md OUT.html
"""
import html
import re
import sys

CSS = ('body{font-family:-apple-system,Segoe UI,Arial,sans-serif;max-width:1040px;margin:40px auto;padding:0 24px;'
       'line-height:1.55;color:#172B4D}h1{font-size:27px}h2{font-size:23px;margin-top:36px;border-bottom:2px solid '
       '#DFE1E6;padding-bottom:6px}h3{font-size:19px;margin-top:28px}h4{font-size:16px;color:#42526E;margin-top:22px}'
       'table{border-collapse:collapse;width:100%;margin:14px 0;font-size:14px}th,td{border:1px solid #DFE1E6;'
       'padding:7px 10px;text-align:left;vertical-align:top}th{background:#F4F5F7;font-weight:600}code{background:'
       '#F4F5F7;padding:1px 4px;border-radius:3px}.fig{background:#FFFAE6;border:2px dashed #FF991F;padding:16px;'
       'color:#7A4B00;font-size:15px}')
ESC = {'\\_': '_', '\\[': '[', '\\]': ']', '\\*': '*', '\\#': '#', '\\>': '>', '\\<': '<'}


def unesc(t):
    for a, b in ESC.items():
        t = t.replace(a, b)
    return t


def inline(t):
    t = unesc(t).replace('\\|', '|')
    parts = re.split(r'(`[^`]+`)', t)
    out = []
    for p in parts:
        if p.startswith('`') and p.endswith('`') and len(p) > 1:
            out.append(f'<code>{html.escape(p[1:-1], quote=False)}</code>')
        else:
            p = html.escape(p, quote=False)
            p = re.sub(r'\*\*(.+?)\*\*', r'<strong>\1</strong>', p)
            p = re.sub(r'(?<![\w*])\*(?!\s)(.+?)(?<!\s)\*(?![\w*])', r'<em>\1</em>', p)
            out.append(p)
    return ''.join(out)


def cells(line):
    s = line.strip()
    s = s[1:] if s.startswith('|') else s
    s = s[:-1] if s.endswith('|') and not s.endswith('\\|') else s
    return [c.strip() for c in re.split(r'(?<!\\)\|', s)]


def render(md):
    lines = md.split('\n')
    out, i, title = [], 0, None
    while i < len(lines):
        ln = lines[i].rstrip()
        if not ln.strip():
            i += 1
            continue
        m = re.match(r'^(#{1,4}) (.*)$', ln)
        if m:
            lvl, txt = len(m.group(1)), m.group(2).strip()
            title = title or unesc(txt)
            out.append(f'<h{lvl}>{inline(txt)}</h{lvl}>')
            i += 1
            continue
        if ln.lstrip().startswith('|'):
            rows = []
            while i < len(lines) and lines[i].lstrip().startswith('|'):
                rows.append(lines[i])
                i += 1
            body = [r for r in rows if not re.match(r'^\s*\|?\s*:?-{3,}', r)]
            t = ['<table>']
            for k, r in enumerate(body):
                tag = 'th' if k == 0 else 'td'
                t.append('<tr>' + ''.join(f'<{tag}>{inline(c)}</{tag}>' for c in cells(r)) + '</tr>')
            t.append('</table>')
            out.append('\n'.join(t))
            continue
        if re.match(r'^\s*[-*] ', ln):
            items = []
            while i < len(lines) and (re.match(r'^\s*[-*] ', lines[i]) or
                                      (lines[i].startswith('  ') and lines[i].strip() and items)):
                l2 = lines[i]
                ind = len(l2) - len(l2.lstrip())
                txt = re.sub(r'^\s*[-*] ', '', l2).strip()
                if ind >= 2 and re.match(r'^\s*[-*] ', l2):
                    items[-1][1].append(txt)
                elif ind >= 2:
                    items[-1][0] += ' ' + txt
                else:
                    items.append([txt, []])
                i += 1
            t = ['<ul>']
            for txt, sub in items:
                s = f'<li>{inline(txt)}'
                if sub:
                    s += '<ul>' + ''.join(f'<li>{inline(x)}</li>' for x in sub) + '</ul>'
                t.append(s + '</li>')
            t.append('</ul>')
            out.append('\n'.join(t))
            continue
        u = unesc(ln.strip())
        m = re.match(r'^\[FIGURE: *([^\]]+?)\] *(.*)$', u)
        if m:
            out.append(f'<p class="fig">[ FIGURE {html.escape(m.group(1).strip())} ] {inline(m.group(2))}</p>')
        else:
            out.append(f'<p>{inline(ln.strip())}</p>')
        i += 1
    head = (f'<!doctype html><html><head><meta charset="utf-8"><title>{html.escape(title or "page")}</title>'
            f'<style>{CSS}</style></head><body>')
    return head + '\n' + '\n'.join(out) + '\n</body></html>\n'


if __name__ == '__main__':
    src, dst = sys.argv[1], sys.argv[2]
    page = render(open(src, encoding='utf-8').read())
    with open(dst + '.new', 'w', encoding='utf-8') as f:
        f.write(page)
    import os
    os.replace(dst + '.new', dst)
    print('wrote', dst)
