"""List what changed between two versions of a Confluence-paste HTML page, section by section.

Pasting a whole page into Confluence loses hand-made table formatting and image
placements. This lists only the blocks that changed, under the section they
belong to, so the page can be updated selectively:

  * a changed table is broken down into changed, added and removed rows;
  * a changed paragraph or list is shown in full (old text struck through,
    new text rendered so it can be copied);
  * a figure placeholder that is new or renamed is called out as an image to
    upload.

Usage:
    python confluence_changes.py OLD.html NEW.html OUT.html [--title TITLE]
"""
import argparse
import difflib
import html
import re

GROUP_TAGS = ('table', 'ul', 'ol', 'pre')
HEAD_RE = re.compile(r'^<(h[1-4])>(.*?)</\1>')


def body_lines(path):
    s = open(path, encoding='utf-8').read()
    s = re.sub(r'(?s)^.*?<body>', '', s)
    s = re.sub(r'(?s)</body>.*$', '', s)
    return [l for l in s.split('\n') if l.strip()]


def blocks(path):
    """Top-level blocks: one per line, except tables/lists/pre kept whole."""
    out, buf, tag = [], [], None
    for line in body_lines(path):
        if tag:
            buf.append(line)
            if f'</{tag}>' in line:
                out.append('\n'.join(buf))
                buf, tag = [], None
            continue
        m = re.match(r'^<(' + '|'.join(GROUP_TAGS) + r')[ >]', line)
        if m and f'</{m.group(1)}>' not in line:
            tag, buf = m.group(1), [line]
            continue
        out.append(line)
    if buf:
        out.append('\n'.join(buf))
    return out


def text(block):
    return re.sub(r'\s+', ' ', html.unescape(re.sub(r'<[^>]+>', ' ', block))).strip()


def heading(block):
    m = HEAD_RE.match(block)
    return text(m.group(2)) if m else None


def section_of(blks):
    """Section name for every block: the nearest heading at or above it."""
    cur, out = '(top of page)', []
    for b in blks:
        h = heading(b)
        if h:
            cur = h
        out.append(cur)
    return out


def rows(table):
    return re.findall(r'(?s)<tr>.*?</tr>', table)


def row_key(r):
    cells = re.findall(r'(?s)<t[hd][^>]*>(.*?)</t[hd]>', r)
    return text(cells[0]) if cells else text(r)


def figs(block):
    return re.findall(r'\[ FIGURE (\S+) \]', block)


def describe(block):
    if block.startswith('<table'):
        return 'table'
    if block.startswith(('<ul', '<ol')):
        return 'list'
    if block.startswith('<pre'):
        return 'code block'
    if figs(block):
        return 'figure placeholder'
    if heading(block):
        return 'heading'
    return 'paragraph'


def row_label(r, dup):
    """First cell, plus the second when the first-column value repeats in the table (e.g. a platform column)."""
    cells = [text(c) for c in re.findall(r'(?s)<t[hd][^>]*>(.*?)</t[hd]>', r)]
    if not cells:
        return text(r)
    if cells[0] in dup and len(cells) > 1:
        return f'{cells[0]} / {cells[1][:60]}'
    return cells[0]


def table_diff(old, new):
    ro, rn = rows(old), rows(new)
    items = []
    if ro and rn and ro[0] != rn[0]:
        items.append(('header row changed', rn[0], ro[0]))
    ko, kn = [row_key(r) for r in ro[1:]], [row_key(r) for r in rn[1:]]
    dup = {k for k in ko if ko.count(k) > 1} | {k for k in kn if kn.count(k) > 1}
    # rows present unchanged in both versions are not changes, whatever their key
    left_old = list(ro[1:])
    rest_new = []
    for r in rn[1:]:
        if r in left_old:
            left_old.remove(r)
        else:
            rest_new.append(r)
    # pair each remaining new row with the most similar remaining old row: same first cell first, else ratio >= 0.5
    for r in rest_new:
        k = row_key(r)
        same = [o for o in left_old if row_key(o) == k]
        pool = same or left_old
        best = max(pool, key=lambda o: difflib.SequenceMatcher(None, text(o), text(r)).ratio(), default=None)
        if best is not None and (same or difflib.SequenceMatcher(None, text(best), text(r)).ratio() >= 0.5):
            left_old.remove(best)
            items.append((f'row changed: {row_label(r, dup)}', r, best))
        else:
            items.append((f'row added: {row_label(r, dup)}', r, None))
    for o in left_old:
        items.append((f'row removed: {row_label(o, dup)}', None, o))
    return items


def render(old_path, new_path, title):
    bo, bn = blocks(old_path), blocks(new_path)
    so, sn = section_of(bo), section_of(bn)
    sm = difflib.SequenceMatcher(a=bo, b=bn, autojunk=False)
    changes = []   # (section, kind, detail, new_html, old_html)
    for op, i1, i2, j1, j2 in sm.get_opcodes():
        if op == 'equal':
            continue
        olds, news = bo[i1:i2], bn[j1:j2]
        # pair same-kind blocks (e.g. table vs table) so tables get row diffs
        pairs = []
        if op == 'replace' and len(olds) == len(news):
            pairs = list(zip(olds, news))
        if pairs and all(describe(a) == describe(b) for a, b in pairs):
            for k, (a, b) in enumerate(pairs):
                sec = sn[j1 + k]
                if describe(b) == 'table':
                    for label, rnew, rold in table_diff(a, b):
                        changes.append((sec, 'table', label, rnew, rold))
                else:
                    fo, fn = figs(a), figs(b)
                    label = (f'figure renamed: {fo[0]} → {fn[0]}' if fo and fn and fo != fn
                             else f'{describe(b)} changed')
                    changes.append((sec, describe(b), label, b, a))
            continue
        # uneven replace: pair each new block with the most similar unused old block of the same kind
        # (tables with the same header row always pair), so edited tables still get row diffs
        used, paired = set(), {}
        for jb, b in enumerate(news):
            best, bs = None, 0.0
            for ia, a in enumerate(olds):
                if ia in used or describe(a) != describe(b):
                    continue
                if describe(b) == 'table' and rows(a)[:1] == rows(b)[:1]:
                    s = 1.0
                else:
                    s = difflib.SequenceMatcher(None, text(a), text(b), autojunk=False).ratio()
                if s > bs:
                    best, bs = ia, s
            if best is not None and bs >= 0.5:
                used.add(best)
                paired[jb] = best
        for k, b in enumerate(news):
            sec = sn[j1 + k]
            if k in paired:
                a = olds[paired[k]]
                if describe(b) == 'table':
                    for label, rnew, rold in table_diff(a, b):
                        changes.append((sec, 'table', label, rnew, rold))
                else:
                    changes.append((sec, describe(b), f'{describe(b)} changed', b, a))
                continue
            label = f'{describe(b)} added'
            if figs(b):
                label = f'figure added: {figs(b)[0]}'
            changes.append((sec, describe(b), label, b, None))
        for k, a in enumerate(olds):
            if k not in used:
                changes.append((so[i1 + k], describe(a), f'{describe(a)} removed', None, a))

    order = []
    for c in changes:
        if c[0] not in order:
            order.append(c[0])

    css = ('body{font-family:-apple-system,Segoe UI,Arial,sans-serif;max-width:1100px;margin:32px auto;'
           'padding:0 20px;color:#172B4D;line-height:1.5}h1{font-size:24px}h2{font-size:19px;margin-top:30px;'
           'border-bottom:2px solid #DFE1E6;padding-bottom:4px}.chg{margin:12px 0 18px;padding-left:12px;'
           'border-left:4px solid #0052CC}.lab{font-weight:600;font-size:14px;color:#0052CC}'
           '.old{color:#97A0AF;text-decoration:line-through;font-size:13px;margin:4px 0}'
           'table{border-collapse:collapse;margin:6px 0;font-size:13px}th,td{border:1px solid #DFE1E6;'
           'padding:5px 8px;text-align:left;vertical-align:top}th{background:#F4F5F7}'
           'code{background:#F4F5F7;padding:1px 4px;border-radius:3px}.fig{background:#FFFAE6;'
           'border:2px dashed #FF991F;padding:10px;color:#7A4B00}pre{background:#F4F5F7;padding:8px}'
           '.toc li{font-size:14px}')
    out = [f'<!doctype html><html><head><meta charset="utf-8"><title>{html.escape(title)}</title>'
           f'<style>{css}</style></head><body>',
           f'<h1>{html.escape(title)}</h1>',
           f'<p>{len(changes)} changes in {len(order)} sections. Old version: <code>{html.escape(old_path)}</code>.'
           ' New content is rendered so it can be copied; old content is struck through.</p>',
           '<ul class="toc">' + ''.join(
               f'<li>{html.escape(s)} — {sum(1 for c in changes if c[0] == s)}</li>' for s in order) + '</ul>']
    for s in order:
        out.append(f'<h2>{html.escape(s)}</h2>')
        for sec, kind, label, new, old in changes:
            if sec != s:
                continue
            out.append(f'<div class="chg"><div class="lab">{html.escape(label)}</div>')
            if new is not None:
                out.append(f'<table>{new}</table>' if new.startswith('<tr>') else new)
            if old is not None:
                out.append(f'<div class="old">was: {html.escape(text(old)[:600])}</div>')
            out.append('</div>')
    out.append('</body></html>')
    return '\n'.join(out), changes, order


def main():
    ap = argparse.ArgumentParser(description=__doc__.split('\n')[0])
    ap.add_argument('old')
    ap.add_argument('new')
    ap.add_argument('out')
    ap.add_argument('--title', default='Page changes')
    a = ap.parse_args()
    page, changes, order = render(a.old, a.new, a.title)
    open(a.out, 'w', encoding='utf-8').write(page)
    print(f'{len(changes)} changes in {len(order)} sections -> {a.out}')
    for s in order:
        labs = [c[2] for c in changes if c[0] == s]
        print(f'  {s}: ' + '; '.join(labs))


if __name__ == '__main__':
    main()
