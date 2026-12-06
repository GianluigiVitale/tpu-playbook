"""Check that every relative markdown link in the repo resolves. Usage: python scripts/check_links.py (exit 1 on broken)"""
import os, re, sys
root = sys.argv[1] if len(sys.argv) > 1 else os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
link_re = re.compile(r'\[[^\]]*\]\(([^)\s]+)(?:\s+"[^"]*")?\)')
bad = []
n = 0
for dp, dn, fn in os.walk(root):
    if '.git' in dp: continue
    for f in fn:
        if not f.endswith('.md'): continue
        p = os.path.join(dp, f)
        txt = open(p, encoding='utf-8').read()
        # strip code spans/blocks
        txt2 = re.sub(r'```.*?```', '', txt, flags=re.S)
        txt2 = re.sub(r'`[^`\n]*`', '', txt2)
        for m in link_re.finditer(txt2):
            t = m.group(1)
            if re.match(r'^[a-z]+:', t) or t.startswith('#'): continue
            n += 1
            path = t.split('#')[0]
            tgt = os.path.normpath(os.path.join(dp, path))
            if not os.path.exists(tgt):
                bad.append((os.path.relpath(p, root), t))
print('checked', n)
for b in bad: print(*b, sep=' -> ')
print('bad', len(bad))
sys.exit(1 if bad else 0)
