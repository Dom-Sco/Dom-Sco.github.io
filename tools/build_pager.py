#!/usr/bin/env python3
"""Regenerate the Previous/Next buttons at the bottom of every tutorial and
post, and make sure every page loads the shared styles and scripts in the
right order (this also removes the old highlight.js CDN theme, since the code
colours now come from assets/css/tutorial.css).

The reading order lives in assets/js/nav.js (SITE.topics / SITE.posts). Edit
it there, then run this from the repo root:

    python3 tools/build_pager.py

It is safe to run repeatedly.
"""
import html
import re
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
js = (ROOT / "assets/js/nav.js").read_text(encoding="utf-8")
topics_src, posts_src = js.split("posts: [", 1)
entry = re.compile(r'\{\s*path:\s*"([^"]+)",\s*title:\s*"([^"]+)"\s*\}')
tutorials = entry.findall(topics_src)
posts = entry.findall(posts_src.split("hub:", 1)[0])

ARTICLE_TAGS = (
    '  <script src="{r}assets/js/theme.js"></script>\n'
    '  <link rel="stylesheet" href="{r}assets/css/site.css">\n'
    '  <link rel="stylesheet" href="{r}assets/css/nav.css">\n'
    '  <link rel="stylesheet" href="{r}assets/css/tutorial.css">\n'
    '  <script defer src="{r}assets/js/nav.js"></script>\n'
)
LANDING_TAGS = (
    '  <script src="{r}assets/js/theme.js"></script>\n'
    '  <link rel="stylesheet" href="{r}assets/css/site.css">\n'
    '  <link rel="stylesheet" href="{r}assets/css/nav.css">\n'
    '  <script defer src="{r}assets/js/site.js"></script>\n'
    '  <script defer src="{r}assets/js/nav.js"></script>\n'
)
# Lines this script owns: it removes and re-adds them so the order is always right.
MANAGED = re.compile(
    r'^[ \t]*<(?:link|script)[^>]*(?:assets/(?:css/(?:site|nav|tutorial)\.css|js/(?:theme|site|nav)\.js)'
    r'|highlight\.js/[^"]*/styles/[^"]*\.css)[^>]*>(?:</script>)?[ \t]*\n',
    re.M,
)
TUTORIAL_JS = '  <script defer src="{r}assets/js/tutorial.js"></script>\n'
FIX_BODY = re.compile(r"<body>")


FOOTER_LINKS = re.compile(
    r'(?:[ \t]*<nav class="pager".*?</nav>\s*)?'
    r'[ \t]*<div class="page-footer-links">.*?</div>',
    re.S,
)


def prefix(path):
    return "../" * path.count("/")


def ensure_head(text, path, article):
    r = prefix(path)
    text = MANAGED.sub("", text)
    tags = (ARTICLE_TAGS if article else LANDING_TAGS).format(r=r)
    if article:
        if "assets/js/tutorial.js" not in text:
            tags += TUTORIAL_JS.format(r=r)
        text = FIX_BODY.sub('<body class="article">', text, count=1)
    return text.replace("</head>", tags + "</head>", 1)


def pager(path, seq, hub_label, hub_href):
    i = [p for p, _ in seq].index(path)
    r = prefix(path)

    def btn(cls, label, item):
        p, t = item
        rel = "/".join([".."] * path.count("/") + [p]) if path.count("/") else p
        # sibling folder links stay short, e.g. "QDA.html"
        if p.rsplit("/", 1)[0] == path.rsplit("/", 1)[0]:
            rel = p.rsplit("/", 1)[1]
        else:
            rel = r + p
        return (
            f'    <a class="pager-{cls}" href="{rel}">'
            f"<small>{label}</small><span>{html.escape(t)}</span></a>\n"
        )

    out = '  <nav class="pager" aria-label="Previous and next">\n'
    if i > 0:
        out += btn("prev", "← Previous", seq[i - 1])
    if i < len(seq) - 1:
        out += btn("next", "Next →", seq[i + 1])
    out += "  </nav>\n"
    out += (
        '  <div class="page-footer-links">\n'
        f'    <a href="{r}index.html">Home</a> |\n'
        f'    <a href="{r}{hub_href}">{hub_label}</a>\n'
        "  </div>"
    )
    return out


changed = []
for seq, hub_label, hub_href in (
    (tutorials, "Tutorial Hub", "tutorialhub.html"),
    (posts, "Other Posts", "otherposts.html"),
):
    for path, _ in seq:
        f = ROOT / path
        text = f.read_text(encoding="utf-8")
        new = ensure_head(text, path, True)
        block = pager(path, seq, hub_label, hub_href)
        new, n = FOOTER_LINKS.subn(lambda m: block, new, count=1)
        assert n == 1, f"no footer links found in {path}"
        if new != text:
            f.write_text(new, encoding="utf-8")
            changed.append(path)

for name, article in (
    ("index.html", False),
    ("tutorialhub.html", False),
    ("otherposts.html", False),
    ("Paid Help.html", False),
    ("explanation.html", True),
):
    f = ROOT / name
    text = f.read_text(encoding="utf-8")
    new = ensure_head(text, name, article)
    if new != text:
        f.write_text(new, encoding="utf-8")
        changed.append(name)

print(f"updated {len(changed)} files")
