"""
Structural checks on the manuscript sources.

Not a substitute for compiling, but it catches the failures that follow from
editing: a reference with no label, a label defined twice, a citation key
missing from the bibliography, an included graphic that is not on disk, and an
unbalanced environment. Run it after any edit to main.tex or supplement.tex.

    cd code && python3 check_manuscript.py
"""
import os, re, sys

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
DOCS = ["main.tex", "supplement.tex"]
BIB = "references.bib"
FIGDIR = "Plots"

RE_LABEL = re.compile(r'\\label\{([^}]*)\}')
RE_REF = re.compile(r'\\(?:page|auto|c|eq|name|v)?ref\{([^}]*)\}')
RE_CITE = re.compile(r'\\(?:cite|citep|citet|citealp|citeauthor|citeyear)\*?'
                     r'(?:\[[^\]]*\])*\{([^}]*)\}')
RE_GRAPHIC = re.compile(r'\\includegraphics(?:\[[^\]]*\])?\{([^}]*)\}')
RE_BIBKEY = re.compile(r'^@\w+\s*\{\s*([^,\s]+)', re.M)
RE_ENV = re.compile(r'\\(begin|end)\{([^}]*)\}')


def strip_comments(text):
    """Drop LaTeX comments so a commented-out \\ref is not counted."""
    return re.sub(r'(?<!\\)%.*', '', text)


def main():
    bib = open(os.path.join(ROOT, BIB)).read()
    keys = set(RE_BIBKEY.findall(bib))
    fails = 0

    for doc in DOCS:
        path = os.path.join(ROOT, doc)
        raw = open(path).read()
        text = strip_comments(raw)
        print(f"\n{doc}")

        labels = RE_LABEL.findall(text)
        dupes = {l for l in labels if labels.count(l) > 1}
        refs = set(RE_REF.findall(text))
        missing = sorted(refs - set(labels))
        unused = sorted(set(labels) - refs)

        cited = set()
        for group in RE_CITE.findall(text):
            cited |= {k.strip() for k in group.split(',') if k.strip()}
        nobib = sorted(cited - keys)

        graphics = RE_GRAPHIC.findall(text)
        nofile = [g for g in graphics
                  if not os.path.exists(os.path.join(ROOT, g))
                  and not os.path.exists(os.path.join(ROOT, g + ".pdf"))]

        stack, unbalanced = [], []
        for kind, env in RE_ENV.findall(text):
            if kind == "begin":
                stack.append(env)
            elif not stack or stack[-1] != env:
                unbalanced.append(f"\\end{{{env}}} without matching begin")
            else:
                stack.pop()
        unbalanced += [f"\\begin{{{e}}} never closed" for e in stack]

        for name, bad in (("reference with no label", missing),
                          ("label defined twice", sorted(dupes)),
                          ("citation key not in bibliography", nobib),
                          ("graphic not found on disk", nofile),
                          ("unbalanced environment", unbalanced)):
            if bad:
                fails += len(bad)
                print(f"  FAIL  {name}: {', '.join(bad)}")
            else:
                print(f"  ok    no {name}")
        if unused:
            print(f"  note  label defined but never referenced: {', '.join(unused)}")
        print(f"  ..    {len(labels)} labels, {len(refs)} refs, {len(cited)} cite keys, "
              f"{len(graphics)} graphics")

    # Does the figure the manuscript ships still match what the code produces?
    # Compared on page content, not bytes: matplotlib stamps a /CreationDate
    # into every PDF, so two identical renderings never hash the same.
    try:
        import hashlib
        import pypdf

        def content_hash(path):
            h = hashlib.sha256()
            for page in pypdf.PdfReader(path).pages:
                h.update(page.get_contents().get_data())
            return h.hexdigest()

        stale = []
        for doc in DOCS:
            text = strip_comments(open(os.path.join(ROOT, doc)).read())
            for g in RE_GRAPHIC.findall(text):
                shipped = os.path.join(ROOT, g)
                built = os.path.join(ROOT, "results", "figures", os.path.basename(g))
                if os.path.exists(shipped) and os.path.exists(built):
                    if content_hash(shipped) != content_hash(built):
                        stale.append(os.path.basename(g))
        print()
        if stale:
            fails += len(stale)
            print(f"  FAIL  figure differs from the current build: {', '.join(sorted(set(stale)))}")
        else:
            print("  ok    every figure matches the current build")
    except ImportError:
        print("\n  note  pypdf not available; figure currency not checked")

    unused_bib = sorted(keys - {k for doc in DOCS
                                for g in RE_CITE.findall(
                                    strip_comments(open(os.path.join(ROOT, doc)).read()))
                                for k in (s.strip() for s in g.split(',')) if k})
    if unused_bib:
        print(f"\nnote  {len(unused_bib)} bibliography entries are never cited: "
              f"{', '.join(unused_bib)}")

    print(f"\n{'FAILURES: %d' % fails if fails else 'all structural checks passed'}")
    return 1 if fails else 0


if __name__ == "__main__":
    sys.exit(main())
