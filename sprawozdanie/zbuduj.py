"""Składa sprawozdanie.pdf ze sprawozdanie.md.

Tekst poprawiamy w sprawozdanie.md. Rysunki, tabele i listingi wstawia ten skrypt:
  {{rysunek id | plik.svg | podpis}}     {{tabela id | nazwa z generuj.TABLES | podpis}}
  {{listing id | plik | pierwsza linia | ostatnia linia | podpis}}
    pierwsza -1 = od linii wyżej, ostatnia +2 = dwie linie dalej; kolejne pary linii = kolejne fragmenty
  [@id] w tekście zamienia się na "rys. 3", "tab. 2" albo "listing 4".
Potrzebne: python3 z pygments, pandoc, node z playwright.
"""
import re
import subprocess
import textwrap
from pathlib import Path

from pygments import highlight
from pygments.formatters import HtmlFormatter
from pygments.lexers import CppLexer

import generuj

HERE = Path(__file__).parent
ROOT = HERE.parent
KIND = {"rysunek": ("Rys.", "rys."), "tabela": ("Tab.", "tab."), "listing": ("Listing", "listing")}


def shift(text, sign):
    """"abc +2" -> ("abc", 2)"""
    m = re.search(rf" \{sign}(\d+)$", text)
    return (text[:m.start()], int(m.group(1))) if m else (text, 0)


def code(file, *bounds):
    """Fragmenty pliku. Każda para to tekst z pierwszej i z ostatniej linii fragmentu."""
    lines = (ROOT / file).read_text(encoding="utf-8").splitlines()
    parts, ranges = [], []
    for first, last in zip(bounds[::2], bounds[1::2], strict=True):
        (first, before), (last, after) = shift(first, "-"), shift(last, "+")
        a = next(i for i, l in enumerate(lines) if first in l)
        b = next(i for i, l in enumerate(lines) if i >= a and last in l) + after
        a -= before
        parts.append(textwrap.dedent("\n".join(lines[a:b + 1])))
        ranges.append(str(a + 1) if a == b else f"{a + 1}–{b + 1}")
    html = highlight("\n// ...\n".join(parts), CppLexer(stripnl=False), HtmlFormatter(nowrap=True))
    where = ("wiersz " if ranges[0].isdigit() and len(ranges) == 1 else "wiersze ") + " i ".join(ranges)
    return html.rstrip(), where


def polish(html):
    """N_stab z indeksem dolnym i twarde spacje, żeby "N = 4096" i "180 W" nie łamały się między wierszami."""
    html = re.sub(r"N_stab", "N<sub>stab</sub>", html)
    html = re.sub(r"(?<=\d) (?=(?:[KMG]?B(?:/s)?|[MG]Hz|K|W|SM|s)\b)", "\u00a0", html)
    return re.sub(r"(?<=[A-Za-z0-9>]) ([=≤]) (?=[0-9−A-Z])", "\u00a0\\1\u00a0", html)


def caption_html(text):
    text = re.sub(r"`(.+?)`", r"<code>\1</code>", text)
    return polish(re.sub(r"\*\*(.+?)\*\*", r"<b>\1</b>", text))


def main():
    generuj.rysunki()
    source = (HERE / "sprawozdanie.md").read_text(encoding="utf-8")
    counters, refs, blocks = {}, {}, []

    def collect(m):
        kind, rest = m.group(1), [p.strip() for p in re.split(r"\s\|\s", m.group(2))]
        ident, caption = rest[0], rest[-1]
        counters[kind] = counters.get(kind, 0) + 1
        long_name, short = KIND[kind]
        assert ident not in refs, f"powtórzone id {ident}"
        refs[ident] = f'<a href="#{ident}">{short}\u00a0{counters[kind]}</a>'
        cls = "tab"
        if kind == "rysunek":
            body, cls = (HERE / "rysunki" / rest[1]).read_text(encoding="utf-8"), "rys"
            # id grotów musi być inne w każdym rysunku
            body = body.replace('id="a"', f'id="a-{ident}"').replace("url(#a)", f"url(#a-{ident})")
        elif kind == "tabela":
            body = generuj.TABLES[rest[1]]()
        else:
            text, where = code(*rest[1:-1])
            body, cls = f"<pre>{text}</pre>", "kod dlugi" if text.count("\n") > 45 else "kod"
            caption += f" ({rest[1]}, {where})"
        cap = f"<figcaption><b>{long_name} {counters[kind]}.</b> {caption_html(caption)}</figcaption>"
        inner = body + cap if kind == "rysunek" else cap + body
        blocks.append(f'<figure id="{ident}" class="{cls}">{inner}</figure>')
        return f"\n\nBLOK{len(blocks) - 1}KONIEC\n\n"

    text = re.sub(r"^\{\{(rysunek|tabela|listing) (.+?)\}\}$", collect, source, flags=re.M | re.S)
    html = subprocess.run(["pandoc", "-f", "markdown-implicit_figures", "-t", "html5", "--mathml"],
                          input=text, capture_output=True, text=True, check=True).stdout
    html = polish(html)
    html = re.sub(r"<p>BLOK(\d+)KONIEC</p>", lambda m: blocks[int(m.group(1))], html)
    html = re.sub(r"\[@([\w-]+)\]", lambda m: refs[m.group(1)], html)
    assert "BLOK" not in html and "{{" not in html
    page = ('<!DOCTYPE html><html lang="pl"><head><meta charset="utf-8">'
            "<title>Programowanie w CUDA na NVIDIA GPU: suma kwadratowego otoczenia</title>"
            f'<link rel="stylesheet" href="styl.css"></head><body>{html}</body></html>')
    out = HERE / "sprawozdanie.html"
    out.write_text(page, encoding="utf-8")
    subprocess.run(["node", str(HERE / "pdf.js"), str(out), str(HERE / "sprawozdanie.pdf")], check=True)
    print("Gotowe:", HERE / "sprawozdanie.pdf", counters)


if __name__ == "__main__":
    main()
