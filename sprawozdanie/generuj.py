"""Rysunki (SVG) i tabele (HTML) do sprawozdania, liczone z dostepy.py i wyniki/*.csv."""
import csv
import math
import re
from pathlib import Path

from dostepy import (BANKS, SEGMENT, WARP, global_reads, passes, shared_read, side,
                     transactions, width)

HERE = Path(__file__).parent
WYNIKI = HERE.parent / "wyniki"
CONFIGS = [(32, 16), (32, 36), (16, 16), (16, 36)]
TDP = {"cpu": 65.0, "gpu": 180.0}
SM = 20
N_STAB = 1536

INK, MUTED, GRID, EMPTY = "#191919", "#5c5c5c", "#d9d9d9", "#f3f3f3"
BLUE, ORANGE, AQUA = "#257de0", "#f47230", "#00b894"
BLUE_L, BLUE_M, ORANGE_L, ORANGE_M = "#d6e6fb", "#a9cbf5", "#fde0d0", "#f9bd9c"
FONT = "Inter, 'Liberation Sans', sans-serif"


# --- pomocnicze do SVG ------------------------------------------------------
class Svg:
    def __init__(self, width=1000):
        self.w, self.h, self.body = width, 0, []

    def add(self, s, bottom=0):
        self.body.append(s)
        self.h = max(self.h, bottom)

    def rect(self, x, y, w, h, fill, stroke="none", sw=1, rx=0, extra=""):
        self.add(f'<rect x="{x:.1f}" y="{y:.1f}" width="{w:.1f}" height="{h:.1f}" fill="{fill}" '
                 f'stroke="{stroke}" stroke-width="{sw}" rx="{rx}" {extra}/>', y + h)

    def text(self, x, y, s, size=15, fill=INK, anchor="start", weight=400, extra=""):
        self.add(f'<text x="{x:.1f}" y="{y:.1f}" font-size="{size}" fill="{fill}" '
                 f'text-anchor="{anchor}" font-weight="{weight}" {extra}>{s}</text>', y + 4)

    def line(self, x1, y1, x2, y2, stroke=MUTED, sw=1.5, extra=""):
        self.add(f'<line x1="{x1:.1f}" y1="{y1:.1f}" x2="{x2:.1f}" y2="{y2:.1f}" '
                 f'stroke="{stroke}" stroke-width="{sw}" {extra}/>', max(y1, y2))

    def save(self, name):
        head = (f'<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 {self.w} {self.h + 6:.0f}" '
                f'width="{self.w}" height="{self.h + 6:.0f}" font-family="{FONT}">')
        arrow = ('<defs><marker id="a" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="7" '
                 f'markerHeight="7" orient="auto-start-reverse"><path d="M0 0L10 5L0 10z" fill="{MUTED}"/></marker></defs>')
        (HERE / "rysunki" / f"{name}.svg").write_text(
            head + arrow + "\n".join(self.body) + "</svg>\n", encoding="utf-8")


def num(x, digits=0):
    """Liczba po polsku: przecinek dziesiętny, spacja co trzy cyfry."""
    s = f"{x:,.{digits}f}"
    return s.replace(",", "\u202f").replace(".", ",")


def odczyty(n):
    few = n % 10 in (2, 3, 4) and n % 100 not in (12, 13, 14)
    return f"{n} " + ("odczyt" if n == 1 else "odczyty" if few else "odczytów")


# --- rys. 1: podział problemu na bloki --------------------------------------
def fig_podzial():
    g = Svg()
    # TAB
    x0, y0, size, r = 2, 46, 380, 44
    g.text(x0, 28, "TAB: N × N (pamięć globalna)", 17, weight=600)
    g.rect(x0, y0, size, size, "#ffffff", INK, 1.5)
    m = size - 2 * r
    bs = m / 3.45  # celowo niepodzielne: ostatni blok wystaje
    g.rect(x0 + r, y0 + r, m, m, "none", MUTED, 1.2, extra='stroke-dasharray="5 4"')
    bx, by = x0 + r + bs, y0 + r + bs
    g.rect(bx - r, by - r, bs + 2 * r, bs + 2 * r, BLUE_L, BLUE, 1.8)
    g.rect(bx, by, bs, bs, BLUE_M, BLUE, 1.2)
    g.text(bx + bs / 2, by + bs / 2 - 2, "BS × BS", 15, anchor="middle", weight=600)
    g.text(bx + bs / 2, by + bs / 2 + 17, "wątków", 14, anchor="middle")
    g.text(bx - r + 6, by - r + 18, "kafelek S × S", 14, weight=600)
    g.line(bx + bs, by + bs + 16, bx + bs + r, by + bs + 16, INK, 1.2,
           'marker-end="url(#a)" marker-start="url(#a)"')
    g.text(bx + bs + r / 2, by + bs + 34, "R", 15, anchor="middle", weight=600)
    g.text(x0 + r + 4, y0 + r - 8, "środki otoczeń (obszar OUT)", 13, MUTED)
    # pamiec wspoldzielona
    cx = 440
    g.text(cx, 28, "Pamięć współdzielona bloku", 17, weight=600)
    s2 = 150
    ky = 120
    g.rect(cx + 20, ky, s2, s2, BLUE_L, BLUE, 1.8)
    g.text(cx + 20 + s2 / 2, ky + s2 / 2 - 2, "kafelek", 15, anchor="middle", weight=600)
    g.text(cx + 20 + s2 / 2, ky + s2 / 2 + 18, "S = BS + 2R", 15, anchor="middle")
    g.line(bx + bs + r + 4, by + 20, cx + 14, ky + s2 / 2, MUTED, 1.8, 'marker-end="url(#a)"')
    g.text(cx + 20, ky + s2 + 24, "1. wspólne ładowanie", 14, MUTED)
    g.text(cx + 20, ky + s2 + 43, "2. __syncthreads()", 14, MUTED)
    g.text(cx + 20, ky + s2 + 62, "3. sumowanie (2R+1)²", 14, MUTED)
    # OUT
    ox, oy, os_ = 728, 90, 225
    g.text(ox, 28, "OUT: M × M, M = N − 2R", 17, weight=600)
    g.text(ox, 50, "(pamięć globalna)", 14, MUTED)
    step = os_ / 3.45
    for i in range(4):
        for j in range(4):
            edge = i == 3 or j == 3
            fill = BLUE_M if (i, j) == (1, 1) else ("#ffffff" if not edge else EMPTY)
            g.rect(ox + j * step, oy + i * step, step, step, fill, GRID, 1)
    g.rect(ox, oy, os_, os_, "none", INK, 1.5)
    g.line(cx + 20 + s2 + 6, ky + s2 / 2, ox + step - 4, oy + 1.5 * step, MUTED, 1.8,
           'marker-end="url(#a)"')
    g.text(ox, oy + 4 * step + 24, "4. wątek zapisuje jeden element", 14, MUTED)
    g.text(ox, oy + 4 * step + 43, "szare: bloki brzegowe, część wątków", 14, MUTED)
    g.text(ox, oy + 4 * step + 62, "leży poza OUT i nic nie liczy", 14, MUTED)
    g.save("podzial")


# --- rys.: rozmieszczenie kafelka w pamięci współdzielonej --------------------
def fig_uklad():
    g = Svg()
    cols, lines, cw, rh, y = 7, 3, 64, 38, 16
    sides = ((1, 34, "Wariant 1: wierszami, słowo = y·W + x", (BLUE_L, BLUE_M)),
             (2, 552, "Wariant 2: kolumnami, słowo = x·S + y", (ORANGE_L, ORANGE_M)))
    for _, x0, title, _ in sides:
        g.text(x0 - 34, y + 4, title, 17, weight=600)
    y += 34
    for i, (bs, r) in enumerate(CONFIGS):
        s = side(bs, r)
        for variant, x0, _, shades in sides:
            w = width(variant, bs, r)
            pad = f" ({s} + {w - s} słowa dopełnienia)" if w != s else ""
            g.text(x0 - 34, y, f"{'abcd'[i]}) BS = {bs}, R = {r}: {'W' if variant == 1 else 'S'} = {w}{pad}", 15, weight=600)
            for x in range(cols):
                g.text(x0 + x * cw + cw / 2, y + 20, f"x={x}", 12.5, MUTED, "middle")
            for ty in range(lines):
                top = y + 27 + ty * rh
                g.text(x0 - 5, top + rh / 2 + 4, f"y={ty}", 12.5, MUTED, "end")
                for x in range(cols):
                    word = ty * w + x if variant == 1 else x * w + ty
                    warp = (ty if variant == 1 else x) % (bs * bs // WARP)
                    g.rect(x0 + x * cw + 1, top, cw - 2, rh - 2, shades[warp % 2], rx=3)
                    g.text(x0 + x * cw + cw / 2, top + 16, word, 15, anchor="middle", weight=600)
                    g.text(x0 + x * cw + cw / 2, top + 30, f"bank {word % BANKS}", 12, MUTED, "middle")
        y += 27 + lines * rh + 26
    g.text(0, y - 4, "x, y: kolumna i wiersz kafelka. Odcień zmienia się z numerem warpa, który ładuje pole: "
           "w wariancie 1 cały wiersz, w wariancie 2 całą kolumnę.", 14, MUTED)
    g.save("uklad")


# --- rys.: odczyty z pamięci globalnej ---------------------------------------
def fig_global1():
    g = Svg()
    left, cw, gap, rh, y = 196, 23, 9, 24, 16
    xpos = [left + l * cw + (l // SEGMENT) * gap for l in range(WARP)]
    for i, (bs, r) in enumerate(CONFIGS):
        reads = global_reads(1, bs, r, 0)
        g.text(0, y + 6, f"{'abcd'[i]}) BS = {bs}, R = {r}, S = {side(bs, r)}, razem {odczyty(len(reads))}", 16, weight=600)
        if i == 0:
            g.text(1000, y + 6, "liczba w polu = numer wątku warpa 0", 14, MUTED, "end")
        y += 18
        for t in range(4):
            x = xpos[t * SEGMENT]
            g.text(x + 4 * cw, y + 12, f"transakcja 32 B: +{t * 32}…{t * 32 + 31} B", 12.5, MUTED, "middle")
        y += 18
        for k, read in enumerate(reads[:4]):
            row, first = read[0]
            g.text(0, y + 17, f"{k + 1}. od {row}·P + {4 * first} B", 14)
            for l in range(WARP):
                on = l in read
                g.rect(xpos[l], y, cw - 1.5, rh - 3, BLUE_M if on else EMPTY, rx=2)
                if on:
                    g.text(xpos[l] + (cw - 1.5) / 2, y + 15.5, l, 13, anchor="middle")
            g.text(1000, y + 17, f"{transactions(read, 0, 0, 8192)} tr.", 14, anchor="end", weight=600)
            y += rh
        y += 24
    g.save("global1")


def fig_global2():
    g = Svg()
    left, cw, y = 168, 24.2, 16

    def threads(y):
        g.text(left - 8, y + 13, "wątek warpa 0", 13, MUTED, "end")
        for l in range(WARP):
            g.text(left + l * cw + cw / 2 - 1, y + 13, l, 13, INK, "middle", 600)
        return y + 20

    # a) jedna instrukcja w powiększeniu: kolumna to jedna transakcja 32 B
    first = global_reads(2, 32, 16, 0)[0]
    assert all(global_reads(2, bs, r, 0)[0] == first for bs, r in CONFIGS)
    g.text(0, y + 6, "a) odczyt 1 w powiększeniu, taki sam w każdej konfiguracji", 16, weight=600)
    g.text(1000, y + 6, "kolumna = osobna transakcja 32 B, wątek bierze z niej 1 z 8 słów", 14, MUTED, "end")
    y, ch = threads(y + 18), 13
    for word in range(SEGMENT):
        g.text(left - 8, y + word * ch + 11, f"słowo {word}", 12, MUTED, "end")
        for l in range(WARP):
            on = first[l][1] % SEGMENT == word
            g.rect(left + l * cw, y + word * ch, cw - 3, ch - 1.5, ORANGE if on else EMPTY)
    y += SEGMENT * ch + 6
    g.text(left - 8, y + 24, "adres", 12.5, MUTED, "end")
    for l in range(WARP):
        cx = left + l * cw + cw / 2 + 3
        g.text(cx, y + 4, f"{first[l][0]}·P", 13, anchor="end", extra=f'transform="rotate(-90 {cx:.1f} {y + 4:.1f})"')
    g.text(1000, y + 24, f"{transactions(first, 0, 0, 8192)} tr.", 14, anchor="end", weight=600)
    y += 64

    # b)-e) kolejność: pierwsze cztery odczyty w każdej konfiguracji
    rh = 22
    for i, (bs, r) in enumerate(CONFIGS):
        reads = global_reads(2, bs, r, 0)
        g.text(0, y + 6, f"{'bcde'[i]}) BS = {bs}, R = {r}, S = {side(bs, r)}, razem {odczyty(len(reads))}", 16, weight=600)
        if i == 0:
            g.text(1000, y + 6, "liczba w polu = wiersz TAB, adres = wiersz·P + bajty podane z lewej", 14, MUTED, "end")
        y = threads(y + 18)
        for k, read in enumerate(reads[:4]):
            x = read[0][1]
            assert all(q[1] == x for q in read.values())
            g.text(0, y + 15.5, f"{k + 1}. kolumna {x}: +{4 * x} B", 14)
            for l in range(WARP):
                g.rect(left + l * cw, y, cw - 1.5, rh - 3, ORANGE_M if l in read else EMPTY, rx=2)
                if l in read:
                    g.text(left + l * cw + (cw - 1.5) / 2, y + 14.5, read[l][0], 12.5 if read[l][0] < 100 else 10.4, anchor="middle")
            g.text(1000, y + 15.5, f"{transactions(read, 0, 0, 8192)} tr.", 14, anchor="end", weight=600)
            y += rh
        y += 22
    g.save("global2")


# --- rys.: banki pamięci współdzielonej ---------------------------------------
LEFT, CELL = 124, 26


def bank_header(g, y):
    g.text(LEFT - 8, y + 13, "numer banku", 13, MUTED, "end")
    for b in range(BANKS):
        g.text(LEFT + b * CELL + CELL / 2 - 1, y + 13, b, 13, MUTED, "middle")
    return y + 19


def bank_rows(g, y, rows, label, fills, bs, rh=30, words=True):
    """rows: lista przebiegów {bank: (wątek, słowo)}"""
    for p, row in enumerate(rows):
        g.text(LEFT - 8, y + rh / 2 + 4, label(p), 13, anchor="end")
        for b in range(BANKS):
            x = LEFT + b * CELL
            if b not in row:
                g.rect(x, y, CELL - 2, rh - 2, EMPTY)
                continue
            lane, word = row[b]
            g.rect(x, y, CELL - 2, rh - 2, fills[(lane // bs) % 2], rx=2)
            if words:
                g.text(x + CELL / 2 - 1, y + 13, lane, 13.5, anchor="middle", weight=600)
                g.text(x + CELL / 2 - 1, y + 25, word, 11.3 if word < 1000 else 10.3, MUTED, "middle")
            else:
                g.text(x + CELL / 2 - 1, y + rh / 2 + 3.5, lane, 13, anchor="middle", weight=600)
        if not words:
            word = next(iter(row.values()))[1]
            g.text(1000, y + rh / 2 + 4, f"sł. {word}", 12, MUTED, "end")
        y += rh
    return y


def fig_shared1():
    g = Svg()
    y = 16
    fills = (BLUE_L, BLUE_M)
    for i, (bs, r) in enumerate(CONFIGS):
        s, w = side(bs, r), width(1, bs, r)
        pad = f", wiersz dopełniony {s} → {w}" if w != s else f", W = {w}"
        g.text(0, y + 6, f"{'abcd'[i]}) BS = {bs}, R = {r}{pad}", 16, weight=600)
        g.text(1000, y + 6, "1 przebieg na odczyt", 14, anchor="end", weight=600)
        y = bank_header(g, y + 14)
        rows = [passes(shared_read(1, bs, r, 0, 0, v)) for v in range(3)]
        assert all(len(p) == 1 for p in rows)
        y = bank_rows(g, y, [p[0] for p in rows], lambda p: f"odczyt v={p}", fills, bs) + 20
    bs, r = 16, 36
    g.text(0, y + 6, "e) dla porównania BS = 16, R = 36 bez dopełnienia (W = 88)", 16, weight=600)
    rows = passes(shared_read(1, bs, r, 0, 0, 0, padded=False))
    g.text(1000, y + 6, f"{len(rows)} przebiegi", 14, anchor="end", weight=600)
    y = bank_header(g, y + 14)
    bank_rows(g, y, rows, lambda p: f"v=0, przeb. {p + 1}", fills, bs)
    g.save("shared1")


def fig_shared2(name, configs):
    g = Svg()
    y = 16
    for i, (bs, r) in enumerate(configs):
        rows = passes(shared_read(2, bs, r, 0, 0, 0))
        banks = sorted({b for row in rows for b in row})
        g.text(0, y + 6, f"{'ab'[i]}) BS = {bs}, R = {r}, S = {side(bs, r)}: " + ("zajęty bank " if len(banks) == 1 else "zajęte banki ")
               + ", ".join(map(str, banks)), 16, weight=600)
        form = "przebiegi" if len(rows) in (2, 3, 4) else "przebiegów"
        g.text(1000, y + 6, f"{len(rows)} {form} na odczyt", 14, anchor="end", weight=600)
        y = bank_header(g, y + 14)
        tall = len(rows) <= 8
        y = bank_rows(g, y, rows, lambda p: f"przebieg {p + 1}", (ORANGE_M, ORANGE_M) if bs == 32 else (ORANGE_L, ORANGE_M), bs,
                      30 if tall else 18, tall) + 22
    g.save(name)


# --- dane pomiarowe ----------------------------------------------------------
def load(name):
    with open(WYNIKI / name, encoding="utf-8") as f:
        return list(csv.DictReader(f))


def flop(n, r):
    return (n - 2 * r) ** 2 * ((2 * r + 1) ** 2 - 1)


def cgma(bs, r):
    return bs * bs * ((2 * r + 1) ** 2 - 1) / (side(bs, r) ** 2 + bs * bs)


NSTAB, POR, CPU = load("nstab.csv"), load("porownanie.csv"), load("cpu.csv")


def t_gpu(n, r, bs, w):
    return next(float(x["czas_mediana_s"]) for x in POR
                if (x["N"], x["R"], x["BS"], x["wariant"]) == tuple(map(str, (n, r, bs, w))))


def t_cpu(n, r, threads=12):
    return next(float(x["czas_mediana_s"]) for x in CPU
                if (x["N"], x["R"], x["watki"]) == tuple(map(str, (n, r, threads))))


def gf(n, r, t):
    return flop(n, r) / t / 1e9


def fig_nstab():
    g = Svg()
    x0, y0, w, h = 78, 46, 830, 330
    lo, hi, top = math.log2(128), math.log2(8192), 1200
    px = lambda n: x0 + (math.log2(n) - lo) / (hi - lo) * w
    py = lambda v: y0 + h - v / top * h
    for v in range(0, top + 1, 200):
        g.line(x0, py(v), x0 + w, py(v), GRID, 1)
        g.text(x0 - 8, py(v) + 5, num(v), 14, MUTED, "end")
    g.text(0, 24, "Wydajność [GFLOP/s]", 15, MUTED)
    for n in (128, 256, 512, 1024, 2048, 4096, 8192):
        g.text(px(n), y0 + h + 22, n, 14, MUTED, "middle")
    g.text(x0 + w / 2, y0 + h + 46, "N (skala logarytmiczna)", 15, MUTED, "middle")
    g.line(px(N_STAB), y0, px(N_STAB), y0 + h, MUTED, 1.5, 'stroke-dasharray="6 4"')
    g.text(px(N_STAB) + 8, py(620), f'N<tspan font-size="11" dy="4">stab</tspan><tspan dy="-4"> = {N_STAB}</tspan>', 15, weight=600)
    for r, color, dy in ((36, ORANGE, -6), (16, BLUE, 14)):
        pts = [(px(int(d["N"])), py(float(d["gflops"]))) for d in NSTAB if d["R"] == str(r)]
        g.add(f'<polyline points="{" ".join(f"{a:.1f},{b:.1f}" for a, b in pts)}" fill="none" '
              f'stroke="{color}" stroke-width="2.5" stroke-linejoin="round"/>')
        for a, b in pts:
            g.add(f'<circle cx="{a:.1f}" cy="{b:.1f}" r="5" fill="{color}" stroke="#fff" stroke-width="2"/>')
        g.add(f'<circle cx="{x0 + w + 16}" cy="{pts[-1][1] + dy - 5:.1f}" r="5" fill="{color}"/>')
        g.text(x0 + w + 27, pts[-1][1] + dy, f"R = {r}", 15, weight=600)
    g.save("nstab")


def fig_porownanie():
    g = Svg()
    n = 8192
    rows = [("GPU wariant 1, BS = 32", BLUE, lambda r: t_gpu(n, r, 32, 1)),
            ("GPU wariant 1, BS = 16", BLUE, lambda r: t_gpu(n, r, 16, 1)),
            ("CPU, 12 wątków", AQUA, lambda r: t_cpu(n, r)),
            ("GPU wariant 2, BS = 16", ORANGE, lambda r: t_gpu(n, r, 16, 2)),
            ("GPU wariant 2, BS = 32", ORANGE, lambda r: t_gpu(n, r, 32, 2))]
    bw = 330
    for k, r in enumerate((16, 36)):
        x0 = 196 + k * 410
        g.text(x0, 20, f"R = {r}", 17, weight=600)
        g.line(x0, 32, x0, 32 + len(rows) * 34, MUTED, 1)
        for i, (name, color, t) in enumerate(rows):
            y = 38 + i * 34
            v = gf(n, r, t(r))
            length = v / 1200 * bw
            if k == 0:
                g.text(x0 - 12, y + 16, name, 15, anchor="end")
            g.add(f'<path d="M{x0} {y}h{length - 4:.1f}q4 0 4 4v14q0 4 -4 4h-{length - 4:.1f}z" fill="{color}"/>',
                  y + 22)
            g.text(x0 + length + 8, y + 16, num(v), 15, weight=600)
    g.save("porownanie")


# --- tabele -------------------------------------------------------------------
def table(head, rows, classes=""):
    """head: lista wierszy nagłówka, każdy to lista (tekst, colspan, rowspan) lub tekst."""
    def cell(c, tag):
        text, cs, rs = c if isinstance(c, tuple) else (c, 1, 1)
        span = (f' colspan="{cs}"' if cs > 1 else "") + (f' rowspan="{rs}"' if rs > 1 else "")
        return f"<{tag}{span}>{text}</{tag}>"
    out = [f'<table class="{classes}"><thead>']
    out += ["<tr>" + "".join(cell(c, "th") for c in row) + "</tr>" for row in head]
    out.append("</thead><tbody>")
    for row in rows:
        cls, cells = row if isinstance(row, tuple) else ("", row)
        out.append(f'<tr class="{cls}">' + "".join(cell(c, "td") for c in cells) + "</tr>")
    out.append("</tbody></table>")
    return "".join(out)


def tab_nstab(r):
    data = [d for d in NSTAB if d["R"] == str(r)]
    best = max(float(d["gflops"]) for d in data)
    rows = []
    for d in data:
        n = int(d["N"])
        blocks = math.ceil((n - 2 * r) / 32) ** 2
        v = float(d["gflops"])
        rows.append(("wyr" if n == N_STAB else "", [
            num(n), num(blocks), num(float(d["czas_mediana_s"]) * 1e3, 3), num(v),
            num(100 * v / best, 1)]))
    return table([["N", "Liczba bloków", "Czas [ms]", "Wydajność [GFLOP/s]", "% maksimum"]], rows)


def tab_wyniki():
    head = [[("Wersja", 1, 2), ("N = 4096", 3, 1), ("N = 8192", 3, 1)],
            ["Czas [ms]", "GFLOP/s", "wzgl. CPU", "Czas [ms]", "GFLOP/s", "wzgl. CPU"]]
    rows = []
    for r in (16, 36):
        rows.append(("grupa", [(f"R = {r}", 7, 1)]))
        items = [("CPU, 6 wątków", lambda n: t_cpu(n, r, 6)), ("CPU, 12 wątków", lambda n: t_cpu(n, r))]
        for w in (1, 2):
            for bs in (16, 32):
                items.append((f"GPU wariant {w}, BS = {bs}", lambda n, w=w, bs=bs: t_gpu(n, r, bs, w)))
        for name, t in items:
            cells = [name]
            for n in (4096, 8192):
                cells += [num(t(n) * 1e3, 1), num(gf(n, r, t(n))), num(t_cpu(n, r) / t(n), 2) + "×"]
            rows.append(cells)
    return table(head, rows)


def tab_energia():
    head = [[("Wersja", 1, 2), ("Moc [W]", 1, 2), ("R = 16", 2, 1), ("R = 36", 2, 1)],
            ["Energia [J]", "wzgl. CPU", "Energia [J]", "wzgl. CPU"]]
    n, rows = 8192, []
    items = [("CPU, 12 wątków", "cpu", lambda r: t_cpu(n, r))]
    for w in (1, 2):
        for bs in (16, 32):
            items.append((f"GPU wariant {w}, BS = {bs}", "gpu", lambda r, w=w, bs=bs: t_gpu(n, r, bs, w)))
    for name, kind, t in items:
        cells = [name, num(TDP[kind])]
        for r in (16, 36):
            e, ref = TDP[kind] * t(r), TDP["cpu"] * t_cpu(n, r)
            cells += [num(e, 1), num(e / ref, 2) + "×"]
        rows.append(cells)
    return table(head, rows)


def analysis(bs, r):
    a = {"S": side(bs, r), "W": width(1, bs, r), "words": side(bs, r) ** 2}
    n = 8192
    blocks = math.ceil((n - 2 * r) / bs) ** 2
    for v in (1, 2):
        reads = [q for w in range(bs * bs // WARP) for q in global_reads(v, bs, r, w)]
        a["instr"] = len(reads)
        a[f"tr{v}"] = sum(transactions(q, 0, 0, n) for q in reads)
        # Najgorszy przypadek: każda transakcja 32 B idzie aż do pamięci karty.
        a[f"gbs{v}"] = blocks * a[f"tr{v}"] * 32 / t_gpu(n, r, bs, v) / 1e9
        a[f"p{v}"] = max(len(passes(shared_read(v, bs, r, w, 0, 0))) for w in range(bs * bs // WARP))
        shared = width(v, bs, r) * side(bs, r) * 4
        a[f"kb{v}"] = shared / 1024
        a[f"sm{v}"] = min(2048 // (bs * bs), 96 * 1024 // shared)
    return a


def tab_analiza():
    head = [[("BS", 1, 2), ("R", 1, 2), ("S", 1, 2), ("Odczyty TAB", 1, 2), ("Instrukcje odczytu", 1, 2),
             ("Transakcje 32 B", 2, 1), ("Przebiegi na odczyt (konflikty)", 2, 1), ("CGMA", 1, 2)],
            ["wariant 1", "wariant 2", "wariant 1", "wariant 2"]]
    rows = []
    for bs, r in CONFIGS:
        a = analysis(bs, r)
        rows.append([bs, r, a["S"], num(a["words"]), num(a["instr"]), num(a["tr1"]), num(a["tr2"]),
                     *(f'{a[p]} ({a[p] - 1})' for p in ("p1", "p2")), num(cgma(bs, r), 1)])
    return table(head, rows)


def tab_pamiec():
    head = [["BS", "R", "Wiersz kafelka S → W", "Kafelek w wariancie 1", "Bloków naraz w SM", "Wątków naraz w SM"]]
    rows = []
    for bs, r in CONFIGS:
        a = analysis(bs, r)
        rows.append([bs, r, f'{a["S"]} → {a["W"]}' if a["W"] != a["S"] else f'{a["S"]}',
                     num(a["kb1"], 2) + " KB", a["sm1"], num(a["sm1"] * bs * bs)])
    return table(head, rows)


def tab_model():
    head = [[("BS", 1, 2), ("R", 1, 2), ("Przebiegi p", 1, 2), ("Wydajność [GFLOP/s]", 2, 1),
             ("Spowolnienie", 1, 2), ("f z modelu [GHz]", 1, 2), ("Ruch z TAB, najwyżej [GB/s]", 2, 1)],
            ["wariant 1", "wariant 2", "wariant 1", "wariant 2"]]
    rows = []
    for bs, r in CONFIGS:
        a = analysis(bs, r)
        v1, v2 = gf(8192, r, t_gpu(8192, r, bs, 1)), gf(8192, r, t_gpu(8192, r, bs, 2))
        rows.append([bs, r, a["p2"], num(v1), num(v2), num(v1 / v2, 1) + "×",
                     num(v2 * a["p2"] / (SM * BANKS), 2), num(a["gbs1"], 1), num(a["gbs2"], 1)])
    return table(head, rows)


def tab_siatka():
    head = [[("BS", 1, 2), ("R", 1, 2), ("N = 4096", 3, 1), ("N = 8192", 3, 1)],
            ["M", "siatka", "liczba bloków", "M", "siatka", "liczba bloków"]]
    rows = []
    for bs, r in CONFIGS:
        cells = [bs, r]
        for n in (4096, 8192):
            m = n - 2 * r
            b = math.ceil(m / bs)
            cells += [num(m), f"{b} × {b}", num(b * b)]
        rows.append(cells)
    return table(head, rows)


def opis(head, rows):
    return table([head] if head else [], [[k, *v] if isinstance(v, tuple) else [k, v] for k, v in rows], "opisowa")


def tab_sprzet_cpu():
    return opis(None, [
        ("Model", "AMD Ryzen 5 3600 (architektura Zen 2)"),
        ("Rdzenie", "6 jednakowych rdzeni (jeden typ)"),
        ("Wątki wykonywane jednocześnie", "najwyżej 12 (2 na rdzeń)"),
        ("Taktowanie", "3,6 GHz podstawowe, do 4,2 GHz boost [1]"),
        ("Pamięć podręczna", "L1d 32 KB i L2 512 KB na rdzeń, L3 32 MB łącznie"),
        ("Instrukcje wektorowe", "AVX2: 8 liczb float w rejestrze"),
        ("Moc nominalna", "65 W (Default TDP, źródło: strona producenta [1])")])


def tab_sprzet_gpu():
    return opis(None, [
        ("Model karty", "NVIDIA GeForce GTX 1080"),
        ("Układ i architektura", "GP104, Pascal [3]"),
        ("Moc znamionowa", "180 W (Graphics Card Power, źródło: strona producenta [2]; ten sam limit podaje nvidia-smi)"),
        ("Compute Capability", "6.1"),
        ("Jednostki wykonawcze", "20 SM po 128 rdzeni CUDA, razem 2560"),
        ("Taktowanie", "1607 MHz podstawowe, 1733 MHz boost [2]"),
        ("Pamięć globalna", "8 GB GDDR5X, 256 bitów, 320 GB/s [2]: tablice TAB i OUT"),
        ("Pamięć współdzielona", "96 KB na SM, najwyżej 48 KB na blok [5]: kafelek. Stąd R ≤ 39 dla BS = 32"),
        ("Banki pamięci współdzielonej", "32 banki, każdy wydaje jedno słowo 4 B w jednym przebiegu [4]"),
        ("Rejestry", "64 K rejestrów 32-bitowych (256 KB) na SM [5]: zmienne prywatne wątków"),
        ("Wątki", "warp = 32 wątki; najwyżej 1024 wątki w bloku i 2048 wątków w SM [4]. Blok 32×32 to więc największy dozwolony blok"),
        ("Dostęp do pamięci globalnej", "transakcje po 32 B; 128 kolejnych bajtów to 4 transakcje [6]")])


def tab_zmienne():
    return opis(["Zmienna", "Zasięg", "Gdzie jest przechowywana"], [
        ("Tablice TAB i OUT", ("wspólne dla wszystkich bloków", "pamięć globalna karty")),
        ("Parametry TAB, OUT (adresy), N, R", ("takie same dla wszystkich wątków, tylko do odczytu", "pamięć stałych, po odczycie rejestry")),
        ("tile[ ]", ("wspólna dla wątków jednego bloku", "pamięć współdzielona SM, istnieje tylko w czasie pracy bloku")),
        ("S, W, M, row0, col0, rows, cols", ("prywatne, ale o tej samej wartości w całym bloku", "rejestry")),
        ("tid, lane, warp, i, j, k, u, v, x, y", ("prywatne wątku", "rejestry")),
        ("sum", ("prywatna wątku, do OUT trafia raz, na końcu", "rejestr")),
        ("threadIdx, blockIdx", ("wbudowane: threadIdx inny dla każdego wątku bloku, blockIdx wspólny dla bloku", "rejestry specjalne"))])


TABLES = {"nstab16": lambda: tab_nstab(16), "nstab36": lambda: tab_nstab(36), "wyniki": tab_wyniki,
          "energia": tab_energia, "analiza": tab_analiza, "pamiec": tab_pamiec, "model": tab_model,
          "siatka": tab_siatka, "sprzet_cpu": tab_sprzet_cpu,
          "sprzet_gpu": tab_sprzet_gpu, "zmienne": tab_zmienne}


def rysunki():
    (HERE / "rysunki").mkdir(exist_ok=True)
    for draw in (fig_podzial, fig_uklad, fig_global1, fig_global2, fig_shared1, fig_nstab, fig_porownanie):
        draw()
    fig_shared2("shared2_bs32", CONFIGS[:2])
    fig_shared2("shared2_bs16", CONFIGS[2:])


if __name__ == "__main__":
    rysunki()
    for name, make in TABLES.items():
        text = make().replace("</tr>", "\n").replace("</td>", " | ").replace("</th>", " | ")
        print(f"== {name}\n" + re.sub("<[^>]+>", "", text))
