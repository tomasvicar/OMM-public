"""Šest krajin klikací hry „ty jsi akviziční funkce“ (`reporty/hra.html`).

Všechno, na co studenti klikají, je definované **dvakrát** – jednou
v JavaScriptu uvnitř `reporty/hra.html` a jednou tady – a tento skript
kontroluje, že obě definice souhlasí:

    uv run python cviceni/C10/kod/hriste.py                  # čísla
    uv run --with playwright python cviceni/C10/kod/hriste.py --zkontroluj
                                                             # + porovnání s JS

(`--check` je totéž co `--zkontroluj`; Playwright je ve skupině `dev`
v pyproject.toml, s `uv run --group dev` funguje taky.)

Krajiny sdílejí osy přednášky (dávka 20–100 mg/m2, interval 10–35 dní),
šum (sm. odchylka 2 body) a první tři z pěti náhodných startovních bodů se
seedem 0, včetně šumu těchto měření. Tři krajiny mají **jeden parametr** –
dávku při pevném intervalu 21 dní (rozpočet 6) – a tři dva (rozpočet 12):

1D-1. pacient z přednášky při 21 dnech (`cerna_skrinka.skore(d, 21)`):
      jeden kopec, 42,13 při 60 mg/m2 (výchozí krajina hry);
1D-2. **tři hrboly** skoro stejné výšky – rozdíly jsou zhruba velikosti
      šumu, takže jedno měření na hrbol je neseřadí;
1D-3. **plošina a sráz** – skóre s dávkou roste, v širokém rozsahu je
      ploché v mezích šumu a pak spadne ze srázu toxicity; nejlepší dávka
      leží blízko hrany;
2D-1. simulátor pacienta z přednášky (`cerna_skrinka.skore`): jeden kopec,
      optimum 42,13 v (60 mg/m2, 21 dní);
2D-2. **dva kopce** – široký nízký vlevo nahoře a úzký vysoký vpravo dole
      na mírné míse. Kdo vyleze na první kopec, který uvidí, a neopustí ho,
      skončí o deset bodů níž;
2D-3. **hřbet** – skóre závisí na intenzitě d/T, takže je vysoké podél
      úhlopříčky. Měnit jeden parametr po druhém z něj spadne.

`--zkontroluj` porovná i gaussovský proces hry (přepis
`mini_bo.gp_posterior`) s Pythonem na pevných datech a první krok UCB
v 1D krajinách.
"""

import argparse
import re
from pathlib import Path

import numpy as np

import cerna_skrinka as cs
import mini_bo

TADY = Path(__file__).resolve().parent
HRA = TADY.parent / "reporty" / "hra.html"
N_START = 3         # hra začíná z prvních tří bodů se seedem 0
SEED = 0
MRIZKA = 401        # stejná mřížka jako v hra.html
KRIVKA_N = 160      # 1D: kandidáti UCB jsou CURVE_N + 1 bodů jednotkového intervalu


def rez_pacienta(d):
    return cs.skore(d, cs.INTERVAL_OPT)


def tri_hrboly(d):
    d = np.asarray(d, float)
    return (33.0 * np.exp(-((d - 30.0) / 6.0) ** 2)
            + 36.0 * np.exp(-((d - 55.0) / 8.0) ** 2)
            + 38.0 * np.exp(-((d - 82.0) / 6.0) ** 2)
            - 0.002 * (d - 60.0) ** 2)


def plosina(d):
    d = np.asarray(d, float)
    return (38.0 * (1.0 - np.exp(-(d - 20.0) / 15.0))
            - 60.0 / (1.0 + np.exp(-(d - 88.0) / 2.5)))


def dva_kopce(d, t):
    d, t = np.asarray(d, float), np.asarray(t, float)
    return (30.0 * np.exp(-((d - 52.0) / 14.0) ** 2 - ((t - 30.0) / 5.0) ** 2)
            + 42.0 * np.exp(-((d - 84.0) / 7.0) ** 2 - ((t - 14.0) / 3.0) ** 2)
            - 0.004 * (d - 60.0) ** 2 - 0.03 * (t - 22.0) ** 2)


def hrbet(d, t):
    d, t = np.asarray(d, float), np.asarray(t, float)
    return (45.0 * np.exp(-((d / t - 3.0) / 0.4) ** 2)
            - 0.05 * (t - 24.0) ** 2 - 0.002 * (d - 70.0) ** 2)


# (jméno, dimenze, skóre); 1D skóre berou jen dávku. Pořadí = pořadí v hra.html.
KRAJINY = [
    ("Krajina 1D-1 – pacient z přednášky při 21 dnech", 1, rez_pacienta),
    ("Krajina 1D-2 – tři hrboly", 1, tri_hrboly),
    ("Krajina 1D-3 – plošina a sráz", 1, plosina),
    ("Krajina 2D-1 – pacient z přednášky", 2, cs.skore),
    ("Krajina 2D-2 – dva kopce", 2, dva_kopce),
    ("Krajina 2D-3 – hřbet", 2, hrbet),
]
VYCHOZI = 0         # hra se otevře na pacientovi v 1D (tam algoritmus optimum najde)


def vyhodnot(dim, skore, d, t):
    return skore(d) if dim == 1 else skore(d, t)


def optimum(dim, skore):
    """Nejlepší bod na mřížce s MRIZKA body na osu – hvězdička, kterou hra kreslí."""
    dd = np.linspace(*cs.MEZE[0], MRIZKA)
    if dim == 1:
        hodnoty = skore(dd)
        i = int(np.argmax(hodnoty))
        return float(dd[i]), cs.INTERVAL_OPT, float(hodnoty[i]), float(hodnoty.min())
    tt = np.linspace(*cs.MEZE[1], MRIZKA)
    hodnoty = skore(dd[:, None], tt[None, :])
    i, j = np.unravel_index(np.argmax(hodnoty), hodnoty.shape)
    return float(dd[i]), float(tt[j]), float(hodnoty[i, j]), float(hodnoty.min())


def lokalni_maxima(skore):
    """Lokální maxima 1D krajiny na mřížce (dávka, hodnota) – do taháku."""
    dd = np.linspace(*cs.MEZE[0], MRIZKA)
    h = skore(dd)
    i = [k for k in range(1, MRIZKA - 1) if h[k] > h[k - 1] and h[k] >= h[k + 1]]
    return [(float(dd[k]), float(h[k])) for k in i]


def navrh_seed_nula():
    """Pět náhodných bodů se seedem 0 (jako notebook přednášky), s jejich zašuměnými skóre."""
    rng = np.random.default_rng(SEED)
    body = cs.nahodne_body(rng, 5)
    y = np.array([float(cs.zmer(d, t, rng)) for d, t in body])
    return body, y


def startovni_body(dim, skore):
    """Prvních N_START bodů se seedem 0 a jejich šumem, změřené na `skore`."""
    body, y = navrh_seed_nula()
    body, y = body[:N_START], y[:N_START]
    sum_ = y - cs.skore(body[:, 0], body[:, 1])
    if dim == 1:
        body = np.column_stack([body[:, 0], np.full(len(body), cs.INTERVAL_OPT)])
    return body, vyhodnot(dim, skore, body[:, 0], body[:, 1]) + sum_


def prvni_krok_ucb_1d(skore, delka):
    """Index kandidáta, kam UCB (kapa 2) pošle první měření v 1D krajině."""
    body, y = startovni_body(1, skore)
    x = ((body[:, 0] - cs.MEZE[0][0]) / (cs.MEZE[0][1] - cs.MEZE[0][0]))[:, None]
    kandidati = (np.arange(KRIVKA_N + 1) / KRIVKA_N)[:, None]
    puvodni = mini_bo.DELKA_JADRA
    mini_bo.DELKA_JADRA = delka
    try:
        mu, sigma = mini_bo.gp_posterior(x, y, kandidati)
    finally:
        mini_bo.DELKA_JADRA = puvodni
    return int(np.argmax(mini_bo.ucb(mu, sigma)))


def vypis():
    for jmeno, dim, skore in KRAJINY:
        d, t, hodnota, nejnizsi = optimum(dim, skore)
        kde = f"{d:.1f} mg/m2" if dim == 1 else f"({d:.1f}, {t:.1f})"
        print(f"{jmeno}: nejlépe {hodnota:.2f} v {kde}; nejníž {nejnizsi:.1f}")
        if dim == 1:
            vrcholy = ", ".join(f"{h:.1f} v {dv:.0f}" for dv, h in lokalni_maxima(skore))
            print(f"    lokální maxima: {vrcholy}")
        body, y = startovni_body(dim, skore)
        for (bd, bt), by in zip(body, y):
            print(f"    start ({bd:5.1f}, {bt:4.1f}) naměřeno {by:6.2f} "
                  f"skutečně {float(vyhodnot(dim, skore, bd, bt)):6.2f}")
        print(f"    nejlepší ze startovních měření: {y.max():.2f}")


def skript_hry():
    """Vytáhne JavaScript hry z reporty/hra.html (blok <script id="hra-skript">)."""
    html = HRA.read_text(encoding="utf-8")
    m = re.search(r'<script id="hra-skript">(.*?)</script>', html, re.S)
    assert m, f"v {HRA} chybí <script id=\"hra-skript\">"
    return m.group(1)


def zkontroluj_javascript():
    """Spustí JavaScript hry v prohlížeči bez okna a porovná ho s tímto souborem."""
    from playwright.sync_api import sync_playwright

    js = skript_hry()
    with sync_playwright() as pw:
        prohlizec = pw.chromium.launch()
        stranka = prohlizec.new_page()
        stranka.set_content("<html><body></body></html>")   # bez stránky jen výpočty
        stranka.evaluate(js)
        h = "window.hraAkvizice"
        dd = np.linspace(*cs.MEZE[0], 97)
        tt = np.linspace(*cs.MEZE[1], 89)
        mrizka_d, mrizka_t = np.meshgrid(dd, tt, indexing="ij")
        assert stranka.evaluate(f"{h}.VYCHOZI") == VYCHOZI, "výchozí krajina se liší"
        for k, (jmeno, dim, skore) in enumerate(KRAJINY):
            jejich = np.array(stranka.evaluate(
                f"([k, dd, tt]) => dd.map(d => tt.map(t => {h}.KRAJINY[k].skore(d, t)))",
                [k, dd.tolist(), tt.tolist()]))
            nase = (np.broadcast_to(skore(dd)[:, None], jejich.shape) if dim == 1
                    else skore(mrizka_d, mrizka_t))
            odchylka = float(np.abs(nase - jejich).max())
            assert odchylka < 1e-9, f"{jmeno}: JS se odchýlil o {odchylka}"
            kr = stranka.evaluate(f"{h}.KRAJINY[{k}]")
            assert kr["dim"] == dim, f"{jmeno}: liší se dimenze"
            assert kr["rozpocet"] == (6 if dim == 1 else 12), f"{jmeno}: liší se rozpočet"
            opt = kr["optimum"]
            d, t, hodnota, nejnizsi = optimum(dim, skore)
            assert abs(opt["d"] - d) < 1e-9 and abs(opt["t"] - t) < 1e-9 \
                and abs(opt["hodnota"] - hodnota) < 1e-9 and abs(opt["min"] - nejnizsi) < 1e-9, \
                f"{jmeno}: optimum v JS {opt} se liší od ({d}, {t}, {hodnota}, {nejnizsi})"
            start = stranka.evaluate(f"{h}.START")
            assert len(start) == N_START == stranka.evaluate(f"{h}.N_START")
            body, y = startovni_body(dim, skore)
            for (bd, bt), by, s in zip(body, y, start):
                st = cs.INTERVAL_OPT if dim == 1 else s["t"]
                jejich_y = float(vyhodnot(dim, skore, s["d"], st)) + s["sum"]
                assert abs(s["d"] - bd) < 1e-9 and abs(st - bt) < 1e-9 \
                    and abs(jejich_y - by) < 1e-9, f"{jmeno}: liší se startovní bod {s}"
            print(f"{jmeno}: JS souhlasí (největší odchylka {odchylka:.1e}, "
                  f"optimum {hodnota:.2f})")
        beta, gama = stranka.evaluate(f"[{h}.BETA, {h}.GAMA]")
        assert abs(beta - cs.BETA) < 1e-12 and abs(gama - cs.GAMA) < 1e-12
        assert stranka.evaluate(f"{h}.SIGMA_SUM") == cs.SIGMA_SUM
        assert stranka.evaluate(f"{h}.KAPA") == mini_bo.KAPA

        # Gaussovský proces proti mini_bo v 1D a 2D, s délkovými škálami hry
        # a amplitudou mini_bo. Hra pracuje v jednotkové krychli, takže mini_bo
        # dostane skalární délkovou škálu hry.
        puvodni = mini_bo.DELKA_JADRA
        rng = np.random.default_rng(3)
        delky = stranka.evaluate(f"{h}.DELKA")
        assert stranka.evaluate(f"{h}.AMPLITUDA") == mini_bo.AMPLITUDA
        for dim in (1, 2):
            x = rng.random((7, dim))
            y = rng.normal(20.0, 10.0, 7)
            xq = rng.random((40, dim))
            delka = delky[str(dim)]
            mini_bo.DELKA_JADRA = delka
            try:
                mu, sigma = mini_bo.gp_posterior(x, y, xq)
            finally:
                mini_bo.DELKA_JADRA = puvodni
            jejich = stranka.evaluate(
                f"([x, y, xq, l]) => {h}.gpPosterior(x, y, xq, l)",
                [x.tolist(), y.tolist(), xq.tolist(), delka])
            odchylka = max(float(np.abs(mu - jejich["mu"]).max()),
                           float(np.abs(sigma - jejich["sigma"]).max()))
            assert odchylka < 1e-8, f"gaussovský proces v JS se od mini_bo odchýlil o {odchylka} ({dim}D)"
            print(f"Gaussovský proces {'v' if dim == 1 else 've'} {dim}D (délka {delka}): "
                  f"JS souhlasí s mini_bo (největší odchylka {odchylka:.1e})")

        # První krok UCB v 1D: ze stejných startů musí JS i Python vybrat
        # stejného kandidáta (deterministické, kandidáti jsou mřížka).
        for k, (jmeno, dim, skore) in enumerate(KRAJINY):
            if dim != 1:
                continue
            nas = prvni_krok_ucb_1d(skore, delky["1"])
            jejich = stranka.evaluate(f"{h}.prvniKrok1d({k})")
            assert nas == jejich, f"{jmeno}: první krok UCB v JS {jejich}, v Pythonu {nas}"
            davka = cs.MEZE[0][0] + nas / KRIVKA_N * (cs.MEZE[0][1] - cs.MEZE[0][0])
            print(f"{jmeno}: první krok UCB souhlasí (d = {davka:.1f} mg/m2)")
        prohlizec.close()
    print("hra.html souhlasí s hriste.py, cerna_skrinka.py a mini_bo.py")


def main():
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--zkontroluj", "--check", action="store_true",
                        help="spustí i JavaScript z hra.html v prohlížeči a porovná")
    args = parser.parse_args()
    vypis()
    if args.zkontroluj:
        print()
        zkontroluj_javascript()


if __name__ == "__main__":
    main()
