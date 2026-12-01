"""Obrázky k bloku 4 desáté přednášky: celá smyčka a jak poznám, že fungovala.

Vytváří dva obrázky a vypisuje referenční běh pro widget:

* `bo-smycka.gif` — **klíčová animace přednášky**. Ukazuje referenční běh ze
  zadání (seed 4, 4 startovní body + 8 kroků, akvizice EI) na hlavním
  příkladu, a to ve čtyřech panelech: vlevo nahoře skutečná krajina, kterou
  algoritmus nevidí, vpravo nahoře střední hodnota modelu ve stejných
  hladinách, aby šly obě roviny přímo porovnat, dole nejistota modelu a
  akviziční funkce s vyznačeným maximem, které se právě vybírá. **První
  snímek je výsledný stav** (v PDF a v tisku se ukáže jen on), poslední má
  dlouhou výdrž. V animaci je vidět příběh: krok 5 je jediná návštěva
  nebezpečného rohu (−143 bodů) a algoritmus se tam už nikdy nevrátil,
  krok 8 dosedne na optimum;
* `sila-metody.svg` — **síla metody číslem a křivkou**. Vlevo skutečné skóre
  nejlepšího dosud změřeného bodu podle počtu vyhodnocení, medián a pás
  mezi 25. a 75. percentilem ze 40 běhů: bayesovská optimalizace (EI),
  náhodné hledání a mřížka navržená vždy na daný rozpočet. Seedy jsou tytéž
  jako v `pacient_simulator._behy`, takže sedí i čísla „skóre 41 za medián
  9 vyhodnocení“. Vpravo týchž 40 běhů po 12 vyhodnoceních: nejlepší
  **naměřené** číslo je kvůli šumu nadhodnocené, doporučení modelu ne;
* `smycka_1d()` — referenční běh widgetu „krokuj smyčku“ v `_blok4.qmd`
  (řez při T = 21 dní, 3 startovní body + 7 kroků, EI). Šum se losuje
  v Pythonu a widget ho má opsaný, takže JavaScript musí vybrat přesně tytéž
  dávky; výpis slouží ke kontrole.

Spouští se samostatně::

    cd prednasky/L10/kod && uv run python obrazky_blok4.py

S proměnnou ``OMM_NAHLEDY`` se vedle SVG uloží PNG náhledy; u animace se uloží
její první a několik prostředních snímků::

    cd prednasky/L10/kod && OMM_NAHLEDY=/tmp/nahledy4 uv run python obrazky_blok4.py
"""

import os
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
from matplotlib.colors import LinearSegmentedColormap

plt.rcParams["figure.max_open_warning"] = 0   # snímky animace držíme v seznamu

from spolecne import (
    AMPLITUDA,
    CERVENA,
    DAVKA_OPT,
    DELKA_JADRA,
    HLADINY,
    INTERVAL_OPT,
    MEZE,
    MODRA,
    ORANZOVA,
    SEED,
    SEDIVA,  # noqa: F401  (paleta předmětu — držíme ji pohromadě)
    SIGMA_SUM,
    SKORE_OPT,
    SVETLE_MODRA,
    TYRKYSOVA,
    akvizice_ei,
    bayesovska_optimalizace,
    doporuceni_z_modelu,
    gp_posterior,
    krajina,
    mrizka_kandidatu,
    na_jednotkovou,
    skore,
    uloz,
    uloz_gif,
    zmer,
)

STITEK = {"facecolor": "white", "edgecolor": "none", "alpha": 0.86, "pad": 2.0}


def _cislo(x, mist=2):
    """Číslo s desetinnou čárkou a typografickým minusem, jak se píše česky."""
    return f"{x:.{mist}f}".replace(".", ",").replace("-", "−")


def _skala(barva, jmeno):
    """Barevná škála od bílé k dané barvě palety."""
    return LinearSegmentedColormap.from_list(jmeno, ["#ffffff", barva])


SKALA_SKORE = _skala(MODRA, "skore")          # data a skutečnost
SKALA_MODEL = _skala(TYRKYSOVA, "model")      # cokoli, co říká model
SKALA_AKVIZICE = _skala(ORANZOVA, "akvizice")

# Nejistota se kreslí ve **fixních** hladinách, aby bylo přes snímky vidět,
# jak se pás kolem navštívených bodů zavírá. Apriorní směrodatná odchylka je
# amplituda jádra, tedy 43 bodů skóre.
HLADINY_SIGMA = np.linspace(0.0, AMPLITUDA + 1.0, 12)


def _nahled(fig, jmeno: str) -> None:
    """Uloží PNG náhled vybraného snímku animace, je-li nastavené OMM_NAHLEDY."""
    adresar = os.environ.get("OMM_NAHLEDY")
    if adresar:
        cesta = Path(adresar)
        cesta.mkdir(parents=True, exist_ok=True)
        fig.savefig(cesta / f"{jmeno}.png", dpi=110, bbox_inches="tight")


# --- (1) klíčová animace: celá smyčka na hlavním příkladu --------------------

# Komentář k jednotlivým krokům referenčního běhu. Prázdný řetězec znamená
# „nic zvláštního se nestalo“; čísla se dopisují automaticky z běhu.
POZNAMKY = {
    1: "rohy oblasti jsou zatím neprozkoumané, tak se akvizice ptá tam",
    2: "druhý roh — a je to poslední velký výlet do prázdna",
    4: "první bod v okolí optima; model od teď ví, kde je kopec",
    5: "nebezpečný roh: velká dávka každých deset dní. Sem už se běh nevrátí",
    6: "pás nejistoty kolem vrcholu se zavírá, kroky se zkracují",
    8: "dosedlo prakticky na optimum (60 mg/m², 21 dní)",
}


def _panel_mapa(osa, x, y, z, hladiny, skala, nadpis, barva_nadpisu,
                popisky=None, extend="both", cary_od=0):
    """Vykreslí jednu vrstevnicovou mapu v rovině (dávka, interval).

    `cary_od` vynechá nejnižší hladiny při kreslení vrstevnic — u akvizice by
    se jinak čára na nulové hladině roztřepila do drobných smítek.
    """
    osa.contourf(x, y, z, levels=hladiny, cmap=skala, extend=extend)
    cary = osa.contour(x, y, z, levels=hladiny[cary_od:], colors="#7f929e",
                       linewidths=0.55)
    if popisky:
        osa.clabel(cary, levels=popisky, fmt=lambda v: _cislo(v, 0), fontsize=9.5,
                   inline=True, colors="#41525e")
    osa.set(xlim=MEZE[0], ylim=MEZE[1])
    osa.set_title(nadpis, fontsize=14.5, color=barva_nadpisu, pad=5)
    osa.tick_params(labelsize=11)


def _body(osa, body):
    """Dosud změřené body: bílé kolečko s modrým okrajem.

    `clip_on=False` je tu proto, že se běh několikrát ptá přesně do rohu
    oblasti a půlka kolečka by se jinak schovala za rámeček.
    """
    osa.scatter(body[:, 0], body[:, 1], s=42, facecolor="white",
                edgecolor=MODRA, linewidth=1.5, zorder=6, clip_on=False)


def _vybrany(osa, bod):
    """Bod, který právě vybrala akvizice."""
    osa.scatter([bod[0]], [bod[1]], s=190, marker="*", color=ORANZOVA,
                edgecolor="white", linewidth=1.2, zorder=9, clip_on=False)


def _optimum(osa):
    """Skutečné optimum — je na obrázku jen pro nás, algoritmus ho nevidí."""
    osa.scatter([DAVKA_OPT], [INTERVAL_OPT], s=140, marker="X", color=CERVENA,
                edgecolor="white", linewidth=1.2, zorder=8)
    osa.annotate("optimum 42,13", (DAVKA_OPT, INTERVAL_OPT),
                 textcoords="offset points", xytext=(-12, -17), ha="right",
                 va="top", fontsize=11, color=CERVENA, weight="bold",
                 bbox=STITEK, zorder=10)


def bo_smycka() -> None:
    """Animace referenčního běhu: čtyři panely, dvanáct vyhodnocení."""
    historie = bayesovska_optimalizace()
    body_vse = historie["body"][-1]
    hodnoty_vse = historie["hodnoty"][-1]
    doporuceni = historie["doporuceni"]

    # Pojistka, že animace ukazuje týž běh, na který se odkazují slidy.
    assert np.isclose(hodnoty_vse[8], -143.36, atol=0.01), "jiny beh nez v zadani"
    assert np.isclose(hodnoty_vse[-1], 46.61, atol=0.01), "jiny beh nez v zadani"
    assert np.allclose(doporuceni, (61.3, 21.7), atol=0.1), "jine doporuceni"

    d_jemne, t_jemne, s_jemne = krajina(241)
    dd_jemne, tt_jemne = np.meshgrid(d_jemne, t_jemne, indexing="ij")
    d_hrube, t_hrube, kandidati = mrizka_kandidatu()
    dd, tt = np.meshgrid(d_hrube, t_hrube, indexing="ij")
    tvar = (len(d_hrube), len(t_hrube))
    popisky = [-20.0, 0.0, 20.0, 34.0, 41.0]

    # Stav po posledním vyhodnocení: model postavený na všech dvanácti bodech.
    mu_konec, sigma_konec = gp_posterior(na_jednotkovou(body_vse), hodnoty_vse,
                                         na_jednotkovou(kandidati))
    ei_konec = akvizice_ei(mu_konec, sigma_konec, hodnoty_vse.max())

    def snimek(krok):
        """`krok` = 1 až 8; `krok = None` je výsledný stav po dvanácti bodech."""
        konec = krok is None
        if konec:
            body, mu, sigma, akvizice = body_vse, mu_konec, sigma_konec, ei_konec
            vybrany = doporuceni
        else:
            body = historie["body"][krok - 1]
            mu = historie["mu"][krok - 1]
            sigma = historie["sigma"][krok - 1]
            akvizice = historie["akvizice"][krok - 1]
            vybrany = historie["vybrany"][krok - 1]

        fig, osy = plt.subplots(2, 2, figsize=(11.6, 6.5), sharex=True,
                               sharey=True, layout="constrained")
        fig.get_layout_engine().set(h_pad=0.045, w_pad=0.03, hspace=0.02)
        (skutecnost, model), (nejistota, akvizice_osa) = osy

        _panel_mapa(skutecnost, dd_jemne, tt_jemne, s_jemne, HLADINY,
                    SKALA_SKORE, "skutečná krajina — tu algoritmus nevidí",
                    MODRA, popisky=popisky)
        _body(skutecnost, body)
        _optimum(skutecnost)

        _panel_mapa(model, dd, tt, mu.reshape(tvar), HLADINY, SKALA_MODEL,
                    "model: střední hodnota $\\mu$ (tytéž hladiny)", TYRKYSOVA,
                    popisky=popisky)
        _body(model, body)

        _panel_mapa(nejistota, dd, tt, sigma.reshape(tvar), HLADINY_SIGMA,
                    SKALA_MODEL, "model: nejistota $\\sigma$ [body skóre]",
                    TYRKYSOVA, popisky=[8.0, 20.0, 32.0], extend="neither")
        _body(nejistota, body)

        vrchol = float(np.max(akvizice))
        _panel_mapa(akvizice_osa, dd, tt, akvizice.reshape(tvar),
                    np.linspace(0.0, max(vrchol, 1e-9), 11), SKALA_AKVIZICE,
                    f"akvizice EI — kam se zeptat (maximum {_cislo(vrchol)})",
                    ORANZOVA, extend="neither", cary_od=1)
        _body(akvizice_osa, body)

        if konec:
            for osa in (skutecnost, model):
                _vybrany(osa, doporuceni)
            model.annotate("doporučení", (doporuceni[0], doporuceni[1]),
                           textcoords="offset points", xytext=(0, -13),
                           ha="center", va="top", fontsize=11, color="#8a5b12",
                           weight="bold", bbox=STITEK, zorder=10)
            nadpis = ("výsledek po 12 vyhodnoceních — doporučení modelu "
                      f"$d$ = {_cislo(doporuceni[0], 1)} mg/m², "
                      f"$T$ = {_cislo(doporuceni[1], 1)} dne")
            podnadpis = (f"skutečné skóre {_cislo(float(skore(*doporuceni)))}, "
                         f"optimum {_cislo(SKORE_OPT)}")
        else:
            namereno = float(historie["hodnoty"][krok][-1])
            for osa in (skutecnost, model, nejistota, akvizice_osa):
                _vybrany(osa, vybrany)
            nadpis = (f"krok {krok} z 8 — akvizice vybrala "
                      f"$d$ = {_cislo(vybrany[0], 1)} mg/m², "
                      f"$T$ = {_cislo(vybrany[1], 1)} dne, "
                      f"naměřeno {_cislo(namereno)} bodu")
            podnadpis = POZNAMKY.get(krok, "")
        if konec or krok >= 5:
            skutecnost.annotate("−143", (100.0, 10.0),
                                textcoords="offset points", xytext=(-6, 10),
                                ha="right", fontsize=11, color=CERVENA,
                                weight="bold", bbox=STITEK, zorder=10)

        for osa in (nejistota, akvizice_osa):
            osa.set_xlabel("dávka na cyklus $d$ [mg/m²]", fontsize=12)
        for osa in (skutecnost, nejistota):
            osa.set_ylabel("interval $T$ [dny]", fontsize=12)
        fig.suptitle(f"{nadpis}\n{podnadpis}", fontsize=15, color=MODRA,
                     linespacing=1.5)
        return fig

    snimky = [snimek(None)] + [snimek(k) for k in range(1, 9)] + [snimek(None)]
    _nahled(snimky[0], "bo-smycka-vysledek")
    _nahled(snimky[1], "bo-smycka-krok1")
    _nahled(snimky[5], "bo-smycka-krok5")
    _nahled(snimky[8], "bo-smycka-krok8")
    doby = [2200] + [1500] * 8 + [4000]
    uloz_gif(snimky, doby, "bo-smycka", dpi=88)


# --- (2) síla metody: křivka nejlepší hodnoty a doporučení -----------------

import pacient_simulator as ps   # noqa: E402  (seedy a pomocná funkce srovnání)

SEDA_MRIZKA = "#5d7581"          # mřížka má stejnou barvu jako v bloku 1
MRIZKY = ((2, 2), (3, 3), (4, 4), (5, 5), (5, 6))   # mřížka navržená na rozpočet
ROZPOCET_DOPORUCENI = 12


def _behy_srovnani():
    """40 běhů BO (EI) a náhody po 30 vyhodnoceních + mřížky; týmiž seedy jako simulátor."""
    n, opak = ps.POCET_SROVNANI, ps.OPAKOVANI
    nahoda = np.zeros((opak, n))
    bo = np.zeros((opak, n))
    doporuceni = np.zeros((opak, 3))
    for b in range(opak):
        rng = np.random.default_rng(2000 + b)
        body = np.column_stack([rng.uniform(*MEZE[0], n), rng.uniform(*MEZE[1], n)])
        nahoda[b] = ps._nejlepsi_po_krocich(body, zmer(body[:, 0], body[:, 1], rng))

        historie = bayesovska_optimalizace(pocet_kroku=n - 4, seed=2000 + b,
                                           akvizice="EI")
        body_bo, hodnoty_bo = historie["body"][-1], historie["hodnoty"][-1]
        bo[b] = ps._nejlepsi_po_krocich(body_bo, hodnoty_bo)

        # Prvních 12 vyhodnocení je přesně běh s rozpočtem 12 (tentýž rng).
        k = ROZPOCET_DOPORUCENI
        i = int(np.argmax(hodnoty_bo[:k]))
        dop = doporuceni_z_modelu(body_bo[:k], hodnoty_bo[:k])
        doporuceni[b] = (hodnoty_bo[i], float(skore(*body_bo[i])), float(skore(*dop)))

    # Mřížka kd x kt, v každém běhu náhodně posunutá o zlomek buňky: optimum
    # (60; 21) leží přesně uprostřed oblasti, takže pevná mřížka by ho podle
    # počtu bodů buď trefila zadarmo, nebo minula. Posun z toho dělá férový
    # průměr přes to, kde optimum vůči mřížce leží — v praxi to nevíme.
    mrizky = {}
    for kd, kt in MRIZKY:
        vysl = []
        for b in range(opak):
            rng = np.random.default_rng(3000 + b)
            posun = rng.uniform(0.0, 1.0, 2)
            dm = MEZE[0][0] + (np.arange(kd) + posun[0]) * (MEZE[0][1] - MEZE[0][0]) / kd
            tm = MEZE[1][0] + (np.arange(kt) + posun[1]) * (MEZE[1][1] - MEZE[1][0]) / kt
            body = np.array([(a, c) for a in dm for c in tm])
            hodnoty = zmer(body[:, 0], body[:, 1], rng)
            vysl.append(float(skore(*body[int(np.argmax(hodnoty))])))
        mrizky[kd * kt] = np.array(vysl)
    return nahoda, bo, mrizky, doporuceni


def _kolik_na_cil(pole, cil=ps.CIL):
    """Pro každý běh první n se skóre aspoň `cil` (nebo n + 1, když nedosáhl)."""
    kolik = []
    for radek in pole:
        i = int(np.argmax(radek >= cil))
        kolik.append(i + 1 if radek[i] >= cil else len(radek) + 1)
    return np.array(kolik)


def sila_metody() -> None:
    """Křivka nejlepší nalezené hodnoty (medián a kvartily) a doporučení vs. měření."""
    nahoda, bo, mrizky, doporuceni = _behy_srovnani()
    n = np.arange(1, nahoda.shape[1] + 1)

    na_cil_bo, na_cil_nah = _kolik_na_cil(bo), _kolik_na_cil(nahoda)
    med_bo = float(np.median(na_cil_bo))
    uspech_bo = float((na_cil_bo <= len(n)).mean() * 100)
    uspech_nah = float((na_cil_nah <= len(n)).mean() * 100)
    # Táž čísla jako výpis `pacient_simulator.py` (median 9, 92 % a 48 %).
    assert med_bo == 9.0 and round(uspech_bo) == 92 and round(uspech_nah) == 48

    fig, (osa, osa_dop) = plt.subplots(
        1, 2, figsize=(12.4, 4.4), gridspec_kw={"width_ratios": [1.75, 1.0],
                                                 "wspace": 0.22})
    for pole, barva, jmeno in ((nahoda, ORANZOVA, "náhodné hledání"),
                               (bo, MODRA, "bayesovská optimalizace (EI)")):
        q25, med, q75 = np.percentile(pole, [25, 50, 75], axis=0)
        osa.fill_between(n, q25, q75, color=barva, alpha=0.2, lw=0, zorder=2)
        osa.plot(n, med, color=barva, lw=2.6, zorder=4, label=jmeno)
    kolik = np.array(sorted(mrizky))
    q = np.array([np.percentile(mrizky[k], [25, 50, 75]) for k in kolik])
    osa.errorbar(kolik, q[:, 1], yerr=[q[:, 1] - q[:, 0], q[:, 2] - q[:, 1]],
                 fmt="s-", color=SEDA_MRIZKA, ms=7, mec="white", mew=1.0, lw=1.6,
                 capsize=3, zorder=5, label="mřížka na daný rozpočet\n(náhodně posunutá)")

    osa.axhline(SKORE_OPT, color=CERVENA, lw=1.5, ls="--", zorder=3)
    osa.text(n[-1], SKORE_OPT + 0.25, f"optimum {_cislo(SKORE_OPT)}", ha="right",
             va="bottom", fontsize=10, color=CERVENA, bbox=STITEK, zorder=7)
    osa.axhline(ps.CIL, color="#7f929e", lw=1.0, ls=":", zorder=3)
    osa.plot([med_bo, med_bo], [30.0, ps.CIL], color=MODRA, lw=1.2,
             ls=(0, (2, 2)), zorder=3)
    osa.annotate(f"skóre {ps.CIL:.0f}: bayesovská optimalizace\nza medián {med_bo:.0f} vyhodnocení",
                 (med_bo, ps.CIL), xytext=(med_bo + 1.5, 34.6), fontsize=10.5,
                 color=MODRA, weight="bold", bbox=STITEK, zorder=8,
                 arrowprops={"arrowstyle": "->", "color": MODRA, "lw": 1.0})
    osa.text(n[-1] - 0.3, 38.4, f"náhoda dosáhne {ps.CIL:.0f}\nv {uspech_nah:.0f} % běhů "
             f"do {len(n)} vyhodnocení", ha="right", va="center", fontsize=10,
             color="#9a6200", bbox=STITEK, zorder=8)
    osa.set(xlim=(1, len(n)), ylim=(30.0, 43.4))
    osa.set_xlabel("počet vyhodnocení $n$ (drahých)", fontsize=11.5)
    osa.set_ylabel("skutečné skóre nejlepšího\nzměřeného bodu", fontsize=11.5)
    osa.set_title("medián a pás 25–75 % ze 40 běhů, stejný rozpočet",
                  fontsize=12.5, color=MODRA, pad=8)
    osa.grid(alpha=0.22)
    osa.legend(loc="lower right", fontsize=10, framealpha=0.95)

    # Pravý panel: 40 běhů po 12 vyhodnoceních, tři čísla na běh.
    sloupce = (("nejlepší\nměření", doporuceni[:, 0], ORANZOVA),
               ("jeho skutečné\nskóre", doporuceni[:, 1], "#7f929e"),
               ("doporučení\nmodelu", doporuceni[:, 2], TYRKYSOVA))
    rozptyl = np.random.default_rng(0).uniform(-0.17, 0.17, len(doporuceni))
    for j, (_, hodnoty, barva) in enumerate(sloupce):
        osa_dop.scatter(j + rozptyl, hodnoty, s=22, color=barva, alpha=0.8,
                        edgecolor="white", linewidth=0.5, zorder=4)
        med = float(np.median(hodnoty))
        osa_dop.plot([j - 0.3, j + 0.3], [med, med], color=MODRA, lw=2.4, zorder=5)
        osa_dop.text(j + 0.33, med, _cislo(med), fontsize=10, color=MODRA,
                     va="center", weight="bold", bbox=STITEK, zorder=6)
    osa_dop.axhline(SKORE_OPT, color=CERVENA, lw=1.5, ls="--", zorder=3)
    nad = int((doporuceni[:, 0] > SKORE_OPT).sum())
    osa_dop.text(0.0, 47.6, f"{nad} ze {len(doporuceni)} běhů\nnad optimem (šum)",
                 ha="center", va="top", fontsize=10, color="#9a6200",
                 bbox=STITEK, zorder=7)
    osa_dop.set_xticks(range(3), [c[0] for c in sloupce], fontsize=10)
    osa_dop.set(xlim=(-0.5, 2.75), ylim=(36.0, 48.0))
    osa_dop.set_ylabel("skóre [body]", fontsize=11.5)
    osa_dop.set_title(f"po {ROZPOCET_DOPORUCENI} vyhodnoceních: co doporučit?",
                      fontsize=12.5, color=MODRA, pad=8)
    osa_dop.grid(alpha=0.22, axis="y")
    uloz(fig, "sila-metody")

    q_bo = np.percentile(bo, [25, 50, 75], axis=0)
    q_nah = np.percentile(nahoda, [25, 50, 75], axis=0)
    for k in (5, 10, 12, 20, 30):
        print(f"  n = {k:2d}: BO median {q_bo[1, k - 1]:.2f} "
              f"({q_bo[0, k - 1]:.2f}-{q_bo[2, k - 1]:.2f}), nahoda median "
              f"{q_nah[1, k - 1]:.2f} ({q_nah[0, k - 1]:.2f}-{q_nah[2, k - 1]:.2f})")
    for k in kolik:
        print(f"  mrizka {k:2d} bodu: median {np.median(mrizky[k]):.2f}")
    print(f"  skore {ps.CIL:.0f}: BO median {med_bo:.0f} vyhodnoceni, uspech "
          f"{uspech_bo:.0f} %, nahoda uspech {uspech_nah:.0f} %")
    med = np.median(doporuceni, axis=0)
    print(f"  po {ROZPOCET_DOPORUCENI}: median nejlepsiho mereni {med[0]:.2f}, jeho "
          f"skutecne skore {med[1]:.2f}, doporuceni modelu {med[2]:.2f}; "
          f"mereni nad optimem v {nad} ze {len(doporuceni)} behu")


# --- (3) referenční běh widgetu „krokuj smyčku“ (1D) ------------------------

T_REZ = 21.0
DAVKY_1D = np.linspace(*MEZE[0], 401)
START_1D = (28.0, 52.0, 88.0)    # tři startovní dávky widgetu
ROZPOCET_1D = 10                 # 3 starty + 7 kroků
DELKA_1D, AMPLITUDA_1D = 0.18, 22.0   # stejné jádro jako řez v bloku 3


def smycka_1d(vypis=True):
    """Bayesovská optimalizace v řezu T = 21 dní; šum z `default_rng(SEED)`."""
    sum_ = np.random.default_rng(SEED).normal(0.0, SIGMA_SUM, ROZPOCET_1D)
    jednotkova = lambda x: ((np.asarray(x, float) - MEZE[0][0])
                            / (MEZE[0][1] - MEZE[0][0]))[:, None]
    body = list(START_1D)
    hodnoty = [float(skore(d, T_REZ)) + sum_[i] for i, d in enumerate(body)]
    for i in range(len(body), ROZPOCET_1D):
        mu, sigma = gp_posterior(jednotkova(body), hodnoty, jednotkova(DAVKY_1D),
                                 DELKA_1D, AMPLITUDA_1D)
        a = akvizice_ei(mu, sigma, max(hodnoty))
        novy = float(DAVKY_1D[int(np.argmax(a))])
        body.append(novy)
        hodnoty.append(float(skore(novy, T_REZ)) + sum_[i])
    mu, _ = gp_posterior(jednotkova(body), hodnoty, jednotkova(DAVKY_1D),
                         DELKA_1D, AMPLITUDA_1D)
    doporuceni = float(DAVKY_1D[int(np.argmax(mu))])
    if vypis:
        print("  sum widgetu: [" + ", ".join(f"{v:.15f}" for v in sum_) + "]")
        for i, (d, y) in enumerate(zip(body, hodnoty)):
            print(f"  {'start' if i < len(START_1D) else 'krok'} {i + 1:2d}: "
                  f"d = {d:5.1f}, namereno {y:6.2f}")
        j = int(np.argmax(hodnoty))
        print(f"  doporuceni d = {doporuceni:.1f} (skutecne {float(skore(doporuceni, T_REZ)):.2f}), "
              f"nejlepsi mereni {hodnoty[j]:.2f} v d = {body[j]:.1f} "
              f"(skutecne {float(skore(body[j], T_REZ)):.2f})")
    return body, hodnoty, doporuceni


def main() -> None:
    bo_smycka()
    sila_metody()
    smycka_1d()


if __name__ == "__main__":
    main()
