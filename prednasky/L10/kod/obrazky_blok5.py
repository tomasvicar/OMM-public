"""Obrázky pátého bloku desáté přednášky: TPE, když proměnné nejsou čísla.

Vytváří:

* `tpe-strom.svg`         — smíšený, podmíněný prostor nakreslený jako strom:
  v kořeni volba kategorie, pod každou větví sloupec jejích parametrů (čísla
  i kategorie); parametry jedné větve v druhé neexistují. To je ten *tree* v názvu „tree-structured
  Parzen estimator“;
* `tpe-rozdeleni-kde.svg` — TPE nejdřív na jedné proměnné (dávka, 12 pokusů,
  interval pevně v optimu, bez způsobu podání): práh y* rozdělí pokusy na
  dobré a špatné (nahoře) a nad každou skupinou vznikne hustota jako *kernel
  density estimate*, jeden hrbolek na pokus plus plochý pomyslný pokus (dole);
* `tpe-pomer.svg`         — týchž 12 pokusů: l a g (nahoře), poměr l / g
  s kandidáty nalosovanými z l a s tím, který má poměr největší (dole).
  Na slidu je místo něj interaktivní ukázka se stejným výchozím stavem;
  obrázek je její statická podoba;
* `tpe-dobre-spatne.svg`  — co TPE ví před posledním návrhem referenčního
  běhu, pro dávku a pro způsob podání: hustota dobrých pokusů `l`, hustota
  špatných `g` (horní řada) a jejich poměr s vyznačeným návrhem (dolní
  řada). Číslo i kategorie — stejný recept, žádná vzdálenost. Sloupec
  s intervalem je schválně vynechaný, aby slide zůstal lehký; v animaci
  jsou všechny tři;
* `tpe-smycka.gif`        — všechny tři proměnné krok za krokem referenčním
  během (4 náhodné starty + 12 kroků TPE). **První snímek je výsledný stav**
  (v PDF je vidět jen on), poslední snímek má dlouhou výdrž.

Hustoty, losování kandidátů i celou smyčku bere z `tpe_od_nuly.py`; příklad
v jedné proměnné a stav hustot před každým krokem dopočítává sám (oddíl
„výpočty jen pro obrázky“), aby studentská ukázka zůstala na jednu obrazovku.

Druhá polovina souboru je **referenční výpočet pro dvě interaktivní ukázky
ve slidech** (posuvníky gamma a h; krokování smyčky). Ukázky počítají
v prohlížeči, tady je totéž v Pythonu, aby šlo ověřit, že JavaScript dává
stejná čísla::

    uv run python obrazky_blok5.py --ukazka     # JSON: tabulky pro slide a kontrolní čísla

Samotné obrázky::

    cd prednasky/L10/kod && MPLBACKEND=Agg uv run python obrazky_blok5.py
"""

import json
import math
import sys

import numpy as np
import matplotlib.pyplot as plt
from matplotlib.patches import FancyArrowPatch, FancyBboxPatch
from matplotlib.ticker import FuncFormatter

import spolecne as s
import tpe_od_nuly as tpe

plt.rcParams["figure.max_open_warning"] = 0   # snímky animace zavírá až uloz_gif

DOBRE, SPATNE, NAVRH = s.TYRKYSOVA, s.CERVENA, s.ORANZOVA
PRAVDA = "#5c6b76"
POPISKY = {"davka": "dávka $d$ [mg/m$^2$]", "interval": "interval $T$ [dny]",
           "podani": "způsob podání"}
MEZE_DAVKY = tpe.CISLA["davka"]
CARKA = FuncFormatter(lambda v, _: f"{v:g}".replace(".", ",").replace("-", "−"))

# --- výpočty jen pro obrázky ---------------------------------------------------
#
# `tpe_od_nuly.py` je studentská ukázka a drží se jedné obrazovky. Všechno, co
# potřebují jen obrázky a interaktivní ukázky (příklad v jedné proměnné, stav
# hustot před každým krokem), je proto tady — a počítá se **týmiž funkcemi**
# a ve stejném pořadí losování, takže se slidy a ukázka nemůžou rozejít.

NEJLEPSI_PODANI = "infuze"
OPTIMUM = {"davka": s.DAVKA_OPT, "interval": s.INTERVAL_OPT, "podani": NEJLEPSI_PODANI}
SEED = 7                # referenční běh na třech proměnných
PRIKLAD_SEED = 18       # příklad v jedné proměnné: tři dobré pokusy dost daleko od sebe
PRIKLAD_N = 12          # počet náhodných dávek v příkladu


def rozdel_dobre_spatne(hodnoty, podil=tpe.GAMA):
    """Indexy dobrých (nejlepší podíl) a špatných pokusů. Větší skóre je lepší."""
    hodnoty = np.asarray(hodnoty, dtype=float)
    pocet_dobrych = max(1, int(np.ceil(podil * len(hodnoty))))
    poradi = np.argsort(-hodnoty)
    return poradi[:pocet_dobrych], poradi[pocet_dobrych:]


def stav(pokusy, hodnoty, n_mrizka=321):
    """Co TPE po dosavadních pokusech ví: rozdělení a pro každou proměnnou
    mřížka (nebo výčet kategorií) a na ní hustoty l a g."""
    dobre, spatne = rozdel_dobre_spatne(hodnoty)
    vysledek = {"dobre": dobre, "spatne": spatne,
                "prah": float(np.min(np.asarray(hodnoty)[dobre]))}
    for jmeno, meze in tpe.CISLA.items():
        mrizka = np.linspace(meze[0], meze[1], n_mrizka)
        vysledek[jmeno] = {
            "mrizka": mrizka,
            "l": tpe.hustota_cisla([pokusy[i][jmeno] for i in dobre], mrizka, meze),
            "g": tpe.hustota_cisla([pokusy[i][jmeno] for i in spatne], mrizka, meze)}
    vysledek["podani"] = {
        "mrizka": list(tpe.PODANI),
        "l": tpe.hustota_podani([pokusy[i]["podani"] for i in dobre]),
        "g": tpe.hustota_podani([pokusy[i]["podani"] for i in spatne])}
    return vysledek


def referencni_beh():
    """Referenční běh `tpe.tpe(SEED)` rozepsaný po krocích: před k-tým krokem
    dosavadní pokusy, stav hustot a návrh, který z nich vzešel."""
    pokusy, hodnoty = tpe.tpe(SEED)
    beh = {"pokusy": [], "hodnoty": [], "stav": [], "navrh": []}
    for k in range(tpe.KROKU):
        n = tpe.START + k
        beh["pokusy"].append(pokusy[:n])
        beh["hodnoty"].append(hodnoty[:n])
        beh["stav"].append(stav(pokusy[:n], hodnoty[:n]))
        beh["navrh"].append(pokusy[n])
    nejlepsi = int(np.argmax(hodnoty))
    beh["doporuceni"] = (pokusy[nejlepsi], hodnoty[nejlepsi])
    return beh


def priklad_jedne_promenne(n_mrizka=481):
    """TPE na jediné proměnné, aby šel každý krok nakreslit: 12 náhodných
    dávek, každá změřená jednou při intervalu 21 dní (bez způsobu podání).
    Vrací pokusy a všechno, co z nich TPE spočítá, včetně kandidátů z l
    a prvního návrhu."""
    meze = MEZE_DAVKY
    rng = np.random.default_rng(PRIKLAD_SEED)
    davky = rng.uniform(*meze, size=PRIKLAD_N)
    hodnoty = s.skore(davky, s.INTERVAL_OPT) + rng.normal(0.0, s.SIGMA_SUM, size=PRIKLAD_N)
    dobre, spatne = rozdel_dobre_spatne(hodnoty)
    mrizka = np.linspace(*meze, n_mrizka)
    l = tpe.hustota_cisla(davky[dobre], mrizka, meze)
    g = tpe.hustota_cisla(davky[spatne], mrizka, meze)
    kandidati = tpe.kandidati_z_l(davky[dobre], meze, rng)
    pomer_kandidatu = (tpe.hustota_cisla(davky[dobre], kandidati, meze)
                       / tpe.hustota_cisla(davky[spatne], kandidati, meze))
    vyber = int(np.argmax(pomer_kandidatu))
    return {"davky": davky, "hodnoty": hodnoty, "dobre": dobre, "spatne": spatne,
            "prah": float(hodnoty[dobre].min()), "mrizka": mrizka, "l": l, "g": g,
            "kandidati": kandidati, "pomer_kandidatu": pomer_kandidatu,
            "navrh": float(kandidati[vyber]), "pomer_navrhu": float(pomer_kandidatu[vyber])}



def _cislo(hodnota, mist=1):
    return f"{hodnota:.{mist}f}".replace(".", ",").replace("-", "−")


def _pokusu(n, tvary):
    """Česky skloňovaný počet: tvary = (1, 2–4, 5 a víc)."""
    return f"{n} {tvary[0] if n == 1 else tvary[1] if 2 <= n <= 4 else tvary[2]}"


# --- 1 · prohledávaný prostor je strom ---------------------------------------

def strom() -> None:
    """Podmíněný prostor: které parametry existují, záleží na volbě výš."""
    fig, ax = plt.subplots(figsize=(8.4, 5.0))
    ax.set(xlim=(0, 8.4), ylim=(0.25, 5.25))
    ax.axis("off")

    def krabicka(stred, sirka, vyska, nadpis, popis, vypln, okraj, tucne=False):
        x, y = stred
        ax.add_patch(FancyBboxPatch(
            (x - sirka / 2, y - vyska / 2), sirka, vyska,
            boxstyle="round,pad=0.02,rounding_size=0.12",
            facecolor=vypln, edgecolor=okraj, linewidth=2.6 if tucne else 1.7, zorder=3))
        ax.text(x, y + (0.17 if popis else 0.0), nadpis, ha="center", va="center",
                fontsize=14 if tucne else 13, weight="bold", color=okraj, zorder=5)
        if popis:
            ax.text(x, y - 0.17, popis, ha="center", va="center", fontsize=12,
                    color="#3d4a55", zorder=5)

    def sipka(odkud, kam):
        ax.add_patch(FancyArrowPatch(odkud, kam, arrowstyle="-|>", mutation_scale=15,
                                     linewidth=1.9, color=PRAVDA, zorder=4,
                                     shrinkA=0, shrinkB=0))

    # kořen: volba kategorie
    koren = (4.2, 4.75)
    krabicka(koren, 4.6, 0.82, "způsob léčby", "kategorie: chemoterapie / radioterapie",
             "#fdefd4", "#9a6200", tucne=True)

    # dvě větve, pod každou sloupec listů
    vetve = [
        (2.1, "chemoterapie", "#d5eff0", "#f0f9f9", s.TYRKYSOVA,
         [("dávka $d$", "číslo, 20 až 100 mg/m$^2$"),
          ("interval $T$", "číslo, 10 až 35 dní"),
          ("způsob podání", "kategorie: tableta / bolus / infuze")]),
        (6.3, "radioterapie", s.SVETLE_MODRA, "#eef4fb", s.MODRA,
         [("počet frakcí $n$", "celé číslo, 5 až 35"),
          ("dávka na frakci", "číslo, 1,8 až 8 Gy")]),
    ]
    for x, jmeno, vypln, vypln_listu, barva, listy in vetve:
        krabicka((x, 3.62), 2.7, 0.56, jmeno, "", vypln, barva)
        sipka((koren[0] + (x - koren[0]) * 0.35, koren[1] - 0.43), (x, 3.62 + 0.3))
        kmen = x - 1.82                       # svislý „kmen“ vlevo od listů
        ax.plot([x - 1.37, kmen, kmen], [3.62, 3.62, 2.72 - 0.9 * (len(listy) - 1)],
                color=PRAVDA, linewidth=1.9, zorder=2, solid_capstyle="round")
        for i, (nadpis, popis) in enumerate(listy):
            y = 2.72 - 0.9 * i
            krabicka((x + 0.12, y), 3.5, 0.74, nadpis, popis, vypln_listu, barva)
            sipka((kmen, y), (x + 0.12 - 1.77, y))

    ax.text(6.42, 0.92, "pokus s chemoterapií\ntyhle dva parametry nemá",
            ha="center", va="center", fontsize=12, color="#3d4a55", style="italic",
            linespacing=1.3)

    fig.subplots_adjust(left=0.0, right=1.0, top=1.0, bottom=0.0)
    s.uloz(fig, "tpe-strom")


# --- 2 · jedna proměnná, krok za krokem --------------------------------------

# Dva slidy „krok za krokem“ pracují s jedinou proměnnou, aby šly hustoty
# nakreslit hrbolek po hrbolku: 12 náhodných dávek, každá změřená jednou při
# optimálním intervalu (způsob podání se vynechává). Příklad počítá
# `priklad_jedne_promenne` (seed 18).


def _hrbolky(ax, pozorovane, mrizka, barva, n):
    """Jednotlivé hrbolky odhadu hustoty, každý se svým podílem 1/(n+1)."""
    h = tpe.SIRKA * (MEZE_DAVKY[1] - MEZE_DAVKY[0])
    for x in pozorovane:
        hrbolek = np.exp(-0.5 * ((mrizka - x) / h) ** 2) / (h * np.sqrt(2.0 * np.pi)) / (n + 1)
        ax.plot(mrizka, hrbolek, color=barva, linewidth=1.1, linestyle="--", alpha=0.75, zorder=3)


def _carky(ax, davky, dobre, y_max):
    """Každý pokus jako krátká barevná čárka na dně panelu s hustotami."""
    for i, d in enumerate(davky):
        ax.plot([d, d], [0, 0.07 * y_max], color=DOBRE if i in dobre else SPATNE,
                linewidth=2.2, solid_capstyle="butt", zorder=5)


def rozdeleni_kde() -> None:
    """Krok 1 a 2 na jedné proměnné: rozdělení prahem y* a hustoty l, g jako KDE."""
    pr = priklad_jedne_promenne()
    davky, hodnoty, mrizka = pr["davky"], pr["hodnoty"], pr["mrizka"]
    dobre = set(int(i) for i in pr["dobre"])
    n = len(davky)
    n_dobre, n_spatne = len(pr["dobre"]), len(pr["spatne"])
    y_dole, y_nahore = hodnoty.min() - 6.0, hodnoty.max() + 8.0

    # Pojistky: nejlepší čtvrtina z 12 jsou 3, práh skupiny opravdu odděluje,
    # žádný pokus neleží mimo nakreslené osy a obě hustoty mají integrál
    # jedna až na hmotu uříznutou okraji rozsahu.
    assert n_dobre == 3 and n_spatne == 9
    assert all((hodnoty[i] >= pr["prah"]) == (i in dobre) for i in range(n))
    assert all(MEZE_DAVKY[0] <= d <= MEZE_DAVKY[1] for d in davky)
    for hustota in (pr["l"], pr["g"]):
        assert 0.9 < np.trapezoid(hustota, mrizka) <= 1.0 + 1e-9

    fig, (nahore, dole) = plt.subplots(2, 1, figsize=(9.6, 6.6), sharex=True,
                                       gridspec_kw={"height_ratios": [1.0, 1.1], "hspace": 0.12})

    pravda = s.skore(mrizka, s.INTERVAL_OPT)
    nahore.plot(mrizka, pravda, color=PRAVDA, linestyle="--", linewidth=1.3, alpha=0.7,
                label="skutečné skóre — TPE ho nikdy nevidí")
    nahore.axhspan(pr["prah"], y_nahore, color=DOBRE, alpha=0.08, zorder=0)
    nahore.axhline(pr["prah"], color=DOBRE, linewidth=1.6, zorder=2)
    nahore.text(MEZE_DAVKY[1] - 1.0, pr["prah"] + 1.2,
                f"práh $y^*$ = {_cislo(pr['prah'])}: nejlepší čtvrtina ($\\gamma$ = 0,25) je dobrá",
                ha="right", va="bottom", fontsize=11, color=DOBRE, weight="bold")
    i_dobre, i_spatne = sorted(dobre), [i for i in range(n) if i not in dobre]
    nahore.scatter(davky[i_dobre], hodnoty[i_dobre], s=90, color=DOBRE, edgecolor="white",
                   linewidth=1.3, zorder=6, label=_pokusu(n_dobre, ("dobrý pokus", "dobré pokusy", "dobrých pokusů")))
    nahore.scatter(davky[i_spatne], hodnoty[i_spatne], s=80, marker="X", color=SPATNE,
                   edgecolor="white", linewidth=0.8, zorder=6,
                   label=_pokusu(n_spatne, ("špatný pokus", "špatné pokusy", "špatných pokusů")))
    nahore.set(ylim=(y_dole, y_nahore), ylabel="změřené skóre $y$")
    nahore.legend(loc="lower left", fontsize=10.5, framealpha=0.95)
    nahore.set_title("1 · rozděl pokusy podle skóre", fontsize=12.5, color=s.MODRA, loc="left")

    y_max = 1.15 * max(pr["l"].max(), pr["g"].max())
    _hrbolky(dole, davky[i_dobre], mrizka, DOBRE, n_dobre)
    _hrbolky(dole, davky[i_spatne], mrizka, SPATNE, n_spatne)
    dole.plot(mrizka, pr["l"], color=DOBRE, linewidth=2.8,
              label="$\\ell(x)$ = hustota dobrých: součet tyrkysových hrbolků")
    dole.plot(mrizka, pr["g"], color=SPATNE, linewidth=2.8,
              label="$g(x)$ = hustota špatných: součet červených hrbolků")
    dole.fill_between(mrizka, 0, pr["l"], color=DOBRE, alpha=0.10)
    dole.fill_between(mrizka, 0, pr["g"], color=SPATNE, alpha=0.08)
    dole.annotate("plochá část = pomyslný pokus:\nhustota není nikde nulová",
                  xy=(23.0, float(np.interp(23.0, mrizka, pr["l"]))),
                  xytext=(31.0, 0.72 * y_max), fontsize=10.5, color=DOBRE, ha="center",
                  arrowprops={"arrowstyle": "->", "color": DOBRE})
    _carky(dole, davky, dobre, y_max)
    dole.plot([], [], color="#5c6b76", linewidth=1.1, linestyle="--",
              label="jeden hrbolek na každý pokus (čárkovaně)")
    dole.set(ylim=(0, y_max), xlim=MEZE_DAVKY, xlabel=POPISKY["davka"],
             ylabel="hustota nastavení")
    dole.set_yticks([])
    dole.legend(loc="upper right", fontsize=10.5, framealpha=0.95)
    dole.set_title("2 · nad každou skupinou hustota dávek: hrbolek na každý pokus",
                   fontsize=12.5, color=s.MODRA, loc="left")

    for ax in (nahore, dole):
        ax.tick_params(labelsize=10)
        ax.yaxis.label.set_size(11.5)
    dole.xaxis.label.set_size(11.5)
    fig.subplots_adjust(left=0.08, right=0.99, top=0.95, bottom=0.09)
    s.uloz(fig, "tpe-rozdeleni-kde")
    print(f"  tpe-rozdeleni-kde: {n} pokusů, práh {pr['prah']:.2f}, dobré dávky "
          + ", ".join(f"{davky[i]:.1f}" for i in i_dobre)
          + f"; šířka hrbolku {tpe.SIRKA * (MEZE_DAVKY[1] - MEZE_DAVKY[0]):.0f} mg/m2")


def pomer() -> None:
    """Krok 3 na jedné proměnné: poměr l / g, kandidáti z l, návrh."""
    pr = priklad_jedne_promenne()
    davky, mrizka, l, g = pr["davky"], pr["mrizka"], pr["l"], pr["g"]
    dobre = set(int(i) for i in pr["dobre"])
    r = l / g
    i_max = int(np.argmax(r))

    # Pojistky: návrh je kandidát s největším poměrem, leží blízko vrcholu
    # poměru na celém rozsahu a blízko optima.
    assert pr["pomer_navrhu"] == pr["pomer_kandidatu"].max()
    assert pr["pomer_navrhu"] > 0.85 * r.max()
    assert abs(pr["navrh"] - s.DAVKA_OPT) < 10.0

    fig, (nahore, dole) = plt.subplots(2, 1, figsize=(9.6, 6.6), sharex=True,
                                       gridspec_kw={"height_ratios": [1.0, 1.0], "hspace": 0.12})
    y_max = 1.15 * max(l.max(), g.max())
    nahore.plot(mrizka, l, color=DOBRE, linewidth=2.8, label="$\\ell(x)$ — kde leží dobré pokusy")
    nahore.plot(mrizka, g, color=SPATNE, linewidth=2.8, label="$g(x)$ — kde leží špatné pokusy")
    nahore.fill_between(mrizka, 0, l, color=DOBRE, alpha=0.12)
    nahore.fill_between(mrizka, 0, g, color=SPATNE, alpha=0.10)
    _carky(nahore, davky, dobre, y_max)
    nahore.set(ylim=(0, y_max), ylabel="hustota nastavení")
    nahore.set_yticks([])
    nahore.legend(loc="upper right", fontsize=10.5, framealpha=0.95)
    nahore.set_title("dvě hustoty z předchozího slidu", fontsize=12.5, color=s.MODRA, loc="left")

    dole.plot(mrizka, r, color="#3d4a55", linewidth=2.6, label="$\\ell(x)\\,/\\,g(x)$")
    dole.fill_between(mrizka, 0, r, color=NAVRH, alpha=0.18)
    dole.scatter(pr["kandidati"], pr["pomer_kandidatu"], s=26, color="white",
                 edgecolor="#3d4a55", linewidth=1.1, zorder=5,
                 label=f"{tpe.KANDIDATU} kandidátů nalosovaných z $\\ell$")
    dole.plot([pr["navrh"]], [pr["pomer_navrhu"]], "o", color=NAVRH, markersize=13,
              markeredgecolor="white", markeredgewidth=1.6, zorder=7,
              label=f"návrh: největší poměr, $d$ = {_cislo(pr['navrh'])}")
    dole.axvline(pr["navrh"], color=NAVRH, linewidth=1.6, zorder=2)
    r_nahore = 1.3 * r.max()
    dole.annotate("$\\ell$ vysoko, $g$ nízko\n→ velký poměr", xy=(mrizka[i_max], r[i_max]),
                  xytext=(mrizka[i_max] - 30.0, 0.9 * r.max()), fontsize=11, color=s.MODRA,
                  ha="center", arrowprops={"arrowstyle": "->", "color": s.MODRA})
    i_spatny = int(np.argmax(g * (mrizka > s.DAVKA_OPT + 10)))
    dole.annotate("hodně špatných pokusů\n→ malý poměr", xy=(mrizka[i_spatny], r[i_spatny]),
                  xytext=(mrizka[i_spatny] + 2.0, 0.55 * r.max()), fontsize=11, color=SPATNE,
                  ha="center", arrowprops={"arrowstyle": "->", "color": SPATNE})
    dole.set(ylim=(0, r_nahore), xlim=MEZE_DAVKY, xlabel=POPISKY["davka"], ylabel="$\\ell / g$")
    dole.yaxis.set_major_formatter(CARKA)
    dole.legend(loc="upper right", fontsize=10.5, framealpha=0.95)
    dole.set_title("3 · navrhni tam, kde je dobré pravděpodobné a špatné ne", fontsize=12.5,
                   color=s.MODRA, loc="left")

    for ax in (nahore, dole):
        ax.tick_params(labelsize=10)
        ax.yaxis.label.set_size(11.5)
    dole.xaxis.label.set_size(11.5)
    fig.subplots_adjust(left=0.08, right=0.99, top=0.95, bottom=0.09)
    s.uloz(fig, "tpe-pomer")
    print(f"  tpe-pomer: poměr má vrchol v d = {mrizka[i_max]:.1f} ({r.max():.2f}); návrh "
          f"d = {pr['navrh']:.1f} s poměrem {pr['pomer_navrhu']:.2f}")


# --- 3 · hustota dobrých, hustota špatných, poměr ----------------------------

def _snimek(stav, pokusy, hodnoty, navrh, nadpis, cisla=("davka", "interval")):
    """Dvě řady (hustoty, poměr) krát jeden sloupec na každé číslo v `cisla`
    plus sloupec pro způsob podání."""
    n_sloupcu = len(cisla) + 1
    # Tři sloupce (animace) jsou na slidu úzké: menší plátno = relativně větší písmo.
    rozmer = (8.4, 5.9) if n_sloupcu == 2 else (9.2, 5.0)
    fig, axes = plt.subplots(2, n_sloupcu, figsize=rozmer,
                             gridspec_kw={"height_ratios": [1.25, 1.0], "hspace": 0.42,
                                          "wspace": 0.28})
    dobre, spatne = set(int(i) for i in stav["dobre"]), set(int(i) for i in stav["spatne"])
    n_dobre, n_spatne = len(dobre), len(spatne)

    for sloupec, jmeno in enumerate(cisla):
        mrizka, l, g = stav[jmeno]["mrizka"], stav[jmeno]["l"], stav[jmeno]["g"]
        pomer_lg = l / g
        nahore, dole = axes[0, sloupec], axes[1, sloupec]
        nahore.plot(mrizka, l, color=DOBRE, linewidth=2.6,
                    label="$\\ell$ — " + _pokusu(n_dobre, ("dobrý pokus", "dobré pokusy", "dobrých pokusů")))
        nahore.plot(mrizka, g, color=SPATNE, linewidth=2.6,
                    label="$g$ — " + _pokusu(n_spatne, ("špatný pokus", "špatné pokusy", "špatných pokusů")))
        nahore.fill_between(mrizka, 0, l, color=DOBRE, alpha=0.12)
        nahore.fill_between(mrizka, 0, g, color=SPATNE, alpha=0.10)
        # první sloupec nese legendu: nechat jí místo nad křivkami
        y_max = (1.5 if sloupec == 0 else 1.12) * max(l.max(), g.max())
        for i, p in enumerate(pokusy):
            barva = DOBRE if i in dobre else SPATNE
            nahore.plot([p[jmeno], p[jmeno]], [0, 0.08 * y_max], color=barva, linewidth=2.0,
                        solid_capstyle="butt", zorder=5)
        nahore.axvline(OPTIMUM[jmeno], color=PRAVDA, linestyle="--", linewidth=1.3, zorder=1)
        nahore.set(xlim=(mrizka[0], mrizka[-1]), ylim=(0, y_max), xlabel=POPISKY[jmeno],
                   ylabel="hustota nastavení")
        nahore.set_yticks([])

        dole.plot(mrizka, pomer_lg, color="#3d4a55", linewidth=2.4)
        dole.fill_between(mrizka, 0, pomer_lg, color=NAVRH, alpha=0.18)
        dole.axvline(OPTIMUM[jmeno], color=PRAVDA, linestyle="--", linewidth=1.3, zorder=1)
        if navrh is not None:
            r_navrh = float(np.interp(navrh[jmeno], mrizka, pomer_lg))
            dole.plot([navrh[jmeno]], [r_navrh], "o", color=NAVRH, markersize=11,
                      markeredgecolor="white", markeredgewidth=1.5, zorder=6)
            dole.axvline(navrh[jmeno], color=NAVRH, linewidth=1.6, zorder=2)
        dole.set(xlim=(mrizka[0], mrizka[-1]), ylim=(0, 1.15 * pomer_lg.max()),
                 xlabel=POPISKY[jmeno], ylabel="$\\ell / g$")
        dole.yaxis.set_major_formatter(CARKA)

    # sloupec s kategorií: totéž jako sloupce
    podani, l, g = stav["podani"]["mrizka"], stav["podani"]["l"], stav["podani"]["g"]
    pomer_lg = l / g
    nahore, dole = axes[0, n_sloupcu - 1], axes[1, n_sloupcu - 1]
    x = np.arange(len(podani))
    nahore.bar(x - 0.19, l, width=0.36, color=DOBRE, alpha=0.9)
    nahore.bar(x + 0.19, g, width=0.36, color=SPATNE, alpha=0.9)
    pocty_dobre = [sum(1 for i in dobre if pokusy[i]["podani"] == c) for c in podani]
    pocty_spatne = [sum(1 for i in spatne if pokusy[i]["podani"] == c) for c in podani]
    for xi, (cd, cs) in enumerate(zip(pocty_dobre, pocty_spatne)):
        nahore.text(xi - 0.19, l[xi] + 0.02, str(cd), ha="center", va="bottom",
                    fontsize=10.5, color=DOBRE, weight="bold")
        nahore.text(xi + 0.19, g[xi] + 0.02, str(cs), ha="center", va="bottom",
                    fontsize=10.5, color=SPATNE, weight="bold")
    nahore.set(xticks=x, xticklabels=podani, ylim=(0, 1.25 * max(l.max(), g.max())),
               xlabel=POPISKY["podani"], ylabel="podíl pokusů")
    nahore.set_yticks([])
    i_nej = podani.index(OPTIMUM["podani"])
    nahore.text(i_nej, 1.12 * max(l.max(), g.max()), "★ nejlepší", ha="center",
                va="bottom", fontsize=10, color=PRAVDA)

    barvy = [NAVRH if navrh is not None and c == navrh["podani"] else "#9aa8b3"
             for c in podani]
    dole.bar(x, pomer_lg, width=0.55, color=barvy, alpha=0.95)
    for xi, r in enumerate(pomer_lg):
        dole.text(xi, r + 0.02 * pomer_lg.max(), _cislo(r, 2), ha="center", va="bottom",
                  fontsize=10.5, color="#3d4a55")
    dole.set(xticks=x, xticklabels=podani, ylim=(0, 1.25 * pomer_lg.max()),
             xlabel=POPISKY["podani"], ylabel="$\\ell / g$")
    dole.yaxis.set_major_formatter(CARKA)

    for ax in axes.ravel():
        ax.tick_params(labelsize=9.5)
        ax.xaxis.label.set_size(11)
        ax.yaxis.label.set_size(11)

    axes[0, 0].legend(loc="upper right", fontsize=9.5, framealpha=0.94)
    axes[0, 0].set_title("kde leží dobré a špatné pokusy", fontsize=12,
                         color=s.MODRA, loc="left")
    axes[1, 0].set_title("poměr — kam TPE navrhne další pokus", fontsize=12,
                         color=s.MODRA, loc="left")
    if n_sloupcu > 2:
        axes[0, 1].set_title("každá proměnná zvlášť", fontsize=12, color=s.MODRA,
                             loc="left")
    axes[0, n_sloupcu - 1].set_title("kategorie: hustota je histogram", fontsize=12,
                                     color=s.MODRA, loc="left")
    fig.suptitle(nadpis, fontsize=12.5 if n_sloupcu > 2 else 11.5, color=s.MODRA, weight="bold", x=0.01, ha="left",
                 y=0.995)
    fig.subplots_adjust(left=0.05, right=0.99, top=0.9, bottom=0.1)
    return fig


def _nadpis(n_pokusu, navrh, prah):
    return (f"před pokusem {n_pokusu + 1} z {tpe.START + tpe.KROKU} · "
            f"práh {_cislo(prah, 1)} · návrh "
            f"$d$ = {_cislo(navrh['davka'])}, $T$ = {_cislo(navrh['interval'])}, "
            f"{navrh['podani']}")


def dobre_spatne() -> None:
    """Statický obrázek: stav před posledním návrhem referenčního běhu."""
    beh = referencni_beh()
    k = tpe.KROKU - 1
    stav, navrh = beh["stav"][k], beh["navrh"][k]
    pokusy, hodnoty = beh["pokusy"][k], beh["hodnoty"][k]
    n = len(pokusy)

    # Pojistky: rozdělení je nejlepší čtvrtina, žádný pokus neleží mimo
    # nakreslené osy, hustoty mají integrál jedna (až na hmotu uříznutou
    # okraji), návrh leží tam, kde je poměr velký, a navržený způsob podání
    # je ten s největším poměrem.
    assert len(stav["dobre"]) == int(np.ceil(tpe.GAMA * n)) == 4 and n == 15
    for jmeno in ("davka", "interval"):
        dolni, horni = tpe.CISLA[jmeno]
        assert all(dolni <= p[jmeno] <= horni for p in pokusy)
        mrizka = stav[jmeno]["mrizka"]
        for klic in ("l", "g"):
            hmota = np.trapezoid(stav[jmeno][klic], mrizka)
            assert 0.85 < hmota <= 1.0 + 1e-9, (jmeno, klic, hmota)
        pomer_lg = stav[jmeno]["l"] / stav[jmeno]["g"]
        assert np.interp(navrh[jmeno], mrizka, pomer_lg) > 0.6 * pomer_lg.max(), jmeno
    podani = stav["podani"]["mrizka"]
    pomer_podani = stav["podani"]["l"] / stav["podani"]["g"]
    assert podani[int(np.argmax(pomer_podani))] == navrh["podani"] == NEJLEPSI_PODANI
    x, _ = beh["doporuceni"]
    assert x["podani"] == NEJLEPSI_PODANI and abs(x["davka"] - s.DAVKA_OPT) < 12.0

    fig = _snimek(stav, pokusy, hodnoty, navrh, _nadpis(n, navrh, stav["prah"]),
                  cisla=("davka",))
    s.uloz(fig, "tpe-dobre-spatne")
    dobre, spatne = set(int(i) for i in stav["dobre"]), set(int(i) for i in stav["spatne"])
    print(f"  tpe-dobre-spatne: {n} pokusů, {len(stav['dobre'])} dobré, práh "
          f"{stav['prah']:.2f}; návrh d = {navrh['davka']:.1f}, "
          f"T = {navrh['interval']:.1f}, {navrh['podani']}; poměry podání "
          + ", ".join(f"{c} {r:.2f}" for c, r in zip(podani, pomer_podani))
          + "; počty dobré/špatné "
          + ", ".join(f"{c} {sum(1 for i in dobre if pokusy[i]['podani'] == c)}/"
                      f"{sum(1 for i in spatne if pokusy[i]['podani'] == c)}" for c in podani)
          + "; dobré dávky " + ", ".join(f"{pokusy[i]['davka']:.1f}" for i in sorted(dobre)))


def smycka() -> None:
    """Animace referenčního běhu; první snímek je výsledný stav."""
    beh = referencni_beh()
    snimky, doby = [], []
    poradi = [tpe.KROKU - 1] + list(range(tpe.KROKU))
    for k in poradi:
        stav, navrh = beh["stav"][k], beh["navrh"][k]
        pokusy, hodnoty = beh["pokusy"][k], beh["hodnoty"][k]
        snimky.append(_snimek(stav, pokusy, hodnoty, navrh,
                              _nadpis(len(pokusy), navrh, stav["prah"])))
        doby.append(1300)
    doby[0] = 2600       # výsledný stav slouží i jako statická záloha
    doby[-1] = 5200      # dlouhá výdrž, než smyčka začne znovu
    s.uloz_gif(snimky, doby, "tpe-smycka", dpi=120)
    x, y = beh["doporuceni"]
    print(f"  tpe-smycka: {len(snimky)} snímků; doporučení {x['podani']}, "
          f"d = {x['davka']:.1f}, T = {x['interval']:.1f}, změřeno {y:.2f}, "
          f"skutečně {tpe.skutecne_skore(x):.2f}")


# --- 4 · referenční výpočet pro interaktivní ukázky ve slidech ---------------
#
# Obě ukázky pracují s příkladem v jedné proměnné (12 dávek, seed 18).
# Aby se obrázek při tahání za posuvník netřásl a aby výchozí stav dal
# přesně čísla ze slidu, losují se kandidáti z **pevné tabulky náhodných
# čísel** (U, Z, V), jeden řádek na kandidáta:
#
#   ktery = floor(U * (k + 1))            # k = počet dobrých pokusů
#   ktery < k:  kandidát = dobre[ktery] + h * Z     (hrbolek kolem dobrého pokusu)
#   jinak:      kandidát = 20 + 80 * V              (pomyslný rovnoměrný pokus)
#
# Tabulka je vytažená z téhož proudu náhodných čísel, kterým losuje
# `priklad_jedne_promenne`, takže pro gamma = 0,25 a h = 8 vyjdou stejní
# kandidáti a stejný návrh 54,5 jako na obrázku `tpe-pomer.svg`.
#
# Ukázka „krokuj TPE“ potřebuje náhodná čísla i pro další kroky. Ta bere
# z generátoru mulberry32 (šest řádků, stejně v JavaScriptu i tady) a normální
# rozdělení z nich dělá Boxovou–Mullerovou transformací.

UKAZKA_SEED = 1          # seed mulberry32 pro krokování ve slidech
UKAZKA_MAX_KROKU = 28    # 12 + 28 = 40 pokusů


def tabulka_ukazky():
    """Pevná náhodná čísla pro kandidáty (zaokrouhlená na 6 míst, jako ve slidu)."""
    k = len(rozdel_dobre_spatne(np.zeros(PRIKLAD_N))[0])     # 3 z 12
    h = tpe.SIRKA * (MEZE_DAVKY[1] - MEZE_DAVKY[0])
    rng = np.random.default_rng(PRIKLAD_SEED)
    rng.uniform(*MEZE_DAVKY, size=PRIKLAD_N)                      # dávky
    rng.normal(0.0, s.SIGMA_SUM, size=PRIKLAD_N)                  # šum měření
    ktery = rng.integers(0, k + 1, size=tpe.KANDIDATU)
    z = rng.normal(0.0, h, size=tpe.KANDIDATU) / h
    v = (rng.uniform(*MEZE_DAVKY, size=tpe.KANDIDATU) - MEZE_DAVKY[0]) \
        / (MEZE_DAVKY[1] - MEZE_DAVKY[0])
    # U tak, aby floor(U * 4) dalo vylosovaný index; zlomek uvnitř z jiného proudu.
    zlomek = np.random.default_rng([PRIKLAD_SEED, 1]).uniform(0.05, 0.95,
                                                                  size=tpe.KANDIDATU)
    u = (ktery + zlomek) / (k + 1)
    return {"U": [round(float(a), 6) for a in u],
            "Z": [round(float(a), 6) for a in z],
            "V": [round(float(a), 6) for a in v]}


def ukazka_stav(davky, hodnoty, podil, h, nahoda, n_mrizka=161):
    """Totéž, co počítá JavaScript ukázky: rozdělení, hustoty, poměr, návrh.

    `nahoda` je slovník s tabulkami U, Z, V (viz výše), `h` je šířka hrbolku
    v mg/m².
    """
    davky, hodnoty = np.asarray(davky, float), np.asarray(hodnoty, float)
    dolni, horni = MEZE_DAVKY
    sirka = h / (horni - dolni)
    dobre, spatne = rozdel_dobre_spatne(hodnoty, podil)
    k = len(dobre)
    kandidati = []
    for u, z, v in zip(nahoda["U"], nahoda["Z"], nahoda["V"]):
        ktery = int(math.floor(u * (k + 1)))
        c = davky[dobre[ktery]] + h * z if ktery < k else dolni + (horni - dolni) * v
        kandidati.append(min(horni, max(dolni, c)))
    kandidati = np.array(kandidati)
    pomer_k = (tpe.hustota_cisla(davky[dobre], kandidati, MEZE_DAVKY, sirka)
               / tpe.hustota_cisla(davky[spatne], kandidati, MEZE_DAVKY, sirka))
    vyber = int(np.argmax(pomer_k))
    mrizka = np.linspace(dolni, horni, n_mrizka)
    l = tpe.hustota_cisla(davky[dobre], mrizka, MEZE_DAVKY, sirka)
    g = tpe.hustota_cisla(davky[spatne], mrizka, MEZE_DAVKY, sirka)
    return {"pocet_dobrych": k, "prah": float(hodnoty[dobre].min()),
            "dobre": sorted(int(i) for i in dobre),
            "navrh": float(kandidati[vyber]), "pomer_navrhu": float(pomer_k[vyber]),
            "max_pomeru": float((l / g).max()),
            "d_max_pomeru": float(mrizka[int(np.argmax(l / g))]),
            "l_60": float(tpe.hustota_cisla(davky[dobre], [60.0], MEZE_DAVKY, sirka)[0]),
            "g_60": float(tpe.hustota_cisla(davky[spatne], [60.0], MEZE_DAVKY, sirka)[0])}


def mulberry32(seed):
    """Generátor mulberry32: vrací funkci, která dává čísla z [0, 1)."""
    stav = [seed & 0xFFFFFFFF]

    def dalsi():
        stav[0] = (stav[0] + 0x6D2B79F5) & 0xFFFFFFFF
        t = stav[0]
        t = ((t ^ (t >> 15)) * (t | 1)) & 0xFFFFFFFF
        t ^= (t + (((t ^ (t >> 7)) * (t | 61)) & 0xFFFFFFFF)) & 0xFFFFFFFF
        return ((t ^ (t >> 14)) & 0xFFFFFFFF) / 4294967296.0

    return dalsi


def _normalni(nahodne):
    """Boxova–Mullerova transformace: dvě rovnoměrná čísla → jedno normální."""
    u1, u2 = 1.0 - nahodne(), nahodne()
    return math.sqrt(-2.0 * math.log(u1)) * math.cos(2.0 * math.pi * u2)


def ukazka_krokuj(pocet_kroku=UKAZKA_MAX_KROKU, seed=UKAZKA_SEED,
                  podil=tpe.GAMA, h=None):
    """Krokování smyčky TPE na jedné proměnné přesně jako v ukázce ve slidu.

    Začíná z 12 pokusů příkladu. První návrh bere kandidáty z pevné tabulky
    (je to návrh 54,5 ze slidu), další kroky z mulberry32: nejdřív 24 trojic
    (U, Z, V), po návrhu jedno normální číslo na šum měření.
    """
    h = tpe.SIRKA * (MEZE_DAVKY[1] - MEZE_DAVKY[0]) if h is None else h
    pr = priklad_jedne_promenne()
    davky, hodnoty = list(pr["davky"]), list(pr["hodnoty"])
    nahodne = mulberry32(seed)
    nahoda = tabulka_ukazky()
    kroky = []
    for krok in range(pocet_kroku):
        if krok > 0:
            nahoda = {"U": [], "Z": [], "V": []}
            for _ in range(tpe.KANDIDATU):
                nahoda["U"].append(nahodne())
                nahoda["Z"].append(_normalni(nahodne))
                nahoda["V"].append(nahodne())
        st = ukazka_stav(davky, hodnoty, podil, h, nahoda)
        d = st["navrh"]
        y = float(s.skore(d, s.INTERVAL_OPT)) + s.SIGMA_SUM * _normalni(nahodne)
        davky.append(d)
        hodnoty.append(y)
        kroky.append({"navrh": d, "zmereno": y, "prah": st["prah"]})
    return {"davky": davky, "hodnoty": hodnoty, "kroky": kroky}


def ukazka_json():
    """Tabulky pro slide a kontrolní čísla pro porovnání s JavaScriptem."""
    pr = priklad_jedne_promenne()
    nahoda = tabulka_ukazky()
    davky, hodnoty = [float(d) for d in pr["davky"]], [float(y) for y in pr["hodnoty"]]
    kontrola = []
    for procent in range(10, 55, 5):
        for h in (2, 5, 8, 12, 20):
            st = ukazka_stav(davky, hodnoty, procent / 100, float(h), nahoda)
            kontrola.append({"procent": procent, "h": h, **st})
    beh = ukazka_krokuj()
    return {"davky": davky, "hodnoty": hodnoty, **nahoda,
            "skore": {"BETA": float(s.BETA), "GAMA": float(s.GAMA),
                      "v_60": float(s.skore(60.0, 21.0)), "v_35": float(s.skore(35.0, 21.0))},
            "kontrola": kontrola,
            "krokovani": {"seed": UKAZKA_SEED, "davky": beh["davky"], "hodnoty": beh["hodnoty"]}}


def pojistky_behu() -> None:
    """Čísla o TPE, která stojí na slidech — hlídá je generátor, ne studentská
    ukázka `tpe_od_nuly.py`, která je schválně bez kontrol."""
    def ztrata(x):
        return tpe.OPTIMUM - tpe.skutecne_skore(x)

    # Referenční běh skončí u správného způsobu podání blízko vrcholu.
    x, y = referencni_beh()["doporuceni"]
    assert x["podani"] == NEJLEPSI_PODANI
    assert (round(x["davka"], 1), round(x["interval"], 1)) == (55.6, 21.1), x
    assert (round(y, 2), round(tpe.skutecne_skore(x), 2)) == (48.54, 47.77), (y, x)
    assert abs(tpe.OPTIMUM - (s.SKORE_OPT + tpe.BONUS[NEJLEPSI_PODANI])) < 0.005

    # Varovný běh (seed 4): oba starty s infuzí daleko od optimální dávky,
    # dobrá čtvrtina samý bolus a infuze už nikdy nenavržená; ztráta 13,6 bodu.
    pokusy, hodnoty = tpe.tpe(s.SEED)
    starty_infuze = [p for p in pokusy[:tpe.START] if p["podani"] == NEJLEPSI_PODANI]
    assert len(starty_infuze) == 2
    assert all(abs(p["davka"] - s.DAVKA_OPT) > 30 for p in starty_infuze)
    assert not any(p["podani"] == NEJLEPSI_PODANI for p in pokusy[tpe.START:])
    dobre, _ = rozdel_dobre_spatne(hodnoty[:-1])
    assert {pokusy[i]["podani"] for i in dobre} == {"bolus"}
    xv = pokusy[int(np.argmax(hodnoty))]
    assert xv["podani"] == "bolus" and round(ztrata(xv), 1) == 13.6, xv

    # 40 běhů při stejném rozpočtu: TPE proti náhodnému hledání.
    z_tpe, z_nahoda = [], []
    for seed in range(100, 140):
        pokusy, hodnoty = tpe.tpe(seed)
        z_tpe.append(ztrata(pokusy[int(np.argmax(hodnoty))]))
        rng = np.random.default_rng(seed)
        pokusy = [tpe.nahodny_pokus(rng) for _ in range(tpe.START + tpe.KROKU)]
        hodnoty = [tpe.zmer(p, rng) for p in pokusy]
        z_nahoda.append(ztrata(pokusy[int(np.argmax(hodnoty))]))
    assert (round(float(np.median(z_tpe)), 1), round(float(np.median(z_nahoda)), 1)) == (2.2, 6.4)
    assert (sum(z <= 2 for z in z_tpe), sum(z <= 2 for z in z_nahoda)) == (17, 6)
    print(f"  pojistky běhů: referenční {x['davka']:.1f}/{x['interval']:.1f}, varovný "
          f"−{ztrata(xv):.1f}, medián ztráty {np.median(z_tpe):.2f} proti {np.median(z_nahoda):.2f}")


def main() -> None:
    if "--ukazka" in sys.argv:
        print(json.dumps(ukazka_json()))
        return
    print(f"Obrázky -> {s.OUT}")
    strom()
    rozdeleni_kde()
    pomer()
    dobre_spatne()
    smycka()
    # Pojistka: tabulka ukázky dá ve výchozím stavu přesně návrh z obrázku.
    pr = priklad_jedne_promenne()
    st = ukazka_stav(pr["davky"], pr["hodnoty"], tpe.GAMA, 8.0, tabulka_ukazky())
    assert abs(st["navrh"] - pr["navrh"]) < 1e-4 and abs(st["prah"] - pr["prah"]) < 1e-12, st
    print(f"  ukázka ve slidu: výchozí návrh d = {st['navrh']:.2f}, poměr {st['pomer_navrhu']:.2f}, "
          f"práh {st['prah']:.2f}")
    pojistky_behu()
    print("Hotovo.")


if __name__ == "__main__":
    main()
