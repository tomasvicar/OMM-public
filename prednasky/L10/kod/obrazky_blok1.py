"""Obrázky prvního bloku desáté přednášky: drahá černá skříňka.

Vzniknou čtyři obrázky:

- `ropny-pruzkumnik.svg`  — motivace: neznámá funkce výnosu pod mlhou;
- `krajina-rezimu.svg`    — hlavní příklad: skóre režimu v rovině (d, T)
                            jako vrstevnice (3D panel vypadl podle AUI:
                            ve velikosti slidu nebyl čitelný, mapa řekne vše);
- `mrizka-vs-nahoda.svg`  — dva panely v duchu Bergstry a Bengia;
- `srovnani-strategii.gif`— mřížka × náhoda × bayesovská optimalizace nad
                            touž krajinou, tři mapy vedle sebe (jeden běh
                            každé strategie; křivky přes 40 běhů jsou až
                            v bloku 4).

Všechna čísla pocházejí ze `spolecne.py`; rozpočet běhu se bere
z `pacient_simulator.py`. Nic se tu nedopočítává „od oka“.

Spuštění:

    cd prednasky/L10/kod && uv run python obrazky_blok1.py
"""

import matplotlib.pyplot as plt
import numpy as np
from matplotlib.colors import LinearSegmentedColormap

import pacient_simulator as ps
import spolecne as s

plt.rcParams["figure.max_open_warning"] = 0   # snímky animací zavírá až uloz_gif

STITEK = {"facecolor": "white", "edgecolor": "none", "alpha": 0.86, "pad": 2.0}
SEDA_CARA = "#7f9aa8"
SEDA_TEXT = "#4a6470"

# Tmavá je nízké skóre, světlá vysoké: nebezpečný roh je pak na první pohled
# temný a body v okolí vrcholu jsou vidět i na barevné výplni.
MAPA = LinearSegmentedColormap.from_list(
    "omm-l10-krajina", [s.MODRA, "#1d5580", "#2f7ba1", "#529ec0", "#7fbcd6",
                        "#a8d4e6", "#c8e6f1", s.SVETLE_MODRA, "#ecf7fb",
                        "#fbfdfe"]
)


def cislo(hodnota: float, mist: int = 2) -> str:
    """Číslo s desetinnou čárkou do běžného textu."""
    return f"{hodnota:.{mist}f}".replace(".", ",")


def mat(hodnota: float, mist: int = 2) -> str:
    """Totéž do matematiky: čárka se musí zabalit, jinak kolem ní vznikne mezera."""
    return f"{hodnota:.{mist}f}".replace(".", "{,}")


def vrstevnice(osa, vypln=True, hustota=241):
    """Vykreslí krajinu skóre do roviny (davka, interval) a vrátí mřížku."""
    d, t, S = s.krajina(hustota)
    if vypln:
        hladiny = np.concatenate(([S.min() - 1.0], s.HLADINY, [S.max() + 1.0]))
        vypln_ = osa.contourf(d, t, S.T, levels=hladiny, cmap=MAPA, alpha=0.92,
                              zorder=0)
        vypln_.set_rasterized(True)   # hustá výplň se v SVG rastruje, osy ne
    osa.contour(d, t, S.T, levels=s.HLADINY, colors=[SEDA_CARA], linewidths=0.8,
                zorder=1)
    osa.set(xlim=s.MEZE[0], ylim=s.MEZE[1])
    osa.set_xlabel("dávka $d$ [mg/m$^2$]", fontsize=11)
    osa.set_ylabel("interval $T$ [dny]", fontsize=11)
    osa.tick_params(labelsize=10)
    return d, t, S


def optimum(osa, popis=True, velikost=260):
    """Červená hvězda v optimu (60, 21)."""
    osa.scatter(s.DAVKA_OPT, s.INTERVAL_OPT, s=velikost, marker="*",
                color=s.CERVENA, edgecolor="white", linewidth=1.0, zorder=9)
    if popis:
        osa.annotate(f"optimum $(60,\\,21)$\n$S={mat(s.SKORE_OPT)}$",
                     xy=(s.DAVKA_OPT, s.INTERVAL_OPT), xytext=(30.0, 29.0),
                     fontsize=11, weight="bold", color=s.CERVENA, zorder=10,
                     bbox=STITEK, linespacing=1.3,
                     arrowprops={"arrowstyle": "->", "color": s.CERVENA})


# --- 1 · ropný průzkumník ---------------------------------------------------

# Neznámá funkce výnosu podél území. Je to schéma, ne geologický model —
# jediné, co má sdělit, je „hladká křivka, ze které známe tři body“. Mlha
# zakrývá celé území, bez odkrytého okna kolem vrtu: okno by ukázalo kus
# křivky, tedy trend vedle vrtu, a ten vrt neprozradí (stav AUI 14. 9. 2026).
VRTY_X = (1.4, 3.6, 8.6)
MLHA = "#c3d0d7"


def _vynos(x):
    """Výnos vrtu podle místa na území [mil. barelů]."""
    x = np.asarray(x, dtype=float)
    return (1.85 * np.exp(-(((x - 2.1) / 1.35) ** 2))
            + 3.45 * np.exp(-(((x - 6.5) / 1.15) ** 2))
            + 1.30 * np.exp(-(((x - 9.2) / 0.95) ** 2))
            + 0.30)


def _derrick(osa, x, y, vyska=0.52, sirka=0.26, barva=s.MODRA):
    """Schematická vrtná věž stojící v bodě (x, y)."""
    osa.plot([x - sirka, x], [y, y + vyska], color=barva, linewidth=1.8,
             zorder=8, solid_capstyle="round")
    osa.plot([x + sirka, x], [y, y + vyska], color=barva, linewidth=1.8,
             zorder=8, solid_capstyle="round")
    osa.plot([x - 0.16, x + 0.16], [y + 0.30, y + 0.30], color=barva,
             linewidth=1.4, zorder=8)


def ropny_pruzkumnik() -> None:
    """Neznámá funkce výnosu pod mlhou a tři už provrtaná místa."""
    fig, osa = plt.subplots(figsize=(11.2, 4.5))

    x = np.linspace(0.0, 10.0, 600)
    osa.plot(x, _vynos(x), color=s.MODRA, linewidth=2.4, linestyle="--",
             zorder=2, label="skutečný výnos podle místa — nikdo ho nezná")
    osa.fill_between(x, 0.0, _vynos(x), color=s.SVETLE_MODRA, alpha=0.55,
                     zorder=1)

    # Mlha zakrývá celou křivku; vrt prozradí jediné číslo, ne své okolí.
    osa.axvspan(0.0, 10.0, color=MLHA, alpha=0.95, zorder=5, linewidth=0)

    for vrt in VRTY_X:
        hodnota = float(_vynos(vrt))
        # Vrt: tenká čára od země k jediné naměřené hodnotě.
        osa.plot([vrt, vrt], [0.0, hodnota], color=s.MODRA, linewidth=1.2,
                 linestyle=":", zorder=8)
        osa.scatter(vrt, hodnota, s=95, color=s.MODRA, edgecolor="white",
                    linewidth=1.4, zorder=9)
        _derrick(osa, vrt, hodnota)
        osa.text(vrt, hodnota + 0.66, cislo(hodnota, 1), fontsize=12,
                 weight="bold", color=s.MODRA, ha="center", va="bottom",
                 zorder=10, bbox=STITEK)

    osa.text(6.4, 2.35, "?", fontsize=54, weight="bold", color=s.CERVENA,
             ha="center", va="center", zorder=7)
    osa.text(6.4, 1.35, "kam vrtat příště?", fontsize=13, weight="bold",
             color=s.CERVENA, ha="center", va="center", zorder=7, bbox=STITEK)
    osa.text(4.6, 0.14, "šedá = neznámo; vrt změří jen svůj bod", fontsize=11.5,
             color=SEDA_TEXT, ha="center", va="bottom", zorder=10, bbox=STITEK)
    osa.text(9.85, 3.9, "jeden zkušební vrt: desítky milionů\na pár měsíců",
             fontsize=11.5, color=SEDA_TEXT, ha="right", va="top", zorder=10,
             bbox=STITEK, linespacing=1.3)

    osa.set(xlim=(0.0, 10.0), ylim=(0.0, 4.1))
    osa.set_xlabel("místo na území [km]", fontsize=12)
    osa.set_ylabel("výnos vrtu [mil. barelů]", fontsize=12)
    osa.tick_params(labelsize=10.5)
    osa.grid(alpha=0.18, zorder=0)
    osa.legend(loc="upper left", fontsize=11, framealpha=0.95)
    osa.set_title("tři čísla, zbytek pod mlhou — a další vrt stojí miliony",
                  fontsize=13.5, color=s.MODRA)

    fig.tight_layout()
    s.uloz(fig, "ropny-pruzkumnik")


# --- 2 · krajina dávkovacích režimů -----------------------------------------

def krajina_rezimu() -> None:
    """Hlavní příklad jako mapa: vrstevnice skóre v rovině (d, T).

    Do 9. 9. 2026 měl obrázek i 3D panel; v AUI vypadl (ve velikosti slidu
    nečitelný, mapa řekne všechno) a tady se přebírá totéž.
    """
    fig, osa = plt.subplots(figsize=(7.2, 4.9))
    d, t, S = vrstevnice(osa)
    cary = osa.contour(d, t, S.T, levels=[-40.0, -10.0, 20.0, 34.0, 41.0],
                       colors=["#3d5866"], linewidths=1.2, zorder=2)
    osa.clabel(cary, levels=[20.0, 34.0], fmt=lambda v: f"{v:.0f}",
               fontsize=9.5, inline=True)
    optimum(osa)
    osa.scatter(100.0, 10.0, s=170, marker="X", color=s.CERVENA,
                edgecolor="white", linewidth=1.2, zorder=9)
    osa.annotate("nebezpečný roh:\nvysoká dávka, krátká pauza\n"
                 f"$S={mat(float(s.skore(100.0, 10.0)))}$",
                 xy=(99.0, 10.4), xytext=(96.0, 14.4), fontsize=10.5,
                 weight="bold", color=s.CERVENA, ha="right", va="bottom",
                 zorder=10, bbox=STITEK, linespacing=1.3,
                 arrowprops={"arrowstyle": "->", "color": s.CERVENA})
    osa.set_title("vrstevnice skóre v rovině (dávka, interval)",
                  fontsize=12.5, color=s.MODRA)
    fig.tight_layout()
    # Výplň vrstevnic se rastruje na 200 dpi, osy a popisky zůstávají vektorové.
    fig.set_dpi(200)
    s.uloz(fig, "krajina-rezimu")


# --- 3 · mřížka a náhoda v duchu Bergstry a Bengia --------------------------

POCET_BB = 25
SEED_BB = 11


def _dulezity(u):
    """Marginální průběh podél důležitého parametru (na výsledku záleží)."""
    return (np.exp(-(((u - 0.60) / 0.13) ** 2))
            + 0.55 * np.exp(-(((u - 0.24) / 0.16) ** 2)))


def _nedulezity(u):
    """Marginální průběh podél nedůležitého parametru (skoro plochý)."""
    return 0.5 + 0.045 * np.sin(7.0 * u)


def _panel_bb(fig, mrizka_gs, body, nadpis, popis, barva):
    """Jeden panel: čtverec s body a dva marginální průběhy u okrajů."""
    vnitrek = mrizka_gs.subgridspec(2, 2, width_ratios=[3.1, 1.0],
                                    height_ratios=[1.0, 3.1],
                                    wspace=0.06, hspace=0.06)
    nahore = fig.add_subplot(vnitrek[0, 0])
    hlavni = fig.add_subplot(vnitrek[1, 0])
    vpravo = fig.add_subplot(vnitrek[1, 1])

    u = np.linspace(0.0, 1.0, 400)
    nahore.plot(u, _dulezity(u), color=s.TYRKYSOVA, linewidth=2.0)
    nahore.scatter(body[:, 0], _dulezity(body[:, 0]), s=26, color=barva,
                   zorder=5, clip_on=False)
    nahore.set(xlim=(0, 1), ylim=(-0.08, 1.25), xticks=[], yticks=[])
    nahore.set_title(nadpis, fontsize=12.5, color=s.MODRA, pad=6)

    vpravo.plot(_nedulezity(u), u, color=s.TYRKYSOVA, linewidth=2.0)
    vpravo.scatter(_nedulezity(body[:, 1]), body[:, 1], s=26, color=barva,
                   zorder=5, clip_on=False)
    vpravo.set(xlim=(0.35, 0.65), ylim=(0, 1), xticks=[], yticks=[])

    hlavni.scatter(body[:, 0], body[:, 1], s=58, color=barva, edgecolor="white",
                   linewidth=0.9, zorder=5)
    hlavni.set(xlim=(0, 1), ylim=(0, 1), xticks=[], yticks=[])
    hlavni.set_xlabel("důležitý parametr", fontsize=11.5, color=s.MODRA)
    hlavni.set_ylabel("nedůležitý parametr", fontsize=11.5, color=s.MODRA)
    hlavni.text(0.5, -0.20, popis, transform=hlavni.transAxes, fontsize=11.5,
                color=SEDA_TEXT, ha="center", va="top", linespacing=1.35)
    for osa in (nahore, hlavni, vpravo):
        for strana in osa.spines.values():
            strana.set_color("#b9c7ce")


def mrizka_vs_nahoda() -> None:
    """Pětadvacet běhů dvakrát: mřížka je vyzkouší v pěti hodnotách, náhoda v 25."""
    krok = np.linspace(0.1, 0.9, 5)
    mrizka = np.array([(a, b) for a in krok for b in krok])
    rng = np.random.default_rng(SEED_BB)
    nahoda = rng.uniform(0.03, 0.97, size=(POCET_BB, 2))

    fig = plt.figure(figsize=(9.6, 4.9))
    vnejsek = fig.add_gridspec(1, 2, wspace=0.22, left=0.05, right=0.98,
                               top=0.90, bottom=0.16)
    _panel_bb(fig, vnejsek[0], mrizka, "mřížka 5 × 5",
              "25 běhů, ale důležitý parametr\nvyzkoušený jen v 5 hodnotách",
              s.MODRA)
    _panel_bb(fig, vnejsek[1], nahoda, "náhodné hledání, 25 bodů",
              "25 běhů = 25 různých hodnot\ndůležitého parametru",
              s.ORANZOVA)
    s.uloz(fig, "mrizka-vs-nahoda")


# --- 4 · mřížka × náhoda × bayesovská optimalizace ---------------------------

SEED_UKAZKA = 2000          # týž seed jako první běh v `pacient_simulator._behy`
# Delší než rozpočet srovnání v simulátoru (30): až s víc kroky je vidět,
# jak se EI po rozhlédnutí stáhne k vrcholu. Mřížka 8 × 6 má stejný počet.
POCET_UKAZKA = 48
BLIZKO = 38.0               # od jakého skóre počítáme bod za „v okolí vrcholu“


def _ukazkove_behy():
    """Jeden běh každé strategie — týmiž seedy jako srovnání v simulátoru."""
    dm = np.linspace(*s.MEZE[0], 10)[1:-1]
    tm = np.linspace(*s.MEZE[1], 8)[1:-1]
    mrizka = np.array([(a, b) for a in dm for b in tm])[:POCET_UKAZKA]

    rng = np.random.default_rng(SEED_UKAZKA)
    nahoda = np.column_stack([rng.uniform(*s.MEZE[0], POCET_UKAZKA),
                              rng.uniform(*s.MEZE[1], POCET_UKAZKA)])
    historie = s.bayesovska_optimalizace(pocet_kroku=POCET_UKAZKA - 4,
                                         seed=SEED_UKAZKA, akvizice="EI")
    return mrizka, nahoda, historie["body"][-1]


def _snimek_srovnani(behy, n):
    """Jeden snímek animace: tři krajiny vedle sebe, v každé prvních `n` bodů."""
    fig, osy = plt.subplots(1, 3, figsize=(11.6, 4.5), sharey=True)
    for osa, (jmeno, body, barva) in zip(osy, behy):
        vrstevnice(osa, hustota=161)
        optimum(osa, popis=False, velikost=220)
        vidno = body[:n]
        osa.scatter(vidno[:, 0], vidno[:, 1], s=60, color=barva,
                    edgecolor="white", linewidth=1.0, zorder=6)
        osa.scatter(*vidno[-1], s=170, color=barva, edgecolor=s.CERVENA,
                    linewidth=2.0, zorder=7)
        blizko = int((s.skore(vidno[:, 0], vidno[:, 1]) >= BLIZKO).sum())
        osa.set_title(f"{jmeno}\nu vrcholu {blizko} z {n}", fontsize=15,
                      color=s.MODRA, linespacing=1.35)
        osa.set_xlabel("dávka $d$ [mg/m²]", fontsize=13)
        osa.tick_params(labelsize=12)
    osy[0].set_ylabel("interval $T$ [dny]", fontsize=13)
    for osa in osy[1:]:
        osa.set_ylabel("")
    fig.subplots_adjust(left=0.065, right=0.975, top=0.84, bottom=0.14, wspace=0.13)
    return fig


def srovnani_strategii() -> None:
    """Animace: body přibývají třem strategiím naráz. Jeden běh každé strategie;
    křivky přes 40 běhů jsou až v obrázku `sila-metody.svg` (blok 4)."""
    mrizka, nahoda, bo = _ukazkove_behy()
    behy = [("mřížka 8 × 6", mrizka, "#5d7581"),
            ("náhodné hledání", nahoda, s.ORANZOVA),
            ("bayesovská optimalizace", bo, s.MODRA)]

    # První snímek je statickou zálohou pro PDF, takže do něj patří výsledný stav.
    poradi = [POCET_UKAZKA] + list(range(1, POCET_UKAZKA + 1))
    snimky = [_snimek_srovnani(behy, n) for n in poradi]
    doby = [2600] + [240] * (POCET_UKAZKA - 1) + [3600]
    s.uloz_gif(snimky, doby, "srovnani-strategii", dpi=78)

    for jmeno, body, _barva in behy:
        blizko = int((s.skore(body[:, 0], body[:, 1]) >= BLIZKO).sum())
        print(f"  {jmeno:<30} v okoli vrcholu {blizko:2d} z {POCET_UKAZKA}")


def main() -> None:
    ropny_pruzkumnik()
    krajina_rezimu()
    mrizka_vs_nahoda()
    srovnani_strategii()
    print("hotovo — obrázky bloku 1 leží v", s.OUT)


if __name__ == "__main__":
    main()
