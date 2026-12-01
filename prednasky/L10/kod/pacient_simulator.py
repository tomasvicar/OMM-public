"""Simulátor pacienta — drahá černá skříňka, kterou celá přednáška optimalizuje.

Dostane dávku a interval, vrátí jedno zašuměné skóre a nic víc: žádný vzorec,
žádnou derivaci. Samotný simulátor je funkce `skore` ve `spolecne.py`; tenhle
skript ji jen zkouší a vypíše čísla, která jsou na slidech.

    cd prednasky/L10/kod && uv run python pacient_simulator.py
"""

import numpy as np

import spolecne as s

CIL = 41.0             # skóre, kterého chceme dosáhnout
POCET_SROVNANI = 30    # rozpočet jednoho běhu
OPAKOVANI = 40         # kolik běhů se srovnává


def _nejlepsi_po_krocich(body, hodnoty):
    """Skutečné skóre nejlepšího dosud změřeného bodu po 1, 2, … vyhodnoceních."""
    return np.maximum.accumulate(
        [float(s.skore(*body[np.argmax(hodnoty[:i + 1])]))
         for i in range(len(hodnoty))])


def _behy():
    """Náhodné hledání a bayesovská optimalizace, 40 běhů po 30 vyhodnoceních."""
    nahoda = np.zeros((OPAKOVANI, POCET_SROVNANI))
    bo = np.zeros_like(nahoda)
    for b in range(OPAKOVANI):
        rng = np.random.default_rng(2000 + b)
        body = np.column_stack([rng.uniform(*s.MEZE[0], POCET_SROVNANI),
                                rng.uniform(*s.MEZE[1], POCET_SROVNANI)])
        nahoda[b] = _nejlepsi_po_krocich(body, s.zmer(body[:, 0], body[:, 1], rng))
        beh = s.bayesovska_optimalizace(pocet_kroku=POCET_SROVNANI - 4, seed=2000 + b)
        bo[b] = _nejlepsi_po_krocich(beh["body"][-1], beh["hodnoty"][-1])
    return nahoda, bo


def main():
    print(f"optimum: d = {s.DAVKA_OPT:.0f} mg/m2, T = {s.INTERVAL_OPT:.0f} dni, "
          f"skore {s.SKORE_OPT:.2f}")

    print("\nskore ve vybranych rezimech (bez sumu)")
    for d, t in [(60, 21), (60, 14), (60, 28), (40, 21), (80, 21), (100, 10)]:
        print(f"  d = {d:3d}, T = {t:2d}:  {float(s.skore(d, t)):8.2f}")

    print("\nz ceho se sklada skore v optimu")
    d, t = s.DAVKA_OPT, s.INTERVAL_OPT
    inten = d / t                                   # dávková intenzita
    print(f"  ucinek na nador    +{100 * (1 - np.exp(-s.K * inten)):6.2f}")
    print(f"  akutni toxicita    -{s.ALFA / (1 + np.exp(-(d - s.D0) / s.W)):6.2f}")
    print(f"  kumulativni tox.   -{s.BETA * inten**2:6.2f}")
    print(f"  zatez navstevami   -{s.GAMA * 21 / t:6.2f}")
    print(f"  dorust nadoru      -{s.RO * max(0, t - s.T_REF) ** 2:6.2f}")

    print("\nbayesovska optimalizace: 4 startovni body + 8 kroku, akvizice EI")
    beh = s.bayesovska_optimalizace()
    body, hodnoty = beh["body"][-1], beh["hodnoty"][-1]
    for bod, hodnota in zip(body, hodnoty):
        print(f"  d = {bod[0]:5.1f}, T = {bod[1]:4.1f}  ->  zmereno {hodnota:7.2f}"
              f"   (bez sumu {float(s.skore(*bod)):7.2f})")
    nej, dop = body[np.argmax(hodnoty)], beh["doporuceni"]
    print(f"  nejlepsi mereni:   d = {nej[0]:.1f}, T = {nej[1]:.1f}, zmereno {hodnoty.max():.2f}")
    print(f"  doporuceni modelu: d = {dop[0]:.1f}, T = {dop[1]:.1f}, "
          f"skutecne skore {float(s.skore(*dop)):.2f}")

    print(f"\nnahodne hledani a bayesovska optimalizace, prumer z {OPAKOVANI} behu")
    nahoda, bo = _behy()
    print("  vyhodnoceni   nahoda   bayesovska")
    for n in (5, 10, 15, 20, 30):
        print(f"  {n:11d}   {nahoda.mean(0)[n - 1]:6.2f}   {bo.mean(0)[n - 1]:10.2f}")
    for jmeno, pole in (("nahoda", nahoda), ("bayesovska", bo)):
        # po kolika vyhodnoceních běh poprvé dosáhne cíle (31 = nedosáhl)
        kolik = np.where((pole >= CIL).any(1), (pole >= CIL).argmax(1) + 1,
                         POCET_SROVNANI + 1)
        print(f"  skore {CIL:.0f}: {jmeno:10s} median {np.median(kolik):4.1f} vyhodnoceni, "
              f"uspeje {100 * (kolik <= POCET_SROVNANI).mean():.0f} % behu")


if __name__ == "__main__":
    main()
