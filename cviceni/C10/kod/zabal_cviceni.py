"""Slozi studentskou stranku desateho cviceni do jednoho samostatneho HTML.

Zaklad je klikaci hra (reporty/hra.html). Styl z prvniho cviceni se vlozi
dovnitr, pasaze <!-- vyucujici --> ... <!-- /vyucujici --> se vyhodi a za
uvod se prida prubeh hodiny s odkazy na notebooky a simulator tiskarny.

    uv run python cviceni/C10/kod/zabal_cviceni.py
        cviceni/C10/cviceni10-pro-studenty.html
"""

import re
from pathlib import Path

KOREN = Path(__file__).resolve().parents[1]
HRA = KOREN / "reporty" / "hra.html"
STYL = KOREN.parent / "C1" / "reporty" / "styl.css"
VYSTUP = KOREN / "cviceni10-pro-studenty.html"
COLAB = "https://colab.research.google.com/github/tomasvicar/OMM-public/blob/master/cviceni/C10/notebooks/"

PRUBEH = f"""<h2>Průběh cvičení</h2>
<ol class="scenar">
<li><b>Hra níže:</b> ty jsi akviziční funkce. Vyber, kde měřit, a porovnej se s algoritmem.</li>
<li><b>Notebook o principu:</b> gaussovský proces, horní mez (UCB) a TPE na pár řádcích.
<a href="{COLAB}princip.ipynb">Otevřít v Colabu</a></li>
<li><b>Tiskárna, která se nedá derivovat:</b> nejdřív pět tisků od oka v
<a href="C10-tisk.html">simulátoru 3D tiskárny</a>, pak totéž nechá ladit Optuna.
<a href="{COLAB}tisk.ipynb">Otevřít notebook v Colabu</a></li>
</ol>
<p>Podklady: <a href="../prednasky/L10.html">přednáška 10</a> ·
<a href="../podcasts/week-10.html">podcast ke cvičení</a></p>
"""


def main() -> None:
    text = HRA.read_text(encoding="utf-8")
    text = re.sub(r"<!-- vyucujici -->.*?<!-- /vyucujici -->\n?", "", text, flags=re.S)
    text = text.replace('<link rel="stylesheet" href="../../C1/reporty/styl.css">',
                        "<style>\n" + STYL.read_text(encoding="utf-8") + "</style>")
    text = text.replace("<title>Cvičení 10: Ty jsi akviziční funkce</title>",
                        "<title>Cvičení 10: Bayesovská optimalizace</title>")
    text = text.replace("<h2>Co dělat</h2>", PRUBEH + "\n<h2>Hra: co dělat</h2>", 1)
    if "<!-- vyucujici" in text or 'class="pro-vyucujiciho' in text or "../../" in text:
        raise SystemExit("ve strance zustal ucitelsky blok nebo relativni odkaz")
    VYSTUP.write_text(text, encoding="utf-8")
    print(VYSTUP)


if __name__ == "__main__":
    main()
