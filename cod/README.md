# Clasificarea celulelor din sânge (BloodMNIST)

```
python3.12 -m venv .venv && .venv/bin/pip install -r requirements.txt
.venv/bin/python experimente.py --lista              # toate cele 61 de rulări
.venv/bin/python experimente.py se64_w16_b4 0        # o rulare: configurație, sămânță
.venv/bin/python experimente.py --lista | xargs -L 1 .venv/bin/python experimente.py   # tot (câteva ore)
.venv/bin/python figuri.py                           # figurile și tabelele, în ../lucrare/generat/
.venv/bin/python figuri.py --duplicate               # imaginile identice între seturi
```

Datele se descarcă automat. O rulare care are deja `rezultate/<nume>_s<sămânță>.json` nu se repetă.
Arhiva conține numai modelul ales (`se64_w16_b4.keras`). `figuri.py` folosește latența și testul pe imagini
rotite deja salvate în `rezultate/`; `--latenta` le cere pe toate modelele antrenate local.
