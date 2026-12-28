# ModernOCR (`ocr_strata_trainer`)

> [!NOTE]
> **Status: Aktiv prototype under utvikling (Work in Progress).**
> Prosjektet er fortsatt i en eksperimentell fase og er **ikke perfekt eller produksjonsklart**. Modellen (`8,02M` parametre, `6×96` 2D-visuelt rutenett + `ModelEMA`) er trent lokalt på én enkelt bærbar GPU (RTX 4060) utelukkende på syntetisk stratifiserte data og lukket self-feedback-trening. Resultatene under viser et stort løft (**93,30 % Exact Match** og **0,73 % CER** på tvers av alle 1 080 strata), men det gjenstår arbeid på sterkt uskarpe/komprimerte skjermbilder, store `3×3`-matriser, nakne tallceller i små tabeller, skjeve dokumenter og ekte skannede data (se [Kjente begrensninger og videre arbeid](#kjente-begrensninger-og-videre-arbeid)).

Python 3-prosjekt for **stratifisert opptrening og evaluering av en egenutviklet 2D OCR-modell** (`2D ResNet-CNN` + `2D Sinusoidal PE` + `Transformer Encoder-Decoder` med `ModelEMA`) med støtte for ren norsk/engelsk tekst, blandet tekst + matematikk + alle 55 greske symboler, 2D-matematikk (flerintegraler, lukkede sirkelintegraler, vektoranalyse, funksjonsmatriser), **ASCII-tabeller**, **ASCII-ruter** (innrammede bokser, kodekort og avkrysningsruter `[ ]`/`[x]`), **web copy-paste-ikoner (`[COPY]`)**, nummererte/unummererte lister og et lokalt Windows Tkinter-GUI for direkte skjermbildetesting (`Ctrl+V`).

---

## Foreløpige resultater (Iterasjon 7 — `6×96` 8,02M + EMA + ASCII-tabeller/ruter + `[COPY]` + Blandet Matte/Gresk/Tekst)

### 1. Hold-out testsett (3 640 usette testbilder over alle 1 080 strata)

Testsettet er strengt isolert med **0 % innholdslekkasje** på tekst, matematikk og sammensatte greske uttrykk (SHA-256 hash-partisjonert 70 / 15 / 15 splitt, verifisert i `audit_stratification`), og inkluderer alle 10 skrifttyper, 5 skriftstørrelser (`14–38 px`), alle 8 stilkombinasjoner (`fet`, `kursiv`, `understrek`), alle 55 greske symboler, 7 matematiske underkategorier, 24 varianter blandet tekst+matte+gresk, avkrysningsruter `[ ]`/`[x]` og 6 web-varianter av `[COPY]`-ikonet.

| Metrikk (Hold-out Test) | Iter 1 (`6×48`) | Iter 3 (`4×96`+SF) | Iter 5 (`4×96`, 1 080 strata) | Iter 6 (`6×96` 8,02M+EMA) | Iter 7 (`6×96` 8,02M+EMA+Fokus-SF, 25 360 bilder) | 95 % Bootstrap KI (Iter 7) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| **Exact Match (alle strata)** | 68,27 % | 76,19 % | 80,46 % | 90,74 % | **93,30 %** | `[92,47 %, 94,09 %]` |
| **CER (Character Error Rate)** | 3,64 % | 2,60 % | 1,99 % | 1,06 % | **0,73 %** | `[0,59 %, 0,91 %]` |
| **TER (Token Error Rate)** | 4,33 % | 2,91 % | 2,35 % | 1,23 % | **0,86 %** | `[0,70 %, 1,07 %]` |
| **Normalisert Edit Similarity** | 95,21 % | 96,73 % | 97,20 % | 98,60 % | **99,08 %** | — |
| **Hjelpehoder (Domene / Fet / Kursiv / Understrek)** | 99,2 / 95,8 / 94,2 / 99,9 % | 99,3 / 97,0 / 96,2 / 99,9 % | 99,5 / 97,7 / 95,2 / 99,9 % | 99,4 / 97,4 / 95,1 / 99,9 % | **99,6 / 98,4 / 96,0 / 99,8 %** | — |

#### Resultater per domene og underkategori (3 640 testbilder — Iterasjon 7)

| Kategori | Antall | CER | TER | Exact Match | Edit Similarity |
| :--- | :---: | :---: | :---: | :---: | :---: |
| **Gresk** (alle 55 symboler × 10 fonter × 5 str × 8 stiler) | 1 200 | **0,41 %** | **0,41 %** | **97,67 %** | 99,43 % |
| **Tekst** (ren tekst + 24 varianter blandet matte/gresk + `[ ]`/`[x]` + `[COPY]`) | 1 600 | **0,71 %** | **0,74 %** | **91,50 %** | 99,05 % |
| **Matematikk (samlet — 7 kategorier)** | 840 | **0,85 %** | **1,24 %** | **90,48 %** | 98,65 % |
| └ Integral (`\int`, navngitte `I = \int_{a}^{b} A(t) dt`, `\oint`) | 120 | **0,03 %** | **0,04 %** | **99,17 %** | 99,96 % |
| └ Vektor (`\vec`, `\overrightarrow`, `\hat`, `\nabla`) | 120 | **0,07 %** | **0,14 %** | **98,33 %** | 99,76 % |
| └ Flerintegraler (`\iint`, `\iiint`, `\iiiint`, `\idotsint`, `\oiint`, `\oiiint`) | 120 | **0,11 %** | **0,16 %** | **96,67 %** | 99,83 % |
| └ Vektoranalyse (`vector_calculus`: Stokes, Gauss, Green, grad/div/curl/rot, Laplace, Maxwell) | 120 | **0,30 %** | **0,32 %** | **96,67 %** | 99,29 % |
| └ Brøk (`\frac`, deriverte, partiellderiverte) | 120 | **0,54 %** | **0,82 %** | **90,83 %** | 99,08 % |
| └ Operatorer og relasjoner (`\sum`, `\prod`, `\lim`, `\sqrt`, mengdelære) | 120 | **1,82 %** | **1,85 %** | **82,50 %** | 97,03 % |
| └ Matrise (`2×2` inkl. funksjonsmatriser, `3×3`, `2×3`) | 120 | **2,25 %** | **4,10 %** | **69,17 %** | 95,61 % |

#### Resultater per skriftstørrelse (på tvers av alle domener og 8 stiler — Iterasjon 7)

| Skriftstørrelse | Antall | CER | TER | Exact Match |
| :---: | :---: | :---: | :---: | :---: |
| `14 px` | 728 | **1,56 %** | **1,90 %** | **84,89 %** |
| `18 px` | 728 | **0,62 %** | **0,72 %** | **93,27 %** |
| **`24 px`** *(toppunkt)* | 728 | **0,52 %** | **0,64 %** | **97,25 %** |
| `30 px` | 728 | **0,50 %** | **0,54 %** | **95,88 %** |
| `38 px` | 728 | **0,49 %** | **0,55 %** | **95,19 %** |

#### Nytt i Iterasjon 7
- **Tabeller → ASCII-tabeller (`layout.py`, `trainer.py`, `gui.py`):** Automatisk deteksjon av rutenett-tabeller (inkl. lysegrå web-linjer), horisontal-linje/Markdown-tabeller og 1-linjes overskriftstabeller, med celle-for-celle OCR og formatering til ren ASCII-tabell (`+---+---+`, `+===+===+`, `| ... |`).
- **Ruter → ASCII-ruter & avkrysningsruter (`layout.py`, `math_renderer.py`, `corpus.py`):** Gjenkjenner både innrammede 4-kantede ruter (inkl. avrundede web-hjørner og interne kodeboks-skillestreker) og skyggelagte kode-/infokort → pakket i ren ASCII-rute (`+---+` / `| ... |`), samt innebygde firkantede avkrysningsruter (`☐`, `☑`, `☒`, fylt avkryssing) → ren ASCII `[ ]` / `[x]`.
- **Web Copy-Paste-ikon (`[COPY]`):** Nytt atomisk token `[COPY]` + vektorrendrer `CopyIcon` trent på 6 ekte web-stiler (Lucide/ChatGPT/Gemini overlappende ark, GitHub/Material/VS Code, StackOverflow/MDN med tekstlinjer, Bootstrap/Heroicons utklippstavle, med/uten knapperamme og dempede gråtoner).
- **Sterkere blandet tekst + matematikk + gresk & ren tekst:** +260 nye norske/engelske ord (prosa, STEM, tabellceller, enheter, desimalkomma, datoer, kodenavn), 24 varianter blandet tekst + inline KaTeX-matematikk + gresk (vinkler, sub-/superskript, brøker, røtter, vektorer, integraler, mengdelære), +40 % flere teksteksempler i datasettet (`25 360` bilder) — **Tekst Exact Match hoppet fra 86,58 % → 91,50 % (`0,71 %` CER, over halvert tekstfeilrate!)**.
- **GUI oppdatert for ASCII-format:** Horisontal rulling (`wrap=NONE`) i `Consolas` for perfekt kolonnejustering av ASCII-tabeller og -ruter, samt fargekodet layout-overlegg (lilla `TABELL`, oransje `RUTE`, grønn `M`-matte, blå tekst).

![Trenings- og valideringskurver](reports/training_curves.png)

![Lukket self-feedback-trening (4 målrettede runder, 11 200 prober)](reports/self_feedback_curves.png)

![Stratifisert testytelse over 1 080 strata](reports/test_strata_performance.png)

### 2. Foreløpige stikkprøver på ekte Windows-skjermbilder, tabeller, ruter, ikoner og vektoranalyse

Testet direkte med `infer_document_image(..., beam_size=4)` / `infer_pil_image(..., beam_size=4)` uten etterprosessering eller ekstern språkmodell:

- **Norsk prosatekst (9 linjer, 640 tegn, dobbeltkonsonanter og tankestrek `–`):** **9 av 9 linjer 100 % eksakt (0,00 % CER)**.
- **Matriseoppgave med nummererte lister og inline KaTeX (`1.`, `2.`, `3.`, 3 matriser, `A \cdot B`, `\det(A)`, `A^{-1}`, `λ`, `tilhørende`):** **10 av 10 linjer 100 % eksakt (0,00 % CER)**.
- **Skarpt integral-skjermbilde (6 linjer inkl. `Si ifra` og `\int (3x^{2} - 4x + 5) dx`):** **6 av 6 linjer 100 % eksakt (0,00 % CER)**.
- **Uskarpt/nedskalert integral-skjermbilde m/ mørk kant:** Vinduskant strippet automatisk, formel og midtlinjer eksakte (få enkeltbokstavfeil på de mest uskarpe linjene).
- **16 vektoranalyse- og flerintegral-formler** (`\iiint`, `\iiiint`, `\idotsint`, `\oint`, `\oiint`, `\oiiint`, Stokes ×2, Gauss, Green, `grad`, `curl`, `div`, Laplace, Maxwell): **16 av 16 (100,0 %) eksakt**.
- **Web copy-paste-ikoner (`[COPY]` — 6 SVG-stiler, knapperammer, etiketter `Kopier`, `python [COPY]`, `λ = 532 [COPY]`):** **11 av 11 (100,0 %) eksakt**.
- **Avkrysningsruter (`[ ]` / `[x]` — 5 stiler inkl. fylt hake og kryss, med tekst og gresk):** **7 av 7 (100,0 %) eksakt**.
- **Blandet tekst + matematikk + gresk (`vinkelen θ = 45°`, `punktet x_{0} = π`, `funksjon e^{-λt} for`, `der \frac{dy}{dx}`, `feltet \vec{F} langs C`, `for alle x ∈ R`):** **6 av 6 (100,0 %) eksakt**.
- **ASCII-tabeller & ASCII-ruter:** Rutenett-tabeller, horisontal-linje Markdown-tabeller, innrammede ruter og skyggelagte web-kodekort (inkl. `python [COPY]`) detekteres og formateres til rene ASCII-tabeller og -ruter (med 0 falske positiver på de 4 ekte skjermbildene).

Fullstendige tall og rådata per stratum ligger i [reports/test_evaluation_summary.json](reports/test_evaluation_summary.json), [reports/test_per_stratum_metrics.csv](reports/test_per_stratum_metrics.csv), [reports/self_feedback_history.json](reports/self_feedback_history.json) og [reports/training_history.json](reports/training_history.json).

---

## Kjente begrensninger og videre arbeid

Siden dette fortsatt er **arbeid under utvikling**, har løsningen flere tydelige begrensninger:

- **Store 2D-matriser:** `matrix` (`69,2 % EM`, `2,25 % CER`) — særlig tette `3×3`-matriser i liten skrift (`14 px`) — har fortsatt forbedringspotensial.
- **Korte nakne tall/desimaler i tabellceller:** Enkelte helt nakne tallceller uten enhet (`532`, `0.5`, `45°`) kan av og til få feil siffer eller legge til `%` fra treningsmønstre med enhet; videre trening på korte isolerte tall/desimalceller vil gjøre tabellceller enda skarpere.
- **Sterkt komprimerte/uskarpe skjermbilder og `14 px`:** `14 px` er oppe i `84,9 % EM` (`1,56 % CER`), men sterkt komprimerte/nedskalerte skjermbilder får fortsatt enkeltbokstavfeil.
- **Ingen språkmodell eller etterkorreksjon:** Dekoderen leser rent tegn-for-tegn uten ordbok/LM.
- **Avansert layout og ekte skanninger:** `layout.py` håndterer én-kolonnes dokumenter, avsnitt, lister, sentrerte matteformler, rutenett-/horisontallinje-tabeller og ruter/kort, men ikke sammenslåtte tabellceller (`colspan`/`rowspan`), flerkolonnes avissider, skjeve fotoskanninger eller håndskrift.

---

## Hva som er implementert så langt

- **10 utbredte fri-lisens skrifttyper** (hver med 4 ekte statiske `Regular`, `Bold`, `Italic`, `BoldItalic` TTF-filer, se [fonts/LICENSES.md](fonts/LICENSES.md)):
  1. **Roboto** (*SIL OFL 1.1*)
  2. **Open Sans** (*SIL OFL 1.1*)
  3. **Noto Sans** (*SIL OFL 1.1*)
  4. **Noto Serif** (*SIL OFL 1.1*)
  5. **DejaVu Sans** (*Bitstream Vera / DejaVu Free License*)
  6. **Inter** (*SIL OFL 1.1*)
  7. **Lato** (*SIL OFL 1.1*)
  8. **Ubuntu** (*Ubuntu Font Licence 1.0*)
  9. **DejaVu Serif** (*Bitstream Vera / DejaVu Free License*)
  10. **STIX General** (*SIL OFL 1.1*)
  - Pluss **KaTeX Computer Modern** (`KaTeX_Main`, `KaTeX_Math-Italic`, `KaTeX_Size2`, *SIL OFL 1.1*) og `fontTools`-verifisert glyf-fallback (**0 manglende bokser / tofu**).
- **Alle $2^3 = 8$ kombinasjoner av fet, kursiv og understrek** på tvers av 5 skriftstørrelser (`14, 18, 24, 30, 38 px`).
- **Alle 55 greske symboler** (24 store `Α–Ω`, 25 små inkl. slutt-sigma `α–ω, ς`, samt 6 matematiske varianter `ϵ, ϑ, ϕ, ϖ, ϱ, ϰ`) på tvers av fonter, størrelser og alle 8 stiler.
- **7 kategorier 2D-matematikk** (enkelt-/kurveintegral `\int`/`\oint`, flerintegraler `\iint`/`\iiint`/`\iiiint`/`\idotsint` + lukkede sirkelintegraler `\oiint`/`\oiiint`, vektoranalyse [Stokes, Gauss, Green, gradient, divergens, curl/rot, Laplace, Maxwell, Jacobi], matriser inkl. funksjonsmatriser, vektorer, brøker og operatorer/relasjoner).
- **Web UI-symboler & avkrysningsruter:** 6 vektor-stiler for web copy-paste-ikoner (`[COPY]`) og 5 stiler for firkantede avkrysningsruter (`[ ]` / `[x]`).
- **2D ResNet-CNN (`6×96`, `stride_h=16, stride_w=4`, 8,02M parametre) + Transformer Encoder-Decoder (3E/4D, `ff=1024`) + `ModelEMA`** med hjelpehoder for domene, skrifttype og stil (`fet`, `kursiv`, `understrek`).
- **Dokument-, tabell- & rute-segmentering (`layout.py`)** med fjerning av vindusrammer, tabell-til-ASCII-tabell, rute/kort-til-ASCII-rute, linje-/avsnittsdeteksjon, tab-/listesplitting, balansert DP-ordoppdeling og sentrert matteformel-deteksjon.
- **Windows Tkinter Test-GUI (`run_gui.py` / `start_ocr_gui.bat`)** med direkte `Ctrl+V`-innliming fra utklippstavlen (`Win+Shift+S`), horisontal rulling i `Consolas` for ASCII-tabeller/-ruter, mørk-modus auto-invertering, fargekodet layout-overlegg og beam search.

![10 frie skrifttyper × 8 stilkombinasjoner](reports/font_style_matrix.png)

![Alle 55 greske symboler og 2D matematiske uttrykk](reports/greek_and_math_showcase.png)

---

## Stratifisert treningsmetodikk (1 080 fine strata)

Datasettet bygges med streng **~70 % treningsdata / ~15 % verifiseringsdata (validering) / ~15 % testdata** innenfor hvert eneste stratum:

| Domene | Stratum-definisjon | Antall strata |
| :--- | :--- | :---: |
| **Tekst (ren + blandet matte/gresk + `[ ]`/`[x]` + `[COPY]`)** | `text\|<font>\|sz<størrelse>\|b<0/1>_i<0/1>_u<0/1>` | $10 \times 5 \times 8 = 400$ |
| **Greske symboler** | `greek\|<font>\|sz<størrelse>\|b<0/1>_i<0/1>_u<0/1>` | $10 \times 5 \times 8 = 400$ |
| **Matematikk** | `math\|<underkategori>\|sz<størrelse>\|b<0/1>_i<0/1>_u<0/1>` | $7 \times 5 \times 8 = 280$ |
| **Totalt** | Alle 10 fonter, 5 størrelser, 8 stiler, gresk og 2D-matte | **1 080 strata** |

- **Zero leakage:** Tekst-, matte- og sammensatte greske uttrykk partisjoneres deterministisk via SHA-256 hash-bøtter (70/15/15) og revideres automatisk i `audit_stratification()`.
- **Treningsisolert preprosessering:** Tokeniserer-vokabular (`OCRTokenizer.fit`) og pikselnormalisering beregnes utelukkende på treningssplitten.
- **Trenings-eksklusiv augmentering:** Størrelsesbevisst rotasjon, posisjonsjitter, ClearType-gamma, belysningsgradient, sensornøy og nedskalerings-uskarphet legges kun på treningsdata; validering og test rendres rent og deterministisk.
- **`StratifiedBatchSampler` + adaptiv re-vekting + EM+TER Self-Feedback + `ModelEMA`:** Hver mini-batch balanserer alle domener og strata, kombinert med lukket self-feedback-trening som automatisk miner vanskelige prober på feilende strata.

---

## Installasjon og kjøring

> **Merk:** Genererte treningsbilder (`data/`), nedlastede `.ttf`-filer (`fonts/*/*.ttf`) og trente modellvekter (`checkpoints/*.pt`) er utelatt fra Git for å holde repoet lett. Alt reproduseres lokalt med kommandoene under.

```powershell
# 1. Opprett virtuelt miljø og installer prosjektet (for NVIDIA CUDA GPU, installer CUDA-utgaven av PyTorch først)
python -m venv .venv
.\.venv\Scripts\pip.exe install -e .
# Valgfritt for NVIDIA CUDA GPU (f.eks. cu128):
# .\.venv\Scripts\pip.exe install torch --index-url https://download.pytorch.org/whl/cu128

# 2. Last ned alle 10 fri-lisens skrifttyper + KaTeX Computer Modern
.\.venv\Scripts\python.exe -m ocr_strata.cli download-fonts

# 3. Generer stratifisert datasett (25 360 bilder over 1 080 strata) og revider 0 lekkasje
.\.venv\Scripts\python.exe -m ocr_strata.cli generate --samples-per-stratum 20 --samples-per-text-stratum 28 --samples-per-math-stratum 22 --seed 42
.\.venv\Scripts\python.exe -m ocr_strata.cli inspect-strata

# 4. Tren 6x96-modellen (8,02M + EMA), kjør målrettet self-feedback og evaluer på hold-out testsett
.\.venv\Scripts\python.exe -m ocr_strata.cli train --epochs 35 --batch-size 64 --lr 9e-4
.\.venv\Scripts\python.exe -m ocr_strata.cli self-feedback --rounds 4 --probes-per-round 2800 --epochs-per-round 2 --lr 1.5e-4
.\.venv\Scripts\python.exe -m ocr_strata.cli evaluate --split test --batch-size 64 --bootstrap 300

# Eller kjør hele pipelinen i ett steg:
.\.venv\Scripts\python.exe -m ocr_strata.cli run-all --samples-per-stratum 20 --epochs 35

# 5. Kjør OCR på et bilde eller start Windows Tkinter Test-GUI (Win+Shift+S -> Ctrl+V)
.\.venv\Scripts\python.exe -m ocr_strata.cli infer --image skjermbilde.png --beam-size 4 --document
.\.venv\Scripts\python.exe -m ocr_strata.cli gui
# eller kjør: .\.venv\Scripts\python.exe run_gui.py

# 6. Kjør hele testsuiten (32 enhetstester)
.\.venv\Scripts\pytest.exe -v
```

---

## Prosjektstruktur

```text
modernOCR/
├── fonts/
│   └── LICENSES.md            # Lisensoversikt for alle 10 frie fonter + KaTeX (TTF lastes ned via CLI)
├── reports/                   # Evalueringsrapporter, treningshistorikk, per-stratum CSV og grafer
├── scripts/
│   └── download_fonts.py      # Reproduserbar nedlasting og fontTools glyf-revisjon
├── src/ocr_strata/
│   ├── config.py              # 10 fonter + KaTeX, 8 stiler, 5 størrelser, 1 080 strata, modellkonfig (6×96)
│   ├── symbols.py             # Latin+norsk, alle 55 greske, mattesymboler, LaTeX-tokens & [COPY]
│   ├── fonts.py               # FontManager med cmap-verifisert fallback + KaTeX-kursiv (0 manglende glyfer)
│   ├── math_renderer.py       # 2D Math AST + CopyIcon (6 stiler) + Checkbox (5 stiler) + Pillow-rendrer
│   ├── renderer.py            # Lerret-komposisjon og størrelsesbevisst trenings-eksklusiv OCR-augmentering
│   ├── corpus.py              # Hash-partisjonerte generatorer for tekst, blandet matte/gresk, [ ]/[x], [COPY], gresk og 2D-matte
│   ├── layout.py              # 2D dokumentsegmentering (ASCII-tabell, ASCII-rute/kort, linjer, lister, sentrert matte)
│   ├── strata.py              # Stratifisert datasettbygger, lekkasjerevisor og StratifiedBatchSampler
│   ├── tokenizer.py           # Atomær tekst/gresk/LaTeX/[COPY]-tokeniserer (tilpasset kun på treningsdata)
│   ├── dataset.py             # PyTorch Dataset med RAM-caching og trenings-eksklusiv normalisering
│   ├── model.py               # 2D ResNet-CNN (6×96) + 2D PE + Transformer (3E/4D, 8,02M) + ModelEMA
│   ├── metrics.py             # CER, TER, Exact Match, 95 % bootstrap CI, forvirringsmatrise, per-stratum CSV
│   ├── trainer.py             # Treningssløyfe (CUDA bfloat16 AMP, ModelEMA, beam search, tabell/rute/dokument-OCR)
│   ├── self_feedback.py       # Lukket EM+TER-fokusert self-feedback-trening med ModelEMA
│   ├── visualize.py           # Font/stil-matrise, gresk/matte-galleri, trenings- & self-feedback-kurver
│   ├── gui.py                 # Windows Tkinter OCR Test-GUI med Ctrl+V, horisontal ASCII-visning og layout-overlegg
│   └── cli.py                 # CLI (download-fonts, generate, inspect-strata, train, self-feedback, evaluate, infer, gui)
├── tests/                     # 32 pytest-tester inkl. ASCII-tabeller, ASCII-ruter, [ ]/[x], [COPY] og null-lekkasje
├── run_gui.py                 # Hurtigstarter for Tkinter-GUI
├── start_ocr_gui.bat          # Windows dobbeltklikk-starter for GUI
├── pyproject.toml
└── requirements.txt
```
