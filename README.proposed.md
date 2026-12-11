<p align="center">
  <img src="assets/up-logo.png" width="112" alt="Stema e Universitetit të Prishtinës">
</p>

<h2 align="center">Universiteti i Prishtinës “Hasan Prishtina”</h2>

<p align="center">
  <strong>Fakulteti i Inxhinierisë Elektrike dhe Kompjuterike</strong><br>
  Inxhinieri Kompjuterike dhe Softuerike · Master · Semestri III<br>
  Procesimi i gjuhëve natyrale (NLP) · Viti akademik 2026/27
</p>

<h1 align="center">Perceptron-Based Text Classification<br>for Detecting Clickbait Headlines</h1>

<p align="center">
  <strong>Tema 7 · Zbulimi i titujve clickbait me perceptron</strong>
</p>

<p align="center">
  Arton Gërguri · Jon Klinaku<br>
  <strong>Profesor</strong> · Prof. Asst. Dr. Mërgim H. HOTI
</p>

<p align="center">
  <a href="docs/Perceptron-Based%20Text%20Classification%20for%20Detecting%20Clickbait%20Headlines.pdf">Punimi në formatin IEEE</a> ·
  <a href="docs/paper.tex">Burimi LaTeX</a> ·
  <a href="#instalimi-dhe-përdorimi">Instalimi</a> ·
  <a href="#rezultatet-dhe-diskutimi">Rezultatet</a> ·
  <a href="#referencat">Referencat</a>
</p>

## Hyrje

“Nuk do ta besoni çfarë ndodhi më pas” i premton lexuesit një zbulim, por nuk i tregon çfarë ndodhi. Tituj të tillë nxisin klikime duke e lënë lexuesin në pritje të informacionit kryesor. Kjo teknikë njihet si *clickbait*.

**Cilat tipare të tekstit e shtyjnë modelin ta klasifikojë një postim si clickbait?** Për t’iu përgjigjur kësaj pyetjeje, implementuam në NumPy një perceptron me pesha të mesatarizuara (*averaged perceptron*). Për çdo parashikim mund të llogarisim kontributin e secilit prej **32 tipareve leksikore dhe stilistike**.

## Përshkrimi i problemit

Klasifikuesi merr një tekst të shkurtër në anglisht dhe kthen njërën nga dy etiketat, `1` për *clickbait* ose `0` për *jo clickbait*. Vërtetësia e lajmit është jashtë fushës së projektit.

Në korpusin Webis, vlerësuesit kanë gjykuar mënyrën si botuesi e prezanton lajmin në rrjetet sociale. Prandaj modeli merr tekstin e postimit (`postText`), i cili mund të ndryshojë nga titulli i artikullit. [[1]](#ref-1)

Një pyetje ose një numër në fillim mund të shfaqet edhe në një titull informues. Sfida është të mësojmë sa rëndësi ka secili tipar kur shfaqet bashkë me të tjerët.

## Zgjidhja e propozuar

1. **Përpunimi i tekstit.** Normalizojmë karakteret Unicode, apostrofat dhe hapësirat. Fjalët e frazat i kërkojmë në një kopje me shkronja të vogla. Për analizën e stilit ruajmë pikësimin dhe përdorimin origjinal të shkronjave të mëdha.
2. **Nxjerrja e tipareve.** Çdo tekst e paraqesim me 32 vlera numerike. Për shembull, matim nëse teksti fillon me numër, sa herë përdoren përemra si “you” dhe ç’pjesë e fjalëve fillojnë me shkronjë të madhe.
3. **Trajnimi.** Perceptroni llogarit `s = w · x + b`, ku `x` përmban tiparet, `w` peshat dhe `b` është konstanta e modelit. Kur modeli gabon ose rezultati bie në kufirin e vendimit, algoritmi përditëson peshat dhe konstantën. Mesatarizimi gjatë trajnimit zvogëlon ndikimin e përditësimeve të fundit. [[6]](#ref-6) [[7]](#ref-7)
4. **Klasifikimi.** Perceptroni bazë parashikon *clickbait* kur `s > 0`. Te varianti i kalibruar zgjedhim pragun që jep F1 më të lartë në një pjesë të veçantë të të dhënave të trajnimit.

### Si shpjegohet një parashikim?

> 17 Things Only People Who Love Coffee Will Understand

Te **perceptroni bazë**, e llogarisim kontributin e çdo tipari duke shumëzuar vlerën e standardizuar me peshën e mësuar. Për këtë shembull mund ta ndjekim vendimin deri te fjalët e titullit.

| Çfarë vëren modeli | Kontributi në rezultat |
|---|---:|
| Teksti fillon me numrin “17” | +21,92 |
| Përputhja me frazën “things only” | +9,50 |
| Të gjitha fjalët fillojnë me shkronjë të madhe | −9,83 |
| 29 tiparet e tjera së bashku | +6,91 |
| Konstanta e modelit | −13,55 |
| **Rezultati përfundimtar** | **+14,95 → clickbait** |

Numri në fillim dhe fraza e njohur e shtynë rezultatin mbi zero, edhe pse përdorimi i shkronjave të mëdha ndikoi në drejtim të kundërt. [Gjashtë shembujt e analizuar](results/metrics.json) · [Peshat e 32 tipareve](results/feature_weights.csv)

## Të dhënat dhe përgatitja e tyre

Zgjodhëm **Webis-Clickbait-17** sepse ka një ndarje zyrtare për trajnim e testim dhe pesë vlerësime njerëzore për çdo postim. Korpusi përfshin **27 botues lajmesh**. Përdorim etiketën binare `truthClass` që ofrojnë autorët. Të dhënat publikohen me licencën CC BY 4.0. [[1]](#ref-1) [[8]](#ref-8)

| Skedari | Postime | Clickbait | Madhësia në bajtë |
|---|---:|---:|---:|
| [Trajnimi](data/webis17_train.csv) | 19 538 | 4 761 | 2 439 814 |
| [Testimi](data/webis17_test.csv) | 18 979 | 4 515 | 2 360 430 |
| **Gjithsej** | **38 517** | **9 276** | **4 800 244 (4,58 MiB)** |

Dy skedarët CSV kanë **katër atribute** për çdo postim. Identifikuesi `id` lidh postimin me vlerësimin, `text` përmban tekstin, `clickbait` ruan etiketën dhe `postTimestamp` shënon kohën e publikimit. Të 32 tiparet e modelit nxirren vetëm nga `text`. [Burimi, skema dhe konvertimi i të dhënave](data/README.md)

Nga trajnimi hoqëm 54 postime bosh, 737 që përputheshin me tekstet e testit pas normalizimit dhe 288 përsëritje të tjera. Kështu shmangëm përsëritjen e të njëjtit tekst në trajnim dhe testim. Për këtë kontroll përdorëm vetëm tekstet, pa etiketat e testit. Mbetën **18 459 postime për trajnim**, prej të cilave 4 282 ishin *clickbait*. Në test ruajtëm të gjitha 18 979 postimet, përfshirë 66 me tekst bosh.

## Instalimi dhe përdorimi

Skedarët CSV dhe modeli i trajnuar janë pjesë e projektit. Komandat ekzekutohen nga dosja ku ndodhet `main.py`. Për të përdorur modelin në të njëjtin mjedis si në eksperimentet e raportuara, përdorni Python 3.12.10 dhe versionet e bibliotekave të shënuara në raport. [Varësitë](requirements.txt) · [Versionet e sakta të bibliotekave](results/verification.json)

### Instalimi në Windows me PowerShell

```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install -r requirements.txt
```

<details>
<summary>Instalimi në Linux dhe macOS</summary>

```bash
python3 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
```

</details>

### Provë me modelin e ruajtur

A mund ta ndryshojë një pikëçuditje vendimin e modelit? Hapni interpretuesin me komandën `python` dhe ekzekutoni shembullin me **perceptronin e kalibruar**.

```python
import joblib

model = joblib.load("results/perceptron.joblib")
title = "Scientists discover a new species of frog in the Amazon"
texts = [title, title + "!"]

print(model.predict(texts).tolist())                     # [0, 1]
print(model.decision_function(texts).round(3).tolist())  # [-0.329, 0.214]
```

Metoda `decision_function` kthen diferencën mes rezultatit dhe pragut. Shtimi i `!` ndryshon dy tipare, numrin e pikëçuditjeve dhe gjatësinë e tekstit. Për këtë fjali, diferenca kalon nga **−0,329** në **+0,214**, mjaftueshëm për ta ndryshuar klasën.

### Trajnimi dhe vlerësimi

Pas daljes nga interpretuesi me `exit()`, ekzekutoni në terminal komandën për trajnimin e tri modeleve dhe validimin e kryqëzuar me pesë ndarje.

```bash
python main.py
```

Programi ruan metrikat, grafikët dhe modelin e kalibruar te [results/](results/). Për një provë të shpejtë pa validim të kryqëzuar, `python main.py --no-cv --output-dir results-demo` i shkruan rezultatet në një dosje të veçantë.

## Rezultatet dhe diskutimi

Vetëm **23,79%** e postimeve në test janë *clickbait*. Nëse çdo postim do të etiketohej si *jo clickbait*, saktësia do të ishte 76,21%, por do të humbnim të gjitha 4 515 rastet pozitive. Prandaj metrika kryesore është **F1 për klasën clickbait**. Ajo është mesatarja harmonike e dy treguesve, *precision* (sa prej postimeve të sinjalizuara janë vërtet clickbait) dhe *recall* (sa prej rasteve reale arrin të zbulojë modeli).

| Modeli | Saktësia | Precision | Recall | F1 |
|---|---:|---:|---:|---:|
| Gjithmonë *jo clickbait* | 76,21% | 0,0000 | 0,0000 | 0,0000 |
| Perceptroni bazë | **83,40%** | **0,6888** | 0,5515 | 0,6125 |
| Perceptroni i kalibruar | 82,24% | 0,6247 | 0,6352 | 0,6299 |
| Regresioni logjistik me TF-IDF | 81,99% | 0,5966 | **0,7493** | **0,6643** |

**Çfarë ndryshoi mes dy perceptronëve?** Varianti i kalibruar zbuloi 2 868 raste, kundrejt 2 490 të modelit bazë. Pra, varianti i kalibruar identifikoi **378 raste më shumë**, por dha edhe **598 alarme të rreme shtesë**. [Krahasimi i modeleve](results/model_comparison.csv) · [Matrica e konfuzionit](results/figures/confusion_tuned_perceptron.png)

**Sa ndikoi vetëm pragu?** Modelin bazë e trajnuam me 18 459 postime. Te varianti i kalibruar përdorëm `log1p` për të zbutur ndikimin e vlerave të mëdha para standardizimit. Me 14 767 postime mësuam parametrat dhe me 3 692 të tjera zgjodhëm pragun −3,8212. Kur mbajtëm peshat fikse dhe zëvendësuam pragun zero me pragun e zgjedhur, F1 u rrit nga **0,6209 në 0,6299**.

**Pse përfshimë TF-IDF?** TF-IDF u jep më pak peshë termave që shfaqen në shumë postime. E përdorëm me regresion logjistik dhe pesha të balancuara për klasat. Modeli mëson nga 40 000 tipare të nxjerra nga fjalët, çiftet e fjalëve dhe vargjet me 3–5 karaktere. Kështu mund të dallojë edhe shprehje që mungojnë në listat tona.

<details>
<summary>Eksperimentet shtesë me tiparet dhe validimi i kryqëzuar</summary>

Për të gjitha variantet përdorëm të njëjtin perceptron me deri në 30 epoka dhe të njëjtat ndarje, me 11 075 postime për trajnim, 3 692 për kalibrim dhe 3 692 për vlerësim gjatë zhvillimit. Secilit variant ia kalibruam pragun veçmas.

| Tiparet e perceptronit | Numri i tipareve | F1 në zhvillim |
|---|---:|---:|
| Tiparet manuale të standardizuara | 32 | 0,5804 |
| Tiparet manuale me `log1p` dhe standardizim | 32 | 0,5869 |
| I njëjti variant pas heqjes së dy tipareve të frazave | 30 | 0,5785 |
| TF-IDF i fjalëve dhe karaktereve | 40 000 | 0,5492 |
| TF-IDF dhe tiparet manuale me `log1p` | 40 032 | 0,6174 |

Heqja e dy tipareve që matin praninë dhe numrin e frazave e uli F1 me 0,0084. Kombinimi i TF-IDF me tiparet manuale dha rezultatin më të lartë në këtë ndarje të zhvillimit. [Studimi i tipareve](results/representation_study.json)

Në validimin e kryqëzuar me pesë ndarje të trajnimit, F1 mesatare ishte **0,5529** për perceptronin bazë, **0,5831** për atë të kalibruar dhe **0,6317** për regresionin logjistik. Renditja e modeleve ishte e njëjtë si në test, edhe pse rezultatet ishin më të ulëta.

Në një kërkim të veçantë provuam 20 konfigurime. Rezultatin më të lartë në zhvillim (**0,5911 F1**) e dha perceptroni me ndërveprime mes çifteve të tipareve, pesha të balancuara për klasat dhe 10 epoka trajnimi. Përsëritja e të gjithë procesit të përzgjedhjes brenda pesë ndarjeve të jashtme dha F1 mesatare **0,5963**, me devijim standard **0,0084**. [Kërkimi i konfigurimeve](results/optimization_search.json) · [Validimi i ndërthurur](results/nested_validation.json)

</details>

### Sa ndikon stili i shkrimit?

Rishkruam postimet duke e filluar çdo fjalë me shkronjë të madhe. Pa ritrajnim, perceptroni i kalibruar ndryshoi **2 375 parashikime**. F1 ra nga **0,6299 në 0,5140**. Regresioni logjistik dha të njëjtat parashikime, sepse i kthen tekstet në shkronja të vogla para nxjerrjes së tipareve. [Rezultatet sipas ndërhyrjes](results/capitalization_robustness.csv)

<p align="center">
  <img src="results/figures/capitalization_robustness.png" width="680" alt="F1 e tri modeleve për tekstin origjinal dhe dy mënyra të ndryshimit të shkronjave të mëdha">
</p>

### Krahasimi me literaturën

*Clickbait Challenge 2017* vlerësonte kryesisht parashikimin e intensitetit të clickbait-it. Për krahasim përdorim rezultatet binare të tabelës 7 nga Indurthi dhe bashkautorët. Sistemi *pineapplefish* arriti F1 prej 0,6313 dhe rrjeti nervor *zingel* arriti 0,6827. Perceptroni ynë i kalibruar arriti 0,6299. Dallimet në të dhënat hyrëse dhe në procedurat e trajnimit e kufizojnë krahasimin e drejtpërdrejtë. [[2]](#ref-2) [[3]](#ref-3) [[4]](#ref-4) [[5]](#ref-5)

## Organizimi i kodit

<details>
<summary>Modulet kryesore dhe përgjegjësitë e tyre</summary>

| Komponenti | Përgjegjësia |
|---|---|
| [main.py](main.py) | Drejton trajnimin, vlerësimin dhe ruajtjen e rezultateve. |
| [data_loader.py](src/data_loader.py) · [preprocessing.py](src/preprocessing.py) | Lexojnë skedarët, kontrollojnë etiketat dhe normalizojnë tekstet. |
| [features.py](src/features.py) · [perceptron.py](src/perceptron.py) | Nxjerrin tiparet dhe zbatojnë rregullin e mësimit të perceptronit. |
| [models.py](src/models.py) · [threshold.py](src/threshold.py) | Përcaktojnë tri modelet dhe procedurën e kalibrimit. |
| [evaluate.py](src/evaluate.py) · [interpret.py](src/interpret.py) | Llogarisin metrikat dhe shpjegojnë kontributin e tipareve. |
| [experiments.py](src/experiments.py) · [research.py](src/research.py) | Kryejnë validimin, provat e stilit dhe krahasimin e konfigurimeve. |

</details>

## Efikasiteti dhe performanca

Për `n` shembuj me `d` tipare të dendura, një epokë trajnimi kushton `O(n · d)` dhe një parashikim `O(d)` pas nxjerrjes së tipareve. Perceptroni grumbullon shumat për mesatarizim gjatë trajnimit, duke shmangur ruajtjen e çdo versioni të peshave.

Matrica me 18 459 rreshta dhe 32 tipare në `float64` zë **4,51 MiB**. Për TF-IDF përdorim matrica të rralla (*sparse*) që ruajnë vlerat jozero dhe pozicionet e tyre.

Trajnimi zgjati **4,126 s** për perceptronin bazë, **3,528 s** për të kalibruarin dhe **3,375 s** për regresionin logjistik. Këto matje nga një ekzekutim përfshijnë nxjerrjen e tipareve dhe kalibrimin kur aplikohet, pa kohën e validimit të kryqëzuar. Një optimizim i mundshëm është ripërdorimi i 32 tipareve të papërpunuara mes dy perceptronëve, me standardizim të veçantë brenda çdo ndarjeje. [Metrikat e ekzekutimit](results/metrics.json)

## Testimi dhe verifikimi

```bash
python -m pytest -q
```

Në verifikimin e dokumentuar kaluan **238 teste të automatizuara**. Testet krahasojnë peshat me llogaritje të bëra me dorë, kontrollojnë tekste bosh, etiketa të pavlefshme dhe postime të përsëritura, si dhe verifikojnë ndarjen mes trajnimit dhe kalibrimit. Në një provë të veçantë e çaktivizuam mesatarizimin në memorie dhe konfirmuam se testet numerike e zbuluan gabimin. [Testet](tests/) · [Raporti i verifikimit](results/verification.json)

<details>
<summary>Riprodhimi i eksperimenteve dhe verifikimi i modelit të ruajtur</summary>

```bash
python scripts/run_research.py
python main.py
python scripts/verify_results.py
```

Komandat rifreskojnë rezultatet në `results/`. Ekzekutimi i plotë përdor vlerën fillestare `seed = 42` dhe pesë ndarje për validim. Verifikuesi kontrollon versionet e bibliotekave, gjurmët SHA-256 të kodit dhe të të dhënave, si dhe përputhjen e metrikave të modelit të ruajtur me raportin. [Metodologjia](docs/methodology.md) · [Gjenerimi i punimit PDF](docs/README.md) · [Kriteret e lëndës](docs/submission.md)

</details>

## Kufizimet

Rezultatet janë eksploruese, sepse gjatë zhvillimit të hershëm i kishim parë rezultatet e testit zyrtar. Pastrimi ndryshoi edhe përbërjen fillestare të trajnimit. Kemi publikuar listën e frazave, por mënyra si u përpilua fillimisht mbetet e padokumentuar. [Listat e përdorura](results/feature_provenance.json)

Korpusi përmban postime historike në anglisht. Fotografitë shoqëruese mund të kenë ndikuar te vlerësuesit, ndërsa modelet tona përdorin vetëm tekstin.

## Përfundime

Perceptroni i kalibruar identifikoi **63,52% të rasteve clickbait** në test. Regresioni logjistik arriti F1 më të lartë (**0,6643**). Me 32 tiparet e perceptronit mundëm të shpjegojmë sa ndikuan formulimi dhe stili në secilin vendim.

Te shembulli për kafenë, përdorimi i shkronjave të mëdha e uli rezultatin e modelit bazë. Kur çdo fjalë nisi me shkronjë të madhe në të gjitha postimet e testit, F1 ra për të dy perceptronët. Kjo ndjeshmëri ndaj stilit të shkrimit e bën të rëndësishëm një test të pavarur me postime të reja, pasi të jenë përcaktuar tiparet, peshat dhe pragu.

## Referencat

Numrat e citimeve ndjekin renditjen e [punimit në formatin IEEE](docs/Perceptron-Based%20Text%20Classification%20for%20Detecting%20Clickbait%20Headlines.pdf).

<a name="ref-1"></a>**[1]** M. Potthast *et al.*, “Crowdsourcing a Large Corpus of Clickbait on Twitter,” në *Proc. 27th Int. Conf. Computational Linguistics*, 2018, f. 1498–1507. [ACL Anthology](https://aclanthology.org/C18-1127/)

<a name="ref-2"></a>**[2]** Webis, “Clickbait Challenge 2017: Shared Task,” 2017. [Përshkrimi i detyrës](https://webis.de/events/clickbait-challenge/shared-task.html)

<a name="ref-3"></a>**[3]** Y. Zhou, “Clickbait Detection in Tweets Using Self-attentive Network,” 2017. [arXiv:1710.05364](https://arxiv.org/abs/1710.05364)

<a name="ref-4"></a>**[4]** M. Glenski, E. Ayton, D. Arendt dhe S. Volkova, “Fishing for Clickbaits in Social Images and Texts with Linguistically-Infused Neural Network Models,” 2017. [arXiv:1710.06390](https://arxiv.org/abs/1710.06390)

<a name="ref-5"></a>**[5]** V. Indurthi, B. Syed, M. Gupta dhe V. Varma, “Predicting Clickbait Strength in Online Social Media,” në *Proc. 28th Int. Conf. Computational Linguistics*, 2020, f. 4835–4846. [ACL Anthology, tabela 7](https://aclanthology.org/2020.coling-main.425.pdf#page=9)

<a name="ref-6"></a>**[6]** Y. Freund dhe R. E. Schapire, “Large Margin Classification Using the Perceptron Algorithm,” *Machine Learning*, vëll. 37, f. 277–296, 1999. [DOI](https://doi.org/10.1023/A:1007662407062)

<a name="ref-7"></a>**[7]** H. Daumé III, *Practical Structured Learning Techniques for Natural Language Processing*, disertacion doktorate, University of Southern California, 2006. [PDF](https://users.umiacs.umd.edu/~hal3/docs/daume06thesis.pdf)

<a name="ref-8"></a>**[8]** M. Potthast *et al.*, “Webis Clickbait Corpus 2017 (Webis-Clickbait-17),” Zenodo, 2018. [Të dhënat dhe licenca](https://zenodo.org/records/5530410)
