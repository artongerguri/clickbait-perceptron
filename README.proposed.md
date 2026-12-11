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
  Arton Gërguri · Jon Klinaku<br>
  <strong>Profesor</strong> · Prof. Asst. Dr. Mërgim H. HOTI<br>
  <strong>Asistent</strong> · Mr. sc. Blend Berisha
</p>

## Hyrje

> *Scientists discover a new species of frog in the Amazon*
>
> *You won't believe what scientists discovered in the Amazon*

Këta dy tituj mund të prezantojnë të njëjtin lajm. I pari tregon çfarë zbuluan shkencëtarët. I dyti i drejtohet lexuesit dhe e lë të pathënë pikërisht këtë hollësi. Kështu krijon një hendek mes asaj që lexuesi di dhe asaj që pret të mësojë pasi të klikojë. Klasifikuesi ynë i kalibruar e vlerëson shembullin e parë si *jo clickbait* dhe të dytin si *clickbait*.

**Cilat tipare gjuhësore e shpjegojnë këtë vendim dhe sa të besueshme janë ato për zbulimin e clickbait-it në mijëra postime?**

Për t’iu përgjigjur kësaj pyetjeje, implementuam në NumPy një perceptron me pesha të mesatarizuara (*averaged perceptron*). Çdo postim e paraqitëm përmes **32 tipareve leksikore dhe stilistike**. E vlerësuam modelin me të dhënat e Webis-Clickbait-17, e krahasuam me një klasifikues që përdor TF-IDF dhe shqyrtuam si ndikon përdorimi i shkronjave të mëdha në parashikime. Forma lineare e perceptronit na lejon të llogarisim kontributin e secilit tipar në vendim.

## Përshkrimi i problemit

Klasifikuesi merr një tekst të shkurtër lajmi në anglisht dhe i cakton njërën nga dy etiketat, `1` për *clickbait* ose `0` për *jo clickbait*. Etiketa përshkruan mënyrën si botuesi e paraqet lajmin. Verifikimi i vërtetësisë së lajmit është jashtë fushës së projektit.

Në Webis, vlerësuesit kanë gjykuar tekstin me të cilin botuesi e shpërndan lajmin në rrjetet sociale. Prandaj përdorim fushën `postText`, e cila mund të ndryshojë nga titulli i artikullit [1]. Pyetjet, numrat dhe pikëçuditjet shfaqen edhe në tituj informues. Sfida është të mësojmë sa peshë ka secili tipar kur shfaqet bashkë me të tjerët.

## Metodologjia

1. **Përpunimi i tekstit.** Normalizojmë karakteret Unicode, apostrofat dhe hapësirat. Fjalët dhe frazat i kërkojmë në një kopje me shkronja të vogla. Për analizën e stilit ruajmë pikësimin dhe përdorimin origjinal të shkronjave të mëdha.
2. **Nxjerrja e tipareve.** Çdo postim e kodojmë me 32 tregues binarë, numërime dhe raporte. Për shembull, matim nëse teksti fillon me numër, sa herë autori i drejtohet lexuesit me “you” dhe ç’pjesë e fjalëve fillojnë me shkronjë të madhe.
3. **Mësimi i peshave.** Perceptroni llogarit `s = w · x + b`, ku `x` është vektori i tipareve, `w` përmban peshat dhe `b` është konstanta e modelit. Kur modeli gabon ose rezultati është zero, algoritmi përditëson peshat dhe konstantën. Mesatarizimi i parametrave gjatë trajnimit zvogëlon ndikimin e përditësimeve të fundit [6], [7].
4. **Klasifikimi.** Perceptroni bazë parashikon *clickbait* kur `s > 0`. Varianti i dytë zgjedh pragun që jep F1 më të lartë për klasën clickbait në një pjesë të trajnimit të rezervuar për kalibrim.

### Si shpjegohet një parashikim?

> 17 Things Only People Who Love Coffee Will Understand

Te **perceptroni bazë**, kontributin e secilit tipar e llogarisim duke shumëzuar vlerën e standardizuar me peshën e mësuar. Tri kontributet më të mëdha sipas vlerës absolute tregojnë se si tiparet mund të ndikojnë në drejtime të kundërta.

| Përbërësi | Kontributi në rezultat |
|---|---:|
| Numri “17” në fillim | +21,92 |
| Numri i frazave të gjetura, në këtë rast “things only” | +9,50 |
| Të gjitha fjalët fillojnë me shkronjë të madhe | −9,83 |
| 29 tiparet e tjera së bashku | +6,91 |
| Konstanta e modelit | −13,55 |
| **Rezultati përfundimtar** | **+14,95 → clickbait** |

Numri në fillim dha kontributin më të madh. Edhe pas ndikimit negativ të shkronjave të mëdha dhe të konstantës, rezultati mbeti mbi zero. Këto vlera shpjegojnë parashikimin për këtë tekst konkret.

## Të dhënat dhe përgatitja e tyre

Zgjodhëm **Webis-Clickbait-17** sepse ofron një ndarje zyrtare për trajnim e testim dhe pesë vlerësime njerëzore për çdo postim. Korpusi përfshin **27 botues lajmesh**. Përdorim etiketën binare `truthClass` që ofrojnë autorët. Të dhënat publikohen me licencën CC BY 4.0 [1], [8].

| Skedari | Postime | Clickbait | Madhësia në bajtë |
|---|---:|---:|---:|
| `webis17_train.csv` | 19 538 | 4 761 | 2 439 814 |
| `webis17_test.csv` | 18 979 | 4 515 | 2 360 430 |
| **Gjithsej** | **38 517** | **9 276** | **4 800 244 (4,58 MiB)** |

Çdo skedar CSV ka **katër atribute**. Identifikuesi `id` lidh postimin me vlerësimin, `text` përmban tekstin, `clickbait` ruan etiketën dhe `postTimestamp` shënon kohën e publikimit. Të 32 tiparet i nxjerrim vetëm nga `text`.

Për të shmangur përsëritjen e të njëjtit tekst në trajnim dhe testim, hoqëm nga trajnimi 54 postime bosh, 737 që përputheshin me tekstet e testit pas normalizimit dhe 288 përsëritje të tjera. Për këtë kontroll përdorëm vetëm tekstet e testit. Mbetën **18 459 postime për trajnim**, prej të cilave 4 282 ishin *clickbait*. Në test ruajtëm të gjitha 18 979 postimet, përfshirë 66 me tekst bosh.

## Instalimi dhe përdorimi

Projekti përmban të dy skedarët CSV dhe modelin e trajnuar. Ekzekutoni komandat nga dosja ku ndodhet `main.py`. Për modelin e ruajtur përdorëm Python 3.12.10 dhe scikit-learn 1.9.1. Lista e plotë e versioneve të bibliotekave gjendet te `results/verification.json`.

### Windows PowerShell

```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install -r requirements.txt
```

### Linux dhe macOS

```bash
python3 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
```

### Provë me modelin e ruajtur

Çfarë ndodh nëse i ruajmë të gjitha fjalët e shembullit të parë dhe shtojmë vetëm një pikëçuditje? Hapni interpretuesin me komandën `python` dhe provoni shembullin me **perceptronin e kalibruar**.

```python
import joblib

model = joblib.load("results/perceptron.joblib")
title = "Scientists discover a new species of frog in the Amazon"
texts = [title, title + "!"]

print(model.predict(texts).tolist())                     # [0, 1]
print(model.decision_function(texts).round(3).tolist())  # [-0.329, 0.214]
```

Metoda `decision_function` kthen diferencën mes rezultatit dhe pragut të kalibruar. Shtimi i `!` ndryshon dy tipare, numrin e pikëçuditjeve dhe gjatësinë e tekstit. Së bashku ato e zhvendosin diferencën nga **−0,329 në +0,214**. Parashikimi ndryshon sepse rezultati fillestar ishte afër pragut.

### Trajnimi dhe vlerësimi

Dilni nga interpretuesi me `exit()`. Komanda e mëposhtme trajnon të tri modelet, kryen validimin e kryqëzuar me pesë ndarje dhe ruan modelin, metrikat dhe grafikët në `results/`.

```bash
python main.py
```

Kodi më poshtë riprodhon ciklin e trajnimit në `main.py` me parametrat e parazgjedhur. Me `fit`, secili model mëson nga postimet e trajnimit. Funksioni `evaluate_model` e vlerëson secilin model të trajnuar mbi të njëjtat të dhëna të testit.

```python
from src.data_loader import load_benchmark
from src.models import make_models
from src.experiments import evaluate_model

train, test, y_train, y_test, audit = load_benchmark()
models = make_models(epochs=30, seed=42)

for name, model in models.items():
    model.fit(train, y_train)
    metrics = evaluate_model(model, test, y_test)
    print(f"{name}: F1 = {metrics['f1']:.4f}")
```

Vlerat e F1 sipas radhës janë **0,6125**, **0,6299** dhe **0,6643**. Për një provë më të shpejtë që kapërcen validimin e kryqëzuar dhe i ruan rezultatet në një dosje të veçantë, përdorni `python main.py --no-cv --output-dir results-demo`.

## Rezultatet dhe diskutimi

Vetëm **23,79%** e postimeve në test janë *clickbait*. Nëse çdo postim do të etiketohej si *jo clickbait*, saktësia do të ishte 76,21%, por do të humbnim të gjitha 4 515 rastet pozitive. Prandaj metrika kryesore është **F1 për klasën clickbait**. Ajo është mesatarja harmonike e dy treguesve, *precision* (sa prej postimeve të sinjalizuara janë vërtet clickbait) dhe *recall* (sa prej rasteve reale arrin të zbulojë modeli).

| Modeli | Saktësia | Precision | Recall | F1 |
|---|---:|---:|---:|---:|
| Gjithmonë *jo clickbait* | 76,21% | 0,0000 | 0,0000 | 0,0000 |
| Perceptroni bazë | **83,40%** | **0,6888** | 0,5515 | 0,6125 |
| Perceptroni i kalibruar | 82,24% | 0,6247 | 0,6352 | 0,6299 |
| Regresioni logjistik me TF-IDF | 81,99% | 0,5966 | **0,7493** | **0,6643** |

**Çfarë ndryshoi mes dy perceptronëve?** Varianti i kalibruar zbuloi 2 868 raste clickbait, kundrejt 2 490 të modelit bazë. Ai identifikoi **378 raste më shumë**, por dha edhe **598 alarme të rreme shtesë**. Perceptroni bazë kishte vlerën më të lartë të *precision*, ndërsa regresioni logjistik zbuloi më së shumti raste clickbait.

**Sa ndikoi vetëm pragu?** Modelin bazë e trajnuam me 18 459 postime. Te varianti i kalibruar përdorëm `log1p` për të zbutur ndikimin e vlerave të mëdha para standardizimit. Me 14 767 postime përcaktuam parametrat e standardizimit dhe peshat e modelit. Me 3 692 të tjera zgjodhëm pragun. Kur mbajtëm peshat fikse dhe ndryshuam vetëm pragun nga zero në −3,8212, F1 në test u rrit nga **0,6209 në 0,6299**.

**Pse përfshimë TF-IDF?** TF-IDF u jep më pak peshë termave që shfaqen në shumë postime. Trajnuam regresionin logjistik me pesha të balancuara për klasat dhe 40 000 tipare të nxjerra nga fjalët, çiftet e fjalëve dhe vargjet me 3–5 karaktere. Kështu modeli mund të dallojë edhe shprehje që mungojnë në listat tona.

### Krahasimi i tipareve dhe validimi i kryqëzuar

Për të veçuar ndikimin e mënyrës së paraqitjes së tekstit, përdorëm të njëjtin perceptron me pesha të mesatarizuara, deri në 30 epoka dhe të njëjtat ndarje për secilin variant. Nga 18 459 postime, përdorëm 11 075 për trajnim, 3 692 për kalibrim dhe 3 692 për vlerësim gjatë zhvillimit. Secilit model ia kalibruam pragun veçmas.

| Tiparet e perceptronit | Numri i tipareve | F1 në zhvillim |
|---|---:|---:|
| Tiparet manuale të standardizuara | 32 | 0,5804 |
| Tiparet manuale me `log1p` dhe standardizim | 32 | 0,5869 |
| I njëjti variant pas heqjes së dy tipareve të frazave | 30 | 0,5785 |
| TF-IDF i fjalëve dhe karaktereve | 40 000 | 0,5492 |
| TF-IDF dhe tiparet manuale me `log1p` | 40 032 | 0,6174 |

Heqja e dy tipareve që matin praninë dhe numrin e frazave e uli F1 me 0,0084. Kombinimi i TF-IDF me tiparet manuale dha F1 më të lartë në këtë ndarje të zhvillimit.

Në validimin e kryqëzuar me pesë ndarje të trajnimit, F1 mesatare ishte **0,5529** për perceptronin bazë, **0,5831** për atë të kalibruar dhe **0,6317** për regresionin logjistik. Renditja e modeleve ishte e njëjtë si në testin zyrtar, edhe pse të tri modelet morën rezultate më të ulëta.

Në një kërkim të veçantë provuam 20 konfigurime. Rezultatin më të lartë në zhvillim (**0,5911 F1**) e dha perceptroni me ndërveprime mes çifteve të tipareve, pesha të balancuara për klasat dhe 10 epoka trajnimi. Përsëritja e të gjithë procesit të përzgjedhjes brenda pesë ndarjeve të jashtme dha F1 mesatare **0,5963**, me devijim standard **0,0084**.

### Sa ndikon stili i shkrimit?

Rishkruam postimet duke e filluar çdo fjalë me shkronjë të madhe dhe përsëritëm vlerësimin me të njëjtat modele e pragje. Perceptroni i kalibruar ndryshoi **2 375 parashikime**. F1 ra nga **0,6299 në 0,5140**. Regresioni logjistik dha të njëjtat parashikime, sepse i kthen tekstet në shkronja të vogla para nxjerrjes së tipareve me TF-IDF.

<p align="center">
  <img src="results/figures/capitalization_robustness.png" width="680" alt="F1 e tri modeleve për tekstin origjinal, për fjalinë me shkronjë të madhe në fillim dhe për çdo fjalë me shkronjë të madhe në fillim">
</p>

### Krahasimi me literaturën

*Clickbait Challenge 2017* vlerësonte kryesisht parashikimin e intensitetit të clickbait-it [2]. Për klasifikimin binar, tabela 7 e punimit të Indurthi dhe bashkautorëve [5] raporton F1 prej 0,6313 për sistemin *pineapplefish* [4] dhe 0,6827 për rrjetin nervor *zingel* [3]. Perceptroni ynë i kalibruar arriti 0,6299. Dallimet në të dhënat hyrëse dhe në procedurat e trajnimit e kufizojnë krahasimin e drejtpërdrejtë.

## Organizimi i kodit

### Modulet kryesore dhe përgjegjësitë e tyre

| Komponenti | Përgjegjësia |
|---|---|
| `main.py` | Drejton trajnimin, vlerësimin dhe ruajtjen e modelit e të rezultateve. |
| `data_loader.py` · `preprocessing.py` | Lexojnë skedarët CSV, kontrollojnë etiketat dhe normalizojnë tekstet. |
| `features.py` · `perceptron.py` | Nxjerrin 32 tiparet dhe zbatojnë algoritmin e perceptronit me pesha të mesatarizuara. |
| `models.py` · `threshold.py` | Përcaktojnë tri modelet dhe procedurën e përzgjedhjes së pragut. |
| `evaluate.py` · `interpret.py` | Llogarisin metrikat dhe shpjegojnë kontributin e secilit tipar. |
| `experiments.py` · `research.py` | Kryejnë validimin e kryqëzuar, provat e stilit dhe kërkimin e konfigurimeve. |

## Efikasiteti dhe performanca

Për `n` shembuj me `d` tipare të dendura, një epokë trajnimi kërkon `O(n · d)` veprime. Pas nxjerrjes së tipareve, llogaritja e rezultatit për një shembull kërkon `O(d)` veprime. Perceptroni grumbullon shumat për mesatarizim gjatë trajnimit, duke shmangur ruajtjen e çdo versioni të peshave.

Matrica e plotë e trajnimit me 18 459 rreshta dhe 32 tipare në `float64` zë **4,51 MiB**. Për TF-IDF përdorim matrica të rralla (*sparse*) që ruajnë vlerat jozero dhe pozicionet e tyre.

| Modeli | Tipare | Koha e trajnimit | ROC-AUC |
|---|---:|---:|---:|
| Perceptroni bazë | 32 | 4,126 s | 0,8242 |
| Perceptroni i kalibruar | 32 | 3,528 s | 0,8333 |
| Regresioni logjistik me TF-IDF | 40 000 | 3,375 s | 0,8745 |

Kohët janë matur gjatë një ekzekutimi. Përfshijnë nxjerrjen e tipareve dhe kalibrimin kur aplikohet, pa kohën e validimit të kryqëzuar. Për të pakësuar punën e përsëritur, 32 tiparet e papërpunuara mund të nxirren një herë për të dy perceptronët. Secili model pastaj do të llogariste veçmas parametrat e standardizimit brenda ndarjes së vet të trajnimit.

<p align="center">
  <img src="results/figures/roc_curves.png" width="550" alt="Lakoret ROC në testin zyrtar. Regresioni logjistik ka sipërfaqen më të madhe, pasuar nga perceptroni i kalibruar dhe ai bazë.">
</p>

Lakoret ROC tregojnë si ndryshon përqindja e rasteve të zbuluara kundrejt përqindjes së alarmeve të rreme kur ndryshon pragu. Regresioni logjistik kishte sipërfaqen më të madhe nën lakore (**0,8745**). Ndër dy perceptronët, varianti me transformim logaritmik i renditi pak më mirë postimet clickbait. Ndryshimi i pragut, në vetvete, e ruan renditjen.

## Testimi dhe verifikimi

```bash
python -m pytest -q
```

Në verifikimin e dokumentuar kaluan **238 teste të automatizuara**. Testet krahasojnë peshat e modelit me llogaritjet e bëra me dorë dhe mbulojnë tekstet bosh, etiketat e pavlefshme, postimet e përsëritura dhe ndarjen mes trajnimit dhe kalibrimit. Në një provë të veçantë e çaktivizuam mesatarizimin në memorie dhe konfirmuam se testet numerike e zbuluan gabimin.

### Riprodhimi i eksperimenteve dhe verifikimi i modelit të ruajtur

Llogaritja e gjurmës së kodit përfshin edhe komentet. Për ta verifikuar këtë version dhe për t’i ruajtur rezultatet origjinale, ekzekutoni të tri komandat sipas radhës në një kopje të projektit.

```bash
python scripts/run_research.py
python main.py
python scripts/verify_results.py
```

Komandat rifreskojnë skedarët në `results/`. Ekzekutimi i plotë përdor vlerën fillestare `seed = 42` dhe pesë ndarje për validim. Verifikuesi kontrollon versionet e mjedisit të ekzekutimit dhe gjurmët SHA-256 të kodit e të të dhënave, pastaj krahason metrikat e modelit të ruajtur me ato të raportuara.

## Kufizimet

Rezultatet janë eksploruese, sepse gjatë zhvillimit të hershëm i kishim parë rezultatet e testit zyrtar. Heqja e përsëritjeve ndryshoi edhe përbërjen fillestare të trajnimit. Lista e plotë e frazave gjendet te `results/feature_provenance.json`, por mënyra si u përpilua fillimisht mbetet e padokumentuar.

Korpusi përmban postime historike në anglisht. Fotografitë shoqëruese mund të kenë ndikuar te vlerësuesit, ndërsa modelet tona përdorin vetëm tekstin. Për një vlerësim të pavarur nevojiten postime të reja, të mbledhura dhe të etiketuara pasi të jenë përcaktuar tiparet, peshat dhe pragu i modelit.

## Përfundime

Me **32 tipare të interpretueshme**, perceptroni i kalibruar identifikoi **2 868 nga 4 515 rastet clickbait** në 18 979 postimet e testit. Regresioni logjistik arriti F1 më të lartë (0,6643), i ndjekur nga perceptroni i kalibruar (0,6299). Perceptroni na dha edhe mundësinë t’i hetojmë gabimet e tij duke u nisur nga kontributi i një tipari të vetëm.

Përdorimi i shkronjave të mëdha e ilustron rëndësinë e kësaj analize. Kur e filluam çdo fjalë me shkronjë të madhe, modeli dha 1 237 alarme të rreme më pak, por zbuloi edhe **1 138 raste clickbait më pak**. Megjithatë, saktësia e përgjithshme **u rrit nga 82,24% në 82,77%**. Po të mbështeteshim vetëm te saktësia, do të na shpëtonte rënia e aftësisë së modelit për të zbuluar clickbait-in.

Projekti e lidh shpjegimin e një parashikimi individual me një pyetje që mund të testohet në shkallë më të gjerë. Në titullin për kafenë, përdorimi i shkronjave të mëdha dha një kontribut të madh negativ. Ndryshimi sistematik i këtij tipari në të gjitha postimet e testit zbuloi ndjeshmërinë e modelit ndaj stilit redaktorial. Një vlerësim i pavarur me postime nga botues të rinj do të tregonte sa të vlefshme mbeten këto tipare kur ndryshojnë rregullat e shkrimit.

## Referencat

**[1]** M. Potthast *et al.*, “Crowdsourcing a Large Corpus of Clickbait on Twitter,” në *Proceedings of the 27th International Conference on Computational Linguistics*, 2018, f. 1498–1507.

**[2]** Webis, “Clickbait Challenge 2017: Shared Task,” 2017.

**[3]** Y. Zhou, “Clickbait Detection in Tweets Using Self-attentive Network,” *arXiv:1710.05364*, 2017.

**[4]** M. Glenski, E. Ayton, D. Arendt dhe S. Volkova, “Fishing for Clickbaits in Social Images and Texts with Linguistically-Infused Neural Network Models,” *arXiv:1710.06390*, 2017.

**[5]** V. Indurthi, B. Syed, M. Gupta dhe V. Varma, “Predicting Clickbait Strength in Online Social Media,” në *Proceedings of the 28th International Conference on Computational Linguistics*, 2020, f. 4835–4846, tabela 7.

**[6]** Y. Freund dhe R. E. Schapire, “Large Margin Classification Using the Perceptron Algorithm,” *Machine Learning*, vëll. 37, f. 277–296, 1999.

**[7]** H. Daumé III, *Practical Structured Learning Techniques for Natural Language Processing*, disertacion doktorate, University of Southern California, 2006.

**[8]** M. Potthast *et al.*, “Webis Clickbait Corpus 2017 (Webis-Clickbait-17),” Zenodo, 2018, DOI 10.5281/zenodo.5530410.

<!-- Përditësoni bashkë README.md (anglisht) dhe README.proposed.md (shqip). Skripti i vjetër scripts/update_report.py e rishkruan README.md, prandaj ekzekutojeni në një kopje të veçantë kur rigjeneroni punimin. -->
