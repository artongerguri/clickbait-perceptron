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

Të dy titujt mund të jenë për të njëjtin lajm. Nga i pari e kuptojmë menjëherë çfarë zbuluan shkencëtarët. I dyti na drejtohet me fjalën “you”, por për ta marrë vesh çfarë zbuluan, duhet të klikojmë. Perceptroni ynë e klasifikon titullin e parë si *jo clickbait* dhe të dytin si *clickbait*.

**Cilat fjalë dhe veçori të stilit ndikojnë në këtë vendim? Sa na ndihmojnë ato ta dallojmë clickbait-in në mijëra postime?**

Në NumPy ndërtuam një perceptron me pesha të mesatarizuara (*averaged perceptron*). Për çdo postim nxorëm **32 tipare leksikore dhe stilistike**. Meqë modeli është linear, mund të llogarisim sa e rrit ose e ul secili tipar rezultatin. Me të dhënat e Webis-Clickbait-17 e krahasuam perceptronin me një klasifikues që përdor TF-IDF dhe testuam si ndikojnë shkronjat e mëdha në parashikime.

## Përshkrimi i problemit

Modeli lexon një postim të shkurtër në anglisht për një lajm dhe i cakton vlerën `1` për *clickbait* ose `0` për *jo clickbait*. Etiketa tregon si e paraqet botuesi lajmin. Verifikimi i vërtetësisë së lajmit është një detyrë tjetër.

Në Webis, pjesëmarrësit vlerësuan tekstin që botuesit përdorën për të shpërndarë lajmet në rrjetet sociale. Prandaj përdorim tekstin nga fusha `postText`, që mund të ndryshojë nga titulli i artikullit [1]. Edhe titujt informues mund të përmbajnë numra, pyetje ose pikëçuditje. Modeli mëson sa peshë t’i japë secilit tipar kur disa prej tyre shfaqen bashkë.

## Metodologjia

1. **Përpunimi i tekstit.** Normalizojmë karakteret Unicode, apostrofat dhe hapësirat. Fjalët dhe frazat i kërkojmë në një kopje me shkronja të vogla. Për analizën e stilit ruajmë shkronjat e mëdha dhe pikësimin e tekstit origjinal.
2. **Nxjerrja e tipareve.** Përdorim 32 tipare që përfshijnë tregues binarë, numërime dhe raporte. Për shembull, kontrollojmë nëse postimi fillon me numër, sa herë autori i drejtohet lexuesit me “you” dhe ç’pjesë e fjalëve fillojnë me shkronjë të madhe.
3. **Mësimi i peshave.** Perceptroni llogarit `s = w · x + b`, ku `x` është vektori i tipareve, `w` përmban peshat dhe `b` është konstanta e modelit. Sa herë që modeli gabon ose rezultati është zero, ai përditëson peshat dhe konstantën. Kur marrim mesataren e këtyre parametrave gjatë gjithë trajnimit, përditësimet e fundit kanë më pak ndikim [6], [7].
4. **Klasifikimi.** Perceptroni bazë e klasifikon postimin si *clickbait* kur `s > 0`. Për perceptronin e optimizuar, një pjesë të të dhënave të trajnimit e përdorim për të zgjedhur pragun që jep vlerën më të lartë të F1 për klasën clickbait.

### Si shpjegohet një parashikim?

> 17 Things Only People Who Love Coffee Will Understand

Te **perceptroni bazë**, kontributi i secilit tipar llogaritet duke shumëzuar vlerën e standardizuar të tiparit me peshën e tij. Në tabelë dallohen tri kontributet më të mëdha sipas vlerës absolute. Të tjerat i kemi mbledhur në një rresht.

| Përbërësi | Kontributi në rezultat |
|---|---:|
| Numri “17” në fillim | +21,92 |
| Numri i frazave që përputhen (në këtë rast “things only”) | +9,50 |
| Të gjitha fjalët fillojnë me shkronjë të madhe | −9,83 |
| 29 tiparet e tjera së bashku | +6,91 |
| Konstanta e modelit | −13,55 |
| **Rezultati përfundimtar** | **+14,95 → clickbait** |

Numri në fillim të titullit e rriti rezultatin më shumë se çdo tipar tjetër. Edhe pse shkronjat e mëdha dhe konstanta negative e ulën rezultatin, ai mbeti mbi zero. Prandaj modeli e klasifikoi titullin si clickbait.

## Të dhënat dhe përgatitja e tyre

[Webis-Clickbait-17](https://webis.de/data/webis-clickbait-17.html) përmban **38 517 postime në Twitter** nga 27 media të mëdha amerikane, bashkë me informacione për artikujt që lidhen me to. E zgjodhëm këtë dataset sepse autorët i kishin ndarë postimet në dy grupe për trajnim dhe testim, dhe secilin postim e kishin vlerësuar pesë persona. Për të dalluar postimet *clickbait* nga të tjerat, përdorëm etiketën `truthClass` që autorët i dhanë secilit postim në bazë të këtyre vlerësimeve. Të dhënat janë publikuar me licencën CC BY 4.0 [1], [8].

| Fajlli | Postime para pastrimit | Postime pas pastrimit | Clickbait para pastrimit | Madhësia në bajtë |
|---|---:|---:|---:|---:|
| `webis17_train.csv` | 19 538 | 18 459 | 4 761 | 2 439 814 |
| `webis17_test.csv` | 18 979 | 18 979 | 4 515 | 2 360 430 |
| **Gjithsej** | **38 517** | **37 438** | **9 276** | **4 800 244 (4,58 MiB)** |

Çdo fajll CSV ka **katër kolona (atribute)**. Me `id` e lidhim postimin me vlerësimin përkatës. Tri kolonat e tjera përmbajnë tekstin e postimit (`text`), etiketën (`clickbait`) dhe kohën e publikimit (`postTimestamp`). Të 32 tiparet i nxjerrim vetëm nga `text`.

Nga të dhënat e trajnimit hoqëm 54 postime pa tekst, 737 që pas normalizimit kishin të njëjtin tekst si postimet e testit dhe 288 përsëritje të tjera. Për të gjetur përputhjet, krahasuam vetëm tekstet, pa përdorur etiketat e testit. Mbetën **18 459 postime për trajnim**, prej të cilave 4 282 ishin *clickbait*. Në test i mbajtëm të gjitha 18 979 postimet, përfshirë 66 pa tekst.

## Instalimi dhe përdorimi

Projekti përmban të dy fajllat CSV dhe modelin e trajnuar. Hapni terminalin në folderin ku ndodhet `main.py` dhe ekzekutoni komandat për sistemin tuaj operativ. Modelin e ruajtur e trajnuam me Python 3.12.10 dhe scikit-learn 1.9.1. Versionet e të gjitha bibliotekave i gjeni në `results/verification.json`.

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

### Provoni modelin e ruajtur

A ndryshon parashikimi nëse titullit të parë i shtojmë vetëm një pikëçuditje? Shkruani `python` në terminal dhe provoni të dy versionet e titullit me **perceptronin e optimizuar**.

```python
import joblib

model = joblib.load("results/perceptron.joblib")
title = "Scientists discover a new species of frog in the Amazon"
texts = [title, title + "!"]

print(model.predict(texts).tolist())                     # [0, 1]
print(model.decision_function(texts).round(3).tolist())  # [-0.329, 0.214]
```

Metoda `decision_function` kthen diferencën mes rezultatit dhe pragut të zgjedhur. Kur shtojmë `!`, ndryshojnë numri i pikëçuditjeve dhe gjatësia e tekstit. Diferenca kalon nga **−0,329 në +0,214**. Kaq mjafton që rezultati ta kalojë pragun dhe modeli ta klasifikojë titullin si clickbait.

### Trajnimi dhe vlerësimi

Shkruani `exit()` për t’u kthyer në terminal. Komanda më poshtë trajnon të tri modelet, kryen validimin e kryqëzuar me pesë ndarje dhe ruan perceptronin e optimizuar, metrikat dhe grafikët në `results/`.

```bash
python main.py
```

Ky shembull tregon si funksionon cikli i trajnimit në `main.py` me parametrat e parazgjedhur. Me `fit` trajnojmë secilin model, ndërsa me `evaluate_model` i testojmë të tri modelet me të njëjtat postime.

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

Vlerat e F1 janë **0,6125** për perceptronin bazë, **0,6299** për perceptronin e optimizuar dhe **0,6643** për regresionin logjistik. Për një provë më të shpejtë, komanda `python main.py --no-cv --output-dir results-demo` e anashkalon validimin e kryqëzuar dhe i ruan rezultatet në një folder të veçantë.

## Rezultatet dhe diskutimi

Vetëm **23,79%** e postimeve në test janë *clickbait*. Po t’i klasifikonim të gjitha si *jo clickbait*, do të kishim saktësi prej 76,21%, edhe pse do t’i humbnim të gjitha 4 515 rastet clickbait. Prandaj metrika jonë kryesore është **F1 për klasën clickbait**. Ajo është mesatarja harmonike e *precision* (sa prej postimeve që modeli i shënon si clickbait janë vërtet të tilla) dhe *recall* (sa prej të gjitha rasteve clickbait i zbulon modeli).

| Modeli | Saktësia | Precision | Recall | F1 |
|---|---:|---:|---:|---:|
| Gjithmonë *jo clickbait* | 76,21% | 0,0000 | 0,0000 | 0,0000 |
| Perceptroni bazë | **83,40%** | **0,6888** | 0,5515 | 0,6125 |
| Perceptroni i optimizuar | 82,24% | 0,6247 | 0,6352 | 0,6299 |
| Regresioni logjistik me TF-IDF | 81,99% | 0,5966 | **0,7493** | **0,6643** |

**Si ndryshojnë rezultatet e dy perceptronëve?** Perceptroni i optimizuar zbuloi 2 868 postime clickbait, ndërsa ai bazë zbuloi 2 490. Modeli i optimizuar gjeti **378 raste më shumë**, por dha edhe **598 alarme të rreme më shumë**. Perceptroni bazë kishte vlerën më të lartë të *precision*, ndërsa regresioni logjistik zbuloi më së shumti postime clickbait.

**Çfarë ndodh kur ndryshojmë vetëm pragun?** Perceptronin bazë e trajnuam me të gjitha 18 459 postimet që mbetën pas pastrimit. Te perceptroni i optimizuar përdorëm `log1p` për të zvogëluar ndikimin e vlerave të mëdha para standardizimit. Me 14 767 postime përcaktuam parametrat e standardizimit dhe peshat e modelit, ndërsa me 3 692 postimet e mbetura zgjodhëm pragun. Kur i mbajtëm peshat të njëjta dhe e ndryshuam pragun nga zero në −3,8212, F1 në test u rrit nga **0,6209 në 0,6299**.

**Pse përdorëm TF-IDF?** Me TF-IDF modeli mund të dallojë edhe shprehje që mungojnë në listat tona të fjalëve dhe frazave. Termat që shfaqen në shumë postime marrin më pak peshë. Për regresionin logjistik përdorëm pesha të balancuara për klasat dhe 40 000 tipare të nxjerra nga fjalët, çiftet e fjalëve dhe vargjet me 3–5 karaktere.

### Krahasimi i tipareve dhe validimi i kryqëzuar

Për të parë sa ndikojnë tiparet në rezultat, përdorëm të njëjtin perceptron me pesha të mesatarizuara, të njëjtën ndarje të të dhënave dhe deri në 30 epoka trajnimi. Nga 18 459 postime, përdorëm 11 075 për trajnim, 3 692 për zgjedhjen e pragut dhe 3 692 për vlerësim gjatë zhvillimit. Për secilin variant e zgjodhëm pragun veçmas.

| Tiparet e perceptronit | Numri i tipareve | F1 në zhvillim |
|---|---:|---:|
| Tiparet manuale të standardizuara | 32 | 0,5804 |
| Tiparet manuale me `log1p` dhe standardizim | 32 | 0,5869 |
| I njëjti model pa dy tiparet që lidhen me frazat | 30 | 0,5785 |
| TF-IDF i fjalëve dhe karaktereve | 40 000 | 0,5492 |
| TF-IDF dhe tiparet manuale me `log1p` | 40 032 | 0,6174 |

Një tipar tregon nëse postimi përmban ndonjë frazë nga lista jonë. Një tjetër numëron sa fraza të ndryshme nga lista gjenden në postim. Kur i hoqëm këto dy tipare, F1 ra me 0,0084. Në të dhënat e zhvillimit, F1 ishte më e lartë kur kombinuam TF-IDF me tiparet manuale.

Gjatë validimit të kryqëzuar me pesë ndarje të të dhënave të trajnimit, vlera mesatare e F1 ishte **0,5529** për perceptronin bazë, **0,5831** për perceptronin e optimizuar dhe **0,6317** për regresionin logjistik. Të tri modelet patën rezultate më të ulëta se në testin zyrtar, por renditja mbeti e njëjtë.

Në një eksperiment të veçantë testuam 20 konfigurime. Rezultatin më të mirë gjatë zhvillimit (**0,5911 F1**) e arriti perceptroni me ndërveprime mes çifteve të tipareve, pesha të balancuara për klasat dhe 10 epoka trajnimi. Në secilën nga pesë ndarjet e jashtme, e përsëritëm të gjithë procesin e përzgjedhjes vetëm me të dhënat e trajnimit. Në validim, mesatarja e F1 ishte **0,5963**, me devijim standard **0,0084**.

### Sa ndikon stili i shkrimit?

Çdo fjalë e filluam me shkronjë të madhe dhe e përsëritëm testin pa ndryshuar modelet ose pragjet e tyre. Perceptroni i optimizuar e ndryshoi parashikimin për **2 375 postime**. F1 ra nga **0,6299 në 0,5140**. Regresioni logjistik dha të njëjtat parashikime si më parë, sepse gjatë përpunimit me TF-IDF teksti kthehet në shkronja të vogla.

<p align="center">
  <img src="results/figures/capitalization_robustness.png" width="680" alt="F1 e tri modeleve për tekstin origjinal, tekstin me shkronjë të madhe në fillim të fjalisë dhe tekstin me shkronjë të madhe në fillim të çdo fjale">
</p>

### Krahasimi me literaturën

Në *Clickbait Challenge 2017*, detyra kryesore ishte të parashikohej në çfarë mase një postim ishte clickbait [2]. Në tabelën 7, Indurthi dhe bashkautorët [5] japin rezultatet e klasifikimit binar. Vlera e F1 ishte 0,6313 për sistemin *pineapplefish* [4] dhe 0,6827 për rrjetin nervor *zingel* [3]. Perceptroni i optimizuar arriti 0,6299. Modelet përdorën të dhëna hyrëse dhe mënyra trajnimi të ndryshme, prandaj krahasimi është i përafërt.

## Organizimi i kodit

### Modulet kryesore

| Fajlli | Çfarë bën |
|---|---|
| `main.py` | Trajnon dhe vlerëson modelet, pastaj ruan perceptronin e optimizuar dhe rezultatet. |
| `data_loader.py` · `preprocessing.py` | Lexojnë fajllat CSV, kontrollojnë etiketat dhe normalizojnë tekstin. |
| `features.py` · `perceptron.py` | Nxjerrin 32 tiparet dhe zbatojnë algoritmin e perceptronit me pesha të mesatarizuara. |
| `models.py` · `threshold.py` | Përcaktojnë tri modelet dhe zgjedhin pragun e klasifikimit. |
| `evaluate.py` · `interpret.py` | Llogarisin metrikat dhe shpjegojnë kontributin e secilit tipar. |
| `experiments.py` · `research.py` | Kryejnë validimin e kryqëzuar, testojnë ndikimin e shkronjave të mëdha dhe krahasojnë konfigurimet e modeleve. |

## Efikasiteti dhe performanca

Për `n` postime me nga `d` tipare në një matricë të dendur, një epokë trajnimi kërkon `O(n · d)` veprime. Pas nxjerrjes së tipareve, llogaritja e rezultatit për një postim kërkon `O(d)` veprime. Perceptroni i përditëson shumat gjatë trajnimit që ta llogarisë mesataren pa i ruajtur peshat e çdo hapi.

Matrica e trajnimit ka 18 459 rreshta dhe 32 kolona me vlera të tipit `float64`. Ajo zë **4,51 MiB** memorie. Për TF-IDF përdorim matrica të rralla (*sparse*), ku ruajmë vetëm vlerat e ndryshme nga zero dhe pozicionet e tyre.

| Modeli | Tipare | Koha e trajnimit | ROC-AUC |
|---|---:|---:|---:|
| Perceptroni bazë | 32 | 4,126 s | 0,8242 |
| Perceptroni i optimizuar | 32 | 3,528 s | 0,8333 |
| Regresioni logjistik me TF-IDF | 40 000 | 3,375 s | 0,8745 |

Kohën e matëm një herë për secilin model. Në matje përfshimë nxjerrjen e tipareve dhe zgjedhjen e pragut aty ku u përdor. Validimin e kryqëzuar e lamë jashtë matjes. Mund të kursejmë kohë duke i nxjerrë 32 tiparet vetëm një herë për të dy perceptronët. Secili model do t’i llogariste veçmas parametrat e standardizimit me të dhënat e veta të trajnimit.

<p align="center">
  <img src="results/figures/roc_curves.png" width="550" alt="Lakoret ROC në testin zyrtar. Regresioni logjistik ka sipërfaqen më të madhe, pasuar nga perceptroni i optimizuar dhe ai bazë.">
</p>

Lakoret ROC tregojnë si ndryshojnë shkalla e zbulimit të clickbait-it dhe ajo e alarmeve të rreme kur ndryshojmë pragun. Regresioni logjistik kishte sipërfaqen më të madhe nën lakore (**0,8745**). Perceptroni i optimizuar, që përdor tipare me transformim logaritmik, i renditi postimet clickbait pak më mirë se ai bazë. Nëse ndryshojmë vetëm pragun, renditja mbetet e njëjtë.

## Testimi dhe verifikimi

```bash
python -m pytest -q
```

Gjatë verifikimit kaluan të **238 testet e automatizuara**. Krahasuam peshat e modelit me llogaritjet që bëmë me dorë. Testuam raste me postime pa tekst, etiketa të pavlefshme dhe postime të përsëritura. Verifikuam që për trajnimin e modelit dhe zgjedhjen e pragut u përdorën të dhëna të ndara. Kur e çaktivizuam mesatarizimin në memorie, testet numerike e zbuluan gabimin.

### Përsëritja e eksperimenteve dhe verifikimi i modelit të ruajtur

Edhe komentet ndikojnë në vlerën hash të kodit. Për ta verifikuar këtë version pa i mbishkruar rezultatet origjinale, ekzekutoni të tri komandat me radhë në një kopje të projektit.

```bash
python scripts/run_research.py
python main.py
python scripts/verify_results.py
```

Komandat përditësojnë fajllat në `results/`. Për eksperimentet e plota përdorim `seed = 42` dhe pesë ndarje për validim. Skripti kontrollon versionet e Python-it dhe të bibliotekave, si dhe vlerat SHA-256 të kodit dhe të të dhënave. Pastaj e teston sërish modelin e ruajtur dhe i krahason metrikat me ato që kemi raportuar.

## Kufizimet

Rezultatet e testit zyrtar i kishim parë që në fazat e para të zhvillimit. Për këtë arsye studimi ka karakter eksplorues. Heqja e përsëritjeve dhe e postimeve që figuronin edhe në test e ndryshoi përbërjen e të dhënave të trajnimit. Listën e plotë të frazave e gjeni në `results/feature_provenance.json`, por mënyra si u hartua fillimisht nuk është dokumentuar.

Postimet në anglisht janë të viteve të kaluara. Personat që i vlerësuan mund t’i kenë marrë parasysh edhe fotografitë, ndërsa modelet tona përdorin vetëm tekstin. Për një vlerësim të pavarur, duhet t’i përcaktojmë tiparet, peshat dhe pragun para se të mbledhim dhe të etiketojmë postime të reja.

## Përfundime

Me **32 tipare të interpretueshme**, perceptroni i optimizuar zbuloi **2 868 nga 4 515 rastet clickbait** në 18 979 postimet e testit. Regresioni logjistik arriti vlerën më të lartë të F1 (0,6643), pasuar nga perceptroni i optimizuar (0,6299). Kur perceptroni gabonte, mund të shihnim sa kishte ndikuar secili tipar në parashikim.

Në titullin për kafenë, shkronjat e mëdha në fillim të çdo fjale e ulën rezultatin e perceptronit bazë. Sa do të ndikonin ato nëse çdo postim i testit do të shkruhej në këtë mënyrë?

Kur e filluam çdo fjalë me shkronjë të madhe, perceptroni i optimizuar dha 1 237 alarme të rreme më pak, por zbuloi edhe **1 138 raste clickbait më pak**. Saktësia **u rrit nga 82,24% në 82,77%**. Po të shikonim vetëm saktësinë, nuk do ta vërenim sa raste të tjera clickbait i kishin shpëtuar modelit. Një test i pavarur me postime nga botues të tjerë do të tregonte sa mirë funksionojnë këto tipare kur ndryshon stili i shkrimit.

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
