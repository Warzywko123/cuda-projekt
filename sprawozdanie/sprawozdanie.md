<p class="przedmiot">Przetwarzanie równoległe, Informatyka NS, Politechnika Poznańska, 2026/2027</p>

# Programowanie w CUDA na NVIDIA GPU: suma kwadratowego otoczenia

<table class="opisowa"><tbody>
<tr><td>Autorzy</td><td><span class="brak">Imię Nazwisko, nr indeksu</span><br><span class="brak">Imię Nazwisko, nr indeksu</span></td></tr>
<tr><td>Data oddania</td><td><span class="brak">data</span></td></tr>
<tr><td>Przedmiot</td><td>Przetwarzanie równoległe</td></tr>
<tr><td>Projekt</td><td>Programowanie w CUDA na NVIDIA GPU (PKG)</td></tr>
</tbody></table>

## 1. Zakres zadania i najważniejsze wyniki

Dla tablicy `TAB` o wymiarach N×N liczb `float` obliczamy tablicę `OUT` o wymiarach M×M, gdzie M = N − 2R. Każdy element `OUT[i][j]` jest sumą kwadratu (2R+1)×(2R+1) z `TAB` o środku w `TAB[i+R][j+R]`. Przygotowaliśmy:

- program równoległy dla CPU (OpenMP), który jest wzorcem poprawności i punktem odniesienia dla wydajności,
- kernel GPU w wariancie 1 (efektywnym): łączone odczyty pamięci globalnej i brak konfliktów banków pamięci współdzielonej,
- kernel GPU w wariancie 2 (nieefektywnym): odczyty niełączone i konflikty banków.

Oba warianty działają dla bloków 16×16 i 32×32 wątków. Zmierzyliśmy je dla R = 16 i R = 36. Jedna wartość jest mniejsza, a druga większa od BS = 32. R = 36 mieści się jeszcze w limicie 48 KB pamięci współdzielonej na blok, bo dla BS = 32 kafelek (BS+2R)² liczb wymaga R ≤ 39.

Wyniki w skrócie:

- Wydajność GPU stabilizuje się od **N_stab = 1536** dla obu wartości R, dlatego porównania wykonaliśmy dla N = 4096 i N = 8192.
- Wariant 1 osiąga 996–1104 GFLOP/s i jest **4,5–5,0 razy szybszy** od CPU (12 wątków, około 222 GFLOP/s). Zużywa przy tym około 40% mniej energii.
- Wariant 2 jest od 3,3 do 28 razy wolniejszy od wariantu 1. W trzech z czterech konfiguracji przegrywa także z CPU.
- O spowolnieniu wariantu 2 decydują konflikty banków, a nie odczyty pamięci globalnej (rozdz. 6.3).

## 2. Systemy użyte w eksperymencie

{{tabela sprzet-cpu | sprzet_cpu | Procesor, na którym mierzono czas programu CPU}}

{{tabela sprzet-gpu | sprzet_gpu | Karta graficzna i ograniczenia wynikające z jej Compute Capability}}

**Dlaczego dwa komputery.** Karta GTX 1080 pracuje w serwerze uczelni z procesorem Intel Core i7-8700. W czasie pomiarów procesor ten był stale zajęty programami innych użytkowników: średnie obciążenie wynosiło około 18 przy 12 wątkach sprzętowych. Czasy CPU byłyby więc zawyżone. Dlatego czas programu CPU zmierzyliśmy na osobnym komputerze z procesorem Ryzen 5 3600, na którym przed pomiarem 99% mocy procesora było wolne. Test poprawności (CPU i GPU na tych samych danych) wykonaliśmy w całości na serwerze.

**Oprogramowanie.** Serwer: Ubuntu 24.04, CUDA 12.5 (`nvcc -O3 -arch=sm_61`), sterownik 535.309.01, g++ 13.3. Komputer z Ryzenem: Ubuntu w WSL, g++ 13.3 (`-O3 -march=native -fopenmp`).

## 3. Program CPU (OpenMP)

Główna funkcja programu to `stencilCpu` ([@kod-cpu]). CPU i GPU liczą każdy element wprost, tą samą liczbą dodawań i w tej samej kolejności. Nie używamy sum prefiksowych, bo porównanie liczby operacji na sekundę nie byłoby uczciwe.

**Podział pracy.** `#pragma omp parallel for schedule(static)` dzieli wiersze `OUT` na równe, ciągłe zakresy, po jednym dla każdego wątku. Praca na każdy wiersz jest taka sama, więc podział statyczny wystarcza. Każdy wątek zapisuje tylko własne wiersze, dlatego nie ma wyścigów i nie potrzeba synchronizacji.

**Zmienne.** Współdzielone przez wątki są wskaźniki `tab` i `out`, same tablice w pamięci operacyjnej oraz `N`, `M` i `K` (tylko do odczytu). Prywatne są wszystkie zmienne zadeklarowane wewnątrz pętli: `i`, `j`, `src`, `dst` oraz tablica `sum`. Leżą one na stosie wątku albo w jego rejestrach.

{{listing kod-cpu | src/stencil_cpu.cpp | static inline void sumChunk | j < M) sumChunk +2 | Obliczenia na CPU: równoległość wątków i instrukcji wektorowych}}

**Instrukcje wektorowe.** `#pragma omp simd` każe liczyć wiele sąsiednich elementów `OUT` naraz. Paczka ma 128 liczb, czyli 16 rejestrów AVX2 po 8 liczb, więc sumy częściowe nie wracają do pamięci po każdym dodawaniu.

**Lokalność.** Przestrzenna jest bardzo dobra, bo najbardziej wewnętrzna pętla czyta kolejne słowa wiersza. Czasowa też: jedna paczka potrzebuje (128+2R)·(2R+1) liczb, czyli około 21 KB dla R = 16 i 57 KB dla R = 36. Mieści się to w pamięci L1 (32 KB) albo L2 (512 KB) rdzenia, a te same liczby są czytane do (2R+1)² razy.

## 4. Kernel GPU

### 4.1. Wspólny schemat obu wariantów

{{rysunek podzial | podzial.svg | Przebieg obliczeń jednego bloku wątków: wspólne ładowanie kafelka, bariera, sumowanie i zapis wyniku}}

Blok BS×BS wątków oblicza BS×BS elementów `OUT`. Potrzebuje do tego kafelka `TAB` o boku S = BS + 2R. Wątki bloku wspólnie kopiują kafelek do pamięci współdzielonej, a potem każdy wątek sumuje swoje otoczenie już tylko z niej. Dzięki temu element `TAB` jest czytany z wolniejszej pamięci globalnej raz na blok, a nie do (2R+1)² razy.

{{listing kod-zmienne | src/gpu.cu | __global__ void kernelEfficient | const int warps | Początek kernela: parametry, kafelek w pamięci współdzielonej i zmienne prywatne wątku}}

{{tabela zmienne | zmienne | Zmienne kernela: zasięg i miejsce przechowywania}}

**Użyte funkcje i słowa kluczowe.** `__global__` oznacza funkcję uruchamianą z CPU na karcie. `extern __shared__ float tile[]` to tablica w pamięci współdzielonej o rozmiarze podanym przy uruchomieniu, bo zależy on od R. `__syncthreads()` to bariera: żaden wątek bloku nie przejdzie dalej, dopóki wszystkie do niej nie dotrą. Bez niej wątek mógłby czytać fragment kafelka, którego inny warp jeszcze nie załadował.

**Numeracja.** Warp to 32 wątki wykonujące jednocześnie tę samą instrukcję. Zmienna `lane` jest numerem wątku w warpie (0–31), a `warp` numerem warpa w bloku. Blok 16×16 ma 8 warpów, a blok 32×32 ma ich 32. Dla BS = 32 warp to jeden wiersz wątków bloku, a dla BS = 16 dwa wiersze po 16 wątków.

### 4.2. Rozmieszczenie danych w pamięci współdzielonej

Pamięć współdzielona ma 32 banki. Kolejne słowa 4 B leżą w kolejnych bankach, więc **numer banku = numer słowa mod 32**. W jednym przebiegu każdy bank wydaje jedno słowo. Jeżeli wątki warpa chcą różnych słów z tego samego banku, sprzęt dzieli odczyt na kilka przebiegów. To jest właśnie konflikt banków, a jego kosztem są dodatkowe przebiegi.

{{rysunek uklad | uklad.svg | Lewy górny róg kafelka w pamięci współdzielonej dla BS = 32, R = 16 (S = W = 64). W polu: numer słowa i numer banku}}

W wariancie 1 sąsiednie kolumny kafelka leżą w sąsiednich bankach. W wariancie 2 kafelek jest zapisany kolumnami, więc sąsiednie kolumny dzieli S słów. Dla S = 64 cały wiersz kafelka trafia do jednego banku.

### 4.3. Wariant 1: pamięć globalna

{{listing kod-g1 | src/gpu.cu | for (int y = warp; y < rows | tile[y * W + x] = TAB | Wariant 1: ładowanie kafelka, warp czyta wiersz}}

{{rysunek global1 | global1.svg | Wariant 1, pierwsze cztery odczyty `TAB` warpa 0 w bloku (0,0). Adres podano względem początku `TAB`, P = 4N bajtów to długość wiersza `TAB`. Szare pola: wątki, które w danym odczycie nic nie czytają}}

W jednej instrukcji wątki 0–31 czytają 32 kolejne słowa wiersza, czyli 128 kolejnych bajtów. W układach CC 6.x jednostką dostępu do pamięci globalnej jest 32 B [6], więc sprzęt łączy taki odczyt w **4 transakcje po 32 B**. To najmniej, ile się da, bo każdy pobrany bajt jest potrzebny. Ostatni odczyt w wierszu bywa niepełny, gdy S nie dzieli się przez 32: przy S = 104 czyta wtedy 8 wątków (1 transakcja), przy S = 88 czytają 24 wątki (3 transakcje), a przy S = 48 czyta 16 wątków (2 transakcje).

Kolejność wynika z pętli w [@kod-g1]: warp kończy wiersz `y`, a potem przechodzi do wiersza `y + warps`. Pozostałe warpy robią równolegle to samo dla swoich wierszy, więc w ładowaniu uczestniczą wszystkie wątki bloku.

**Lokalność.** Przestrzenna jest pełna: wykorzystujemy wszystkie 8 słów każdej transakcji. Lokalność czasową zapewnia kafelek, bo raz pobrana wartość jest potem czytana wielokrotnie z pamięci współdzielonej.

### 4.4. Wariant 1: pamięć współdzielona

{{listing kod-s1 | src/gpu.cu | const int k = 2 * R + 1; | sum += tile[(threadIdx.y + u) * W | Wariant 1: sumowanie, sąsiednie wątki czytają sąsiednie słowa}}

{{rysunek shared1 | shared1.svg | Wariant 1, odczyty kafelka przez warp 0 dla u = 0 i kolejnych v. Duża liczba: numer wątku, mała: numer słowa. Ciemniejszy odcień: drugi wiersz wątków warpa (BS = 16)}}

Przy przejściu z `v` do `v+1` wszystkie wątki przesuwają się o jedno słowo, a więc też o jeden bank. Banki wątków nadal są różne i każdy odczyt trwa **jeden przebieg**.

{{listing kod-padding | src/gpu.cu | __host__ __device__ inline int paddedWidth | return S + (BS +1 | Wariant 1: dopełnienie wiersza kafelka dla BS = 16}}

Dla BS = 32 warp to jeden wiersz wątków, czyta 32 kolejne słowa i konfliktu nie ma przy żadnym R. Dla BS = 16 warp to dwa wiersze po 16 wątków, odległe w pamięci o W słów. Drugi wiersz trafia w pozostałe 16 banków tylko wtedy, gdy W mod 32 = 16. Dla R = 16 warunek jest spełniony (S = 48). Dla R = 36 kafelek ma S = 88, więc wydłużamy wiersz do W = 112. Bez tego część odczytów wymagałaby dwóch przebiegów, co pokazuje część e) na [@shared1].

**Lokalność.** Przestrzenna jest bardzo dobra (kolejne słowa). Czasowa też: element ze środka kafelka czytają prawie wszystkie wątki bloku. Suma częściowa `sum` cały czas pozostaje w rejestrze.

### 4.5. Wariant 2: pamięć globalna

{{listing kod-g2 | src/gpu.cu | for (int x = warp; x < cols | tile[x * S + y] = TAB | Wariant 2: ładowanie kafelka, warp czyta kolumnę}}

{{rysunek global2 | global2.svg | Wariant 2, pierwsze dwa odczyty `TAB` warpa 0 w bloku (0,0). P = 4N bajtów to długość wiersza `TAB`}}

Role wierszy i kolumn są zamienione: wątki warpa czytają 32 kolejne wiersze tej samej kolumny. Ich adresy dzieli P = 4N bajtów, czyli dla N = 8192 aż 32 KB. Każdy wątek potrzebuje więc osobnej transakcji i jedna instrukcja daje do **32 transakcji** zamiast 4. Z każdych pobranych 32 B wątek bierze 4 B.

{{tabela kolejnosc | kolejnosc | Wariant 2: kolejność odczytów warpa 0. Współrzędne w kafelku, y to numery wierszy czytanych przez kolejne wątki}}

**Lokalność.** Przestrzenna w obrębie warpa nie istnieje: wykorzystujemy 1 z 8 słów transakcji. Sąsiednie słowa pobierają inne warpy, więc część powtórnych pobrań może obsłużyć pamięć podręczna karty. Lokalność czasowa jest taka sama jak w wariancie 1, bo kafelek też jest ładowany raz.

### 4.6. Wariant 2: pamięć współdzielona

{{listing kod-s2 | src/gpu.cu | // Sąsiednie wątki czytają słowa odległe o S. | sum += tile[(threadIdx.x + v) * S | Wariant 2: sumowanie, sąsiednie wątki czytają słowa odległe o S}}

{{rysunek shared2a | shared2_bs32.svg | Wariant 2, BS = 32: pierwszy odczyt kafelka przez warp 0 (u = v = 0) rozłożony na przebiegi. Duża liczba: numer wątku, mała lub z prawej: numer słowa}}

{{rysunek shared2b | shared2_bs16.svg | Wariant 2, BS = 16: pierwszy odczyt kafelka przez warp 0 (u = v = 0) rozłożony na przebiegi. Ciemniejszy odcień: drugi wiersz wątków warpa}}

Sąsiednie wątki wiersza czytają słowa odległe o S, więc trafiają tylko w co NWD(S, 32)-ty bank. Liczba przebiegów na jeden odczyt warpa wynosi:

$$p = \frac{BS \cdot \mathrm{NWD}(S,\,32)}{32}$$

Dla S = 64 wszystkie wątki warpa trafiają w jeden bank i odczyt trwa 32 przebiegi. Jest to najgorszy możliwy przypadek. Dla S = 104 zajęte są 4 banki (8 przebiegów), dla S = 48 też 4 banki (8 przebiegów), a dla S = 88 osiem banków (4 przebiegi). Kolejne odczyty przesuwają wszystkie wątki o tę samą liczbę słów, więc liczba przebiegów się nie zmienia. Kolejność wątków w przebiegach na rysunkach jest umowna, bo producent jej nie podaje.

Zapis do kafelka podczas ładowania jest w obu wariantach bez konfliktów, bo wątki warpa zapisują kolejne słowa. Konflikty dotyczą sumowania, czyli (2R+1)² odczytów na wątek.

### 4.7. Porównanie dostępów do pamięci

{{tabela analiza | analiza | Dostępy jednego pełnego bloku wątków. Instrukcje odczytu i transakcje dotyczą ładowania kafelka z `TAB`}}

Liczby w [@analiza] i na rysunkach policzył skrypt, który używa tych samych wzorów na adresy co kernel. Liczba konfliktów jednego odczytu kafelka to liczba dodatkowych przebiegów, czyli p − 1.

**Wpływ BS i R.** Liczba transakcji zależy od S: wariant 1 potrzebuje S·⌈S/8⌉ transakcji na blok, a wariant 2 aż S², czyli 8 razy więcej. Większe R zwiększa kafelek, ale jeszcze szybciej zwiększa liczbę dodawań, więc CGMA rośnie. Większy BS też podnosi CGMA, bo sąsiednie wątki dzielą więcej wspólnych danych. W wariancie 2 większy blok jest jednak gorszy: w jednym wierszu warpa jest dwa razy więcej wątków, które trafiają w te same banki.

Dla BS = 16 co drugi blok zaczyna się w połowie linii 128 B. Nie zmienia to liczby transakcji 32 B, bo początek nadal wypada na granicy 32 B. Do pomiarów braliśmy N podzielne przez 32, żeby dotyczyło to każdego wiersza `TAB`.

## 5. Uruchomienie, pomiar i sprawdzenie poprawności

### 5.1. Konfiguracja uruchomienia kernela

{{listing kod-siatka | src/gpu.cu | // Tyle bloków, żeby pokryć całe OUT | kernelInefficient<BS><<<grid +1 | Wyznaczanie siatki bloków i uruchomienie kernela}}

Jeden wątek liczy jeden element `OUT`, więc siatka musi pokryć M×M elementów blokami BS×BS:

$$\text{siatka} = \left\lceil \frac{N-2R}{BS} \right\rceil \times \left\lceil \frac{N-2R}{BS} \right\rceil , \qquad \text{wątków w bloku} = BS \times BS$$

Zaokrąglenie w górę zapewnia obliczenie wszystkich elementów także wtedy, gdy M nie dzieli się przez BS. Wątki leżące poza `OUT` kończą pracę po barierze (`if (i >= M || j >= M) return;`), a kafelek na brzegu jest przycinany do wymiarów `TAB` (`rows`, `cols`). Trzeci parametr uruchomienia to rozmiar pamięci współdzielonej na kafelek, czyli 4·W·S bajtów.

{{tabela siatka | siatka | Siatki bloków użyte w porównaniach}}

### 5.2. Pomiar czasu

{{listing kod-czas | src/gpu.cu | CUDA_CHECK(cudaEventRecord(start)); | times.push_back(ms / 1000.0); | Pomiar czasu kernela znacznikami cudaEvent}}

Uruchomienie kernela jest asynchroniczne: CPU zleca pracę i od razu idzie dalej. Dlatego czas odczytujemy ze znaczników `cudaEvent`, które zapisuje karta przed kernelem i po nim. Transfer danych między CPU a GPU jest poza pomiarem. Czas CPU obejmuje tylko obliczenia, bez przygotowania danych.

Przed pomiarem powtarzamy obliczenia przez co najmniej 0,5 s, bo bezczynny układ ma obniżone taktowanie. **Czasem reprezentatywnym jest mediana** z 11 uruchomień przy wyznaczaniu N_stab i z 5 przy porównaniach. Mediana jest odporna na pojedyncze zakłócenia. W porównaniach najdłuższy i najkrótszy czas GPU różniły się najwyżej o 1,8%. Przy N_stab było to do 6,4% (najmniejsze N), a na CPU do 17%.

### 5.3. Test poprawności

{{listing kod-test | src/common.h | inline Comparison compareResults | return c; +1 | Porównanie wyników GPU i CPU element po elemencie}}

Dane wejściowe to liczby pseudolosowe z przedziału [0, 1) ze stałym ziarnem, więc oba programy liczą na tej samej, niejednorodnej tablicy. Tolerancja względna wynosi 10^−5^. Błędy zaokrągleń typu `float` (względem sumy liczonej w `double`) sięgają tu około 5·10^−6^, a pominięcie jednego składnika daje dla R = 36 błąd około 2·10^−4^, więc test odróżnia zaokrąglenie od pomyłki. Przed obliczeniami wypełniamy `OUT` wartościami NaN, żeby wykryć elementy, których żaden wątek nie policzył.

Na serwerze sprawdziliśmy 36 zestawów (N = 512, 1000, 1021; R = 1, 16, 36; oba BS i oba warianty) oraz wszystkie 16 konfiguracji z [@wyniki], do 66,6 mln elementów każda. **Nie wystąpił żaden błąd.** Wyniki GPU i CPU były w tych 16 konfiguracjach dokładnie takie same (największy błąd względny 0), bo oba programy dodają składniki w tej samej kolejności.

### 5.4. Wzory

**Wydajność.** Element `OUT` to suma (2R+1)² liczb, czyli (2R+1)² − 1 dodawań. Dla czasu t:

$$\text{Wydajność} = \frac{(N-2R)^2 \cdot \left((2R+1)^2 - 1\right)}{t} \ \ [\text{FLOP/s}]$$

**Energia.** Szacujemy ją jako iloczyn mocy nominalnej i czasu obliczeń: E = P · t, gdzie P = 65 W dla CPU i P = 180 W dla GPU. Jest to oszacowanie, a nie pomiar zużycia.

**CGMA.** Liczba operacji zmiennoprzecinkowych bloku podzielona przez liczbę jego dostępów do pamięci globalnej (S² odczytów `TAB` i BS² zapisów `OUT`):

$$\text{CGMA} = \frac{BS^2 \cdot \left((2R+1)^2 - 1\right)}{(BS+2R)^2 + BS^2}$$

CGMA liczymy na poziomie kodu źródłowego, więc dla obu wariantów jest takie samo ([@analiza]). Bez pamięci współdzielonej wynosiłoby około 1.

## 6. Wyniki

### 6.1. Wyznaczenie N_stab

Za N_stab przyjmujemy najmniejsze N, dla którego wydajność osiąga co najmniej 99% maksimum, a żadne dalsze zwiększenie N nie daje wzrostu o więcej niż 1%.

{{tabela nstab16 | nstab16 | Wariant 1, BS = 32, **R1 = 16**: czas i wydajność dla rosnącego N (mediana z 11 uruchomień)}}

{{tabela nstab36 | nstab36 | Wariant 1, BS = 32, **R2 = 36**: czas i wydajność dla rosnącego N (mediana z 11 uruchomień)}}

Dla obu wartości R otrzymaliśmy **N_stab = 1536** ([@nstab]). Dla małych N wydajność jest niska, bo karta nie ma dość pracy. W jednym SM mieszczą się naraz 2 bloki po 1024 wątki, czyli cała karta wykonuje jednocześnie 40 bloków. Dla N = 128 i R = 36 bloków jest tylko 4, więc 16 z 20 SM stoi bezczynnie. Pracuje 1/5 karty i mierzymy około 1/7 pełnej wydajności, bo dodatkowo bloki brzegowe są niepełne. Przy N = 1536 bloków jest ponad 2000. Stały koszt uruchomienia kernela i nierówne zakończenie ostatnich bloków przestają wtedy mieć znaczenie.

{{rysunek nstab | nstab.svg | Stabilizacja wydajności GPU (wariant 1, BS = 32)}}

### 6.2. Porównanie CPU i obu wariantów GPU

{{tabela wyniki | wyniki | Czas, wydajność i przyspieszenie względem CPU z 12 wątkami}}

{{rysunek porownanie | porownanie.svg | Wydajność w GFLOP/s dla N = 8192}}

{{tabela energia | energia | Szacunkowa energia obliczeń dla N = 8192}}

**Wpływ N.** Po przekroczeniu N_stab wydajność prawie nie zależy od N. Między N = 4096 i N = 8192 zmienia się na GPU o najwyżej 1%, poza wariantem 1 dla BS = 16 i R = 36 (spadek o 4%). CPU z 12 wątkami także utrzymuje stałą wydajność, bo dane potrzebne jednej paczce mieszczą się w pamięci podręcznej rdzenia.

**Wpływ BS i R w wariancie 1.** Dla R = 16 oba rozmiary bloku są równie szybkie. Dla R = 36 blok 32×32 jest szybszy o 6% (N = 4096) i 11% (N = 8192). Tłumaczymy to liczbą wątków w SM: kafelek bloku 16×16 zajmuje wtedy prawie tyle samo pamięci co kafelek bloku 32×32, więc w SM mieści się czterokrotnie mniej wątków ([@pamiec]). Mniejsza liczba warpów gorzej ukrywa opóźnienia odczytów i dodawań. Samo CGMA tego nie wyjaśnia, bo dla R = 16 jest dwukrotnie niższe w bloku 16×16, a wydajność jest taka sama. Przy BS = 32 większe R daje wydajność wyższą o około 6%, bo na każdy załadowany element i każdy obrót pętli zewnętrznej przypada więcej dodawań.

{{tabela pamiec | pamiec | Zajętość pamięci współdzielonej SM w wariancie 1 (96 KB i 2048 wątków na SM)}}

**Wpływ BS i R w wariancie 2.** Kolejność jest odwrotna: blok 16×16 jest 2 razy szybszy od 32×32 dla R = 36 i 4 razy szybszy dla R = 16. Dokładnie tyle samo wynoszą stosunki liczby przebiegów z [@analiza] (8 : 4 oraz 32 : 8).

### 6.3. Co spowalnia wariant 2

Wariant 2 różni się od wariantu 1 na dwa sposoby naraz, więc sprawdziliśmy obliczeniowo, który z nich decyduje.

**Konflikty banków.** Każde dodawanie potrzebuje jednego słowa z pamięci współdzielonej. Załóżmy, że SM wykonuje jeden przebieg na takt. Odczyt warpa trwa wtedy p taktów i daje 32 słowa, a cała karta osiąga:

$$\text{Wydajność} = \frac{20 \cdot 32 \cdot f}{p}$$

{{tabela model | model | Wariant 1 i 2 dla N = 8192: model konfliktów banków i ruch z pamięci globalnej}}

Podstawiając zmierzoną wydajność wariantu 2 ([@model]), dla **wszystkich czterech konfiguracji otrzymujemy to samo f = 1,86 GHz**, choć same wydajności różnią się ośmiokrotnie. Wartość ta jest zgodna z możliwościami karty, której maksymalne taktowanie według `nvidia-smi` to 1911 MHz. Taktowania w czasie pomiaru nie zapisywaliśmy, więc jest to wniosek z modelu. Model oznacza, że czas wariantu 2 wynika prawie w całości z liczby przebiegów banków.

**Pamięć globalna.** Dwie ostatnie kolumny [@model] podają ruch przy założeniu, że każda transakcja 32 B idzie aż do pamięci karty. Nawet wtedy wariant 2 potrzebuje najwyżej 54 GB/s z dostępnych 320 GB/s. Pobiera 8 razy więcej bajtów niż wariant 1, ale przy CGMA od 109 do 461 ładowanie to mały ułamek pracy, więc prawie tego nie widać. Przy małym R, a więc i małym CGMA, udział pamięci globalnej byłby większy.

**Granica wariantu 1.** Dla p = 1 i f = 1,86 GHz ten sam wzór daje 1190 GFLOP/s. Wariant 1 osiąga 84–93% tej wartości, więc także jego ogranicza przepustowość pamięci współdzielonej, a nie jednostki dodające: SM ma 128 rdzeni, ale w jednym takcie odczytuje z niej tylko 32 słowa.

## 7. Wnioski

1. **Sposób dostępu do pamięci decyduje o sensie użycia GPU.** Ten sam algorytm, z tą samą liczbą dodawań, działa od 3,3 do 28 razy wolniej tylko przez inną kolejność adresów. Wariant 1 jest około 4,5–5 razy szybszy od sześciordzeniowego CPU. Wariant 2 wygrywa z CPU tylko dla BS = 16 i R = 36 (1,34 raza), a w najgorszym przypadku jest od niego 6 razy wolniejszy.

2. **W tym zadaniu liczą się przede wszystkim konflikty banków.** Kafelek jest ładowany raz, a potem czytany (2R+1)² razy przez każdy wątek. Brak łączenia odczytów zwiększa ruch z pamięci globalnej 8 razy, lecz dzięki wysokiemu CGMA pozostaje on daleko od granicy 320 GB/s. Konflikty dotyczą natomiast każdego dodawania.

3. **O konfliktach decyduje arytmetyka S = BS + 2R.** Najgorsze jest S podzielne przez 32, bo wtedy wszystkie wątki wiersza trafiają w jeden bank. Problem usuwa zapis kafelka wierszami, a dla BS = 16 także dopełnienie wiersza do W mod 32 = 16. Kosztuje to tylko trochę pamięci współdzielonej.

4. **Większy blok pomaga dobremu kodowi i szkodzi złemu.** W wariancie 1 blok 32×32 lepiej wykorzystuje pamięć współdzieloną SM: dla R = 36 mieści się w nim 4 razy więcej wątków niż przy blokach 16×16. W wariancie 2 podwaja liczbę wątków trafiających w te same banki.

5. **Przyczyną przewagi GPU jest równoległość.** Karta obsługuje jednocześnie do 40 960 wątków w 20 SM, a każdy SM w jednym takcie obsługuje 32 odczyty z pamięci współdzielonej. CPU ma 6 rdzeni i rejestry na 8 liczb, nadrabia jednak wyższym taktowaniem i szybkimi pamięciami podręcznymi. Drugi wątek sprzętowy na rdzeń przyspieszył program CPU 1,5–1,6 raza, bo lepiej wypełnia jednostki wykonawcze rdzenia.

6. **Energia zależy od tego, czy szybkość rekompensuje moc.** GPU ma 2,8 raza większą moc nominalną niż CPU (180 W wobec 65 W), więc opłaca się dopiero przy przyspieszeniu większym niż 2,8. Wariant 1 spełnia ten warunek i zużywa 56–62% energii CPU. Wariant 2 zawsze zużywa jej więcej: od 2 do prawie 17 razy. Nawet tam, gdzie jest szybszy od CPU (BS = 16, R = 36), zużywa 2 razy więcej energii.

7. **GPU wymaga dostatecznie dużej instancji.** Poniżej N_stab = 1536 część SM nie ma pracy albo widać stały koszt uruchomienia kernela. Dla N = 128 wydajność spada do 15–38% maksimum.

## 8. Źródła

1. AMD, *Ryzen 5 3600* (rdzenie, taktowanie, pamięci podręczne, Default TDP 65 W): <https://www.amd.com/en/support/downloads/drivers.html/processors/ryzen/ryzen-3000-series/amd-ryzen-5-3600.html>
2. NVIDIA, *GeForce GTX 1080* (Graphics Card Power 180 W, pamięć, przepustowość): <https://www.nvidia.com/content/nvidiaGDC/zz/en_ZZ/geforce/products/10series/geforce-gtx-1080.html>
3. NVIDIA, *GeForce GTX 1080 Whitepaper* (układ GP104, architektura Pascal): <https://international.download.nvidia.com/geforce-com/international/pdfs/GeForce_GTX_1080_Whitepaper_FINAL.pdf>
4. NVIDIA, *CUDA C++ Programming Guide 12.6* (tabela parametrów Compute Capability, banki pamięci współdzielonej): <https://docs.nvidia.com/cuda/archive/12.6.2/cuda-c-programming-guide/index.html>
5. NVIDIA, *Pascal Tuning Guide* (96 KB pamięci współdzielonej na SM i 48 KB na blok w GP104): <https://docs.nvidia.com/cuda/pascal-tuning-guide/index.html>
6. NVIDIA, *CUDA C++ Best Practices Guide 12.5* (łączenie dostępów, jednostka 32 B dla CC 6.x): <https://docs.nvidia.com/cuda/archive/12.5.1/pdf/CUDA_C_Best_Practices_Guide.pdf>
