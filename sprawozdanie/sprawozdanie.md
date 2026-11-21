# Programowanie w CUDA na NVIDIA GPU — sprawozdanie

> Szkielet zgodny z wymaganiami z `docs/tresc_projektu.pdf`.
> Listingi, rysunki i tabele numerujemy i podpisujemy jednoznacznie.

## 1. Autorzy

- Imię Nazwisko, nr indeksu
- Imię Nazwisko, nr indeksu
- Data oddania:

## 2. Przedmiot i projekt

Przetwarzanie równoległe — Projekt GPU: suma kwadratowego otoczenia (2R+1)×(2R+1).

## 3. Systemy użyte w eksperymencie

### 3.1 CPU
Model, liczba rdzeni (z podziałem na typy), maks. liczba wątków, moc nominalna + źródło.

### 3.2 GPU
Model karty, układ, architektura, CC, liczba SM, pamięci, moc znamionowa + źródło,
ograniczenia CC istotne dla projektu (pamięć współdzielona na blok, liczba banków itd.).

## 4. Zakres zrealizowanego zadania

## 5. Realizacja

### 5.1 Program CPU (OpenMP)
### 5.2 Kernel — wariant 1 (efektywny)
### 5.3 Kernel — wariant 2 (nieefektywny)
### 5.4 Analiza dostępu do pamięci (rysunki — kluczowy punkt)
Dla każdego wariantu, BS i R: wątki warpa → adresy, kolejność dostępów,
liczba transakcji globalnych, banki i konflikty w pamięci współdzielonej,
fragment kodu kernela przy każdym rysunku.
### 5.5 Konfiguracja uruchomienia kernela
### 5.6 Wzory: wydajność, energia, CGMA

## 6. Wyniki

### 6.1 Wyznaczenie N_stab (BS=32, R1)
### 6.2 Wyznaczenie N_stab (BS=32, R2)
### 6.3 Porównanie CPU / GPU efektywny / GPU nieefektywny
### 6.4 Wpływ BS i R

## 7. Wnioski
