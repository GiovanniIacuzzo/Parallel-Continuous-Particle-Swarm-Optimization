# Parallel Continuous Particle Swarm Optimization

Per la nuova campagna a D = 100 leggere [Studio II sul Mac e sulla VM](docs/STUDIO_II_D100.md).

Tre studi riproducibili su CPU, da un unico punto di ingresso. Il percorso principale usa macOS per lo sviluppo e Linux per le misure a 32 core. Versione derivata da [86963f5](https://github.com/GiovanniIacuzzo/Parallel-Continuous-Particle-Swarm-Optimization/commit/86963f580444b1331019747c9f1f9af598f4bf69).

## Primo avvio sul Mac

Aprire il terminale nella directory che contiene questo README. Servono Python 3.10–3.12 e un compilatore C++20. Su Apple Silicon usare Python arm64. Se manca il compilatore, installare prima le Command Line Tools con `xcode-select --install`.

```bash
python3 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
python cpso.py test
python cpso.py smoke
```

Per riprendere in un altro terminale basta riattivare l'ambiente. Il comando `smoke` compila e prova i tre studi con due worker, compresa la selezione. Non accede al cloud. Non richiede BBOB o CEC. Per controllare anche la suite Python estesa usare `python -m pytest -q`. Le verifiche COCO sono opzionali.

### Come leggere il collaudo

| Controllo | File |
|---|---|
| I, selezione e verifica | `results/dt/smoke/selected_config.json` |
| II, rapporti e intervalli | `results/parallel/smoke/summary.csv` |
| II, sette cartelle di PDF | `results/parallel/smoke/plots/D8/` |
| II, configurazione congelata | `results/parallel/smoke/selection/best_cpso.json` |
| III, confronto nativo | `results/pso/smoke/native/analysis/challenges.csv` |
| III, diffusione inversa | `results/pso/smoke/inverse/analysis/ert.csv` |

Lo smoke seleziona un passo su una griglia minuscola e può restituire anche 30. Per II e III fa fede il valore confermato 0.38125 in `configs/study1.json`. Le prove brevi non sostituiscono quella scelta. Le tabelle inferenziali prive di abbastanza blocchi hanno solo l'intestazione. I risultati dello smoke servono esclusivamente al collaudo.

## Esecuzione delle campagne

Ogni studio è eseguibile separatamente. La sequenza per Google Cloud è in [docs/GOOGLE_CLOUD.md](docs/GOOGLE_CLOUD.md). Il piano conta le esecuzioni senza simularle.

```bash
python cpso.py parallel paper --max-p 32 --plan
```

| Obiettivo | Comando |
|---|---|
| Ripetere lo Studio I completo, facoltativo | `python cpso.py dt paper` |
| Pilot II sul Mac, più lungo dello smoke | `python cpso.py parallel pilot --max-p 8` |
| Stima dello Studio II sullo stesso hardware | `python cpso.py parallel estimate` |
| Selezione sul pilot | `python cpso.py parallel select --profile pilot` |
| Pilot III | `python cpso.py pso pilot` |
| Rigenerare analisi e PDF II | `python cpso.py analyze results/parallel/pilot` |
| Rigenerare i PDF II da CSV | `python cpso.py plots results/parallel/pilot` |
| Rigenerare tabelle e PDF III dalla cache | `python cpso.py analyze results/pso/pilot/inverse` |

Per III scegliere lo stesso profilo usato in II. La configurazione è selezionata su prove di sviluppo dedicate. Per il piano completo e i criteri statistici consultare [docs/PROTOCOLLO.md](docs/PROTOCOLLO.md).

## Ripresa e pubblicazione

- Ripetere il comando originale. Il driver riusa blocchi completi e risultati con impronta coerente. Non eseguire due campagne sullo stesso nodo durante le misure.
- Conservare l'intera cartella dei risultati prima di cambiare programma, build, dipendenze, macchina, profilo hardware o impostazioni. Per una campagna diversa usare una copia pulita. Le directory con lo stesso profilo sono condivise tra configurazioni e il programma rifiuta quelle incompatibili.
- Per usare la nuova struttura in locale estrarre in una cartella separata. Dopo il test, trasferire il contenuto in un checkout pulito, preservando la directory Git locale. Confrontare i file con [docs/MIGRAZIONE.md](docs/MIGRAZIONE.md) e rimuovere soltanto le vecchie voci tracciate che sono state sostituite. Una semplice sovrapposizione lascia i vecchi script.
- I risultati locali, le build e l'ambiente virtuale sono esclusi da Git. Nessun comando effettua push. `paper/` conserva il manoscritto e i risultati storici. Le tabelle e le affermazioni su II e III andranno aggiornate dopo la campagna effettiva.
