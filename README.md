# CPSO · tre campagne

Dalla radice della cartella estratta usare **cpso.py**. Ogni comando compila il motore necessario al primo avvio. Il profilo predefinito è una verifica breve. I risultati vengono separati per studio e profilo.

## Prima installazione su Mac

Usare Python 3.10–3.12 arm64 e un compilatore C++20 (Command Line Tools di Apple).

```bash
python3 -m venv .venv
source .venv/bin/activate
python -m pip install cmake -r requirements.txt
python cpso.py --help
```

Per le sessioni successive basta riattivare l'ambiente con `source .venv/bin/activate`.

| Studio | Prova breve | Campagna estesa |
|---|---|---|
| I · passo dt | `python cpso.py dt` | `python cpso.py dt paper` |
| II · parallelo | `python cpso.py parallel` | `python cpso.py parallel pilot --max-p 8 --dense` sul Mac |
| III · varianti PSO | `python cpso.py pso` | `python cpso.py pso paper` dopo le dipendenze esterne |

## II · scalabilità e Leonardo

Il pilot M2 misura tutti i worker da 1 a 8 e genera CSV, PDF e PNG in `results/parallel/pilot/p8_dynamic_dense/`. Per provare blocchi statici aggiungere `--schedule static`. Per riprendere ripetere il comando originale. Non avviare altre simulazioni durante le misure temporali.

```bash
python cpso.py parallel pilot --max-p 8 --dense
python cpso.py plots results/parallel/pilot/p8_dynamic_dense
python cpso.py parallel paper --max-p 32 --plan
```

Il secondo comando serve solo per rigenerare le figure. Il terzo conta i lavori senza lanciarli. Per il cluster usare il [protocollo Leonardo](docs/STUDIO_II.md), con compilazione sul sistema target, smoke, pilot e array Slurm. Il percorso HPC usa solo Python standard e C++ durante le simulazioni. Dopo il trasferimento sul Mac usare `python cpso.py plots results/leonardo-paper`.

## I · sensibilità e adattività

`python cpso.py dt pilot` avvia una campagna intermedia. Ogni profilo esegue due esperimenti distinti.

1. Selezione su griglia di passi costanti e verifica su semi indipendenti in `results/dt/PROFILO/01_dt`.
2. Screening della configurazione e confronto fra passo fisso, passo adattivo, recupero e combinazione dei due in `adaptation/`. Per isolare il passo confrontare step con fixed. Questo esperimento usa il proprio screening tra 0,38125 e 1, incluso il confronto di topologie e casualità. Mantiene il protocollo esplorativo pilot anche per il profilo paper. Non trasferisce automaticamente il vincitore della griglia.

Lo Studio II mantiene dt = 0,38125 e il III la propria configurazione congelata. Le tre campagne sono eseguibili indipendentemente.

## III · confronto con dieci varianti

La prova breve include diffusione inversa e funzioni native. Per eseguire le stesse suite a budget completo usare `python cpso.py pso paper --suite inverse native`. Il profilo paper senza filtro comprende anche BBOB e CEC2013. Installare prima le [dipendenze delle suite esterne](docs/STUDIO_III.md). Risultati in `results/pso/PROFILO/`.

## Mappa del progetto

- `study2/` e `hpc/` contengono il nuovo motore sperimentale e il batch per Leonardo.
- `cpp/` e `python/` contengono motore e interfaccia. `publication_tools/` raccoglie i driver interni e le analisi.
- `experiments/`, `configs/` e `analysis/` forniscono moduli di supporto. `plot_results/legacy/` conserva gli script grafici precedenti.
- `docs/archive/` contiene materiale storico con percorsi precedenti. Il manifest aggiornato delle impronte dei sorgenti e del paper è in `docs/protected_files_sha256.json`.
- `paper/` conserva il manoscritto e le figure M2 precedenti. Nessuna simulazione nuova sostituisce automaticamente i risultati pubblicati nel testo.
- `bash tests/study2.sh` verifica il flusso parallelo dopo la prima compilazione. Per controllare la discretizzazione eseguire `build/convergence > results/rk4.csv` dopo la prova breve.
