# Campagna CPU su Google Cloud

Gli script operano dentro una VM Linux esistente. Nessuno script crea VM, modifica quote o fatturazione, spegne la macchina o cancella risultati. Cloud Shell è il terminale di gestione. Eseguire i benchmark dentro la VM.

## Preparazione

1. Prima di consumare credito, provare `python cpso.py smoke` sul Mac e pubblicare personalmente la versione verificata. Annota il commit.
2. Quando sei pronto, controlla il progetto e il costo stimato in console. Il target è una VM Linux Ubuntu 24.04 x86_64, tipo `t2d-standard-32`, in `us-west1-a` se disponibile. Le quote non garantiscono capacità. Usa un disco persistente e una durata massima con azione STOP, ad esempio due ore per la prima prova. Il limite tronca il processo attivo. Un blocco incompleto sarà rieseguito.
3. Collegati via SSH alla VM. Per conservare la sessione usa `tmux new -s cpso` dopo il setup. La chiusura del browser non ferma una VM. Controlla in console lo stato e le risorse residue anche dopo uno stop.

```bash
git clone https://github.com/GiovanniIacuzzo/Parallel-Continuous-Particle-Swarm-Optimization.git Parallel-CPSO
cd Parallel-CPSO
git rev-parse HEAD
bash cloud/setup.sh
bash cloud/check_hardware.sh 32
bash cloud/run.sh smoke
```

Controllare modello, socket, NUMA, thread per core, affinità e quota cgroup. Il binding richiede 32 identificativi di core distinti nello stesso socket visibile. In caso di errore esaminare `results/hardware/` prima di procedere. La topologia visibile a una VM non attesta l'esclusività dell'host. Non usare il Mac con `--bind`. Il valore MAX_P può essere ridotto su istanze più piccole.

## Prima il pilot

```bash
bash cloud/run.sh pilot
cat results/parallel/pilot/estimate.json
bash cloud/run.sh select pilot
bash cloud/run.sh pso pilot --suite inverse native
```

Con 32 worker il pilot contiene 200 blocchi e 2.270 esecuzioni misurate di scaling, più i riscaldamenti. L'estrapolazione utilizza le durate per blocco, il volume RK4, la dimensione, il numero di iterazioni e le serie di worker. È una stima orientativa condizionata alla stessa VM. Per confirm usa strong come riferimento. Il parametro `rate_usd_hour` è un valore ipotetico in dollari da verificare prima del pilot. Il margine di default è 30%. Il file non comprende storage, rete, installazione, inattività, selezione, elaborazione grafica o Studio III. Nessun limite di spesa è imposto dal software.

## Campagna principale

Procedere solo dopo aver verificato costo, tempo disponibile e output del pilot. Le misure temporali richiedono una VM senza altre simulazioni. Controllare la durata massima della sessione prima di ogni avvio.

```bash
bash cloud/run.sh paper
bash cloud/run.sh select paper
bash cloud/run.sh pso paper --suite inverse
bash cloud/run.sh pso paper --suite native
```

Lo Studio III sulla diffusione richiede già circa 3 ore e 40 minuti per i soli 440 intervalli da 30 s, oltre alle prove a FE fissate e all'overhead. Il profilo paper può richiedere più sessioni. Dopo un'interruzione, ripetere il comando sulla stessa macchina con la stessa build. Annotare eventuali cambiamenti di host e riesaminare i tempi. La ripresa non annulla il consumo della sessione precedente.

## Suite facoltative

Installare le dipendenze esterne prima delle campagne se si desidera mantenere invariato l'ambiente. Evitare che la risoluzione delle dipendenze cambi NumPy o SciPy a metà studio.

```bash
source .venv/bin/activate
python -m pip install -r docs/requirements-benchmarks-coco.txt
python -m pip install 'setuptools>=65,<81' 'Cython>=3,<4' wheel
python -m pip install --no-build-isolation -r docs/requirements-benchmarks-cec2013.txt
python -m pip freeze > results/packages.txt
bash cloud/run.sh pso smoke --suite bbob cec
bash cloud/run.sh pso paper --suite bbob cec
```

Le suite richiedono la selezione del medesimo profilo. Se si esegue soltanto lo smoke parallelo con lo script cloud, eseguire anche `bash cloud/run.sh select smoke` prima del confronto breve. CEC è distribuito separatamente. I controlli delle funzioni 13 e 14 vengono eseguiti in sottoprocessi prima del paper.

## Salvataggio e arresto

Sul terminale della VM, a simulazioni ferme, creare un archivio datato e verificarlo.

```bash
archive="$HOME/cpso-$(date -u +%Y%m%dT%H%M%SZ).tar.gz"
tar -czf "$archive" results configs
tar -tzf "$archive" >/dev/null
sha256sum "$archive"
echo "$archive"
```

Scaricare l'archivio e verificarlo sul Mac con `shasum -a 256`. Da **Cloud Shell**, selezionare il progetto giusto, leggere nome e zona reali e fermare l'istanza. Sostituire NOME_VM e ZONA con i valori osservati.

```bash
gcloud compute instances list
gcloud compute instances stop NOME_VM --zone=ZONA
gcloud compute instances list
gcloud compute disks list
gcloud compute addresses list
```

Verificare lo stato TERMINATED. Dischi e altre risorse persistenti possono continuare a consumare credito. Il progetto non cancella alcuna risorsa. Per rigenerare PDF sul Mac basta estrarre i risultati in una copia separata con gli stessi sorgenti e usare `cpso.py plots`. Non riutilizzare i dati del Mac per riprendere tempi cloud.
