# Studio III con CPSO 512

Questa estensione si attiva esplicitamente con `--hybrid512`. Copiare i sorgenti in una directory separata e usare un ambiente Python compatibile con il progetto. La provenienza dei vecchi risultati include gli hash del codice e del binario. Conservare il checkout originale per riprendere le campagne precedenti.

## Configurazione

Il CPSO usa 512 particelle e inizialmente random_k8, batch 32 e passo 0,38125. Le dieci varianti mantengono le 64 particelle e i parametri del confronto originale. Il confronto misura le configurazioni complete a budget uguale. Non isola l'effetto del propagatore. Le 512 valutazioni di inizializzazione contano nel budget. Con 12.800 valutazioni rimangono 24 passate complete dello sciame. In CEC il limite di 121.600 si raggiunge esattamente terminando su un confine di batch.

Nella diffusione inversa ciascun metodo dispone di 32 worker per esecuzione. Il CPSO usa il backend fused. Nelle suite con callback scalari (Native, BBOB, CEC) si eseguono fino a 32 prove indipendenti in processi distinti. Ogni prova usa un solo worker. Il confronto di queste suite resta a valutazioni fissate. I tempi delle prove concorrenti non misurano il tempo di soluzione su una macchina dedicata.

## Controlli del CPSO

- Una volta per passata il codice misura il miglioramento relativo del minimo con denominatore limitato inferiormente a 1e-14 e la dispersione RMS delle posizioni normalizzate per il dominio.
- Con progresso sotto 1% il passo cresce del 10%, o del 25% con dispersione sotto 0,025. Altrimenti cala del 10%. Il passo resta tra 0,75 e 2 volte il riferimento. Sono parametri di progetto ancora da validare.
- Dopo due passate si sondano fino a quattro assi ogni quattro batch. Con progresso basso o dispersione ridotta si passa a otto assi per batch e si aggiunge una direzione tra due personal best distinti se disponibile.
- Il modello quadratico diagonale usa solo coppie simmetriche ammissibili con curvatura positiva e sufficientemente grande. Una singola proposta combinata richiede una valutazione nel batch successivo. Si accettano solo miglioramenti misurati.
- Dopo due passate senza miglioramento a dispersione ridotta, oppure otto altrimenti, il restart riguarda particelle senza progresso da almeno quattro passate. Il leader viene escluso. I contatori di raffinamento e restart sono nei singoli JSON. Nel profilo 512 triggers indica le passate di intensificazione.
- Tutti i candidati, compresi restart e sonde, occupano slot del budget. Le scadenze temporali mantengono la regola del batch completato.

## Comandi

Dalla radice del nuovo progetto, con le dipendenze in requirements.txt e l'ambiente attivato, i test tecnici sono disponibili con

```bash
python cpso.py test
python -m pytest -q tests
```

Per le campagne su Linux servono 32 core fisici visibili su un socket. Per BBOB e CEC servono anche coco-experiment e cec2013lsgo come sulla VM precedente.

### Configurazione diretta

```bash
bash cloud/run.sh pso paper --hybrid512 fixed --suite inverse native bbob cec
```

### Selezione opzionale prima del confronto

```bash
bash cloud/run.sh pso paper --hybrid512 select
bash cloud/run.sh pso paper --hybrid512 selected --suite inverse native bbob cec
```

Scegliere una delle due modalità prima di esaminare le classifiche. La selezione opzionale lancia 600 prove di sviluppo, con 5 semi, 4 problemi, 5 budget indipendenti (6.400, 12.800, 25.600, 51.200 e 102.400) e 6 combinazioni di topologia e batch. Popolazione sempre 512. Vince il rango medio minore, con spareggio secondo l'ordine dei candidati. Le prove di sviluppo usano semi separati e includono lo stesso modello inverso. La selezione non costituisce una validazione indipendente del modello.

I risultati vanno in results/pso512/fixed oppure results/pso512/selected e la selezione in results/pso512/development. Le tabelle, i test statistici e le figure sono quelli dello Studio III originale. La chiave cpso_selected identifica anche la configurazione diretta per compatibilità con i grafici. Il protocollo registra la modalità effettiva. Ripetendo il medesimo comando si riusano le prove valide già completate. Questi comandi lasciano accesa la VM.
