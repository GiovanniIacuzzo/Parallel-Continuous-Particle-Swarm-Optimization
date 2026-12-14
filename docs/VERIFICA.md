# Rapporto di collaudo

Controlli effettuati in Linux x86_64 con Python 3.12, CMake 4.4.5 e C++20 prima della distribuzione.

| Prova | Esito |
|---|---|
| CTest | 4 superati |
| Integrazione e analisi su dati di prova | 7 superati |
| Suite pytest, con COCO | 113 superati, un avviso di deprecazione del plugin anyio |
| I, smoke | 80 selezione, 48 verifica, 32 screen, 16 ablation |
| II, smoke a 2 worker | 34 blocchi, 214 misure, PDF in sette sezioni |
| Selezione smoke | 95 prove su sei stadi |
| III, smoke | 22 run inverse, 66 native, 11 BBOB con COCO 2.8.4 |
| Ripresa | Blocco di scaling, selezione e confronto da cache verificati |
| Script Bash | Sintassi verificata |

Si è controllata l'uguaglianza delle storie osservate nei tre backend anche con raffinamento, il rispetto del budget FE, la scadenza dei batch e la riproducibilità fra uno e due worker delle baseline inverse. La statistica su più funzioni e lo stimatore di ore sono stati testati anche con fixture sintetiche. Tali fixture non forniscono stime di durata reali.

Restano da verificare su hardware di destinazione macOS, installazione in una VM Ubuntu pulita, visibilità di socket e core per --bind, tempi reali e capacità del credito. La suite CEC, Slurm e le campagne estese non sono state eseguite. Le prove brevi non autorizzano conclusioni sulle prestazioni né certificano la conformità di ogni variante a una particolare implementazione degli autori originali. Controllare i parametri e le differenze dai riferimenti prima della pubblicazione.
