# Replay delle partite

Riproduce le partite salvate da `labyrinth.play.server` (cartella `games/`) con la stessa grafica del gioco.
Ogni posizione viene ricostruita con il motore `labyrinth/core.py`.

```powershell
python -m labyrinth.replay.server                      # partite in .\games
python -m labyrinth.replay.server --host 0.0.0.0       # anche dal portatile in rete
python -m labyrinth.replay.server games\20261204-132200-26b58c.json   # apre subito quella partita
```

Poi apri http://127.0.0.1:8001 (dal portatile usa l'indirizzo che il server stampa all'avvio).
Si può avviare insieme al gioco (che usa la porta 8000): una partita in corso compare come LIVE e si segue in diretta.

Comandi: Spazio play/pausa · ←/→ un passo · Shift+←/→ un turno · Home/End · +/− velocità.
Puoi anche trascinare un file .json sulla pagina. L'indirizzo `#id@passo` porta a un punto preciso della partita.
