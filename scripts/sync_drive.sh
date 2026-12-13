#!/bin/bash
# sync_drive.sh - LOCALE -> REMOTO: carica notebook (e quello che serve loro) su Google Drive.
#
# Uso:   scripts/sync_drive.sh          carica
#        scripts/sync_drive.sh -n       prova a vuoto: mostra cosa caricherebbe, senza caricare
#
# Usa rclone (nessun Google Drive desktop necessario): serve un remote chiamato "gdrive-tesi",
# da configurare una volta sola, vedi README ("Sincronizzazione con Drive").
#
# Su Drive la cartella "TESI" ha la stessa struttura del repository, cosi' src/hdepic/*.py
# calcola gli stessi percorsi sul Mac e su Colab:
#   notebooks/  i notebook da aprire con Colab (solo .ipynb)
#   src/        codice importato dai notebook (solo .py)
#   data/       annotazioni HD-EPIC e dati derivati (json piccoli), letti dai notebook
# I video, i fotogrammi e results/ non vengono toccati (i risultati si scaricano con
# scripts/scarica_risultati.sh).
#
# Il Mac e' la copia di riferimento: i file diversi su Drive vengono sovrascritti.
# Non cancella nulla su Drive (rclone copy, non sync).
set -euo pipefail

PROG="$(cd "$(dirname "$0")/.." && pwd)"   # radice del progetto: la cartella sopra scripts/
REMOTO="${DRIVE_REMOTE:-gdrive-tesi:TESI}"

command -v rclone >/dev/null || { echo "rclone non installato: brew install rclone"; exit 1; }
rclone listremotes | grep -qx "${REMOTO%%:*}:" || { echo "Remote '${REMOTO%%:*}' non configurato: rclone config (vedi README)"; exit 1; }
rclone lsf "$REMOTO" --max-depth 1 >/dev/null 2>&1 || { echo "Cartella non trovata su Drive: $REMOTO"; exit 1; }

# Sempre un elemento nell'array: con la bash 3.2 di macOS e set -u un array vuoto da' "unbound variable"
PROVA=(--progress)
[ "${1:-}" = "-n" ] && PROVA=(--dry-run -v) && echo "== PROVA A VUOTO: nessun file viene caricato =="

ESCLUDI=(--exclude '.venv/**' --exclude 'venv/**' --exclude '__pycache__/**'
         --exclude '.ipynb_checkpoints/**' --exclude '.DS_Store' --exclude '*.mp4')

echo "-- notebook: notebooks/ -> $REMOTO/notebooks   (solo .ipynb)"
rclone copy "$PROG/notebooks" "$REMOTO/notebooks" "${PROVA[@]}" "${ESCLUDI[@]}" --include '*.ipynb'

echo "-- codice: src/ -> $REMOTO/src   (solo .py)"
rclone copy "$PROG/src" "$REMOTO/src" "${PROVA[@]}" "${ESCLUDI[@]}" --include '*.py'

echo "-- dati: data/ -> $REMOTO/data"
rclone copy "$PROG/data" "$REMOTO/data" "${PROVA[@]}" "${ESCLUDI[@]}"

echo "Fatto. Su Colab: apri i notebook da Drive > TESI > notebooks."
