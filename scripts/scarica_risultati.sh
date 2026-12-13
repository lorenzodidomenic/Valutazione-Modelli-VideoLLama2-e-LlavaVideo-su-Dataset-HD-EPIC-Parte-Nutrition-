#!/bin/bash
# scarica_risultati.sh - REMOTO -> LOCALE: porta in results/ i risultati prodotti su Colab.
#
# Uso:   scripts/scarica_risultati.sh          scarica
#        scripts/scarica_risultati.sh -n       prova a vuoto: mostra cosa scaricherebbe
#
#   Drive: TESI/results/baseline/   ->  results/baseline/
#   Drive: TESI/results/oracolo/    ->  results/oracolo/
#   (e qualsiasi altra sottocartella di TESI/results/)
#
# Usa rclone, remote "gdrive-tesi" (vedi README, "Sincronizzazione con Drive").
# Scrive in locale solo i file nuovi o piu' recenti su Drive (--update).
# Non cancella nulla ne' in locale ne' su Drive.
set -euo pipefail

PROG="$(cd "$(dirname "$0")/.." && pwd)"   # radice del progetto: la cartella sopra scripts/
REMOTO="${DRIVE_REMOTE:-gdrive-tesi:TESI}"

command -v rclone >/dev/null || { echo "rclone non installato: brew install rclone"; exit 1; }
rclone listremotes | grep -qx "${REMOTO%%:*}:" || { echo "Remote '${REMOTO%%:*}' non configurato: rclone config (vedi README)"; exit 1; }
rclone lsf "$REMOTO/results" --max-depth 1 >/dev/null 2>&1 || { echo "Cartella non trovata su Drive: $REMOTO/results (il run su Colab ha scritto in results/?)"; exit 1; }

PROVA=(--progress)
[ "${1:-}" = "-n" ] && PROVA=(--dry-run -v) && echo "== PROVA A VUOTO: nessun file viene scaricato =="

mkdir -p "$PROG/results"
rclone copy "$REMOTO/results" "$PROG/results" --update "${PROVA[@]}" \
      --exclude '.DS_Store' --exclude '.ipynb_checkpoints/**'

echo "Fatto. Risultati in $PROG/results/"
