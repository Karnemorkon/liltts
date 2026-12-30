#!/usr/bin/env bash
set -uo pipefail
# Periodic backup of training artifacts/checkpoints/data.
# Destinations (any combination):
#   local dir:          arg 2 (default backups)                 -> KEEP_LOCAL (default 5)
#   Google Drive mount: DRIVE_DIR=/content/drive/MyDrive/holos-rvc-backups -> KEEP_DRIVE (default 10)
#   rclone remote:      GDRIVE_REMOTE="remote:path"             -> optional
# Env:
#   BACKUP_AUDIO=1     also include ov_out_v2 (large; off by default)
#   LOG_DIR            extra log directory to include (default /content/logs if present)
RUN_DIR="${1:-runs/holos4_v2}"
LOCAL_DIR="${2:-backups}"
KEEP_LOCAL="${KEEP_LOCAL:-5}"
KEEP_DRIVE="${KEEP_DRIVE:-10}"
TS="$(date -u +%Y%m%dT%H%M%SZ)"
RUN_NAME="$(basename "$RUN_DIR")"
NAME="${RUN_NAME}-${TS}"
mkdir -p "$LOCAL_DIR"
TMP="$(mktemp -d)"
trap 'rm -rf "$TMP"' EXIT

mkdir -p "$TMP/$NAME"
shopt -s nullglob
for f in config.json recipe.json metrics.jsonl train.log all.pt inference.pt model.onnx model.json acoustic.pt last.pt; do
  [ -f "$RUN_DIR/$f" ] && cp -a "$RUN_DIR/$f" "$TMP/$NAME/"
done

# numbered checkpoints only on demand (keep periodic backups small & fast)
if [ "${INCLUDE_MILESTONES:-0}" = "1" ] && [ -d "$RUN_DIR" ]; then
  find "$RUN_DIR" -maxdepth 1 -name 'step-*.pt' -mmin -180 -exec cp -a {} "$TMP/$NAME/" \; 2>/dev/null || true
fi

LOG_SRC="${LOG_DIR:-/content/logs}"
if [ -d "$LOG_SRC" ]; then
  mkdir -p "$TMP/$NAME/logs"
  cp -a "$LOG_SRC"/*.log "$TMP/$NAME/logs/" 2>/dev/null || true
fi

mkdir -p "$TMP/$NAME/meta"
for f in data_v2/config.json data_v2/styles.json data_v2/focus.json data_v2/strengths.json data_v2/manifest.json \
         data_v2/strengths-summary.json ov_report_v2/ov_qc.json ov_laugh_report_v2/ov_qc.json \
         dataset_holos_v3/masters_plan.jsonl dataset_holos_v3/laughter_plan.jsonl \
         test/refs_final/voice_map.json; do
  if [ -f "$f" ]; then
    dest="$TMP/$NAME/meta/$f"
    mkdir -p "$(dirname "$dest")"
    cp -a "$f" "$dest"
  fi
done

if [ "${BACKUP_AUDIO:-0}" = "1" ] && [ -d ov_out_v2 ]; then
  cp -a ov_out_v2 "$TMP/$NAME/"
fi

ARCHIVE="$LOCAL_DIR/$NAME.tar.gz"
tar -C "$TMP" -czf "$ARCHIVE.tmp" "$NAME" && mv "$ARCHIVE.tmp" "$ARCHIVE"
echo "[backup] local: $ARCHIVE ($(du -h "$ARCHIVE" | cut -f1))"

# prune old local backups for this run
ls -1t "$LOCAL_DIR/${RUN_NAME}"-*.tar.gz 2>/dev/null | tail -n +"$((KEEP_LOCAL+1))" | xargs -r rm -f || true

# direct copy to mounted Google Drive (e.g. /content/drive/MyDrive/holos-rvc-backups)
if [ -n "${DRIVE_DIR:-}" ]; then
  if [ -d "${DRIVE_DIR}" ] || mkdir -p "${DRIVE_DIR}" 2>/dev/null; then
    DEST="${DRIVE_DIR}/${RUN_NAME}"
    mkdir -p "$DEST"
    cp "$ARCHIVE" "$DEST/$NAME.tar.gz.tmp" && mv "$DEST/$NAME.tar.gz.tmp" "$DEST/$NAME.tar.gz"
    echo "[backup] gdrive(drive-mount): $DEST/$NAME.tar.gz"
    ls -1t "$DEST/${RUN_NAME}"-*.tar.gz 2>/dev/null | tail -n +"$((KEEP_DRIVE+1))" | xargs -r rm -f || true
  else
    echo "[backup] WARN: DRIVE_DIR $DRIVE_DIR not accessible" >&2
  fi
fi

# optional Google Drive via rclone
if [ -n "${GDRIVE_REMOTE:-}" ] && command -v rclone >/dev/null 2>&1; then
  rclone copy "$ARCHIVE" "$GDRIVE_REMOTE/$RUN_NAME/" && echo "[backup] gdrive(rclone): $GDRIVE_REMOTE/$RUN_NAME/"
fi
exit 0
