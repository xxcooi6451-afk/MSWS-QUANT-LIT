#!/usr/bin/env bash
set -euo pipefail

# Vibe-Trading data backup script.
# RPO: 24 hours (run daily via cron/K8s CronJob)
# RTO: < 1 hour (restore = atomic swap + restart pod)

DATA_ROOT="${VIBE_DATA_ROOT:-/app/deploy}"
BACKUP_ROOT="${VIBE_BACKUP_ROOT:-/app/backups}"
DATA_DIR="${VIBE_DATA_DIR:-$DATA_ROOT/data}"
BACKUP_DIR="${VIBE_BACKUP_DIR:-$BACKUP_ROOT}"
RETENTION_DAYS="${VIBE_BACKUP_RETENTION_DAYS:-7}"

guard_root() {
    local root="$1"
    root="$(realpath -m "$root")"
    case "$root" in
        /|/tmp|/home) echo "refusing unsafe root: $root" >&2; exit 2 ;;
    esac
    printf '%s' "$root"
}

guard_path() {
    local root="$1" path="$2"
    root="$(realpath -m "$root")"
    path="$(realpath -m "$path")"
    if [[ "$path" == "$root" || "$path/" != "$root"/* ]]; then
        echo "path must stay strictly below root: root=$root path=$path" >&2
        exit 2
    fi
    printf '%s' "$path"
}

DATA_ROOT="$(guard_root "$DATA_ROOT")"
BACKUP_ROOT="$(guard_root "$BACKUP_ROOT")"
DATA_DIR="$(guard_path "$DATA_ROOT" "$DATA_DIR")"
BACKUP_DIR="$(guard_path "$BACKUP_ROOT" "$BACKUP_DIR")"

if ! [[ "$RETENTION_DAYS" =~ ^[1-9][0-9]*$ ]]; then
    echo "VIBE_BACKUP_RETENTION_DAYS must be a positive integer" >&2
    exit 2
fi

TIMESTAMP=$(date +%Y%m%d_%H%M%S)
BACKUP_FILE="$BACKUP_DIR/vibe-trading_${TIMESTAMP}.tar.gz"

mkdir -p "$DATA_DIR" "$BACKUP_DIR"

echo "[backup] starting at $TIMESTAMP"
echo "[backup] data_dir=$DATA_DIR"
echo "[backup] output=$BACKUP_FILE"

tar -czf "$BACKUP_FILE" -C "$DATA_DIR" .
echo "[backup] created: $BACKUP_FILE ($(du -sh "$BACKUP_FILE" | cut -f1))"

find "$BACKUP_DIR" -maxdepth 1 -type f -name 'vibe-trading_*.tar.gz' \
    -mtime "+$RETENTION_DAYS" -delete

echo "[backup] retention: $RETENTION_DAYS days"
echo "[backup] done"
