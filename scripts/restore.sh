#!/usr/bin/env bash
set -euo pipefail

# Vibe-Trading data restore script.
# Usage: ./restore.sh <backup_file.tar.gz>

BACKUP_FILE="${1:?Usage: restore.sh <backup_file.tar.gz>}"
DATA_ROOT="${VIBE_DATA_ROOT:-/app/deploy}"
BACKUP_ROOT="${VIBE_BACKUP_ROOT:-/app/backups}"
DATA_DIR="${VIBE_DATA_DIR:-$DATA_ROOT/data}"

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
BACKUP_FILE="$(guard_path "$BACKUP_ROOT" "$BACKUP_FILE")"

if [ ! -f "$BACKUP_FILE" ]; then
    echo "error: backup file not found: $BACKUP_FILE" >&2
    exit 2
fi

STAGE="$DATA_DIR.restore.$$"
OLD="$DATA_DIR.pre_restore.$$"
cleanup() {
    rm -rf "$STAGE"
    if [ -d "$OLD" ]; then rm -rf "$OLD"; fi
}
trap cleanup EXIT

echo "[restore] source=$BACKUP_FILE"
echo "[restore] target=$DATA_DIR"

rm -rf "$STAGE"
mkdir -p "$STAGE"
tar -xzf "$BACKUP_FILE" -C "$STAGE"

if [ -d "$DATA_DIR" ]; then
    mv "$DATA_DIR" "$OLD"
fi

if mv "$STAGE" "$DATA_DIR"; then
    rm -rf "$OLD"
else
    if [ -d "$OLD" ]; then
        mv "$OLD" "$DATA_DIR"
    fi
    echo "error: restore failed; original data was restored" >&2
    exit 1
fi

trap - EXIT
rm -rf "$OLD"

echo "[restore] complete"
echo "[restore] restart: kubectl scale deployment vibe-trading --replicas=1 -n vibe-trading"
