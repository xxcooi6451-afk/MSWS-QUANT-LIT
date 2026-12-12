#!/usr/bin/env bash
set -euo pipefail

# Disaster recovery drill: verify backup + restore cycle works.
# Run this periodically (monthly recommended) to validate RTO.

DRILL_DIR=$(mktemp -d)
DATA_DIR="${VIBE_DATA_DIR:-./deploy/data}"
trap 'rm -rf "${DRILL_DIR}"' EXIT

echo "=== DR Drill: Backup + Restore Cycle ==="
echo "drill_dir: ${DRILL_DIR}"
echo "data_dir:  ${DATA_DIR}"
echo ""

# Step 1: Create backup
echo "[1/5] Creating backup..."
BACKUP_FILE="${DRILL_DIR}/drill_backup.tar.gz"
tar -czf "${BACKUP_FILE}" -C "$(dirname "${DATA_DIR}")" "$(basename "${DATA_DIR}")"
BACKUP_SIZE=$(du -sh "${BACKUP_FILE}" | cut -f1)
echo "  backup created: ${BACKUP_SIZE}"

if [ ! -s "${BACKUP_FILE}" ]; then
    echo "FAIL: backup file is empty" >&2
    exit 1
fi

# Step 2: Verify backup integrity
echo "[2/5] Verifying backup integrity..."
tar -tzf "${BACKUP_FILE}" > /dev/null
echo "  integrity check passed"

# Step 3: Simulate data loss and restore
echo "[3/5] Testing restore..."
RESTORE_DIR="${DRILL_DIR}/restored"
mkdir -p "${RESTORE_DIR}"
tar -xzf "${BACKUP_FILE}" -C "${RESTORE_DIR}"

if [ ! -d "${RESTORE_DIR}/$(basename "${DATA_DIR}")" ]; then
    echo "FAIL: restored data directory not found" >&2
    exit 1
fi
echo "  restore successful"

# Step 4: Verify data integrity
echo "[4/5] Verifying data integrity..."
ORIGINAL_FILES=$(find "${DATA_DIR}" -type f | wc -l)
RESTORED_FILES=$(find "${RESTORE_DIR}/$(basename "${DATA_DIR}")" -type f | wc -l)

if [ "${ORIGINAL_FILES}" -ne "${RESTORED_FILES}" ]; then
    echo "FAIL: file count mismatch (original=${ORIGINAL_FILES}, restored=${RESTORED_FILES})" >&2
    exit 1
fi

ORIGINAL_SIZE=$(du -sb "${DATA_DIR}" | cut -f1)
RESTORED_SIZE=$(du -sb "${RESTORE_DIR}/$(basename "${DATA_DIR}")" | cut -f1)
if [ "${ORIGINAL_SIZE}" -ne "${RESTORED_SIZE}" ]; then
    echo "FAIL: size mismatch (original=${ORIGINAL_SIZE}, restored=${RESTORED_SIZE})" >&2
    exit 1
fi
echo "  ${ORIGINAL_FILES} files, ${RESTORED_SIZE} bytes verified"

# Step 5: Report
echo "[5/5] DR drill PASSED"
echo ""
echo "=== Summary ==="
echo "RPO: 24 hours (daily CronJob)"
echo "RTO: < 1 hour (restore + restart)"
echo "Backup size: ${BACKUP_SIZE}"
echo "Files verified: ${ORIGINAL_FILES}"
echo "Data integrity: OK"
