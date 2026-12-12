"""Contract: backup and restore must be defined with retention and safety."""

from __future__ import annotations

from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]


def test_backup_script_exists():
    backup = ROOT / "scripts" / "backup.sh"
    assert backup.exists(), "backup.sh is required for RPO"

    text = backup.read_text(encoding="utf-8")
    assert "tar -czf" in text, "must create compressed archive"
    assert "RETENTION" in text, "must define retention policy"
    assert "find" in text, "must prune old backups"


def test_restore_script_safeguards_data():
    restore = ROOT / "scripts" / "restore.sh"
    assert restore.exists(), "restore.sh is required for RTO"

    text = restore.read_text(encoding="utf-8")
    assert "pre_restore" in text, "must backup current data before overwrite"
    assert "tar -xzf" in text, "must extract archive"


def test_backup_and_restore_scripts_guard_paths():
    backup = ROOT / "scripts" / "backup.sh"
    restore = ROOT / "scripts" / "restore.sh"

    for path in (backup, restore):
        text = path.read_text(encoding="utf-8")
        assert "guard_root" in text
        assert "guard_path" in text
        assert 'rm -rf "${DATA_DIR}"' not in text


def test_restore_uses_atomic_sibling_swap():
    restore = (ROOT / "scripts" / "restore.sh").read_text(encoding="utf-8")
    assert 'STAGE="$DATA_DIR.restore.$$"' in restore
    assert 'OLD="$DATA_DIR.pre_restore.$$"' in restore
    assert 'mv "$STAGE" "$DATA_DIR"' in restore


def test_k8s_cronjob_schedules_backup():
    cronjob = ROOT / "k8s" / "cronjob-backup.yaml"
    assert cronjob.exists(), "k8s backup CronJob is required for automated RPO"

    text = cronjob.read_text(encoding="utf-8")
    assert "kind: CronJob" in text
    assert "schedule:" in text
    assert "tar -czf" in text
    assert "mtime +7" in text, "must retain 7 days of backups"


def test_k8s_backup_volume_is_durable():
    cronjob = ROOT / "k8s" / "cronjob-backup.yaml"
    backup_pvc = ROOT / "k8s" / "backup-pvc.yaml"

    assert backup_pvc.exists(), "backup PVC is required for durable backups"
    assert "name: vibe-trading-backups" in backup_pvc.read_text(encoding="utf-8")

    cronjob_text = cronjob.read_text(encoding="utf-8")
    assert "claimName: vibe-trading-backups" in cronjob_text
    assert "emptyDir" not in cronjob_text, "backup output must not use emptyDir"


def test_k8s_backup_archives_data_mount_root():
    cronjob = ROOT / "k8s" / "cronjob-backup.yaml"
    text = cronjob.read_text(encoding="utf-8")
    assert "-C /data ." in text
    assert "-C /data deploy" not in text


def test_rpo_rto_documented():
    backup = ROOT / "scripts" / "backup.sh"
    text = backup.read_text(encoding="utf-8")
    assert "RPO" in text, "RPO must be documented"
    assert "RTO" in text, "RTO must be documented"
