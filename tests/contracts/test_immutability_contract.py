"""IFC-R3 §10：Immutable Data Rule（铁律3）。

golden expected/ 基线为已产生事实：verify 流程运行前后字节必须不变。
"""
import hashlib
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
EXPECTED_DIR = ROOT / "tests" / "golden" / "expected"
HARNESS = ROOT / "tests" / "golden" / "run_golden.py"


def _fingerprints():
    return {
        p.name: hashlib.sha256(p.read_bytes()).hexdigest()
        for p in sorted(EXPECTED_DIR.glob("*.json"))
    }


def test_verify_run_does_not_mutate_baselines():
    before = _fingerprints()
    assert before, "expected/ 基线不存在"
    r = subprocess.run([sys.executable, str(HARNESS), "verify"],
                       capture_output=True, text=True, cwd=ROOT)
    assert r.returncode == 0, f"golden verify 失败:\n{r.stdout}\n{r.stderr}"
    after = _fingerprints()
    assert before == after, \
        "verify 运行导致 expected/ 基线被修改（违反 Immutable Data Rule，只允许追加新版本）"
