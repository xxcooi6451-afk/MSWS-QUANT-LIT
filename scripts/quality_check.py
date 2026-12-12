#!/usr/bin/env python
# 简单的代码质量检查脚本 (pre-commit 替代)
import subprocess
import sys


def run_checks():
    checks = [
        ('ruff check', ['python', '-m', 'ruff', 'check', 'quant/']),
        ('ruff format', ['python', '-m', 'ruff', 'format', 'quant/', '--check']),
        ('mypy', ['python', '-m', 'mypy', 'quant/', '--ignore-missing-imports']),
    ]

    for name, cmd in checks:
        print(f'=== {name} ===')
        result = subprocess.run(cmd, capture_output=True, text=True)
        if result.returncode != 0:
            print(result.stdout)
            print(result.stderr)
            print(f'{name} FAILED')
            return False
        print(f'{name} PASSED')
    return True

if __name__ == '__main__':
    success = run_checks()
    sys.exit(0 if success else 1)
