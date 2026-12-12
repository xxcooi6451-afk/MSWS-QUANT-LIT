#!/usr/bin/env python3
"""兼容入口：转发到 scripts/build_theme_daily.py（日契约写端）。

用法：
  python scripts/backfill_industry_boards.py --start 20261026 --end 20261124
  python scripts/backfill_industry_boards.py --date 20261124
"""

from __future__ import annotations

import sys

from scripts.build_theme_daily import main

if __name__ == "__main__":
    raise SystemExit(main(sys.argv[1:]))
