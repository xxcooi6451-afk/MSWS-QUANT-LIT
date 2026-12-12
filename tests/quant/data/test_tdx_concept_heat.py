"""概念热度脚本：成分解析与涨跌停判定。"""
from __future__ import annotations

from decimal import Decimal
from pathlib import Path

import pytest

from scripts.tdx_concept_heat import (
    _is_limit_down,
    _is_limit_up,
    invert_blocks,
    read_gn_blocks,
)


def test_limit_up_down_helpers():
    assert _is_limit_up(11.0, 10.0, Decimal("0.10"))
    assert not _is_limit_up(10.5, 10.0, Decimal("0.10"))
    assert _is_limit_down(9.0, 10.0, Decimal("0.10"))
    assert not _is_limit_down(9.5, 10.0, Decimal("0.10"))


@pytest.mark.skipif(
    not Path(r"D:\tdx\T0002\hq_cache\infoharbor_block.dat").is_file(),
    reason="infoharbor_block.dat missing",
)
def test_read_gn_blocks_live():
    blocks = read_gn_blocks(r"D:\tdx", max_members=350)
    assert len(blocks) > 50
    assert "通达信88" not in blocks  # 默认剔除
    inv = invert_blocks(blocks)
    assert len(inv) > 1000
