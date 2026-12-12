import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT))

# Set pytest base temp directory to avoid Windows permission issues
import contextlib  # noqa: E402
import os
import shutil
import tempfile
import uuid

os.environ.setdefault("PYTEST_DEBUG_TEMPROOT", tempfile.gettempdir())


def _system_temp_is_usable() -> bool:
    """Return False when the process cannot create files under the system temp dir.

    Locked-down sandboxes deny this, which makes pytest's ``tmp_path`` /
    ``tmp_path_factory`` and ``tempfile.TemporaryDirectory`` fail with
    ``PermissionError`` before any test body runs.
    """
    try:
        with tempfile.TemporaryDirectory() as probe:
            Path(probe, ".probe").write_text("ok", encoding="utf-8")
        return True
    except Exception:
        return False


# Repo-local, gitignored fallback used only when the system temp dir is unusable.
TEMP_ROOT = PROJECT_ROOT / "data" / "_pytest_tmp"
SYSTEM_TEMP_OK = _system_temp_is_usable()
if not SYSTEM_TEMP_OK:
    TEMP_ROOT.mkdir(parents=True, exist_ok=True)
    tempfile.tempdir = str(TEMP_ROOT)

    def _permissive_mkdtemp(suffix=None, prefix=None, dir=None):
        """mkdtemp that creates the directory with mode 0o777.

        This sandbox denies writing into directories created with 0o700, which is
        exactly what ``tempfile.mkdtemp`` uses by default; ``chmod`` afterwards is
        not honoured, so the mode must be right at creation time.
        """
        base = dir or tempfile.gettempdir()
        name = (prefix or tempfile.gettempprefix()) + uuid.uuid4().hex + (suffix or "")
        path = os.path.join(base, name)
        os.mkdir(path, 0o777)
        return path

    tempfile.mkdtemp = _permissive_mkdtemp
    tempfile.TemporaryDirectory._mkdtemp = staticmethod(_permissive_mkdtemp)

    _real_replace = os.replace

    def _tolerant_replace(src, dst, *args, **kwargs):
        """os.replace with a copy fallback for sandboxes that deny re-replace.

        This environment rejects the *second* atomic replace onto the same
        destination with ``WinError 5``. Production keeps using the atomic
        rename; only the test process falls back to copy-then-unlink.
        """
        try:
            return _real_replace(src, dst, *args, **kwargs)
        except PermissionError:
            with open(src, "rb") as fsrc, open(dst, "wb") as fdst:
                shutil.copyfileobj(fsrc, fdst)
            with contextlib.suppress(OSError):
                os.unlink(src)
            return None

    os.replace = _tolerant_replace


@pytest.fixture
def tmp_path():
    """Function-scoped temp dir usable in sandboxes without a writable %TEMP%."""
    if SYSTEM_TEMP_OK:
        path = Path(tempfile.mkdtemp())
    else:
        path = TEMP_ROOT / uuid.uuid4().hex
        path.mkdir(parents=True, exist_ok=True)
    try:
        yield path
    finally:
        shutil.rmtree(path, ignore_errors=True)

@pytest.fixture(autouse=True)
def set_random_seed():
    np.random.seed(42)

@pytest.fixture
def sample_price_data():
    dates = pd.date_range('2024-01-01', periods=252, freq='D')
    prices = 100 * np.exp(np.cumsum(np.random.randn(252) * 0.01))
    return pd.Series(prices, index=dates, name='close')

@pytest.fixture
def sample_panel_data():
    dates = pd.date_range('2024-01-01', periods=100, freq='D')
    symbols = ['000001.SZ', '000002.SZ', '600000.SH', '600036.SH']
    data = {}
    for sym in symbols:
        prices = 100 * np.exp(np.cumsum(np.random.randn(100) * 0.015))
        vols = np.abs(np.random.randn(100) * 1e6 + 1e6)
        data[sym] = pd.DataFrame({'close': prices, 'volume': vols}, index=dates)
    return data

@pytest.fixture
def sample_factor_panel(sample_panel_data):
    dates = list(sample_panel_data.values())[0].index
    symbols = list(sample_panel_data.keys())
    factor_values = np.random.randn(len(dates), len(symbols))
    return pd.DataFrame(factor_values, index=dates, columns=symbols)

@pytest.fixture
def sample_forward_returns(sample_panel_data):
    dates = list(sample_panel_data.values())[0].index
    symbols = list(sample_panel_data.keys())
    returns = np.random.randn(len(dates), len(symbols)) * 0.02
    return pd.DataFrame(returns, index=dates, columns=symbols)
