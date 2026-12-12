import os
from pathlib import Path

import pytest

os.environ.setdefault('PYTEST_DEBUG_TEMPROOT', 'D:/vibe-trading/temp_pytest')

@pytest.fixture(scope='session', autouse=True)
def set_pytest_temp_root(tmp_path_factory):
    original_basetemp = tmp_path_factory._given_basetemp
    tmp_path_factory._given_basetemp = Path('D:/vibe-trading/temp_pytest')
    yield
    tmp_path_factory._given_basetemp = original_basetemp

