from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
PROVIDER = ROOT / "quant" / "data" / "provider.py"
PACKAGE = ROOT / "quant" / "data" / "providers"

REQUIRED_FILES = {
    "base.py",
    "tencent.py",
    "akshare.py",
    "tushare.py",
    "rds.py",
    "csv.py",
    "cached.py",
    "feed.py",
    "calendar.py",
    "registry.py",
    "circuit_breaker.py",
}


def test_provider_module_is_a_compatibility_facade():
    assert len(PROVIDER.read_text(encoding="utf-8").splitlines()) <= 200


def test_provider_package_exists():
    assert PACKAGE.is_dir()
    for name in REQUIRED_FILES:
        assert (PACKAGE / name).is_file(), f"missing provider module: {name}"


def test_provider_public_api_is_preserved():
    from quant.data.provider import (
        AkshareProvider,
        CachedProvider,
        CsvProvider,
        DataFeed,
        DataProvider,
        ProviderRequest,
        ProviderResult,
        RdsProvider,
        TencentProvider,
        TushareProvider,
    )

    assert all(
        cls is not None
        for cls in (
            AkshareProvider,
            CachedProvider,
            CsvProvider,
            DataFeed,
            DataProvider,
            ProviderRequest,
            ProviderResult,
            RdsProvider,
            TencentProvider,
            TushareProvider,
        )
    )
