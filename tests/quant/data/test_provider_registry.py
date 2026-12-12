"""provider 工厂 create_feed_provider 的测试（此前 45% 覆盖）。

覆盖四个已注册的名字、rds 的配置化构造、别名与未知名字的降级。
"""
from __future__ import annotations

import pytest

from quant.data.providers import registry as reg
from quant.data.providers.akshare import AKShareProvider
from quant.data.providers.rds import RdsProvider
from quant.data.providers.tencent import TencentProvider
from quant.data.providers.tushare import TuShareProvider


class TestBuiltinProviders:
    def test_akshare(self):
        assert isinstance(reg.create_feed_provider("akshare"), AKShareProvider)

    def test_tushare(self):
        assert isinstance(reg.create_feed_provider("tushare"), TuShareProvider)

    def test_tencent(self):
        assert isinstance(reg.create_feed_provider("tencent"), TencentProvider)

    def test_unknown_returns_none(self):
        assert reg.create_feed_provider("nope") is None

    def test_empty_name_returns_none(self):
        assert reg.create_feed_provider("") is None

    def test_min_interval_is_forwarded(self):
        provider = reg.create_feed_provider("tencent", min_interval_sec=2.5)
        assert provider.min_interval_sec == pytest.approx(2.5)


class TestRds:
    def test_uses_configured_instance(self, monkeypatch):
        monkeypatch.setattr(reg, "default_rds_instances", lambda: {
            "rds": {"base_url": "https://x", "api_key": "k", "verify": False,
                    "min_time_mode": "datetime", "use_pro_bar": True}})
        provider = reg.create_feed_provider("rds")
        assert isinstance(provider, RdsProvider)
        assert provider.provider_id == "rds"
        assert provider.min_interval_sec == pytest.approx(0.0)

    def test_promax_alias_resolves_to_its_own_entry(self, monkeypatch):
        monkeypatch.setattr(reg, "default_rds_instances", lambda: {
            "rds_promax": {"base_url": "https://y", "api_key": "k2",
                           "verify": False}})
        provider = reg.create_feed_provider("rds_promax")
        assert provider.provider_id == "rds_promax"

    def test_missing_config_returns_none(self, monkeypatch):
        monkeypatch.setattr(reg, "default_rds_instances", dict)
        assert reg.create_feed_provider("rds") is None

    def test_missing_promax_entry_returns_none(self, monkeypatch):
        monkeypatch.setattr(reg, "default_rds_instances", lambda: {
            "rds": {"base_url": "https://x", "api_key": "k", "verify": False}})
        assert reg.create_feed_provider("rds_promax") is None

    def test_optional_fields_have_defaults(self, monkeypatch):
        # min_time_mode / use_pro_bar 缺省时不应构造失败
        monkeypatch.setattr(reg, "default_rds_instances", lambda: {
            "rds": {"base_url": "https://x", "api_key": "k", "verify": False}})
        assert reg.create_feed_provider("rds") is not None

    def test_min_interval_is_forwarded(self, monkeypatch):
        monkeypatch.setattr(reg, "default_rds_instances", lambda: {
            "rds": {"base_url": "https://x", "api_key": "k", "verify": False}})
        provider = reg.create_feed_provider("rds", min_interval_sec=3.0)
        assert provider.min_interval_sec == pytest.approx(3.0)
