"""
tests/test_sample_size_auto.py — Unit tests for RAM-based sample_size auto mode.

Run with:  pytest tests/test_sample_size_auto.py -v
"""

from src.shared import _resolve_sample_size_auto


def _cfg(**overrides):
    base = {
        "sample_size_auto_ram_fraction": 0.60,
        "sample_size_auto_reserve_mb": 1024,
        "sample_size_auto_overhead_factor": 6.0,
        "sample_size_auto_feature_hint": 40,
        "sample_size_auto_min": 10_000,
        "sample_size_auto_max": None,
    }
    base.update(overrides)
    return base


class TestResolveSampleSizeAuto:
    def test_respects_minimum_when_budget_tiny(self):
        cfg = _cfg(sample_size_auto_min=25_000)
        # Very small available RAM budget after reserve.
        resolved = _resolve_sample_size_auto(cfg, available_ram_bytes=512 * 1024 * 1024)
        assert resolved == 25_000

    def test_applies_max_cap_when_present(self):
        cfg = _cfg(sample_size_auto_max=123_456)
        resolved = _resolve_sample_size_auto(cfg, available_ram_bytes=256 * 1024 * 1024 * 1024)
        assert resolved == 123_456

    def test_increases_with_more_available_ram(self):
        cfg = _cfg()
        small = _resolve_sample_size_auto(cfg, available_ram_bytes=8 * 1024 * 1024 * 1024)
        large = _resolve_sample_size_auto(cfg, available_ram_bytes=32 * 1024 * 1024 * 1024)
        assert large > small

    def test_lower_overhead_yields_larger_result(self):
        low_overhead = _cfg(sample_size_auto_overhead_factor=4.0)
        high_overhead = _cfg(sample_size_auto_overhead_factor=8.0)
        ram = 24 * 1024 * 1024 * 1024
        resolved_low = _resolve_sample_size_auto(low_overhead, available_ram_bytes=ram)
        resolved_high = _resolve_sample_size_auto(high_overhead, available_ram_bytes=ram)
        assert resolved_low > resolved_high
