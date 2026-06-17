"""
Tests for nanochat/report.py - training report utilities.

Run: python -m pytest tests/test_report.py -v
"""
import datetime
import os
import tempfile

import pytest

from nanochat.report import (
    DummyReport,
    EXPECTED_FILES,
    Report,
    estimate_cost,
    extract,
    extract_timestamp,
    run_command,
    slugify,
)


# ---------------------------------------------------------------------------
# run_command
# ---------------------------------------------------------------------------
class TestRunCommand:
    def test_echo(self):
        out = run_command("echo hello")
        assert out == "hello"

    def test_failing_command(self):
        out = run_command("false")
        # 'false' produces no stdout; returncode != 0
        assert out is None or out == ""

    def test_nonexistent_command(self):
        out = run_command("nonexistent_command_xyz_12345 2>/dev/null")
        assert out is None or out == ""

    def test_returns_stdout_on_partial_failure(self):
        # A command that writes stdout but exits non-zero
        out = run_command("echo partial && false")
        # Should return stdout because there is output
        assert out is not None
        assert "partial" in out


# ---------------------------------------------------------------------------
# slugify
# ---------------------------------------------------------------------------
class TestSlugify:
    def test_basic(self):
        assert slugify("Hello World") == "hello-world"

    def test_already_slug(self):
        assert slugify("hello-world") == "hello-world"

    def test_uppercase(self):
        assert slugify("FOO BAR") == "foo-bar"

    def test_no_spaces(self):
        assert slugify("foobar") == "foobar"


# ---------------------------------------------------------------------------
# extract
# ---------------------------------------------------------------------------
class TestExtract:
    def test_single_key(self):
        section = "- CORE: 0.256\n- ARC-Easy: 0.75\n"
        result = extract(section, "CORE")
        assert result == {"CORE": "0.256"}

    def test_multiple_keys(self):
        section = "- CORE: 0.256\n- ARC-Easy: 0.75\n- MMLU: 0.45\n"
        result = extract(section, ["CORE", "MMLU"])
        assert result == {"CORE": "0.256", "MMLU": "0.45"}

    def test_missing_key(self):
        section = "- CORE: 0.256\n"
        result = extract(section, "MISSING")
        assert result == {}

    def test_empty_section(self):
        result = extract("", "CORE")
        assert result == {}


# ---------------------------------------------------------------------------
# extract_timestamp
# ---------------------------------------------------------------------------
class TestExtractTimestamp:
    def test_valid_timestamp(self):
        content = "timestamp: 2025-01-15 10:30:45\nsome data"
        ts = extract_timestamp(content, "timestamp:")
        assert ts is not None
        assert ts.year == 2025
        assert ts.month == 1
        assert ts.day == 15
        assert ts.hour == 10
        assert ts.minute == 30

    def test_missing_prefix(self):
        content = "no timestamp here\n"
        ts = extract_timestamp(content, "timestamp:")
        assert ts is None

    def test_invalid_format(self):
        content = "timestamp: not-a-date\n"
        ts = extract_timestamp(content, "timestamp:")
        assert ts is None

    def test_run_started_prefix(self):
        content = "Run started: 2025-06-01 08:00:00\n"
        ts = extract_timestamp(content, "Run started:")
        assert ts is not None
        assert ts.year == 2025


# ---------------------------------------------------------------------------
# estimate_cost
# ---------------------------------------------------------------------------
class TestEstimateCost:
    def test_no_gpu(self):
        result = estimate_cost({"available": False})
        assert result is None

    def test_h100_with_runtime(self):
        gpu_info = {
            "available": True,
            "count": 8,
            "names": ["NVIDIA H100 80GB HBM3"],
            "memory_gb": [80.0] * 8,
        }
        result = estimate_cost(gpu_info, runtime_hours=2.0)
        assert result is not None
        assert result["gpu_type"] == "NVIDIA H100 80GB HBM3"
        assert result["hourly_rate"] == 3.00 * 8
        assert result["estimated_total"] == 3.00 * 8 * 2.0

    def test_a100(self):
        gpu_info = {
            "available": True,
            "count": 1,
            "names": ["NVIDIA A100-SXM4-80GB"],
            "memory_gb": [80.0],
        }
        result = estimate_cost(gpu_info)
        assert result is not None
        assert result["hourly_rate"] == 1.79

    def test_unknown_gpu_uses_default(self):
        gpu_info = {
            "available": True,
            "count": 2,
            "names": ["Unknown GPU X"],
            "memory_gb": [16.0, 16.0],
        }
        result = estimate_cost(gpu_info, runtime_hours=1.0)
        assert result is not None
        assert result["hourly_rate"] == 2.0 * 2

    def test_no_runtime(self):
        gpu_info = {
            "available": True,
            "count": 1,
            "names": ["NVIDIA V100"],
            "memory_gb": [32.0],
        }
        result = estimate_cost(gpu_info)
        assert result["estimated_total"] is None


# ---------------------------------------------------------------------------
# Report class
# ---------------------------------------------------------------------------
class TestReport:
    def test_log_creates_file(self, tmp_path):
        report = Report(str(tmp_path))
        path = report.log("Test Section", [{"key1": "val1"}, {"key2": 42}])
        assert os.path.exists(path)
        content = open(path).read()
        assert "## Test Section" in content
        assert "key1: val1" in content

    def test_log_float_formatting(self, tmp_path):
        report = Report(str(tmp_path))
        path = report.log("Metrics", [{"loss": 0.123456789}])
        content = open(path).read()
        assert "0.1235" in content

    def test_log_large_int_formatting(self, tmp_path):
        report = Report(str(tmp_path))
        path = report.log("Stats", [{"tokens": 1000000}])
        content = open(path).read()
        assert "1,000,000" in content

    def test_log_string_data(self, tmp_path):
        report = Report(str(tmp_path))
        path = report.log("Notes", ["This is a raw string note.\n"])
        content = open(path).read()
        assert "This is a raw string note." in content

    def test_log_skips_falsy(self, tmp_path):
        report = Report(str(tmp_path))
        path = report.log("Mixed", [None, "", {"key": "val"}])
        content = open(path).read()
        assert "key: val" in content

    def test_log_slug(self, tmp_path):
        report = Report(str(tmp_path))
        path = report.log("Base Model Training", [{"step": 100}])
        assert path.endswith("base-model-training.md")

    def test_reset(self, tmp_path):
        report = Report(str(tmp_path))
        # Create some section files
        for fn in EXPECTED_FILES[:3]:
            open(os.path.join(str(tmp_path), fn), "w").write("test")
        report.reset()
        # Section files should be removed
        for fn in EXPECTED_FILES[:3]:
            assert not os.path.exists(os.path.join(str(tmp_path), fn))
        # Header should be created
        header_path = os.path.join(str(tmp_path), "header.md")
        assert os.path.exists(header_path)
        content = open(header_path).read()
        assert "Run started:" in content

    def test_generate_no_sections(self, tmp_path):
        """Generate should handle missing section files gracefully."""
        report = Report(str(tmp_path))
        report.reset()
        path = report.generate()
        assert os.path.exists(path)
        content = open(path).read()
        assert "Summary" in content


# ---------------------------------------------------------------------------
# DummyReport
# ---------------------------------------------------------------------------
class TestDummyReport:
    def test_log_noop(self):
        r = DummyReport()
        r.log("section", [])

    def test_reset_noop(self):
        r = DummyReport()
        r.reset()
