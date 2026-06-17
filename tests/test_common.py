"""
Tests for nanochat/common.py - common utility functions.

Run: python -m pytest tests/test_common.py -v
"""
import os
import logging

import pytest
import torch

from nanochat.common import (
    ColoredFormatter,
    DummyWandb,
    autodetect_device_type,
    get_base_dir,
    get_peak_flops,
    is_ddp_initialized,
    is_ddp_requested,
    print0,
    get_dist_info,
)


# ---------------------------------------------------------------------------
# get_base_dir
# ---------------------------------------------------------------------------
class TestGetBaseDir:
    def test_default_uses_cache(self):
        # Unset env var if present
        old = os.environ.pop("NANOCHAT_BASE_DIR", None)
        try:
            d = get_base_dir()
            assert d.endswith("nanochat")
            assert ".cache" in d
            assert os.path.isdir(d)
        finally:
            if old is not None:
                os.environ["NANOCHAT_BASE_DIR"] = old

    def test_custom_env(self, tmp_path):
        custom = str(tmp_path / "custom_nanochat")
        old = os.environ.get("NANOCHAT_BASE_DIR")
        os.environ["NANOCHAT_BASE_DIR"] = custom
        try:
            d = get_base_dir()
            assert d == custom
            assert os.path.isdir(d)
        finally:
            if old is not None:
                os.environ["NANOCHAT_BASE_DIR"] = old
            else:
                del os.environ["NANOCHAT_BASE_DIR"]


# ---------------------------------------------------------------------------
# DummyWandb
# ---------------------------------------------------------------------------
class TestDummyWandb:
    def test_log_noop(self):
        w = DummyWandb()
        w.log({"loss": 1.0})

    def test_finish_noop(self):
        w = DummyWandb()
        w.finish()


# ---------------------------------------------------------------------------
# is_ddp_requested / is_ddp_initialized
# ---------------------------------------------------------------------------
class TestDDP:
    def test_not_requested_by_default(self):
        # Remove DDP env vars if set
        saved = {}
        for k in ("RANK", "LOCAL_RANK", "WORLD_SIZE"):
            saved[k] = os.environ.pop(k, None)
        try:
            assert is_ddp_requested() is False
        finally:
            for k, v in saved.items():
                if v is not None:
                    os.environ[k] = v

    def test_requested_when_env_set(self):
        saved = {}
        for k in ("RANK", "LOCAL_RANK", "WORLD_SIZE"):
            saved[k] = os.environ.get(k)
        os.environ["RANK"] = "0"
        os.environ["LOCAL_RANK"] = "0"
        os.environ["WORLD_SIZE"] = "1"
        try:
            assert is_ddp_requested() is True
        finally:
            for k, v in saved.items():
                if v is not None:
                    os.environ[k] = v
                else:
                    os.environ.pop(k, None)

    def test_not_initialized(self):
        assert is_ddp_initialized() is False


# ---------------------------------------------------------------------------
# get_dist_info
# ---------------------------------------------------------------------------
class TestGetDistInfo:
    def test_single_process(self):
        saved = {}
        for k in ("RANK", "LOCAL_RANK", "WORLD_SIZE"):
            saved[k] = os.environ.pop(k, None)
        try:
            ddp, rank, local_rank, world_size = get_dist_info()
            assert ddp is False
            assert rank == 0
            assert local_rank == 0
            assert world_size == 1
        finally:
            for k, v in saved.items():
                if v is not None:
                    os.environ[k] = v


# ---------------------------------------------------------------------------
# autodetect_device_type
# ---------------------------------------------------------------------------
class TestAutodetectDevice:
    def test_returns_string(self):
        dt = autodetect_device_type()
        assert dt in ("cuda", "mps", "cpu")


# ---------------------------------------------------------------------------
# get_peak_flops
# ---------------------------------------------------------------------------
class TestGetPeakFlops:
    def test_h100(self):
        assert get_peak_flops("NVIDIA H100 80GB HBM3") == 989e12

    def test_h100_pcie(self):
        assert get_peak_flops("NVIDIA H100 PCIe") == 756e12

    def test_a100(self):
        assert get_peak_flops("NVIDIA A100-SXM4-80GB") == 312e12

    def test_3090(self):
        assert get_peak_flops("NVIDIA GeForce RTX 3090") == 71e12

    def test_4090(self):
        assert get_peak_flops("NVIDIA GeForce RTX 4090") == 165.2e12

    def test_unknown_returns_inf(self):
        assert get_peak_flops("Unknown GPU XYZ") == float('inf')

    def test_case_insensitive(self):
        # get_peak_flops lowercases the name
        assert get_peak_flops("nvidia h100") == 989e12

    def test_b200(self):
        assert get_peak_flops("NVIDIA B200") == 2.25e15

    def test_mi300x(self):
        assert get_peak_flops("AMD Instinct MI300X") == 1.3074e15


# ---------------------------------------------------------------------------
# print0
# ---------------------------------------------------------------------------
class TestPrint0:
    def test_rank0_prints(self, capsys):
        saved = os.environ.get("RANK")
        os.environ.pop("RANK", None)
        try:
            print0("hello")
            captured = capsys.readouterr()
            assert "hello" in captured.out
        finally:
            if saved is not None:
                os.environ["RANK"] = saved

    def test_non_rank0_suppressed(self, capsys):
        saved = os.environ.get("RANK")
        os.environ["RANK"] = "1"
        try:
            print0("should not appear")
            captured = capsys.readouterr()
            assert "should not appear" not in captured.out
        finally:
            if saved is not None:
                os.environ["RANK"] = saved
            else:
                del os.environ["RANK"]


# ---------------------------------------------------------------------------
# ColoredFormatter
# ---------------------------------------------------------------------------
class TestColoredFormatter:
    def test_info_formatting(self):
        fmt = ColoredFormatter('%(levelname)s - %(message)s')
        record = logging.LogRecord(
            name="test", level=logging.INFO,
            pathname="", lineno=0, msg="Shard 5 processed 100 GB",
            args=(), exc_info=None,
        )
        result = fmt.format(record)
        # Should contain ANSI color codes
        assert '\033[' in result
        assert 'Shard 5' in result

    def test_warning_formatting(self):
        fmt = ColoredFormatter('%(levelname)s - %(message)s')
        record = logging.LogRecord(
            name="test", level=logging.WARNING,
            pathname="", lineno=0, msg="something bad",
            args=(), exc_info=None,
        )
        result = fmt.format(record)
        assert '\033[33m' in result  # yellow

    def test_debug_formatting(self):
        fmt = ColoredFormatter('%(levelname)s - %(message)s')
        record = logging.LogRecord(
            name="test", level=logging.DEBUG,
            pathname="", lineno=0, msg="debug msg",
            args=(), exc_info=None,
        )
        result = fmt.format(record)
        assert '\033[36m' in result  # cyan
