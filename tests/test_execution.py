"""
Tests for nanochat/execution.py - sandboxed code execution.

Run: python -m pytest tests/test_execution.py -v
"""
import io
import os
import pytest

from nanochat.execution import (
    ExecutionResult,
    WriteOnlyStringIO,
    chdir,
    execute_code,
)


# ---------------------------------------------------------------------------
# ExecutionResult
# ---------------------------------------------------------------------------
class TestExecutionResult:
    def test_repr_success(self):
        r = ExecutionResult(success=True, stdout="hello\n", stderr="")
        text = repr(r)
        assert "success=True" in text
        assert "hello" in text

    def test_repr_timeout(self):
        r = ExecutionResult(success=False, stdout="", stderr="", timeout=True, error="Timed out")
        text = repr(r)
        assert "timeout=True" in text
        assert "Timed out" in text

    def test_repr_memory(self):
        r = ExecutionResult(success=False, stdout="", stderr="", memory_exceeded=True, error="OOM")
        text = repr(r)
        assert "memory_exceeded=True" in text

    def test_repr_minimal(self):
        r = ExecutionResult(success=False, stdout="", stderr="")
        text = repr(r)
        assert "success=False" in text
        # No stdout/stderr/error/timeout/memory fields when empty/default
        assert "stdout" not in text
        assert "timeout" not in text

    def test_repr_stderr(self):
        r = ExecutionResult(success=True, stdout="", stderr="warn")
        text = repr(r)
        assert "stderr" in text


# ---------------------------------------------------------------------------
# WriteOnlyStringIO
# ---------------------------------------------------------------------------
class TestWriteOnlyStringIO:
    def test_write_succeeds(self):
        s = WriteOnlyStringIO()
        s.write("hello")
        # Writing should not raise

    def test_read_raises(self):
        s = WriteOnlyStringIO()
        with pytest.raises(IOError):
            s.read()

    def test_readline_raises(self):
        s = WriteOnlyStringIO()
        with pytest.raises(IOError):
            s.readline()

    def test_readlines_raises(self):
        s = WriteOnlyStringIO()
        with pytest.raises(IOError):
            s.readlines()

    def test_readable_returns_false(self):
        s = WriteOnlyStringIO()
        assert s.readable() is False


# ---------------------------------------------------------------------------
# chdir context manager
# ---------------------------------------------------------------------------
class TestChdir:
    def test_chdir_changes_directory(self, tmp_path):
        original = os.getcwd()
        with chdir(str(tmp_path)):
            assert os.getcwd() == str(tmp_path)
        assert os.getcwd() == original

    def test_chdir_dot_is_noop(self):
        original = os.getcwd()
        with chdir("."):
            assert os.getcwd() == original
        assert os.getcwd() == original


# ---------------------------------------------------------------------------
# execute_code - the main public API
# ---------------------------------------------------------------------------
class TestExecuteCode:
    # Use a generous memory limit to avoid flaky subprocess memory errors
    BIG_MEM = 2 * 1024 * 1024 * 1024  # 2 GB

    def test_simple_print(self):
        result = execute_code("print('hello world')", maximum_memory_bytes=self.BIG_MEM)
        assert result.success is True
        assert result.stdout.strip() == "hello world"
        assert result.timeout is False

    def test_arithmetic(self):
        result = execute_code("print(2 + 3)", maximum_memory_bytes=self.BIG_MEM)
        assert result.success is True
        assert "5" in result.stdout

    def test_syntax_error(self):
        result = execute_code("def", maximum_memory_bytes=self.BIG_MEM)
        assert result.success is False
        assert result.error is not None

    def test_runtime_error(self):
        result = execute_code("1/0", maximum_memory_bytes=self.BIG_MEM)
        assert result.success is False
        assert "ZeroDivisionError" in result.error

    def test_name_error(self):
        result = execute_code("print(undefined_variable)", maximum_memory_bytes=self.BIG_MEM)
        assert result.success is False
        assert "NameError" in result.error

    def test_timeout(self):
        result = execute_code("import time; time.sleep(10)", timeout=0.5, maximum_memory_bytes=self.BIG_MEM)
        assert result.success is False
        assert result.timeout is True

    def test_multiline_code(self):
        code = """
x = 10
y = 20
print(x + y)
"""
        result = execute_code(code, maximum_memory_bytes=self.BIG_MEM)
        assert result.success is True
        assert "30" in result.stdout

    def test_import_math(self):
        result = execute_code("import math; print(math.pi)", maximum_memory_bytes=self.BIG_MEM)
        assert result.success is True
        assert "3.14" in result.stdout

    def test_empty_code(self):
        result = execute_code("", maximum_memory_bytes=self.BIG_MEM)
        assert result.success is True
        assert result.stdout == ""

    def test_stderr_capture(self):
        result = execute_code("import sys; print('err', file=sys.stderr)", maximum_memory_bytes=self.BIG_MEM)
        assert result.success is True
        assert "err" in result.stderr

    def test_stdout_and_stderr(self):
        code = """
import sys
print('out')
print('err', file=sys.stderr)
"""
        result = execute_code(code, maximum_memory_bytes=self.BIG_MEM)
        assert result.success is True
        assert "out" in result.stdout
        assert "err" in result.stderr
