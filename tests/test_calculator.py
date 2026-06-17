"""
Tests for nanochat/engine.py - calculator/tool use helpers.

Run: python -m pytest tests/test_calculator.py -v
"""
import pytest

from nanochat.engine import use_calculator, eval_with_timeout, sample_next_token

import torch


# ---------------------------------------------------------------------------
# use_calculator
# ---------------------------------------------------------------------------
class TestUseCalculator:
    # --- Math expressions ---
    def test_addition(self):
        assert use_calculator("2 + 3") == 5

    def test_subtraction(self):
        assert use_calculator("10 - 4") == 6

    def test_multiplication(self):
        assert use_calculator("6 * 7") == 42

    def test_division(self):
        assert use_calculator("10 / 4") == 2.5

    def test_parentheses(self):
        assert use_calculator("(2 + 3) * 4") == 20

    def test_float_result(self):
        result = use_calculator("1 / 3")
        assert abs(result - 0.3333) < 0.01

    def test_comma_removal(self):
        assert use_calculator("1,000 + 2,000") == 3000

    def test_power_disallowed(self):
        assert use_calculator("2 ** 10") is None

    def test_empty_expression(self):
        assert use_calculator("") is None

    def test_spaces_only(self):
        assert use_calculator("   ") is None

    # --- String operations ---
    def test_string_count(self):
        assert use_calculator("'strawberry'.count('r')") == 3

    def test_string_count_single_char(self):
        assert use_calculator("'hello'.count('l')") == 2

    def test_string_count_missing(self):
        assert use_calculator("'hello'.count('z')") == 0

    # --- Dangerous patterns blocked ---
    def test_import_blocked(self):
        assert use_calculator("import os") is None

    def test_exec_blocked(self):
        assert use_calculator("exec('print(1)')") is None

    def test_eval_blocked(self):
        assert use_calculator("eval('1+1')") is None

    def test_dunder_blocked(self):
        assert use_calculator("''.__class__") is None

    def test_getattr_blocked(self):
        assert use_calculator("getattr('', 'join')") is None

    def test_open_blocked(self):
        assert use_calculator("open('/etc/passwd')") is None

    # --- Unsupported string methods ---
    def test_string_without_count_rejected(self):
        # Only .count() is supported
        assert use_calculator("'hello'.upper()") is None

    # --- Special characters rejected ---
    def test_semicolon_rejected(self):
        assert use_calculator("1+1; import os") is None

    def test_bracket_rejected(self):
        assert use_calculator("[1,2,3]") is None


# ---------------------------------------------------------------------------
# eval_with_timeout
# ---------------------------------------------------------------------------
class TestEvalWithTimeout:
    def test_basic_eval(self):
        assert eval_with_timeout("2 + 3") == 5

    def test_invalid_expr_returns_none(self):
        assert eval_with_timeout("invalid code @@@") is None

    def test_division(self):
        assert eval_with_timeout("10 / 2") == 5.0


# ---------------------------------------------------------------------------
# sample_next_token
# ---------------------------------------------------------------------------
class TestSampleNextToken:
    def test_temperature_zero(self):
        logits = torch.tensor([[0.1, 0.9, 0.5]])
        token = sample_next_token(logits, rng=None, temperature=0.0)
        assert token.item() == 1  # argmax

    def test_top_k(self):
        rng = torch.Generator()
        rng.manual_seed(42)
        logits = torch.tensor([[10.0, 0.0, 0.0, 0.0, 0.0]])
        token = sample_next_token(logits, rng=rng, temperature=1.0, top_k=1)
        assert token.item() == 0  # only top-1 considered

    def test_output_shape(self):
        rng = torch.Generator()
        rng.manual_seed(42)
        logits = torch.randn(4, 100)
        token = sample_next_token(logits, rng=rng, temperature=1.0)
        assert token.shape == (4, 1)

    def test_top_k_larger_than_vocab(self):
        rng = torch.Generator()
        rng.manual_seed(42)
        logits = torch.tensor([[1.0, 2.0, 3.0]])
        token = sample_next_token(logits, rng=rng, temperature=1.0, top_k=100)
        assert token.shape == (1, 1)
        assert 0 <= token.item() <= 2
