"""
Tests for nanochat/core_eval.py - pure utility functions.

Run: python -m pytest tests/test_core_eval.py -v
"""
import torch
import pytest

from nanochat.core_eval import (
    find_common_length,
    stack_sequences,
    render_prompts_mc,
    render_prompts_schema,
    render_prompts_lm,
)


# ---------------------------------------------------------------------------
# find_common_length
# ---------------------------------------------------------------------------
class TestFindCommonLength:
    def test_left_prefix(self):
        seqs = [[1, 2, 3, 4, 5], [1, 2, 3, 6, 7], [1, 2, 3, 8, 9]]
        assert find_common_length(seqs, direction='left') == 3

    def test_right_suffix(self):
        seqs = [[10, 20, 3, 4, 5], [30, 40, 3, 4, 5], [50, 60, 3, 4, 5]]
        assert find_common_length(seqs, direction='right') == 3

    def test_no_common_prefix(self):
        seqs = [[1, 2, 3], [4, 5, 6]]
        assert find_common_length(seqs, direction='left') == 0

    def test_no_common_suffix(self):
        seqs = [[1, 2, 3], [4, 5, 6]]
        assert find_common_length(seqs, direction='right') == 0

    def test_identical_sequences(self):
        seqs = [[1, 2, 3], [1, 2, 3]]
        assert find_common_length(seqs, direction='left') == 3

    def test_single_sequence(self):
        seqs = [[1, 2, 3]]
        assert find_common_length(seqs, direction='left') == 3
        assert find_common_length(seqs, direction='right') == 3

    def test_different_lengths_prefix(self):
        seqs = [[1, 2, 3, 4], [1, 2, 5]]
        assert find_common_length(seqs, direction='left') == 2

    def test_different_lengths_suffix(self):
        seqs = [[1, 2, 3], [0, 2, 3]]
        assert find_common_length(seqs, direction='right') == 2

    def test_empty_common(self):
        seqs = [[1], [2]]
        assert find_common_length(seqs, direction='left') == 0


# ---------------------------------------------------------------------------
# stack_sequences
# ---------------------------------------------------------------------------
class TestStackSequences:
    def test_same_length(self):
        tokens = [[1, 2, 3], [4, 5, 6]]
        result = stack_sequences(tokens, pad_token_id=0)
        expected = torch.tensor([[1, 2, 3], [4, 5, 6]])
        assert torch.equal(result, expected)

    def test_different_lengths_padded(self):
        tokens = [[1, 2, 3], [4, 5]]
        result = stack_sequences(tokens, pad_token_id=0)
        assert result.shape == (2, 3)
        assert result[0].tolist() == [1, 2, 3]
        assert result[1].tolist() == [4, 5, 0]

    def test_single_sequence(self):
        tokens = [[10, 20, 30]]
        result = stack_sequences(tokens, pad_token_id=-1)
        assert result.shape == (1, 3)
        assert result[0].tolist() == [10, 20, 30]

    def test_pad_token(self):
        tokens = [[1], [2, 3, 4]]
        result = stack_sequences(tokens, pad_token_id=99)
        assert result[0].tolist() == [1, 99, 99]
        assert result[1].tolist() == [2, 3, 4]


# ---------------------------------------------------------------------------
# render_prompts_mc
# ---------------------------------------------------------------------------
class TestRenderPromptsMC:
    def test_basic_mc(self):
        item = {
            'query': 'What is 1+1?',
            'choices': ['1', '2', '3', '4'],
            'gold': 1,
        }
        prompts = render_prompts_mc(item, continuation_delimiter=' ')
        assert len(prompts) == 4
        # Each prompt should end with the respective choice
        assert prompts[0].endswith('1')
        assert prompts[1].endswith('2')
        assert prompts[2].endswith('3')
        assert prompts[3].endswith('4')
        # All should contain the query
        for p in prompts:
            assert 'What is 1+1?' in p

    def test_with_fewshot(self):
        item = {
            'query': 'Capital of France?',
            'choices': ['London', 'Paris'],
            'gold': 1,
        }
        fewshot = [{
            'query': 'Capital of Germany?',
            'choices': ['Berlin', 'Munich'],
            'gold': 0,
        }]
        prompts = render_prompts_mc(item, continuation_delimiter='\nAnswer: ', fewshot_examples=fewshot)
        assert len(prompts) == 2
        # Fewshot example should appear
        assert 'Capital of Germany?' in prompts[0]
        assert 'Berlin' in prompts[0]  # correct answer from fewshot


# ---------------------------------------------------------------------------
# render_prompts_schema
# ---------------------------------------------------------------------------
class TestRenderPromptsSchema:
    def test_basic_schema(self):
        item = {
            'context_options': ['The dog barked', 'The cat meowed'],
            'continuation': 'because it was hungry.',
            'gold': 0,
        }
        prompts = render_prompts_schema(item, continuation_delimiter=' ')
        assert len(prompts) == 2
        assert 'The dog barked' in prompts[0]
        assert 'The cat meowed' in prompts[1]
        assert 'because it was hungry.' in prompts[0]
        assert 'because it was hungry.' in prompts[1]

    def test_with_fewshot(self):
        item = {
            'context_options': ['A', 'B'],
            'continuation': 'end.',
            'gold': 0,
        }
        fewshot = [{
            'context_options': ['C', 'D'],
            'continuation': 'prev.',
            'gold': 1,
        }]
        prompts = render_prompts_schema(item, continuation_delimiter=' ', fewshot_examples=fewshot)
        assert len(prompts) == 2
        # Fewshot should show the correct context for the gold answer
        assert 'D' in prompts[0]  # D is gold=1


# ---------------------------------------------------------------------------
# render_prompts_lm
# ---------------------------------------------------------------------------
class TestRenderPromptsLM:
    def test_basic_lm(self):
        item = {
            'context': 'The quick brown fox',
            'continuation': ' jumps over the lazy dog',
        }
        prompts = render_prompts_lm(item, continuation_delimiter='')
        assert len(prompts) == 2
        prompt_without, prompt_with = prompts
        # prompt_with should be prompt_without + continuation
        assert prompt_with.startswith(prompt_without)
        assert prompt_with.endswith('jumps over the lazy dog')

    def test_context_trimmed(self):
        item = {
            'context': '  The quick brown fox  ',
            'continuation': ' jumps',
        }
        prompts = render_prompts_lm(item, continuation_delimiter='')
        prompt_without, _ = prompts
        # Context should be trimmed
        assert not prompt_without.startswith(' ')
        assert not prompt_without.endswith(' ')
