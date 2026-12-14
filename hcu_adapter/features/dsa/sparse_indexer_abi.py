"""Explicit Core sparse-indexer contracts shared by GLM and C4 admission."""

import inspect

PARAMETERS = (
    'hidden_states', 'k_cache_prefix', 'kv_cache', 'q_fp8', 'k', 'weights',
    'quant_block_size', 'scale_fmt', 'topk_tokens', 'head_dim', 'max_model_len',
    'total_seq_lens', 'topk_indices_buffer', 'skip_k_cache_insert', 'compress_ratio',
    'candidate_blocks', 'candidate_block_size', 'candidate_write',
)
DEFAULTS = dict(skip_k_cache_insert=False, compress_ratio=1, candidate_blocks=None,
                candidate_block_size=0, candidate_write=False)


def require_indexer_abi(function, *, require_provider=False):
    parameters = inspect.signature(function).parameters
    extended = PARAMETERS + ('prefill_logits_provider',)
    if tuple(parameters) not in (PARAMETERS, extended):
        raise RuntimeError('Core sparse indexer ABI changed')
    for name, parameter in parameters.items():
        expected = DEFAULTS.get(name, inspect.Parameter.empty)
        if name == 'prefill_logits_provider':
            expected = ''
        if (parameter.default != expected
                or parameter.kind != inspect.Parameter.POSITIONAL_OR_KEYWORD):
            raise RuntimeError('Core sparse indexer ABI changed')
    if require_provider and tuple(parameters) != extended:
        raise RuntimeError('C4 native prefill requires the explicit Core prefill_logits_provider seam')
