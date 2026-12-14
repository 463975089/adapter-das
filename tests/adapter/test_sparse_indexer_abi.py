"""Both inspected Core contracts remain usable by all indexer owners."""

import inspect

import pytest

from hcu_adapter.features.dsa.sparse_indexer_abi import (
    DEFAULTS, PARAMETERS, require_indexer_abi,
)


def core_function(provider=False):
    signature = inspect.Signature([
        inspect.Parameter(name, inspect.Parameter.POSITIONAL_OR_KEYWORD,
                          default=DEFAULTS.get(name, inspect.Parameter.empty))
        for name in PARAMETERS
    ] + ([inspect.Parameter('prefill_logits_provider',
                            inspect.Parameter.POSITIONAL_OR_KEYWORD, default='')]
         if provider else []))

    def function():
        pass

    function.__signature__ = signature
    return function


@pytest.mark.parametrize('provider', [False, True])
def test_known_core_contracts(provider):
    function = core_function(provider)
    require_indexer_abi(function)
    if provider:
        require_indexer_abi(function, require_provider=True)
    else:
        with pytest.raises(RuntimeError, match='explicit Core'):
            require_indexer_abi(function, require_provider=True)


@pytest.mark.parametrize('change', ['unknown', 'default', 'kind', 'required'])
def test_uninspected_signatures_fail_closed(change):
    function = core_function(True)
    parameters = list(inspect.signature(function).parameters.values())
    if change == 'unknown':
        parameters[-1] = parameters[-1].replace(name='another_provider')
    elif change == 'default':
        parameters[-1] = parameters[-1].replace(default=None)
    elif change == 'required':
        parameters[0] = parameters[0].replace(kind=inspect.Parameter.POSITIONAL_ONLY)
    else:
        parameters[-1] = parameters[-1].replace(kind=inspect.Parameter.KEYWORD_ONLY)
    function.__signature__ = inspect.Signature(parameters)
    with pytest.raises(RuntimeError, match='ABI changed'):
        require_indexer_abi(function)
