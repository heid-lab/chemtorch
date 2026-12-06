from __future__ import annotations

from typing import Callable, TypeVar

import pandas as pd

T = TypeVar("T")

NamedTestCollection = dict[str, T]


def normalize_named_test_collection(test: T | NamedTestCollection[T]) -> NamedTestCollection[T]:
    """
    Normalize a single test object or a named test collection into a dict.

    The primary test set is always stored under the reserved ``"test"`` key.
    Additional test sets should be stored under keys such as ``"test_all_test"``
    or ``"test_ts_jitter"``.
    """
    if isinstance(test, dict):
        if "test" not in test:
            raise ValueError("Named test collections must include a 'test' entry.")
        return test
    return {"test": test}


def map_named_test_collection(
    test: pd.DataFrame | NamedTestCollection[pd.DataFrame],
    fn: Callable[[pd.DataFrame], pd.DataFrame],
) -> pd.DataFrame | NamedTestCollection[pd.DataFrame]:
    """
    Apply a dataframe transform to a test dataframe or each dataframe in a
    named test collection, preserving the input shape.
    """
    if isinstance(test, dict):
        return {name: fn(df) for name, df in normalize_named_test_collection(test).items()}
    return fn(test)
