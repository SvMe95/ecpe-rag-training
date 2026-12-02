"""Checkpoint helper for the notebooks.

A checkpoint runs a few assertions and prints a clear message instead of
raising an error, so that a notebook keeps running when a modified value
changes a result.
"""

from __future__ import annotations


def checkpoint(label: str, *checks: tuple[bool, str]) -> bool:
    """Evaluate the checks and print "Checkpoint passed" or what to look at.

    Args:
        label: Short name of the checkpoint, for example "W2.1: documents and chunks".
        *checks: Pairs of (condition, hint shown when the condition is false).

    Returns:
        True if every condition holds.
    """
    failed = [hint for ok, hint in checks if not ok]
    if not failed:
        print(f"Checkpoint passed: {label}")
        return True
    print(f"Checkpoint not passed yet: {label}")
    for hint in failed:
        print(f"  - Check: {hint}")
    return False
