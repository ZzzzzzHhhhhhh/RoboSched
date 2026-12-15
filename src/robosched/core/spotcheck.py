"""Uniform spot checks in equal-sized groups, with a fixed number per group.

The zero-discrepancy bound is conditional on fixed potential discrepancies.
It says nothing about a changed machine or new schedule-dependent failures.
"""
from __future__ import annotations

import secrets
from fractions import Fraction
from math import comb


def _validate(groups, size, quota):
    if (any(type(x) is not int or x < 1 for x in (groups, size, quota))
            or quota > size):
        raise ValueError("Expected positive group count, size and feasible quota")


def sample_ranks(groups: int, size: int, quota: int) -> list[int]:
    """Draw independent uniform subsets after the primary results have been frozen."""
    _validate(groups, size, quota)
    choices = comb(size, quota)
    return [secrets.randbelow(choices) for _ in range(groups)]


def decode_rank(size: int, quota: int, rank: int) -> tuple[int, ...]:
    """Replay one recorded lexicographic subset rank without reading a global RNG."""
    _validate(1, size, quota)
    if type(rank) is not int or not 0 <= rank < comb(size, quota):
        raise ValueError("Out-of-range subset rank")
    result = []
    for i in range(size):
        if not quota:
            break
        count = comb(size-i-1, quota-1)
        if rank < count:
            result.append(i)
            quota -= 1
        else:
            rank -= count
    return tuple(result)


def miss_probability(groups: int, size: int, quota: int, differences: int) -> Fraction:
    """Largest probability of seeing no difference at this total count."""
    _validate(groups, size, quota)
    if type(differences) is not int or not 0 <= differences <= groups*size:
        raise ValueError("Invalid discrepancy count")
    each, extra = divmod(differences, groups)
    if each + bool(extra) > size-quota:
        return Fraction(0)
    base = comb(size, quota)
    a = Fraction(comb(size-each, quota), base)
    b = Fraction(comb(size-each-1, quota), base)
    return a**(groups-extra) * b**extra


def zero_upper(groups: int, size: int, quota: int, alpha: Fraction = Fraction(1, 20)) -> int:
    """Upper confidence limit when zero differences were found on a fixed-size check."""
    _validate(groups, size, quota)
    if not isinstance(alpha, Fraction) or not 0 < alpha < 1:
        raise ValueError("Use a rational error level strictly between zero and one")
    low, high = 0, groups*size
    while low < high:
        mid = (low+high+1)//2
        if miss_probability(groups, size, quota, mid) > alpha:
            low = mid
        else:
            high = mid-1
    return low
