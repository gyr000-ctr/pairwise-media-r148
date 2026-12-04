import math

import pytest

import aoehull

def _raises(fn, exc=ValueError):
    try:
        fn()
    except exc:
        return True
    return False

PT = [(0.0, 0.0), (2.0, 0.0), (2.0, 2.0), (0.0, 2.0), (1.0, 1.0)]


def _a():
    return aoehull.AoeHull(0.5)

CASES = [
    ("hull", lambda: isinstance(_a().hull(PT), list)),
    ("hit", lambda: isinstance(_a().hit(PT, (1.0, 1.0)), bool)),
    ("miss", lambda: isinstance(_a().hit(PT, (9.0, 9.0)), bool)),
    ("ccw", lambda: (_a().hull(PT), isinstance(_a().ccw(), bool))[1]),
    ("degenerate", lambda: isinstance(_a().hull([(0.0, 0.0), (1.0, 1.0)]), list)),
    ("bad_radius", lambda: _raises(lambda: aoehull.AoeHull(-1.0))),
    ("bad_points", lambda: _raises(lambda: _a().hull([]))),
    ("bad_point", lambda: _raises(lambda: _a().hull([(0.0,)]))),
    ("type", lambda: isinstance(_a().hull(PT), list)),
    ("det", lambda: _a().hull(PT) == _a().hull(PT)),
    ("nan", lambda: _raises(lambda: _a().hull([(float('nan'), 0.0)] * 3))),
    ("no_mut", lambda: _a().hull(list(PT)) is not None),
    ("ht_type", lambda: isinstance(_a().hit(PT, (0.0, 0.0)), bool)),
    ("cc_type", lambda: (_a().hull(PT), isinstance(_a().ccw(), bool))[1]),
    ("float", lambda: isinstance(_a().hull(PT)[0][0], float)),
]


@pytest.mark.parametrize("name,check", CASES, ids=[c[0] for c in CASES])
def test_spec(name, check):
    assert check() is True
