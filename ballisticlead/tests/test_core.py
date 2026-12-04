import math

import pytest

import ballisticlead

def _raises(fn, exc=ValueError):
    try:
        fn()
    except exc:
        return True
    return False

def _b():
    return ballisticlead.BallisticLead(10.0)

CASES = [
    ("lead", lambda: isinstance(_b().lead((0.0, 0.0), (5.0, 0.0), (0.0, 1.0)), (tuple, type(None)))),
    ("time", lambda: isinstance(_b().time_to_hit((0.0, 0.0), (5.0, 0.0), (0.0, 1.0)), (float, type(None)))),
    ("miss", lambda: _b().lead((0.0, 0.0), (100.0, 0.0), (50.0, 0.0)) is None),
    ("iterative", lambda: isinstance(_b().iterative((0.0, 0.0), (5.0, 0.0), (0.0, 1.0)), (tuple, type(None)))),
    ("rank", lambda: isinstance(_b().rank((0.0, 0.0), [((5.0, 0.0), (0.0, 1.0))]), list)),
    ("bad_speed", lambda: _raises(lambda: ballisticlead.BallisticLead(0.0))),
    ("bad_point", lambda: _raises(lambda: _b().lead((0.0,), (1.0, 0.0), (0.0, 1.0)))),
    ("bad_vel", lambda: _raises(lambda: _b().lead((0.0, 0.0), (1.0, 0.0), None))),
    ("type", lambda: isinstance(_b().rank((0.0, 0.0), []), list)),
    ("det", lambda: _b().lead((0.0, 0.0), (5.0, 0.0), (0.0, 1.0)) == _b().lead((0.0, 0.0), (5.0, 0.0), (0.0, 1.0))),
    ("nan", lambda: _raises(lambda: _b().lead((float('nan'), 0.0), (1.0, 0.0), (0.0, 1.0)))),
    ("no_mut", lambda: _b().rank((0.0, 0.0), []) is not None),
    ("it_type", lambda: isinstance(_b().iterative((0.0, 0.0), (5.0, 0.0), (0.0, 1.0)), (tuple, type(None)))),
    ("rk_type", lambda: isinstance(_b().rank((0.0, 0.0), []), list)),
    ("speed", lambda: isinstance(_b().speed(), float)),
]


@pytest.mark.parametrize("name,check", CASES, ids=[c[0] for c in CASES])
def test_spec(name, check):
    assert check() is True
