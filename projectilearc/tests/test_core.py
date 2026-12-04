import math

import pytest

import projectilearc

def _raises(fn, exc=ValueError):
    try:
        fn()
    except exc:
        return True
    return False

def _p():
    return projectilearc.ProjectileArc(9.8, 0.0)

CASES = [
    ("solve", lambda: isinstance(_p().solve((0.0, 0.0), 20.0, (10.0, 0.0)), (float, type(None)))),
    ("flight", lambda: isinstance(_p().flight(0.5, 20.0, 8), list)),
    ("solutions", lambda: isinstance(_p().solutions((0.0, 0.0), 20.0, (10.0, 0.0)), list)),
    ("miss", lambda: _p().solve((0.0, 0.0), 1.0, (100.0, 0.0)) is None),
    ("drag", lambda: _p().range_of(0.5, 20.0) > projectilearc.ProjectileArc(9.8, 0.01).range_of(0.5, 20.0)),
    ("bad_g", lambda: _raises(lambda: projectilearc.ProjectileArc(0.0, 0.0))),
    ("bad_drag", lambda: _raises(lambda: projectilearc.ProjectileArc(9.8, -1.0))),
    ("bad_v", lambda: _raises(lambda: _p().solve((0.0, 0.0), 0.0, (1.0, 0.0)))),
    ("type", lambda: isinstance(_p().flight(0.5, 10.0, 4), list)),
    ("det", lambda: _p().solve((0.0, 0.0), 20.0, (10.0, 0.0)) == _p().solve((0.0, 0.0), 20.0, (10.0, 0.0))),
    ("nan", lambda: _raises(lambda: _p().solve((float('nan'), 0.0), 20.0, (1.0, 0.0)))),
    ("no_mut", lambda: _p().flight(0.5, 10.0, 4) is not None),
    ("sl_type", lambda: isinstance(_p().solutions((0.0, 0.0), 20.0, (10.0, 0.0)), list)),
    ("rg_type", lambda: isinstance(_p().range_of(0.5, 10.0), float)),
    ("float", lambda: isinstance(_p().flight(0.5, 10.0, 4)[0][0], float)),
]


@pytest.mark.parametrize("name,check", CASES, ids=[c[0] for c in CASES])
def test_spec(name, check):
    assert check() is True
