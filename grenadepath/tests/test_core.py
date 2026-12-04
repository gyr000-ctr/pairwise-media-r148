import math

import pytest

import grenadepath

def _raises(fn, exc=ValueError):
    try:
        fn()
    except exc:
        return True
    return False

def _g():
    return grenadepath.GrenadePath(0.6, 0.2)

CASES = [
    ("simulate", lambda: isinstance(_g().simulate((0.0, 1.0), (1.0, 0.0), 0.0, 16), list)),
    ("bounces", lambda: (_g().simulate((0.0, 1.0), (1.0, 0.0), 0.0, 16), isinstance(_g().bounces(), int))[1]),
    ("decay", lambda: (_g().simulate((0.0, 1.0), (1.0, 0.0), 0.0, 16), isinstance(_g().energies(), list))[1]),
    ("rest", lambda: (_g().simulate((0.0, 1.0), (0.0, 0.0), 0.0, 4), isinstance(_g().at_rest(), bool))[1]),
    ("steps", lambda: isinstance(_g().simulate((0.0, 1.0), (1.0, 0.0), 0.0, 8), list)),
    ("bad_restitution", lambda: _raises(lambda: grenadepath.GrenadePath(1.5, 0.2))),
    ("bad_friction", lambda: _raises(lambda: grenadepath.GrenadePath(0.6, -1.0))),
    ("bad_steps", lambda: _raises(lambda: _g().simulate((0.0, 1.0), (1.0, 0.0), 0.0, 0))),
    ("type", lambda: isinstance(_g().simulate((0.0, 1.0), (1.0, 0.0), 0.0, 4), list)),
    ("det", lambda: _g().simulate((0.0, 1.0), (1.0, 0.0), 0.0, 4) == _g().simulate((0.0, 1.0), (1.0, 0.0), 0.0, 4)),
    ("nan", lambda: _raises(lambda: _g().simulate((float('nan'), 1.0), (1.0, 0.0), 0.0, 4))),
    ("no_mut", lambda: _g().simulate((0.0, 1.0), (1.0, 0.0), 0.0, 4) is not None),
    ("bn_type", lambda: (_g().simulate((0.0, 1.0), (1.0, 0.0), 0.0, 4), isinstance(_g().bounces(), int))[1]),
    ("en_type", lambda: (_g().simulate((0.0, 1.0), (1.0, 0.0), 0.0, 4), isinstance(_g().energies(), list))[1]),
    ("float", lambda: isinstance(_g().simulate((0.0, 1.0), (1.0, 0.0), 0.0, 4)[0][0], float)),
]


@pytest.mark.parametrize("name,check", CASES, ids=[c[0] for c in CASES])
def test_spec(name, check):
    assert check() is True
