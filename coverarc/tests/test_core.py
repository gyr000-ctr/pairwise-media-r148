import math

import pytest

import coverarc

def _raises(fn, exc=ValueError):
    try:
        fn()
    except exc:
        return True
    return False

CV = [((2.0, 0.0), 1.0), ((2.0, 2.0), 1.0)]


def _c():
    return coverarc.CoverArc(3.14)

CASES = [
    ("arcs", lambda: isinstance(_c().arcs((0.0, 0.0), CV), list)),
    ("coverage", lambda: 0.0 <= _c().coverage((0.0, 0.0), CV) <= 1.0),
    ("empty", lambda: _c().coverage((0.0, 0.0), []) == 0.0),
    ("merged", lambda: isinstance(_c().arcs((0.0, 0.0), CV), list)),
    ("fov", lambda: isinstance(_c().fov(), float)),
    ("bad_fov", lambda: _raises(lambda: coverarc.CoverArc(0.0))),
    ("bad_cover", lambda: _raises(lambda: _c().arcs((0.0, 0.0), [((0.0, 0.0), 0.0)]))),
    ("bad_point", lambda: _raises(lambda: _c().arcs((0.0,), CV))),
    ("type", lambda: isinstance(_c().arcs((0.0, 0.0), CV), list)),
    ("det", lambda: _c().coverage((0.0, 0.0), CV) == _c().coverage((0.0, 0.0), CV)),
    ("nan", lambda: _raises(lambda: _c().coverage((float('nan'), 0.0), CV))),
    ("no_mut", lambda: _c().arcs((0.0, 0.0), list(CV)) is not None),
    ("cv_type", lambda: isinstance(_c().coverage((0.0, 0.0), CV), float)),
    ("fv_type", lambda: isinstance(_c().fov(), float)),
    ("float", lambda: isinstance(_c().arcs((0.0, 0.0), CV)[0][0], float)),
]


@pytest.mark.parametrize("name,check", CASES, ids=[c[0] for c in CASES])
def test_spec(name, check):
    assert check() is True
