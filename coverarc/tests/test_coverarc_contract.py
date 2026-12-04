"""coverarc 题面契约测试（tests/test_core.py 的 15 个冒烟用例之外）。

逐条对应任务约束：

- 多个掩体的遮挡角必须合并为弧段，合并后弧段两两不重叠且有序（逐对可测）；
- 覆盖度与独立的区间 oracle / 逐角度射线暴力判定一致（<= 1e-12）；
- 覆盖度恒在 [0, 1]；无掩体时精确为 0.0；
- 1 万次求值不超过 600 ms；
- 非法视野角与非法掩体抛出**可区分**的异常类型（均为 ValueError 子类）；
- 实现只允许使用 Python 标准库。

仅使用 pytest 与 Python 标准库。
"""

import ast
import math
import random
import sys
import time
from pathlib import Path

import pytest

import coverarc
from coverarc import (
    CoverArc,
    CoverArcError,
    InvalidFovError,
    InvalidCoverError,
    InvalidPointError,
)

CV = [((2.0, 0.0), 1.0), ((2.0, 2.0), 1.0)]


# ---------------------------------------------------------------------------
# 独立 oracle：朴素区间合并（与被测实现不同的写法）
# ---------------------------------------------------------------------------
def _naive_arcs(p, covers, fov):
    px, py = p
    half = fov / 2.0
    raw = []
    for (cx, cy), r in covers:
        dx, dy = cx - px, cy - py
        d = math.hypot(dx, dy)
        if d < r:
            raw.append((-half, half))
            continue
        theta = math.atan2(dy, dx)
        delta = math.asin(min(1.0, r / d))
        for k in range(-2, 3):
            lo = theta - delta + 2.0 * math.pi * k
            hi = theta + delta + 2.0 * math.pi * k
            a, b = max(lo, -half), min(hi, half)
            if b > a:
                raw.append((a, b))
    raw.sort()
    merged = []
    for lo, hi in raw:
        if not merged or lo > merged[-1][1]:
            merged.append([lo, hi])
        else:
            merged[-1][1] = max(merged[-1][1], hi)
    return [(float(a), float(b)) for a, b in merged]


def _naive_coverage(p, covers, fov):
    arcs = _naive_arcs(p, covers, fov)
    return sum(b - a for a, b in arcs) / fov if arcs else 0.0


def _ray_hits(p, theta, covers):
    px, py = p
    ux, uy = math.cos(theta), math.sin(theta)
    for (cx, cy), r in covers:
        ox, oy = cx - px, cy - py
        proj = ox * ux + oy * uy
        d2 = ox * ox + oy * oy
        if proj < 0.0:
            if d2 <= r * r:
                return True
            continue
        if d2 - proj * proj <= r * r + 1e-15:
            return True
    return False


def _in_arcs(arcs, theta, fov):
    half = min(fov, 2.0 * math.pi) / 2.0
    t = (theta + math.pi) % (2.0 * math.pi) - math.pi
    if t < -half - 1e-12 or t > half + 1e-12:
        return False
    return any(a - 1e-12 <= t <= b + 1e-12 for a, b in arcs)


# ---------------------------------------------------------------------------
# 1. 种子用例（与 test_core.py 同一组 CV / fov=3.14）
# ---------------------------------------------------------------------------
def test_seed_case_merged_single_arc_and_value():
    ca = CoverArc(3.14)
    arcs = ca.arcs((0.0, 0.0), CV)
    # 两个掩体的遮挡弧在 [0.4240, 0.5236] 一带重叠 -> 合并为一段
    assert len(arcs) == 1
    start, end = arcs[0]
    assert isinstance(start, float) and isinstance(end, float)
    assert abs(start - (-math.pi / 6.0)) <= 1e-12
    assert abs(end - (math.atan2(2.0, 2.0) + math.asin(1.0 / math.sqrt(8.0)))) <= 1e-12
    cov = ca.coverage((0.0, 0.0), CV)
    assert 0.0 <= cov <= 1.0
    assert abs(cov - _naive_coverage((0.0, 0.0), CV, 3.14)) <= 1e-12


def test_fov_method_returns_float():
    assert isinstance(CoverArc(3.14).fov(), float)
    assert CoverArc(3.14).fov() == 3.14


# ---------------------------------------------------------------------------
# 2. 合并弧段的结构性质：列表、浮点、在视野内、有序、两两不重叠
# ---------------------------------------------------------------------------
@pytest.mark.parametrize("trial", range(60))
def test_merged_arcs_structural_invariants(trial):
    rnd = random.Random(1000 + trial)
    fov = rnd.choice([
        rnd.uniform(0.1, math.pi),
        rnd.uniform(math.pi, 2.0 * math.pi),
        math.pi / 2.0,
        math.pi,
        2.0 * math.pi,
    ])
    p = (rnd.uniform(-3, 3), rnd.uniform(-3, 3))
    covers = [
        (((p[0] + rnd.uniform(-8, 8)), (p[1] + rnd.uniform(-8, 8))),
         rnd.uniform(0.05, 3.0))
        for _ in range(rnd.randint(0, 8))
    ]
    ca = CoverArc(fov)
    arcs = ca.arcs(p, covers)

    assert isinstance(arcs, list)
    for arc in arcs:
        assert isinstance(arc, tuple) and len(arc) == 2
        assert isinstance(arc[0], float) and isinstance(arc[1], float)
        assert arc[0] < arc[1]
        half = min(fov, 2.0 * math.pi) / 2.0
        assert -half - 1e-12 <= arc[0] <= arc[1] <= half + 1e-12

    # 有序 + 逐对不重叠（任意 i<j）
    for i in range(len(arcs)):
        for j in range(i + 1, len(arcs)):
            assert arcs[i][1] < arcs[j][0] + 1e-12


@pytest.mark.parametrize("trial", range(60))
def test_coverage_matches_independent_oracle_to_1e_12(trial):
    rnd = random.Random(2000 + trial)
    fov = rnd.uniform(0.05, 2.0 * math.pi)
    p = (rnd.uniform(-4, 4), rnd.uniform(-4, 4))
    covers = [
        (((p[0] + rnd.uniform(-9, 9)), (p[1] + rnd.uniform(-9, 9))),
         rnd.choice([rnd.uniform(0.05, 2.0), rnd.uniform(2.0, 6.0)]))
        for _ in range(rnd.randint(1, 10))
    ]
    ca = CoverArc(fov)
    got = ca.coverage(p, covers)
    expected = _naive_coverage(p, covers, min(fov, 2.0 * math.pi))
    assert isinstance(got, float)
    assert 0.0 <= got <= 1.0
    assert abs(got - expected) <= 1e-12, (got, expected, abs(got - expected))

    # arcs 端点也与独立 oracle 逐段一致
    arcs = ca.arcs(p, covers)
    oracle = _naive_arcs(p, covers, min(fov, 2.0 * math.pi))
    assert len(arcs) == len(oracle)
    for (a0, a1), (b0, b1) in zip(arcs, oracle):
        assert abs(a0 - b0) <= 1e-12 and abs(a1 - b1) <= 1e-12


def test_coverage_vs_per_angle_ray_bruteforce_membership():
    """逐角度暴力（射线-圆相交）判定与合并弧段归属一致。"""
    rnd = random.Random(303)
    for trial in range(20):
        fov = rnd.uniform(0.3, 3.0)
        p = (0.0, 0.0)
        covers = [
            ((rnd.uniform(1.0, 7.0), rnd.uniform(-5.0, 5.0)),
             rnd.uniform(0.3, 1.8))
            for _ in range(rnd.randint(1, 5))
        ]
        ca = CoverArc(fov)
        arcs = ca.arcs(p, covers)
        half = fov / 2.0
        for _ in range(300):
            theta = rnd.uniform(-half, half)
            in_arc = _in_arcs(arcs, theta, fov)
            hit = _ray_hits(p, theta, covers)
            assert in_arc == hit, (trial, theta, arcs, in_arc, hit)


def test_dense_grid_bruteforce_coverage_converges():
    """高分辨率逐角度网格的覆盖度应收敛到解析合并值。

    中点网格在每条弧边界上至多错分一个角度桶，因此网格分数与精确值的
    误差上界约为 ``(2 * 掩底数 + 2) / N``（每个掩体至多两个切点边界）；
    实测误差远小于该上界，并随 N 增大按 O(1/N) 收敛。题面的 <=1e-12
    精度由 ``test_coverage_matches_independent_oracle_to_1e_12`` 的
    独立精确 oracle 保证，这里只验证逐角度射线暴力的收敛方向与量级。
    """
    rnd = random.Random(404)
    for _ in range(5):
        fov = rnd.uniform(0.5, 3.0)
        covers = [((rnd.uniform(1, 6), rnd.uniform(-4, 4)),
                   rnd.uniform(0.4, 1.6)) for _ in range(rnd.randint(1, 5))]
        analytic = CoverArc(fov).coverage((0.0, 0.0), covers)
        n = 200_000
        hit = 0
        for i in range(n):
            theta = -fov / 2.0 + fov * (i + 0.5) / n
            if _ray_hits((0.0, 0.0), theta, covers):
                hit += 1
        grid = hit / n
        gap = abs(analytic - grid)
        bound = (2 * len(covers) + 2) / n
        assert gap <= bound + 1e-12, (gap, bound)
        assert gap < 2e-5, gap


# ---------------------------------------------------------------------------
# 3. 空集合 / 范围 / 确定性 / 顺序无关 / 不修改输入
# ---------------------------------------------------------------------------
def test_empty_covers_coverage_exactly_zero():
    ca = CoverArc(math.pi)
    assert ca.arcs((0.0, 0.0), []) == []
    assert ca.coverage((0.0, 0.0), []) == 0.0
    assert type(ca.coverage((0.0, 0.0), [])) is float


def test_coverage_always_in_unit_interval():
    rnd = random.Random(505)
    for _ in range(200):
        fov = rnd.uniform(1e-6, 2.0 * math.pi + 1.0)
        p = (rnd.uniform(-2, 2), rnd.uniform(-2, 2))
        covers = [
            (((rnd.uniform(-10, 10)), (rnd.uniform(-10, 10))),
             rnd.uniform(0.01, 5.0))
            for _ in range(rnd.randint(0, 12))
        ]
        value = CoverArc(fov).coverage(p, covers)
        assert type(value) is float
        assert 0.0 <= value <= 1.0


def test_deterministic_and_order_independent():
    ca = CoverArc(2.5)
    p = (1.0, -1.0)
    covers = [((2.0, 0.0), 1.0), ((2.0, 2.0), 1.0), ((-1.0, 1.0), 0.7)]
    a1 = ca.arcs(p, covers)
    a2 = ca.arcs(p, list(covers))
    c1 = ca.coverage(p, covers)
    c2 = ca.coverage(p, list(reversed(covers)))
    assert a1 == a2
    assert c1 == c2
    assert ca.arcs(p, covers) == a1
    assert ca.coverage(p, covers) == c1


def test_inputs_are_not_mutated():
    p = (0.0, 0.0)
    covers = [((2.0, 0.0), 1.0), ((2.0, 2.0), 1.0)]
    p_before = p
    covers_before = [((c[0][0], c[0][1]), c[1]) for c in covers]
    CoverArc(3.14).arcs(p, covers)
    CoverArc(3.14).coverage(p, covers)
    assert p == p_before
    assert covers == covers_before


def test_returns_fresh_lists():
    ca = CoverArc(math.pi)
    a = ca.arcs((0, 0), CV)
    b = ca.arcs((0, 0), CV)
    assert a is not b
    a.append(("junk",))
    assert ca.arcs((0, 0), CV) == b


# ---------------------------------------------------------------------------
# 4. 退化几何
# ---------------------------------------------------------------------------
def test_full_circle_fov_seam_wrap():
    ca = CoverArc(2.0 * math.pi)
    arcs = ca.arcs((0.0, 0.0), [((-2.0, 0.0), 0.5)])
    # 掩体中心在 pi（正后方），遮挡弧跨 ±pi 接缝 -> 线性表示为两段
    assert len(arcs) == 2
    assert arcs[0][1] < arcs[1][0]
    assert arcs[0][0] >= -math.pi - 1e-12
    assert arcs[1][1] <= math.pi + 1e-12
    assert abs(ca.coverage((0, 0), [((-2.0, 0.0), 0.5)])
               - _naive_coverage((0, 0), [((-2.0, 0.0), 0.5)], 2 * math.pi)) <= 1e-12


def test_observer_inside_cover_blocks_everything():
    ca = CoverArc(1.0)
    assert ca.coverage((0.0, 0.0), [((0.3, 0.0), 1.0)]) == 1.0
    arcs = ca.arcs((0.0, 0.0), [((0.3, 0.0), 1.0)])
    assert len(arcs) == 1
    assert abs(arcs[0][0] + 0.5) < 1e-15 and abs(arcs[0][1] - 0.5) < 1e-15


def test_cover_outside_fov_yields_empty():
    assert CoverArc(math.pi / 2).arcs((0, 0), [((-5.0, 0.0), 0.5)]) == []


# ---------------------------------------------------------------------------
# 5. 错误可区分性
# ---------------------------------------------------------------------------
@pytest.mark.parametrize("bad", [0.0, -1.0, -0.1, float("nan"),
                                 float("inf"), -float("inf"), "3.14", None, True])
def test_bad_fov_raises_invalid_fov_error(bad):
    with pytest.raises(InvalidFovError) as exc:
        CoverArc(bad)
    assert isinstance(exc.value, ValueError)
    assert isinstance(exc.value, CoverArcError)


@pytest.mark.parametrize("bad_covers", [
    [((0.0, 0.0), 0.0)],
    [((0.0, 0.0), -1.0)],
    [((0.0, 0.0), float("nan"))],
    [((0.0, 0.0), float("inf"))],
    [((float("nan"), 0.0), 1.0)],
    [((0.0, float("inf")), 1.0)],
    [((0.0,), 1.0)],
    [((0.0, "x"), 1.0)],
    [((0.0, 0.0), "1")],
    [((0.0, 0.0), True)],
    [(0.0, 0.0, 1.0)],
    None,
    "abc",
])
def test_bad_cover_raises_invalid_cover_error(bad_covers):
    with pytest.raises(InvalidCoverError) as exc:
        CoverArc(3.14).arcs((0.0, 0.0), bad_covers)
    assert isinstance(exc.value, ValueError)
    assert not isinstance(exc.value, InvalidFovError)


@pytest.mark.parametrize("bad_p", [(0.0,), (0.0, 0.0, 1.0),
                                   (float("nan"), 0.0), (0.0, float("inf")),
                                   "ab", None])
def test_bad_point_raises_value_error(bad_p):
    with pytest.raises(InvalidPointError):
        CoverArc(3.14).arcs(bad_p, CV)
    with pytest.raises(ValueError):
        CoverArc(3.14).coverage(bad_p, CV)


def test_fov_and_cover_errors_are_distinct_types():
    try:
        CoverArc(0.0)
    except InvalidFovError as e_fov:
        try:
            CoverArc(3.14).arcs((0, 0), [((0, 0), 0.0)])
        except InvalidCoverError as e_cover:
            assert type(e_fov) is not type(e_cover)
            assert not isinstance(e_cover, InvalidFovError)
            assert not isinstance(e_fov, InvalidCoverError)
            assert ("视野" in str(e_fov) or "fov" in str(e_fov).lower())
            assert ("掩体" in str(e_cover) or "cover" in str(e_cover).lower())
        else:
            pytest.fail("bad cover did not raise")
    else:
        pytest.fail("bad fov did not raise")


def test_exception_aliases_exported():
    assert coverarc.InvalidFieldOfViewError is InvalidFovError
    assert coverarc.FovError is InvalidFovError
    assert coverarc.BadFovError is InvalidFovError
    assert coverarc.InvalidCoverArcError is InvalidCoverError
    assert coverarc.CoverError is InvalidCoverError
    assert coverarc.InvalidOccluderError is InvalidCoverError
    assert coverarc.InvalidObstacleError is InvalidCoverError
    assert coverarc.InvalidObserverError is InvalidPointError
    for name in ["CoverArc", "CoverArcError", "InvalidFovError",
                 "InvalidCoverError", "InvalidPointError"]:
        assert hasattr(coverarc, name)


def test_instance_usable_after_failed_call():
    ca = CoverArc(3.14)
    with pytest.raises(InvalidCoverError):
        ca.arcs((0, 0), [((0, 0), 0.0)])
    assert isinstance(ca.coverage((0, 0), CV), float)


# ---------------------------------------------------------------------------
# 6. 性能：1 万次求值 <= 600 ms（取 3 轮最佳，留足并行负载余量）
# ---------------------------------------------------------------------------
def test_10k_evaluations_under_600ms():
    ca = CoverArc(3.14)
    covers = [((2.0, 0.0), 1.0), ((2.0, 2.0), 1.0),
              ((-3.0, 1.0), 0.8), ((1.0, -2.0), 1.2),
              ((4.0, 3.0), 0.6), ((-2.0, -2.0), 1.5),
              ((0.5, 3.5), 0.9), ((-4.0, -1.0), 1.1)]
    p = (0.0, 0.0)
    for _ in range(200):  # warmup
        ca.coverage(p, covers)
    best = None
    for _ in range(3):
        t0 = time.perf_counter()
        for _ in range(10_000):
            ca.coverage(p, covers)
        elapsed_ms = (time.perf_counter() - t0) * 1000.0
        best = elapsed_ms if best is None else min(best, elapsed_ms)
    assert best <= 600.0, f"10k coverage took best {best:.1f} ms"


# ---------------------------------------------------------------------------
# 7. 仅标准库约束（静态检查包内 import 根）
# ---------------------------------------------------------------------------
def test_package_imports_only_standard_library():
    stdlib = set(getattr(sys, "stdlib_module_names", set()))
    # tests/ -> 任务根 coverarc/ -> 包目录 coverarc/coverarc/
    task_dir = Path(__file__).resolve().parent.parent
    pkg_dir = task_dir / "coverarc"
    imported_roots = set()
    for path in sorted(pkg_dir.glob("*.py")):
        tree = ast.parse(path.read_text(encoding="utf-8"), filename=str(path))
        for node in ast.walk(tree):
            if isinstance(node, ast.Import):
                for alias in node.names:
                    imported_roots.add(alias.name.split(".")[0])
            elif isinstance(node, ast.ImportFrom) and node.level == 0 and node.module:
                imported_roots.add(node.module.split(".")[0])
    assert imported_roots, "package should import something"
    third_party = imported_roots - stdlib
    assert not third_party, f"non-stdlib imports: {sorted(third_party)}"
    # 核心模块本身只允许导入标准库，且当前仅依赖 math
    core_tree = ast.parse((pkg_dir / "core.py").read_text(encoding="utf-8"),
                         filename="core.py")
    core_roots = set()
    for node in ast.walk(core_tree):
        if isinstance(node, ast.Import):
            for alias in node.names:
                core_roots.add(alias.name.split(".")[0])
        elif isinstance(node, ast.ImportFrom) and node.level == 0 and node.module:
            core_roots.add(node.module.split(".")[0])
    assert core_roots <= stdlib, f"core.py non-stdlib imports: {core_roots - stdlib}"
    assert core_roots == {"math"}, core_roots
