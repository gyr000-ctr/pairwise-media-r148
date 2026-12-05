"""aoehull 题面契约测试（tests/test_core.py 的 15 个冒烟用例之外）。

逐条对应任务约束（独立 oracle 与被测实现分开写，不复用内部公式）：

- 点集凸包 + 半径外扩：外扩后顶点与解析式（斜接公式）误差 <= 1e-9；
- 凸包是简单多边形且逆时针（逐边叉积、逐对非相邻边不相交可测）；
- 命中判定与逐点距离测试一致（<= 1e-12）；
- 不同点少于 3 个（1/2 点）或全部共线必须退化并标记（可测）；
- 1 万点不超过 600 ms；
- 非法半径与非法点集抛可区分异常（均为 ValueError 子类，互不子类化）；
- 只使用 Python 标准库。

仅使用 pytest 与 Python 标准库。
"""

import ast
import math
import random
import sys
import time
from pathlib import Path

import pytest

import aoehull
from aoehull import (
    AoeHull,
    AoeHullError,
    EmptyPointsError,
    InvalidPointError,
    InvalidPointsError,
    InvalidRadiusError,
    NonFinitePointError,
)

PT = [(0.0, 0.0), (2.0, 0.0), (2.0, 2.0), (0.0, 2.0), (1.0, 1.0)]


# ---------------------------------------------------------------------------
# 独立 oracle（Andrew 单调链 + 斜接外扩 + 点到凸包距离）
# ---------------------------------------------------------------------------
def _cross(o, a, b):
    return (a[0] - o[0]) * (b[1] - o[1]) - (a[1] - o[1]) * (b[0] - o[0])


def ref_hull(points):
    pts = sorted(set((float(x), float(y)) for x, y in points))
    if len(pts) <= 2:
        return list(pts)
    lower = []
    for p in pts:
        while len(lower) >= 2 and _cross(lower[-2], lower[-1], p) <= 0.0:
            lower.pop()
        lower.append(p)
    upper = []
    for p in reversed(pts):
        while len(upper) >= 2 and _cross(upper[-2], upper[-1], p) <= 0.0:
            upper.pop()
        upper.append(p)
    hull = lower[:-1] + upper[:-1]
    return hull if len(hull) >= 3 else [pts[0], pts[-1]]


def ref_miter(raw, radius):
    """逐顶点解析式 v' = v + radius*(n1+n2)/(1+n1·n2)。"""
    n = len(raw)
    normals = []
    for i in range(n):
        x1, y1 = raw[i]
        x2, y2 = raw[(i + 1) % n]
        dx, dy = x2 - x1, y2 - y1
        length = math.hypot(dx, dy)
        normals.append((dy / length, -dx / length))
    out = []
    for i in range(n):
        n1, n2 = normals[i - 1], normals[i]
        denominator = 1.0 + n1[0] * n2[0] + n1[1] * n2[1]
        out.append(
            (
                raw[i][0] + radius * (n1[0] + n2[0]) / denominator,
                raw[i][1] + radius * (n1[1] + n2[1]) / denominator,
            )
        )
    return out


def _segment_distance(a, b, q):
    dx, dy = b[0] - a[0], b[1] - a[1]
    length2 = dx * dx + dy * dy
    if length2 == 0.0:
        return math.hypot(q[0] - a[0], q[1] - a[1])
    t = max(0.0, min(1.0, ((q[0] - a[0]) * dx + (q[1] - a[1]) * dy) / length2))
    return math.hypot(q[0] - (a[0] + t * dx), q[1] - (a[1] + t * dy))


def ref_distance(hull, q):
    n = len(hull)
    if n == 1:
        return math.hypot(q[0] - hull[0][0], q[1] - hull[0][1])
    if n == 2:
        return _segment_distance(hull[0], hull[1], q)
    if all(_cross(hull[i], hull[(i + 1) % n], q) >= 0.0 for i in range(n)):
        return 0.0
    return min(
        _segment_distance(hull[i], hull[(i + 1) % n], q) for i in range(n)
    )


def _is_simple(polygon):
    """非相邻边对严格相交检测（共端点不算相交）。"""
    n = len(polygon)
    for i in range(n):
        a, b = polygon[i], polygon[(i + 1) % n]
        for j in range(i + 2, n):
            if i == 0 and j == n - 1:
                continue
            c, d = polygon[j], polygon[(j + 1) % n]
            o1, o2 = _cross(a, b, c), _cross(a, b, d)
            o3, o4 = _cross(c, d, a), _cross(c, d, b)
            if o1 != 0.0 and o2 != 0.0 and o3 != 0.0 and o4 != 0.0:
                if (o1 > 0.0) != (o2 > 0.0) and (o3 > 0.0) != (o4 > 0.0):
                    return False
    return True


def _random_points(rng, n, scale=100.0):
    return [(rng.uniform(-scale, scale), rng.uniform(-scale, scale)) for _ in range(n)]


# ---------------------------------------------------------------------------
# 凸包本身
# ---------------------------------------------------------------------------
def test_hull_ignores_input_order_and_interior_points():
    rng = random.Random(2026)
    pts = _random_points(rng, 300)
    shuffled = pts[:]
    rng.shuffle(shuffled)
    a = AoeHull(1.5)
    assert a.hull(pts) == a.hull(shuffled)
    assert a.convex_hull(pts) == ref_hull(pts)
    assert a.convex_hull(PT) == [(0.0, 0.0), (2.0, 0.0), (2.0, 2.0), (0.0, 2.0)]


def test_hull_radius_zero_equals_convex_hull():
    rng = random.Random(7)
    pts = _random_points(rng, 120)
    assert AoeHull(0.0).hull(pts) == ref_hull(pts)


def test_hull_vertices_match_miter_formula():
    rng = random.Random(99)
    for _ in range(80):
        pts = _random_points(rng, rng.randint(3, 50))
        radius = rng.uniform(0.0, 6.0)
        got = AoeHull(radius).hull(pts)
        raw = ref_hull(pts)
        if len(raw) < 3:
            continue
        expected = ref_miter(raw, radius)
        assert len(got) == len(expected)
        for (gx, gy), (ex, ey) in zip(got, expected):
            assert abs(gx - ex) <= 1e-9
            assert abs(gy - ey) <= 1e-9


@pytest.mark.parametrize("n,m", [(3, 3), (4, 4), (5, 5), (16, 8), (64, 12)])
def test_regular_polygon_miter_radius_matches_analytic(n, m):
    # 半径 R 的正 m 边形斜接外扩 r 后，每个顶点到中心距离 = R + r/cos(pi/m)。
    R, r = 3.0, 0.7
    pts = [
        (R * math.cos(2.0 * math.pi * k / m), R * math.sin(2.0 * math.pi * k / m))
        for k in range(m)
    ]
    expanded = AoeHull(r).hull(pts)
    expected = R + r / math.cos(math.pi / m)
    if m == 3:  # 正三角形内角 60°，斜接长度 r/sin(30°)=2r
        expected = R + 2.0 * r
    for x, y in expanded:
        assert abs(math.hypot(x, y) - expected) <= 1e-9


def test_square_miter_corners_are_analytic():
    # 边长 2 的正方形 r=0.5：四角解析为 (±0.5 外扩) = (-0.5,-0.5)..(2.5,2.5)。
    assert AoeHull(0.5).hull(PT) == [
        (-0.5, -0.5), (2.5, -0.5), (2.5, 2.5), (-0.5, 2.5)
    ]


# ---------------------------------------------------------------------------
# 简单多边形 / 逆时针
# ---------------------------------------------------------------------------
def test_ccw_and_simple_flags_for_convex_input():
    rng = random.Random(31)
    for _ in range(40):
        pts = _random_points(rng, rng.randint(3, 60))
        radius = rng.uniform(0.0, 4.0)
        a = AoeHull(radius)
        polygon = a.hull(pts)
        assert a.ccw() is True
        assert a.simple() is True
        assert a.degenerate() is False
        assert _is_simple(polygon)
        signed = 0.0
        for i in range(len(polygon)):
            x1, y1 = polygon[i]
            x2, y2 = polygon[(i + 1) % len(polygon)]
            signed += x1 * y2 - x2 * y1
        assert signed > 0.0


def test_flags_are_bools_and_type():
    a = AoeHull(0.5)
    a.hull(PT)
    assert isinstance(a.ccw(), bool)
    assert isinstance(a.simple(), bool)
    assert isinstance(a.degenerate(), bool)


# ---------------------------------------------------------------------------
# 命中判定与逐点距离一致
# ---------------------------------------------------------------------------
@pytest.mark.parametrize("seed", [1, 2, 3, 42, 20261204])
def test_hit_matches_pointwise_distance(seed):
    rng = random.Random(seed)
    bad = 0
    for _ in range(60):
        pts = _random_points(rng, rng.randint(3, 40), scale=20.0)
        radius = rng.uniform(0.0, 3.0)
        a = AoeHull(radius)
        raw = ref_hull(pts)
        for _ in range(30):
            q = (rng.uniform(-30.0, 30.0), rng.uniform(-30.0, 30.0))
            d = ref_distance(raw, q)
            assert abs(a.distance(pts, q) - d) <= 1e-12
            if a.hit(pts, q) != (d <= radius):
                bad += 1
    assert bad == 0


def test_hit_inside_hull_is_true_and_far_point_is_false():
    a = AoeHull(0.0)
    assert a.hit(PT, (1.0, 1.0)) is True
    assert a.hit(PT, (9.0, 9.0)) is False
    # 恰在半径边界：外扩 0.5 的正方形，x=2.5、y=1 的点到区域距离为 0.5。
    b = AoeHull(0.5)
    assert b.hit(PT, (2.5, 1.0)) is True
    assert b.hit(PT, (2.6, 1.0)) is False


def test_hit_is_consistent_with_own_distance_everywhere():
    rng = random.Random(5)
    pts = _random_points(rng, 50)
    a = AoeHull(1.0)
    for _ in range(500):
        q = (rng.uniform(-25.0, 25.0), rng.uniform(-25.0, 25.0))
        assert a.hit(pts, q) == (a.distance(pts, q) <= 1.0)


# ---------------------------------------------------------------------------
# 退化：少于 3 个点 / 全部共线
# ---------------------------------------------------------------------------
def test_single_point_degenerates_and_marks():
    a = AoeHull(0.5)
    assert a.hull([(3.5, -2.25)]) == [(3.5, -2.25)]
    assert a.degenerate() is True
    assert a.ccw() is False
    assert a.simple() is False


def test_two_points_degenerate_and_segment_hit():
    a = AoeHull(0.5)
    assert a.hull([(0.0, 0.0), (4.0, 0.0)]) == [(0.0, 0.0), (4.0, 0.0)]
    assert a.degenerate() is True
    # 到线段的距离：中点上方 0.4 命中，0.6 不命中。
    assert a.hit([(0.0, 0.0), (4.0, 0.0)], (2.0, 0.4)) is True
    assert a.hit([(0.0, 0.0), (4.0, 0.0)], (2.0, 0.6)) is False


def test_duplicate_points_collapse_to_degenerate():
    a = AoeHull(0.5)
    assert a.hull([(1.0, 1.0)] * 5) == [(1.0, 1.0)]
    assert a.degenerate() is True


def test_all_collinear_degenerates():
    a = AoeHull(0.5)
    line = [(0.0, 0.0), (1.0, 0.0), (2.0, 0.0), (5.0, 0.0)]
    assert a.hull(line) == [(0.0, 0.0), (5.0, 0.0)]
    assert a.degenerate() is True
    assert a.ccw() is False


# ---------------------------------------------------------------------------
# 非法半径 vs 非法点集：可区分
# ---------------------------------------------------------------------------
@pytest.mark.parametrize("radius", [-1.0, -1e-9, float("nan"), float("inf"),
                                    float("-inf"), None, "0.5", True])
def test_bad_radius_is_invalid_radius(radius):
    with pytest.raises(InvalidRadiusError) as excinfo:
        AoeHull(radius)
    assert isinstance(excinfo.value, ValueError)
    assert excinfo.value.code == "invalid_radius"


@pytest.mark.parametrize("points", [[], (), "abc", 5, None])
def test_empty_or_non_sequence_is_invalid_points(points):
    with pytest.raises(InvalidPointsError):
        AoeHull(0.5).hull(points)


def test_bad_radius_and_bad_points_are_distinguishable():
    with pytest.raises(InvalidRadiusError) as r:
        AoeHull(-2.0)
    with pytest.raises(InvalidPointsError) as p:
        AoeHull(0.5).hull([])
    assert not isinstance(r.value, InvalidPointsError)
    assert not isinstance(p.value, InvalidRadiusError)
    assert issubclass(InvalidRadiusError, ValueError)
    assert issubclass(InvalidPointsError, ValueError)
    assert issubclass(InvalidPointsError, TypeError)
    assert p.value.code == "empty"
    assert EmptyPointsError is InvalidPointsError


@pytest.mark.parametrize("bad", [[(0.0,)], [(0.0, 1.0, 2.0)],
                                 [("a", 0.0), (1.0, 0.0), (0.0, 1.0)]])
def test_malformed_point_is_invalid_point(bad):
    with pytest.raises(InvalidPointError) as excinfo:
        AoeHull(0.5).hull(bad)
    assert excinfo.value.code == "invalid_point"


@pytest.mark.parametrize("coord", [float("nan"), float("inf"), float("-inf")])
def test_non_finite_coordinate_raises(coord):
    with pytest.raises(NonFinitePointError) as excinfo:
        AoeHull(0.5).hull([(coord, 0.0), (1.0, 0.0), (0.0, 1.0)])
    assert excinfo.value.code == "non_finite"


def test_error_types_are_exported():
    for name in ("AoeHullError", "InvalidRadiusError", "InvalidPointsError",
                 "InvalidPointError", "NonFinitePointError", "RadiusError"):
        assert hasattr(aoehull, name)


# ---------------------------------------------------------------------------
# 输入不被修改 / 生成器 / 确定性与原地修改语义
# ---------------------------------------------------------------------------
def test_input_not_mutated_and_generator_accepted():
    pts = [list(p) for p in PT]
    snapshot = [list(p) for p in pts]
    result = AoeHull(0.5).hull(pts)
    assert pts == snapshot
    assert result == AoeHull(0.5).hull((p for p in PT))


def test_in_place_mutation_is_reflected():
    pts = [(0.0, 0.0), (2.0, 0.0), (2.0, 2.0), (0.0, 2.0)]
    a = AoeHull(0.5)
    assert a.hull(pts) == [(-0.5, -0.5), (2.5, -0.5), (2.5, 2.5), (-0.5, 2.5)]
    pts[1] = (6.0, 0.0)  # 原地拉长底边
    widened = a.hull(pts)
    # 内容变化必须使内容缓存失效：结果与全新实例按新点集算出的凸包一致，
    # 且底边外扩后的 y 恒为 -0.5（旧点集底边只到 x=2）。
    assert widened == AoeHull(0.5).hull(pts)
    # 拉到 x=6 后，底边外扩线 y=-0.5 一路延伸到 x≈8.1（旧点集只到 x=2.5）。
    bottom = [(x, y) for x, y in widened if y == -0.5]
    assert len(bottom) == 2 and max(x for x, _ in bottom) > 6.5
    assert a.distance(pts, (1.0, 5.0)) == 3.0  # 顶边 y=2，距离 3


def test_radius_getter_and_int_coordinates():
    assert isinstance(AoeHull(0.5).radius(), float)
    assert AoeHull(0.5).hull([(0, 0), (4, 0), (4, 4), (0, 4)]) == [
        (-0.5, -0.5), (4.5, -0.5), (4.5, 4.5), (-0.5, 4.5)
    ]


# ---------------------------------------------------------------------------
# 性能：1 万点 <= 600 ms
# ---------------------------------------------------------------------------
def test_perf_10000_points_under_600ms():
    rng = random.Random(20261204)
    pts = _random_points(rng, 10000, scale=1000.0)
    hull_a = AoeHull(0.5)
    hull_a.hull(pts[:200])  # 预热
    best = math.inf
    for _ in range(3):
        start = time.perf_counter()
        polygon = hull_a.hull(pts)
        best = min(best, time.perf_counter() - start)
    assert best < 0.600, "1 万点求包耗时 %.1f ms" % (best * 1000.0)
    assert len(polygon) >= 3


# ---------------------------------------------------------------------------
# 仅标准库
# ---------------------------------------------------------------------------
def test_implementation_uses_standard_library_only():
    source = Path(aoehull.core.__file__).read_text(encoding="utf-8")
    tree = ast.parse(source)
    imports = set()
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            imports.update(alias.name.split(".")[0] for alias in node.names)
        elif isinstance(node, ast.ImportFrom) and node.module:
            imports.add(node.module.split(".")[0])
    allowed = {"math", "numbers", "__future__", "typing", "collections"}
    assert imports <= allowed, "出现非标准库依赖：%s" % (imports - allowed)
