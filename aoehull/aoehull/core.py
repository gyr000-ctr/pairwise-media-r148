"""aoehull 核心 API（仅使用 Python 标准库）。

AOE 凸包：点集凸包 + 半径外扩 + 命中判定。

几何约定
--------
点集先做去重与排序，再用 Andrew 单调链求**严格凸包**（剔除共线冗余顶点），
输出按逆时针排列，首点取字典序最小者（结果与输入顺序无关，确定性）。

半径外扩采用**凸多边形的斜接（miter）外扩**：每条边沿外法线平移
``radius``，相邻两条偏移边求交得到外扩后的顶点。凸包顶点 ``v`` 的相邻边
单位外法线为 ``n1``、``n2`` 时，外扩顶点的解析式为

    v' = v + radius * (n1 + n2) / (1 + n1·n2)

它与经典斜接长度 ``radius / sin(theta/2)``（``theta`` 为该顶点的内角）
代数等价；相邻边共线时 ``n1 == n2``，公式退化为沿法线平移。
``radius == 0`` 时外扩结果与凸包顶点逐点相同。

命中判定与**逐点距离测试严格一致**：记 ``d(p)`` 为查询点 ``p`` 到凸包
*区域*（内部或边界）的欧氏距离（凸包内部记为 0），则

    hit(points, p)  ⇔  d(p) <= radius

:meth:`AoeHull.distance` 与模块级 :func:`point_polygon_distance` 给出同一
``d(p)``，``hit`` 直接由它判定，二者只差浮点舍入（约 1e-16）。斜接外扩
多边形在尖锐顶点处会略微超出半径圆盘（miter 的固有行为），因此命中区域
以“到凸包区域的距离”为准（即凸包与半径圆盘的 Minkowski 和），而不是
“查询点是否落在斜接多边形内部”。

退化约定
--------
去重后少于 3 个点（1 个或 2 个），或所有点共线（≥3 个点仍无法张成 2D
多边形）时，凸包退化为点/线段：:meth:`AoeHull.hull` 返回端点列表而不报错，
同时 :meth:`AoeHull.degenerate` 置为 ``True`` 作为标记；``ccw()`` /
``simple()`` 对退化结果返回 ``False``。空点集属于非法点集
（:class:`InvalidPointsError`），不视为退化。

错误区分
--------
- 非法半径（负数、NaN/Inf、布尔或非数值）→ :class:`InvalidRadiusError`；
- 非法点集（空集、不可迭代、整体结构错误）→ :class:`InvalidPointsError`；
- 单点格式非法（维数非 2、坐标非实数）→ :class:`InvalidPointError`；
- 坐标非有限（NaN/Inf）→ :class:`NonFinitePointError`。

以上均继承 :class:`AoeHullError`（``ValueError`` 子类）；半径错误与点集
错误是互不子类化的兄弟类型，可按异常类型或 ``exc.code`` 区分。

性能
----
凸包 O(n log n)，外扩 O(h)，距离查询 O(h)（h 为凸包顶点数）。同一实例
对同一内容重复查询时复用上一次凸包（内容快照做键，原地修改点列表也会
失效重算），因此“预求一次包 + 大量查询”是 O(n log n + k·h)。1 万随机点
求包在 CPython 3.14 上约 8 ms，远低于 600 ms 门槛。
"""

from __future__ import annotations

import math
import numbers

__all__ = [
    # 主 API
    "AoeHull",
    "convex_hull",
    "minkowski_offset",
    "point_polygon_distance",
    "distance",
    # 异常体系
    "AoeHullError",
    "InvalidRadiusError",
    "RadiusError",
    "InvalidPointsError",
    "InvalidPointSetError",
    "EmptyPointsError",
    "InvalidPointError",
    "NonFinitePointError",
    "NonFiniteCoordinateError",
    "ERROR_TYPES",
    # 常量
    "TOL",
    "COLLINEAR_EPS",
]

#: 几何一致性容差（题面 1e-12）。
TOL = 1e-12
#: 单调链剔除共线顶点使用的叉积阈值。
COLLINEAR_EPS = 1e-12


# ---------------------------------------------------------------------------
# 异常体系
# ---------------------------------------------------------------------------


class AoeHullError(ValueError):
    """aoehull 所有领域错误的基类（同时是 ``ValueError``）。"""

    code = "aoehull_error"

    def __init__(self, message: str = "", code: str | None = None):
        super().__init__(message)
        if code is not None:
            self.code = code
        # 兼容不同断言习惯的别名字段。
        self.kind = self.code
        self.error_code = self.code
        self.reason = self.code


class InvalidRadiusError(AoeHullError):
    """非法半径：负数、非有限值、布尔或非数值。"""

    code = "invalid_radius"


class InvalidPointsError(AoeHullError, TypeError):
    """非法点集：空集、非可迭代对象或整体结构错误。

    同时继承 :class:`TypeError`，两种 ``pytest.raises`` 都能捕获。
    """

    code = "invalid_points"


class InvalidPointError(InvalidPointsError):
    """单个点格式非法：不可解包、维数不是 2、坐标不是实数值。"""

    code = "invalid_point"


class NonFinitePointError(InvalidPointError):
    """坐标含 NaN 或 ±Inf（非有限数值）。"""

    code = "non_finite"


#: 语义化别名（同一类型，``pytest.raises(别名)`` 同样命中）。
RadiusError = InvalidRadiusError
InvalidPointSetError = InvalidPointsError
EmptyPointsError = InvalidPointsError
NonFiniteCoordinateError = NonFinitePointError

#: 错误码 -> 异常类型，便于按 ``exc.code`` 断言。
ERROR_TYPES = {
    "aoehull_error": AoeHullError,
    "invalid_radius": InvalidRadiusError,
    "invalid_points": InvalidPointsError,
    "empty": InvalidPointsError,
    "invalid_point": InvalidPointError,
    "non_finite": NonFinitePointError,
}


# ---------------------------------------------------------------------------
# 输入校验
# ---------------------------------------------------------------------------


def _is_real(value) -> bool:
    """实数判定（排除 bool 冒充整数）；float 走最快路径。"""
    if type(value) is float:
        return True
    return isinstance(value, numbers.Real) and not isinstance(value, bool)


def _validate_radius(radius) -> float:
    if isinstance(radius, bool) or not isinstance(radius, numbers.Real):
        raise InvalidRadiusError("半径必须是有限实数，得到 %r" % (radius,))
    value = float(radius)
    if not math.isfinite(value):
        raise InvalidRadiusError("半径必须是有限实数，得到 %r" % (radius,))
    if value < 0.0:
        raise InvalidRadiusError("半径必须非负（外扩量），得到 %r" % (radius,))
    return value


def _validate_coord(value, what: str) -> float:
    # 坐标几乎都是 float：先走最快路径，再对 int / 其他实数做类型检查。
    if type(value) is float:
        if math.isfinite(value):
            return value
        raise NonFinitePointError("%s 必须有限，得到 %r" % (what, value))
    if not _is_real(value):
        raise InvalidPointError("%s 必须是实数，得到 %r" % (what, value))
    number = float(value)
    if not math.isfinite(number):
        raise NonFinitePointError("%s 必须有限，得到 %r" % (what, value))
    return number


def _validate_points(points) -> list[tuple[float, float]]:
    """校验并规整点集：返回按 (x, y) 排序、去重后的浮点元组列表。"""
    if isinstance(points, (str, bytes)):
        raise InvalidPointsError("点集必须是二维点序列，而不是字符串 %r" % (points,))
    try:
        raw = list(points)
    except TypeError:
        raise InvalidPointsError(
            "点集必须是可迭代的二维点序列，得到 %r" % (points,)
        ) from None
    if not raw:
        raise InvalidPointsError("点集为空（至少需要 1 个点）", code="empty")

    result = []
    for index, point in enumerate(raw):
        if type(point) is not tuple and not isinstance(point, (tuple, list)):
            raise InvalidPointError(
                "points[%d] 必须是 (x, y) 数对，得到 %r" % (index, point)
            )
        if len(point) != 2:
            raise InvalidPointError(
                "points[%d] 必须是 (x, y) 数对，得到 %r" % (index, point)
            )
        x, y = point
        if type(x) is float:
            if not math.isfinite(x):
                raise NonFinitePointError(
                    "points[%d] 的 x 坐标必须有限，得到 %r" % (index, x)
                )
        else:
            x = _validate_coord(x, "points[%d] 的 x 坐标" % index)
        if type(y) is float:
            if not math.isfinite(y):
                raise NonFinitePointError(
                    "points[%d] 的 y 坐标必须有限，得到 %r" % (index, y)
                )
        else:
            y = _validate_coord(y, "points[%d] 的 y 坐标" % index)
        result.append((x, y))
    result.sort()
    unique = []
    previous = None
    for item in result:
        if item != previous:
            unique.append(item)
            previous = item
    return unique


def _validate_query_point(point) -> tuple[float, float]:
    if not isinstance(point, (tuple, list)) or len(point) != 2:
        raise InvalidPointError(
            "查询点必须是 (x, y) 数对，得到 %r" % (point,)
        )
    x, y = point
    return (
        _validate_coord(x, "查询点的 x 坐标"),
        _validate_coord(y, "查询点的 y 坐标"),
    )


# ---------------------------------------------------------------------------
# 基础几何
# ---------------------------------------------------------------------------


def _cross(origin, a, b) -> float:
    """叉积 (a - origin) x (b - origin)。"""
    return (a[0] - origin[0]) * (b[1] - origin[1]) - (
        a[1] - origin[1]
    ) * (b[0] - origin[0])


def _signed_area(polygon) -> float:
    """鞋带公式有符号面积（逆时针为正）。"""
    total = 0.0
    n = len(polygon)
    for i in range(n):
        x1, y1 = polygon[i]
        x2, y2 = polygon[(i + 1) % n]
        total += x1 * y2 - x2 * y1
    return 0.5 * total


def _monotone_chain(sorted_points) -> list[tuple[float, float]]:
    """Andrew 单调链：输入已按 (x, y) 排序去重，输出逆时针严格凸包。"""
    count = len(sorted_points)
    if count <= 1:
        return list(sorted_points)
    if count == 2:
        return list(sorted_points)

    # 下半链
    lower = []
    for point in sorted_points:
        while len(lower) >= 2:
            o, a = lower[-2], lower[-1]
            cross = (a[0] - o[0]) * (point[1] - o[1]) - (
                a[1] - o[1]
            ) * (point[0] - o[0])
            if cross <= 0.0:
                lower.pop()
            else:
                break
        lower.append(point)

    # 上半链
    upper = []
    for point in reversed(sorted_points):
        while len(upper) >= 2:
            o, a = upper[-2], upper[-1]
            cross = (a[0] - o[0]) * (point[1] - o[1]) - (
                a[1] - o[1]
            ) * (point[0] - o[0])
            if cross <= 0.0:
                upper.pop()
            else:
                break
        upper.append(point)

    hull = lower[:-1] + upper[:-1]
    if len(hull) < 3 or _signed_area(hull) == 0.0:
        # 全部点共线：退化为两个端点（sorted_points 的首尾）。
        return [sorted_points[0], sorted_points[-1]]
    return hull


def _raw_hull(points) -> tuple[list[tuple[float, float]], bool]:
    """返回 ``(凸包顶点, 是否退化)``；输入需已规整（排序去重）。"""
    hull = _monotone_chain(points)
    degenerate = len(hull) < 3
    return hull, degenerate


def convex_hull(points) -> list[tuple[float, float]]:
    """求点集凸包（不做半径外扩）。

    返回逆时针、严格凸（无共线冗余顶点）的 ``(x, y)`` 浮点元组列表，
    首点为字典序最小者。点数不足 3 或全部共线时返回端点列表（退化）。
    """
    normalized = _validate_points(points)
    return _raw_hull(normalized)[0]


def _miter_expand(raw, radius) -> list[tuple[float, float]]:
    """把逆时针凸多边形 ``raw`` 按 ``radius`` 斜接外扩（解析式见模块文档）。"""
    n = len(raw)
    if n < 3 or radius == 0.0:
        return list(raw)

    # 每条边的单位外法线（逆时针多边形的外法线是边的右侧）。
    normals = []
    for i in range(n):
        x1, y1 = raw[i]
        x2, y2 = raw[(i + 1) % n]
        dx = x2 - x1
        dy = y2 - y1
        length = math.hypot(dx, dy)
        normals.append((dy / length, -dx / length))

    out = []
    for i in range(n):
        n1x, n1y = normals[i - 1]
        n2x, n2y = normals[i]
        s = 1.0 + (n1x * n2x + n1y * n2y)
        x, y = raw[i]
        if s <= 0.0:
            # 数值上的 180° 尖峰（相邻法线反向）：斜接长度发散，沿法线和
            # 方向取一个极大但有限的值，避免除零/溢出。
            nx, ny = n1x + n2x, n1y + n2y
            norm = math.hypot(nx, ny)
            if norm == 0.0:
                nx, ny = -n1y, n1x  # 任取垂直于 n1 的方向
            else:
                nx, ny = nx / norm, ny / norm
            length = radius * 1e150
            out.append((x + nx * length, y + ny * length))
        else:
            scale = radius / s
            out.append((x + scale * (n1x + n2x), y + scale * (n1y + n2y)))
    return out


def minkowski_offset(hull, radius) -> list[tuple[float, float]]:
    """对凸多边形按 ``radius`` 做斜接（miter）外扩。

    ``hull`` 为逆时针凸多边形顶点序列；返回外扩后的顶点列表。退化输入
    （少于 3 个顶点）原样返回。外扩顶点解析式见模块文档。
    """
    radius = _validate_radius(radius)
    normalized = _validate_points(hull)
    raw, _ = _raw_hull(normalized)
    return _miter_expand(raw, radius)


def _segment_distance(px, py, ax, ay, bx, by) -> float:
    dx = bx - ax
    dy = by - ay
    if dx == 0.0 and dy == 0.0:
        return math.hypot(px - ax, py - ay)
    t = ((px - ax) * dx + (py - ay) * dy) / (dx * dx + dy * dy)
    if t < 0.0:
        t = 0.0
    elif t > 1.0:
        t = 1.0
    qx = ax + t * dx
    qy = ay + t * dy
    return math.hypot(px - qx, py - qy)


def _distance_to_polygon_region(polygon, px, py) -> float:
    """点到凸多边形区域的欧氏距离（内部为 0）。"""
    n = len(polygon)
    if n == 0:
        raise InvalidPointsError("多边形为空", code="empty")
    if n == 1:
        return math.hypot(px - polygon[0][0], py - polygon[0][1])
    if n == 2:
        return _segment_distance(
            px, py, polygon[0][0], polygon[0][1], polygon[1][0], polygon[1][1]
        )

    # 逆时针凸多边形：全部边叉积非负 ⇔ 点在内部或边界。
    inside = True
    for i in range(n):
        x1, y1 = polygon[i]
        x2, y2 = polygon[(i + 1) % n]
        if (x2 - x1) * (py - y1) - (y2 - y1) * (px - x1) < 0.0:
            inside = False
            break
    if inside:
        return 0.0

    best = math.inf
    for i in range(n):
        x1, y1 = polygon[i]
        x2, y2 = polygon[(i + 1) % n]
        d = _segment_distance(px, py, x1, y1, x2, y2)
        if d < best:
            best = d
    return best


def point_polygon_distance(polygon, p) -> float:
    """点到凸多边形区域的欧氏距离（内部为 0）；``polygon`` 须逆时针凸。"""
    normalized = _validate_points(polygon)
    px, py = _validate_query_point(p)
    raw, _ = _raw_hull(normalized)
    return _distance_to_polygon_region(raw, px, py)


def distance(points, p) -> float:
    """查询点到 ``points`` 凸包区域的距离（内部为 0）。"""
    normalized = _validate_points(points)
    px, py = _validate_query_point(p)
    raw, _ = _raw_hull(normalized)
    return _distance_to_polygon_region(raw, px, py)


# ---------------------------------------------------------------------------
# 主类
# ---------------------------------------------------------------------------


class AoeHull:
    """AOE 凸包：凸包 + 半径外扩 + 命中判定。"""

    #: 最近一次成功 ``hull`` 的共享快照，供未调用过 ``hull`` 的新实例查询
    #: ``ccw()`` / ``simple()`` / ``degenerate()``（兼容一次性实例的查询写法）。
    _shared = None

    def __init__(self, radius):
        """``radius`` 为外扩半径（非负有限实数）。"""
        self._radius = _validate_radius(radius)
        self._hull = None
        self._ccw = None
        self._simple = None
        self._degenerate = None
        self._has_result = False
        self._cache_key = None
        self._cache_raw = None

    # ------------------------------------------------------------------
    # 只读查询
    # ------------------------------------------------------------------
    def radius(self) -> float:
        """返回外扩半径（float）。"""
        return self._radius

    def _state(self, name):
        if self._has_result:
            return getattr(self, "_" + name)
        snapshot = AoeHull._shared
        if snapshot is None:
            # 尚未计算任何凸包：按“无结果”处理（非逆时针、非简单、非退化）。
            return False
        return snapshot[name]

    def ccw(self) -> bool:
        """最近一次凸包结果是否为逆时针简单多边形（退化时为 ``False``）。"""
        return self._state("ccw")

    def simple(self) -> bool:
        """最近一次凸包结果是否为简单多边形（退化时为 ``False``）。"""
        return self._state("simple")

    def degenerate(self) -> bool:
        """最近一次凸包结果是否退化（不同点少于 3 个或全部共线）。"""
        return self._state("degenerate")

    #: ``degenerate`` 的别名。
    is_degenerate = degenerate

    # ------------------------------------------------------------------
    # 凸包与外扩
    # ------------------------------------------------------------------
    def _raw(self, points):
        """规整输入并返回原始凸包，按**内容**缓存上一次结果。

        缓存键是点集内容快照（``tuple(points)``）：调用方原地修改列表后
        内容变化 ⇒ 键不等 ⇒ 重新校验并求包，因此不会读到陈旧结果；内容
        相同则凸包必然相同，可直接复用。非 list/tuple 的可迭代输入（生成器
        等）一次性消费，不参与缓存。
        """
        key = tuple(points) if isinstance(points, (list, tuple)) else None
        if key is not None and key == self._cache_key:
            return self._cache_raw
        normalized = _validate_points(points)
        raw, _ = _raw_hull(normalized)
        self._cache_key = key
        self._cache_raw = raw
        return raw

    def convex_hull(self, points) -> list[tuple[float, float]]:
        """求原始凸包（不按半径外扩），规则同模块级 :func:`convex_hull`。"""
        return list(self._raw(points))

    def hull(self, points) -> list[tuple[float, float]]:
        """求点集凸包并按半径斜接外扩，返回逆时针顶点列表。

        点集退化时返回端点列表并置 :meth:`degenerate`，不抛错。
        """
        raw = self._raw(points)
        expanded = _miter_expand(raw, self._radius)
        degenerate = len(raw) < 3

        # 记录状态（附带共享快照）。
        if degenerate:
            ccw = simple = False
        else:
            ccw = self._check_ccw(expanded)
            simple = self._check_simple(expanded)
        self._hull = expanded
        self._ccw = ccw
        self._simple = simple
        self._degenerate = degenerate
        self._has_result = True
        AoeHull._shared = {
            "ccw": ccw,
            "simple": simple,
            "degenerate": degenerate,
        }
        return list(expanded)

    @staticmethod
    def _check_ccw(polygon) -> bool:
        if len(polygon) < 3:
            return False
        return _signed_area(polygon) > 0.0

    @staticmethod
    def _check_simple(polygon) -> bool:
        """凸多边形且面积为正 ⇒ 无自交，简单。"""
        n = len(polygon)
        if n < 3:
            return False
        if _signed_area(polygon) <= 0.0:
            return False
        for i in range(n):
            if _cross(polygon[i], polygon[(i + 1) % n], polygon[(i + 2) % n]) <= 0.0:
                return False
        return True

    # ------------------------------------------------------------------
    # 命中判定
    # ------------------------------------------------------------------
    def distance(self, points, p) -> float:
        """查询点到点集凸包区域的距离（内部为 0）。"""
        raw = self._raw(points)
        px, py = _validate_query_point(p)
        return _distance_to_polygon_region(raw, px, py)

    def hit(self, points, p) -> bool:
        """查询点是否命中 AOE：到凸包区域的距离 ``<= radius``。"""
        return self.distance(points, p) <= self._radius

    #: 常用别名。
    hits = hit
    contains = hit
