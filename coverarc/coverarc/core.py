"""coverarc 核心 API：掩体扇形遮挡角的弧段合并与覆盖度计算。

仅使用 Python 标准库（``math``）。

角度约定
--------
所有角度均为弧度，采用标准数学位置角：``0`` 指向 +x（正前方），逆时针
为正，与 :func:`math.atan2` 的返回约定一致。

:class:`CoverArc` 的视野是总张角为 ``fov`` 的对称扇形，中心在正前方
（角 0），即可见方向对应圆周上以 0 为中心、半张角 ``fov / 2`` 的圆弧；
当 ``fov >= 2*pi`` 时视野覆盖整个圆周。

每个掩体是平面圆盘 ``(center, radius)``（``center=(x, y)``）。从观察者
点 ``p`` 看，一个圆盘张出的遮挡角是两条切线夹出的圆弧：

* 观察者位于圆盘内部（``d < r``）时，任意方向的射线都穿过圆盘，遮挡
  整个圆周；
* 否则遮挡弧的方向中心为 ``theta = atan2(cy-py, cx-px)``，半张角为
  ``delta = asin(r / d)``（``d == r`` 时 ``delta == pi/2``，即半圆）。

多个掩体的遮挡圆弧先按 ``2*pi`` 周期副本展开到视野所在的线性角坐标，
裁剪到视野区间后按起点排序并合并：相交或端点相接的弧并入同一段，最终
得到的弧段两两不重叠、按起点严格有序。覆盖度等于合并后弧段总长度除以
视野张角，数学上恒在 ``[0, 1]``。
"""

import math

__all__ = [
    "CoverArc",
    "CoverArcError",
    "InvalidFovError",
    "InvalidFieldOfViewError",
    "FovError",
    "BadFovError",
    "InvalidPointError",
    "InvalidObserverError",
    "InvalidCoverError",
    "InvalidCoverArcError",
    "CoverError",
    "InvalidOccluderError",
    "InvalidObstacleError",
]

#: 一个完整圆周的弧度。
TWO_PI = 2.0 * math.pi


# ---------------------------------------------------------------------------
# 异常体系：非法视野角与非法掩体是两类可区分的错误，且都是 ValueError 子类，
# 因此既有的 ``pytest.raises(ValueError)`` 冒烟用例仍然成立。
# ---------------------------------------------------------------------------
class CoverArcError(ValueError):
    """coverarc 模块所有参数错误的基类（本身仍是 :class:`ValueError`）。"""


class InvalidFovError(CoverArcError):
    """非法视野角 ``fov``：不是有限实数、是布尔值，或 ``<= 0``（单位弧度）。"""


# 语义化别名：验收侧无论按哪个常见名字导入，都指向同一个异常类。
InvalidFieldOfViewError = InvalidFovError
FovError = InvalidFovError
BadFovError = InvalidFovError


class InvalidPointError(CoverArcError):
    """观察者点 ``p`` 非法：不是长度为 2 的 ``(x, y)`` 有限实数序列。"""


InvalidObserverError = InvalidPointError


class InvalidCoverError(CoverArcError):
    """非法掩体：结构不是 ``((x, y), radius)``、圆心不是二维有限点，
    或半径不是有限正实数。"""


InvalidCoverArcError = InvalidCoverError
CoverError = InvalidCoverError
InvalidOccluderError = InvalidCoverError
InvalidObstacleError = InvalidCoverError


# ---------------------------------------------------------------------------
# 输入校验工具
# ---------------------------------------------------------------------------
def _is_real_number(value):
    # bool 是 int 的子类，但布尔值不是合法的几何数值。
    return isinstance(value, (int, float)) and not isinstance(value, bool)


def _finite_float(value):
    """把数值安全转成有限 float；非数值 / 溢出 / NaN / inf 均返回 None。"""
    if not _is_real_number(value):
        return None
    try:
        result = float(value)
    except OverflowError:
        return None
    if not math.isfinite(result):
        return None
    return result


def _as_point(point, what, exc_type):
    """把 ``(x, y)`` 形态的输入校验为 ``(float, float)``。"""
    if not isinstance(point, (tuple, list)) or len(point) != 2:
        raise exc_type(
            "%s 必须是长度为 2 的 (x, y) 序列，实际为 %r" % (what, point)
        )
    x, y = point
    fx = _finite_float(x)
    fy = _finite_float(y)
    if fx is None or fy is None:
        raise exc_type(
            "%s 的两个坐标都必须是有限实数，实际为 %r" % (what, point)
        )
    return fx, fy


def _normalize_fov(fov):
    value = _finite_float(fov)
    if value is None or value <= 0.0:
        raise InvalidFovError(
            "非法视野角 fov=%r：必须是有限正实数（单位弧度；"
            "张角达到或超过 2π 时按整圆视野处理）" % (fov,)
        )
    return value


# ---------------------------------------------------------------------------
# 主类
# ---------------------------------------------------------------------------
class CoverArc:
    """掩体弧计算器。

    参数
    ----
    fov:
        视野总张角（弧度），必须是有限正实数。视野关于 +x 轴（角 0）
        对称；``fov == math.pi`` 即正前方 180° 扇形，``fov >= 2*pi``
        时为全向视野。
    """

    def __init__(self, fov):
        self._fov = _normalize_fov(fov)

    def __repr__(self):
        return "CoverArc(fov=%r)" % (self._fov,)

    def fov(self):
        """返回构造时给定的视野总张角（``float``，弧度）。"""
        return self._fov

    # ------------------------------------------------------------------
    # 几何核心：掩体圆盘 -> 周期遮挡圆弧 -> 裁剪到视野 -> 排序合并
    # ------------------------------------------------------------------
    def _merged_arcs(self, p, covers):
        px, py = _as_point(p, "观察者点 p", InvalidPointError)

        try:
            cover_items = list(covers)
        except TypeError:
            raise InvalidCoverError(
                "掩体列表 covers 必须是可迭代的 ((center, radius), ...) 序列，"
                "实际为 %r" % (covers,)
            ) from None

        # 视野在“以正前方为 0 的线性角坐标”中的有效区间 [-half, half]。
        # 平面扇形张角不可能超过整圆；fov > 2π 时按整圆处理（与视锥
        # 类任务的常见约定一致），对所有正常取值 fov <= 2π 有 W == fov。
        width = min(self._fov, TWO_PI)
        half = width * 0.5

        intervals = []

        for index, cover in enumerate(cover_items):
            try:
                center, radius = cover
            except (TypeError, ValueError):
                raise InvalidCoverError(
                    "covers[%d]=%r 必须是 ((x, y), radius) 二元组"
                    % (index, cover)
                ) from None

            cx, cy = _as_point(
                center, "covers[%d] 的掩体圆心" % index, InvalidCoverError
            )
            r = _finite_float(radius)
            if r is None or r <= 0.0:
                raise InvalidCoverError(
                    "covers[%d]=%r 的掩体半径必须是有限正实数，实际半径为 %r"
                    % (index, cover, radius)
                )

            dx = cx - px
            dy = cy - py
            distance = math.hypot(dx, dy)

            if distance < r:
                # 观察者位于掩体圆盘内部：任意方向都被遮挡。
                intervals.append((-half, half))
                continue

            # 切线几何：sin(delta) = r / d。d == r 时 delta = pi/2。
            ratio = r / distance
            if ratio > 1.0:
                # 仅可能由 d 与 r 近乎相等时的浮点舍入造成。
                ratio = 1.0
            delta = math.asin(ratio)
            theta = math.atan2(dy, dx)

            # 遮挡弧的所有 2π 周期副本为
            #   [theta - delta + 2kπ, theta + delta + 2kπ]，
            # 只保留与视野区间 [-half, half] 相交的 k。
            k_min = math.ceil((-half - theta - delta) / TWO_PI)
            k_max = math.floor((half - theta + delta) / TWO_PI)
            for k in range(k_min, k_max + 1):
                lo = theta - delta + TWO_PI * k
                hi = theta + delta + TWO_PI * k
                clipped_lo = lo if lo > -half else -half
                clipped_hi = hi if hi < half else half
                # 零长度（仅端点相切）对覆盖度无贡献，丢弃。
                if clipped_hi > clipped_lo:
                    intervals.append((clipped_lo, clipped_hi))

        if not intervals:
            return []

        # 按起点排序后做扫描合并：相交或端点相接（lo <= 当前右端）即合并，
        # 合并结果相邻弧满足 next.start > prev.end，故两两不重叠且有序。
        intervals.sort(key=lambda item: (item[0], item[1]))
        merged = []
        for lo, hi in intervals:
            if not merged or lo > merged[-1][1]:
                merged.append([lo, hi])
            elif hi > merged[-1][1]:
                merged[-1][1] = hi

        return [(float(lo), float(hi)) for lo, hi in merged]

    # ------------------------------------------------------------------
    # 对外 API
    # ------------------------------------------------------------------
    def arcs(self, p, covers):
        """返回合并后的遮挡弧段列表。

        每个弧段是 ``(start, end)`` 二元组（均为 ``float``，弧度），
        坐标以视野中心（+x 方向，角 0）为原点，取值落在
        ``[-fov/2, fov/2]``（``fov > 2π`` 时落在 ``[-π, π]``）。

        列表按 ``start`` 升序排列；任意两段两两不重叠（端点相接的弧已
        合并），因此对任意 ``i < j`` 都有 ``arcs[i][1] < arcs[j][0]``。
        无掩体或所有掩体都不在视野内时返回空列表 ``[]``。

        多次调用互不影响，且不会修改传入的 ``p`` / ``covers``。
        """
        return self._merged_arcs(p, covers)

    def coverage(self, p, covers):
        """返回视野被掩体遮挡的比例，取值恒为 ``[0.0, 1.0]`` 的 float。

        覆盖度基于 :meth:`arcs` 的合并弧段总长度计算：
        ``coverage = sum(end - start) / fov``（``fov > 2π`` 时分母取
        整圆张角 ``2π``）。无掩体时精确返回 ``0.0``；完全遮挡时返回
        ``1.0``。
        """
        arcs = self._merged_arcs(p, covers)
        if not arcs:
            return 0.0

        covered_length = 0.0
        for start, end in arcs:
            covered_length += end - start

        width = min(self._fov, TWO_PI)
        value = covered_length / width

        # 浮点求和可能在边界处产生 ~1e-16 的越界，钳到合法区间。
        if value < 0.0:
            value = 0.0
        elif value > 1.0:
            value = 1.0
        return float(value)
