"""projectilearc 核心 API（仅标准库）。

解析弹道求解：给定发射点、初速与目标点，解析求出发射角，
支持低弧/高弧两个解（低弧优先）；线性阻力模型下提供阻力修正的
射程与飞行轨迹采样。
"""

import math

__all__ = [
    "ProjectileArc",
    "ProjectileArcError",
    "InvalidVelocityError",
    "InvalidTargetError",
]


class ProjectileArcError(ValueError):
    """projectilearc 参数错误基类（ValueError 子类）。"""


class InvalidVelocityError(ProjectileArcError):
    """初速非法（非有限正数）。"""


class InvalidTargetError(ProjectileArcError):
    """发射点/目标点非法（非二维有限坐标）。"""


def _is_finite_number(x):
    return (
        isinstance(x, (int, float))
        and not isinstance(x, bool)
        and math.isfinite(x)
    )


def _check_point(pt, name):
    try:
        x, y = pt
    except (TypeError, ValueError):
        raise InvalidTargetError(f"非法{name}坐标（需为二维点）: {pt!r}") from None
    if not (_is_finite_number(x) and _is_finite_number(y)):
        raise InvalidTargetError(f"非法{name}坐标（需为有限数值）: {pt!r}")
    return float(x), float(y)


def _check_v(v):
    if not _is_finite_number(v) or v <= 0.0:
        raise InvalidVelocityError(f"非法初速（需为有限正数）: {v!r}")
    return float(v)


def _check_angle(angle):
    if not _is_finite_number(angle):
        raise ProjectileArcError(f"非法发射角（需为有限数值）: {angle!r}")
    return float(angle)


class ProjectileArc:
    """弹道弧求解器。

    g:    重力加速度（有限正数）
    drag: 线性阻力系数（有限非负数，0 表示无阻力）
    """

    def __init__(self, g, drag):
        if not _is_finite_number(g) or g <= 0.0:
            raise ProjectileArcError(f"非法重力加速度（需为有限正数）: {g!r}")
        if not _is_finite_number(drag) or drag < 0.0:
            raise ProjectileArcError(f"非法阻力系数（需为有限非负数）: {drag!r}")
        self.g = float(g)
        self.drag = float(drag)

    # ------------------------------------------------------------------
    # 解析发射角求解（无阻力封闭解）
    # ------------------------------------------------------------------

    def solutions(self, p, v, target):
        """返回命中 target 的全部发射角 [低弧, 高弧]（升序按弹道平坦度）。

        无解时返回空列表。两解重合（判别式为 0）时只返回一个解。
        """
        x0, y0 = _check_point(p, "发射点")
        tx, ty = _check_point(target, "目标点")
        v = _check_v(v)
        g = self.g
        dx = tx - x0
        dy = ty - y0
        v2 = v * v

        if dx == 0.0:
            # 目标在正上方/正下方：垂直发射，可达当且仅当最大射高覆盖 dy
            if dy <= v2 / (2.0 * g):
                return [math.pi / 2.0]
            return []

        # tan(theta) 的二次方程：
        #   g*dx^2*t^2 - 2*v^2*dx*t + (g*dx^2 + 2*v^2*dy) = 0
        disc = v2 * v2 - g * (g * dx * dx + 2.0 * dy * v2)
        if disc < 0.0:
            return []
        root = math.sqrt(disc)
        # 分子取 v^2 - root 对应低弧（较平坦），v^2 + root 对应高弧；
        # 用 atan2 保证 dx < 0 时象限正确。
        low = math.atan2(v2 - root, g * dx)
        high = math.atan2(v2 + root, g * dx)
        if low == high:
            return [low]
        return [low, high]

    def solve(self, p, v, target):
        """求解命中 target 的发射角（弧度）。

        存在两个解时优先低弧；无解时返回 None。
        """
        sols = self.solutions(p, v, target)
        if not sols:
            return None
        return sols[0]

    # ------------------------------------------------------------------
    # 轨迹与射程（含线性阻力修正）
    # ------------------------------------------------------------------

    def _position(self, angle, v, t):
        """t 时刻相对发射点的位移 (x, y)（线性阻力解析解）。"""
        vx0 = v * math.cos(angle)
        vy0 = v * math.sin(angle)
        k = self.drag
        if k == 0.0:
            return (vx0 * t, vy0 * t - 0.5 * self.g * t * t)
        e = math.exp(-k * t)
        x = vx0 * (1.0 - e) / k
        y = (vy0 + self.g / k) * (1.0 - e) / k - self.g * t / k
        return (x, y)

    def _flight_time(self, angle, v):
        """从地面发射到落回地面的飞行时间（阻力情形二分求解）。"""
        vy0 = v * math.sin(angle)
        if vy0 <= 0.0:
            # 水平或向下发射：立即落地，返回小段时间供采样使用
            return v / self.g
        if self.drag == 0.0:
            return 2.0 * vy0 / self.g
        # 线性阻力下飞行时间必短于无阻力情形，以此为初始上界
        hi = 2.0 * vy0 / self.g
        for _ in range(100):
            if self._position(angle, v, hi)[1] <= 0.0:
                break
            hi *= 2.0
        lo = 0.0
        for _ in range(80):
            mid = 0.5 * (lo + hi)
            if self._position(angle, v, mid)[1] > 0.0:
                lo = mid
            else:
                hi = mid
        return 0.5 * (lo + hi)

    def range_of(self, angle, v):
        """给定发射角与初速，返回落回发射高度时的水平射程（含阻力修正）。

        阻力系数大于 0 时射程严格小于无阻力射程。
        """
        angle = _check_angle(angle)
        v = _check_v(v)
        s = math.sin(2.0 * angle)
        if s <= 0.0:
            return 0.0
        if self.drag == 0.0:
            return v * v * s / self.g
        t = self._flight_time(angle, v)
        return max(0.0, self._position(angle, v, t)[0])

    def flight(self, angle, v, n):
        """沿弹道均匀采样 n 个点的 [(x, y), ...]（相对发射点，含阻力修正）。"""
        angle = _check_angle(angle)
        v = _check_v(v)
        if not isinstance(n, int) or isinstance(n, bool) or n < 1:
            raise ProjectileArcError(f"非法采样点数（需为正整数）: {n!r}")
        t_total = self._flight_time(angle, v)
        if n == 1:
            ts = [0.0]
        else:
            ts = [t_total * i / (n - 1) for i in range(n)]
        return [
            (float(x), float(y)) for x, y in (self._position(angle, v, t) for t in ts)
        ]
