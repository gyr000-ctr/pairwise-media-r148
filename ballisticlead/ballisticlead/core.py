"""ballisticlead 核心 API：匀速目标提前量求解（仅使用 Python 标准库）。

物理模型
--------
射手位于 ``p``，目标做匀速直线运动：``t=0`` 时位于 ``tp``，速度 ``tv``。
弹丸以恒定速率 ``s`` 沿直线飞行（瞬时转向，无重力、无阻力）。

相对位置 ``R = tp - p``，``t`` 时刻提前点为 ``L(t) = R + tv * t``，
命中条件为弹丸在 ``t`` 时间内飞到该点::

    |L(t)| = s * t

两边平方得到关于命中时间 ``t`` 的二次方程::

    a*t^2 + b*t + c = 0
    a = |tv|^2 - s^2
    b = 2 * (R . tv)
    c = |R|^2

取最小的非负根（最早命中时刻）；不存在非负根表示追不上，返回 ``None``。

根的判定
--------
- ``a < 0``（弹速 > 目标速度）：判别式恒非负，恰有一个正根，必能命中。
- ``a == 0``（弹速 = 目标速度）：退化为线性方程，仅当目标接近射手
  （``b < 0``）时有解。
- ``a > 0``（弹速 < 目标速度）：只有目标正对射手接近、且判别式非负时，
  才存在非负根。

迭代法
------
对 ``F(t) = a*t^2 + b*t + c`` 使用牛顿迭代，并选取保证落在根单侧的起点，
使迭代序列严格单调且不越过根：

- ``a < 0``（凹函数）：起点取正根的右侧，序列单调递减收敛到正根；
- ``a > 0``（凸函数）：起点取 ``t0 = 0``（位于最小正根左侧），序列单调
  递增收敛到最小正根；
- ``a == 0``：线性方程，一步到位。
"""

import math

__all__ = [
    "BallisticLead",
    "InvalidSpeedError",
    "InvalidTargetVelocityError",
]

# 维度允许 2D / 3D
_DIMS = (2, 3)
# 判别式相对容差：吸收真实为 0 时的浮点舍入误差
_DISC_TOL = 1e-14
# 根的非负判定容差（相对尺度）
_ROOT_TOL = 1e-12


class InvalidSpeedError(ValueError):
    """非法弹速：非数值、非有限值或小于等于 0。"""


class InvalidTargetVelocityError(ValueError):
    """非法目标速度：结构错误、分量非数值或含非有限值。"""


def _finite_float(x, exc, what):
    """校验标量为有限的 int/float（bool 视为非法），返回 float。"""
    if isinstance(x, bool) or not isinstance(x, (int, float)):
        raise exc(f"{what}必须是 int/float，实际为 {type(x).__name__}")
    f = float(x)
    if not math.isfinite(f):
        raise exc(f"{what}必须是有限值，实际为 {x!r}")
    return f


def _check_vector(x, exc, what):
    """校验 2D/3D 向量：tuple/list、长度 2 或 3、分量均为有限数。"""
    if not isinstance(x, (tuple, list)):
        raise exc(f"{what}必须是 tuple/list，实际为 {type(x).__name__}")
    n = len(x)
    if n not in _DIMS:
        raise exc(f"{what}维度必须是 2 或 3，实际为 {n}")
    out = []
    for i, comp in enumerate(x):
        if isinstance(comp, bool) or not isinstance(comp, (int, float)):
            raise exc(f"{what}[{i}] 必须是 int/float，实际为 {type(comp).__name__}")
        f = float(comp)
        if not math.isfinite(f):
            raise exc(f"{what}[{i}] 必须是有限值，实际为 {comp!r}")
        out.append(f)
    return out


class BallisticLead:
    """恒定弹速下的匀速目标提前量求解器。"""

    def __init__(self, speed):
        """``speed`` 为弹丸速率，必须是正数且有限。"""
        s = _finite_float(speed, InvalidSpeedError, "弹速 speed ")
        if s <= 0.0:
            raise InvalidSpeedError(f"弹速必须为正数，实际为 {speed!r}")
        self._speed = s

    def speed(self):
        """返回弹速（float）。"""
        return self._speed

    # ------------------------------------------------------------------
    # 输入校验与方程系数
    # ------------------------------------------------------------------
    def _unpack(self, p, tp, tv):
        """校验全部输入，返回 (相对位置 R, 目标速度 v, 目标位置 tp)。"""
        pv = _check_vector(p, ValueError, "射手位置 p ")
        tvp = _check_vector(tp, ValueError, "目标位置 tp ")
        vel = _check_vector(tv, InvalidTargetVelocityError, "目标速度 tv ")
        if len(pv) != len(tvp):
            raise ValueError("p 与 tp 维度必须一致")
        if len(vel) != len(tvp):
            raise InvalidTargetVelocityError(
                f"目标速度 tv 维度 {len(vel)} 与位置维度 {len(tvp)} 不一致"
            )
        r = [tvp[i] - pv[i] for i in range(len(pv))]
        return r, vel, tvp

    def _coeffs(self, r, v):
        """计算二次方程系数 (a, b, c)。"""
        c = 0.0
        rv = 0.0
        v2 = 0.0
        for ri, vi in zip(r, v):
            c += ri * ri
            rv += ri * vi
            v2 += vi * vi
        return v2 - self._speed * self._speed, 2.0 * rv, c

    # ------------------------------------------------------------------
    # 解析解（稳定求根）
    # ------------------------------------------------------------------
    def _hit_time(self, r, v):
        """返回最早命中时间 float；追不上返回 None。"""
        a, b, c = self._coeffs(r, v)

        # 目标此刻就在射手位置：立即命中
        if c == 0.0:
            return 0.0

        # 弹速恰好等于目标速度：退化为线性方程 b*t + c = 0
        if a == 0.0:
            if b < 0.0:
                return -c / b
            return None

        disc = b * b - 4.0 * a * c
        scale = b * b + abs(4.0 * a * c)
        tol = _DISC_TOL * scale
        if disc < 0.0:
            # 真实判别式为 0 时可能因舍入微微为负
            if disc >= -tol:
                disc = 0.0
            else:
                return None

        if disc == 0.0:
            t = -b / (2.0 * a)
            return t if t >= 0.0 else None

        sq = math.sqrt(disc)
        # 稳定求根（q 法，避免 -b 与 sqrt(disc) 相近时的相消误差）
        q = -0.5 * (b + math.copysign(sq, b))
        roots = [q / a]
        if q != 0.0:
            roots.append(c / q)

        eps = _ROOT_TOL * max(1.0, math.sqrt(c))
        best = None
        for t in roots:
            if t < 0.0:
                if t >= -eps:
                    t = 0.0  # 真实根为 0，舍入成微小负数
                else:
                    continue
            if best is None or t < best:
                best = t
        return best

    def _lead_at(self, tpv, v, t):
        """返回 t 时刻的提前点（float tuple）。"""
        return tuple(tpv[i] + v[i] * t for i in range(len(tpv)))

    def time_to_hit(self, p, tp, tv):
        """最早命中时间（float）；无解返回 None。"""
        r, v, _ = self._unpack(p, tp, tv)
        return self._hit_time(r, v)

    def lead(self, p, tp, tv):
        """提前点（与输入同维的 tuple[float]）；无解返回 None。"""
        r, v, tvp = self._unpack(p, tp, tv)
        t = self._hit_time(r, v)
        if t is None:
            return None
        return self._lead_at(tvp, v, t)

    # ------------------------------------------------------------------
    # 迭代解（单侧牛顿法，严格单调收敛）
    # ------------------------------------------------------------------
    def iterative(self, p, tp, tv, tol=1e-14, max_iter=100):
        """迭代法求提前量。

        返回 ``(time, lead_point, history)``：

        - ``time``：命中时间；无解返回 ``None``；
        - ``lead_point``：提前点 tuple；
        - ``history``：每次迭代的时间序列，严格单调（凹问题递减、
          凸问题递增），收敛到解析解。
        """
        r, v, tvp = self._unpack(p, tp, tv)
        a, b, c = self._coeffs(r, v)

        if c == 0.0:
            return 0.0, tuple(tvp), [0.0]

        # 先用判别式判定可解性（迭代本身不使用解析根）
        if a == 0.0:
            if b >= 0.0:
                return None
            # 线性方程：牛顿法一步到位
            t = -c / b
            return t, self._lead_at(tvp, v, t), [0.0, t]

        if self._hit_time(r, v) is None:
            return None

        if a < 0.0:
            # 凹函数：取正根右侧的起点，牛顿序列单调递减
            k = -a
            # hi = max(0, b)/k + sqrt(c/k)，可证 F(hi) <= 0 且 hi > t*
            t = max(0.0, b) / k + math.sqrt(c / k)
            decreasing = True
        else:
            # 凸函数：t0 = 0 位于最小根左侧（可解时必有 b < 0），
            # 牛顿序列单调递增
            t = 0.0
            decreasing = False

        history = [t]
        for _ in range(max_iter):
            fp = 2.0 * a * t + b
            if fp == 0.0:
                break
            f = a * t * t + b * t + c
            nt = t - f / fp
            # 单调保护：舍入导致反向或越过根时停止，不采纳越界步
            if decreasing:
                if nt >= t:
                    break
            else:
                if nt <= t:
                    break
            history.append(nt)
            prev, t = t, nt
            if abs(t - prev) <= tol * max(1.0, abs(t)):
                break

        return t, self._lead_at(tvp, v, t), history

    # ------------------------------------------------------------------
    # 多目标排序
    # ------------------------------------------------------------------
    def rank(self, p, targets):
        """对多目标按命中时间从早到晚排序。

        ``targets`` 为 ``[(tp, tv), ...]``。追不上的目标（无解）跳过。
        返回 list[dict]，每项含 ``index``（原下标）、``time``、``lead``、
        ``target``；命中时间相同保持原顺序（稳定排序）。不修改入参。
        """
        if not isinstance(targets, (tuple, list)):
            raise ValueError("targets 必须是 (tp, tv) 元组的列表")
        results = []
        for index, item in enumerate(targets):
            if not isinstance(item, (tuple, list)) or len(item) != 2:
                raise ValueError(f"targets[{index}] 必须是 (tp, tv) 二元组")
            tp, tv = item
            r, v, tvp = self._unpack(p, tp, tv)
            t = self._hit_time(r, v)
            if t is None:
                continue
            results.append({
                "index": index,
                "time": t,
                "lead": self._lead_at(tvp, v, t),
                "target": (tp, tv),
            })
        results.sort(key=lambda d: (d["time"], d["index"]))
        return results
