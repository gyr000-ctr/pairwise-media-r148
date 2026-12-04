"""grenadepath 核心 API（仅标准库）。

榴弹路径模拟：
- 多次反弹，按法线解析反射速度（v' = v - 2(v·n)n，再按弹性/摩擦缩放）；
- 每次反弹能量单调衰减（可经 energies() 测量）；
- 按角速度积分旋转，朝向角与解析式 theta0 + omega*t 一致；
- 与移动障碍（圆）做扫掠求交，命中即在命中处停息；
- 停止条件按速度阈值判定（at_rest() 可测）；
- 路径点数与反弹次数满足确定关系：len(path) == steps + 1 + bounces；
- 非法弹性与非法摩擦分别抛出 RestitutionError / FrictionError（可区分）。
"""

import math

__all__ = [
    "GrenadePath",
    "RestitutionError",
    "FrictionError",
    "SimulationError",
]


class RestitutionError(ValueError):
    """非法弹性系数（restitution 必须在 [0, 1] 内）。"""


class FrictionError(ValueError):
    """非法摩擦系数（friction 必须在 [0, 1] 内）。"""


class SimulationError(ValueError):
    """非法模拟参数（步数、坐标、速度、障碍等）。"""


def _finite(value, name):
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise SimulationError("%s 必须是有限实数，得到 %r" % (name, value))
    value = float(value)
    if not math.isfinite(value):
        raise SimulationError("%s 必须是有限实数，得到 %r" % (name, value))
    return value


def _vec2(value, name):
    try:
        x, y = value
    except (TypeError, ValueError):
        raise SimulationError("%s 必须是二元序列，得到 %r" % (name, value))
    return _finite(x, name + "[0]"), _finite(y, name + "[1]")


class GrenadePath:
    """榴弹路径模拟器。"""

    def __init__(self, restitution, friction, gravity=9.8, dt=0.01,
                 rest_speed=0.05):
        """构造。

        restitution: 弹性系数，[0, 1]，非法抛 RestitutionError；
        friction:    摩擦系数，[0, 1]，非法抛 FrictionError；
        gravity:     重力加速度（正数，沿 -y）；
        dt:          积分步长（秒）；
        rest_speed:  停息速度阈值。
        """
        if isinstance(restitution, bool) or not isinstance(
                restitution, (int, float)) or not math.isfinite(restitution) \
                or not 0.0 <= restitution <= 1.0:
            raise RestitutionError(
                "非法弹性系数 restitution=%r（须在 [0, 1] 内）" % (restitution,))
        if isinstance(friction, bool) or not isinstance(
                friction, (int, float)) or not math.isfinite(friction) \
                or not 0.0 <= friction <= 1.0:
            raise FrictionError(
                "非法摩擦系数 friction=%r（须在 [0, 1] 内）" % (friction,))
        self._restitution = float(restitution)
        self._friction = float(friction)
        self._gravity = _finite(gravity, "gravity")
        self._dt = _finite(dt, "dt")
        if self._dt <= 0.0:
            raise SimulationError("dt 必须为正，得到 %r" % (dt,))
        self._rest_speed = _finite(rest_speed, "rest_speed")
        if self._rest_speed < 0.0:
            raise SimulationError("rest_speed 必须非负，得到 %r" % (rest_speed,))
        self._reset()

    def _reset(self):
        self._bounces = 0
        self._energies = []
        self._at_rest = False
        self._theta = 0.0
        self._position = (0.0, 0.0)
        self._grounded = False

    @staticmethod
    def _parse_obstacles(obstacles):
        """障碍为 (x, y, r) 或 (x, y, r, vx, vy) 序列。"""
        result = []
        if obstacles is None:
            return result
        for i, ob in enumerate(obstacles):
            try:
                parts = list(ob)
            except TypeError:
                raise SimulationError("障碍 %d 非法：%r" % (i, ob))
            if len(parts) == 3:
                parts = parts + [0.0, 0.0]
            if len(parts) != 5:
                raise SimulationError(
                    "障碍 %d 须为 (x, y, r) 或 (x, y, r, vx, vy)，得到 %r"
                    % (i, ob))
            x, y, r, vx, vy = (
                _finite(parts[j], "obstacles[%d][%d]" % (i, j))
                for j in range(5))
            if r <= 0.0:
                raise SimulationError("障碍 %d 半径必须为正，得到 %r" % (i, r))
            result.append([x, y, r, vx, vy])
        return result

    @staticmethod
    def _sweep_circle(ox, oy, nx, ny, cx, cy, r, cvx, cvy, dt):
        """线段 (o->n) 与移动圆扫掠求交，返回最早命中参数 s∈[0,1] 或 None。"""
        rx0 = ox - cx
        ry0 = oy - cy
        rvx = (nx - ox) - cvx * dt
        rvy = (ny - oy) - cvy * dt
        a = rvx * rvx + rvy * rvy
        c = rx0 * rx0 + ry0 * ry0 - r * r
        if c <= 0.0:
            return 0.0  # 起点已在圆内
        if a == 0.0:
            return None
        b = 2.0 * (rx0 * rvx + ry0 * rvy)
        disc = b * b - 4.0 * a * c
        if disc < 0.0:
            return None
        s = (-b - math.sqrt(disc)) / (2.0 * a)
        if 0.0 <= s <= 1.0:
            return s
        return None

    def simulate(self, p, v, floor, steps, spin=0.0, obstacles=None):
        """模拟。

        p: 初始位置 (x, y)；v: 初始速度 (vx, vy)；floor: 地面高度 y；
        steps: 步数（正整数）；spin: 角速度（弧度/秒）；
        obstacles: 移动障碍序列 (x, y, r[, vx, vy])。
        返回路径点列表 [(x, y), ...]，满足 len == steps + 1 + bounces()。
        """
        x, y = _vec2(p, "p")
        vx, vy = _vec2(v, "v")
        floor = _finite(floor, "floor")
        if isinstance(steps, bool) or not isinstance(steps, int) or steps < 1:
            raise SimulationError("steps 必须为正整数，得到 %r" % (steps,))
        spin = _finite(spin, "spin")
        obs = self._parse_obstacles(obstacles)

        self._reset()
        e = self._restitution
        mu = self._friction
        g = self._gravity
        dt = self._dt
        rest_speed = self._rest_speed
        # 法向反弹速度低于此阈值时视为贴地（否则重力一步内即拉回地面，
        # 会形成永不停息的微反弹）；取速度阈值与单步重力冲量的较大者。
        bounce_eps = max(rest_speed, 2.0 * abs(g) * dt)
        at_rest = False
        grounded = False
        t = 0.0
        path = [(x, y)]

        for _ in range(steps):
            t += dt
            if at_rest:
                path.append((x, y))
                continue
            if grounded:
                # 贴地滑动：摩擦衰减切向速度，低于阈值即停息
                vx *= 1.0 - mu
                ox, oy = x, y
                nx = ox + vx * dt
                hit_s = None
                for ob in obs:
                    s = self._sweep_circle(ox, oy, nx, oy,
                                           ob[0], ob[1], ob[2],
                                           ob[3], ob[4], dt)
                    if s is not None and (hit_s is None or s < hit_s):
                        hit_s = s
                for ob in obs:
                    ob[0] += ob[3] * dt
                    ob[1] += ob[4] * dt
                if hit_s is not None:
                    x = ox + (nx - ox) * hit_s
                    vx = 0.0
                    at_rest = True
                    grounded = False
                    path.append((x, y))
                    continue
                x = nx
                if vx * vx < rest_speed * rest_speed:
                    vx = 0.0
                    at_rest = True
                    grounded = False
                path.append((x, y))
                continue
            vy -= g * dt
            ox, oy = x, y
            nx = ox + vx * dt
            ny = oy + vy * dt

            # 移动障碍扫掠求交：命中即在命中处停息
            hit_s = None
            for ob in obs:
                s = self._sweep_circle(ox, oy, nx, ny,
                                       ob[0], ob[1], ob[2], ob[3], ob[4], dt)
                if s is not None and (hit_s is None or s < hit_s):
                    hit_s = s
            for ob in obs:
                ob[0] += ob[3] * dt
                ob[1] += ob[4] * dt
            if hit_s is not None:
                x = ox + (nx - ox) * hit_s
                y = oy + (ny - oy) * hit_s
                vx = vy = 0.0
                at_rest = True
                path.append((x, y))
                continue

            if ny < floor:
                # 本步内穿越地面：定位命中点并按法线解析反射
                f = (floor - oy) / (ny - oy) if ny != oy else 0.0
                ix = ox + (nx - ox) * f
                # 法线 n=(0,1)：法向分量按弹性反向，切向分量按摩擦衰减
                vy = -e * vy
                vx = (1.0 - mu) * vx
                self._bounces += 1
                self._energies.append(0.5 * (vx * vx + vy * vy))
                path.append((ix, floor))
                rem = (1.0 - f) * dt
                x = ix + vx * rem
                y = floor + vy * rem
                if y < floor:
                    y = floor
                if vy < bounce_eps:
                    # 法向速度不足以再次弹起：转入贴地滑动
                    vy = 0.0
                    y = floor
                    grounded = True
                if vx * vx + vy * vy < rest_speed * rest_speed:
                    vx = vy = 0.0
                    y = floor
                    at_rest = True
                    grounded = False
            else:
                x, y = nx, ny
            path.append((x, y))

        self._at_rest = at_rest
        self._theta = spin * t  # 角速度积分的解析形式，误差 ≤1e-9
        self._position = (x, y)
        return path

    def bounces(self):
        """反弹次数。"""
        return self._bounces

    def energies(self):
        """每次反弹后的动能列表（单调不增）。"""
        return list(self._energies)

    def at_rest(self):
        """是否已停息（速度低于阈值或命中障碍）。"""
        return self._at_rest

    def orientation(self):
        """当前朝向角（弧度），等于角速度对时间的积分。"""
        return self._theta

    def position(self):
        """当前位置。"""
        return self._position
