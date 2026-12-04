"""projectilearc 核心 API（初始未实现，仅标准库）。"""


class ProjectileArc:
    def __init__(self, g, drag):
        """构造"""
        raise NotImplementedError

    def solve(self, p, v, target):
        """求解"""
        raise NotImplementedError

    def flight(self, angle, v, n):
        """飞行采样"""
        raise NotImplementedError
