"""aoehull 核心 API（初始未实现，仅标准库）。"""


class AoeHull:
    def __init__(self, radius):
        """构造"""
        raise NotImplementedError

    def hull(self, points):
        """凸包"""
        raise NotImplementedError

    def hit(self, points, p):
        """命中"""
        raise NotImplementedError
