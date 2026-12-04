"""ballisticlead 核心 API（初始未实现，仅标准库）。"""


class BallisticLead:
    def __init__(self, speed):
        """构造"""
        raise NotImplementedError

    def lead(self, p, tp, tv):
        """提前点"""
        raise NotImplementedError

    def time_to_hit(self, p, tp, tv):
        """命中时间"""
        raise NotImplementedError
