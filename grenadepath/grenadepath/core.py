"""grenadepath 核心 API（初始未实现，仅标准库）。"""


class GrenadePath:
    def __init__(self, restitution, friction):
        """构造"""
        raise NotImplementedError

    def simulate(self, p, v, floor, steps):
        """模拟"""
        raise NotImplementedError

    def bounces(self):
        """反弹次数"""
        raise NotImplementedError
