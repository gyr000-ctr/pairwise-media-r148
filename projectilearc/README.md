# projectilearc

## 题面（可直接粘贴）

弹道弧（发射角求解 + 阻力修正 + 多解择优）。约束：必须解析求解发射角并支持低/高弧两个解，命中点与解析式 ≤1e-9；无解时必须返回 None（可测）；阻力修正后射程必须单调小于无阻力射程（可测）；两解射程相同时必须优先低弧（可测）；1 万次求解不超过 500 ms；非法初速与非法目标可区分报错。 工作目录为仓库内的 projectilearc/。 验收：cd projectilearc && python -m pytest tests -q。 实现只允许使用 Python 标准库。

## 运行方式

```bash
cd projectilearc && python -m pytest tests -q
```

初始 15 failed（实现前）。仅使用 Python 标准库。

## 字段

- 所属领域：游戏、图形与多媒体
- 子方向：游戏开发
- 任务类型：Bugfix
- 语言/框架：Python 3, pytest
- 环境可复现等级：无外部依赖
