"""
app.core —— 跨层基础设施层
============================

职责边界（Day 16 新增）：
    errors.py          项目级异常树（AgentError 家族）
    retry.py           tenacity 指数退避装饰器 + 异常映射
    circuit_breaker.py 熔断器（基于连续失败次数，OPEN/HALF_OPEN/CLOSED 三态）
    concurrency.py     全局 task 并发信号量

原则：
    - core 层不依赖 agents / api / mcp，任何地方都能 import
    - 异常语义与具体技术栈解耦（不写 tenacity 的 RetryError，写业务含义的 LLMTimeout）
"""
