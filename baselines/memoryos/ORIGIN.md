# MemoryOS 来源

vendor 目录来自 [BAI-LAB/MemoryOS 的 memoryos-pypi](https://github.com/BAI-LAB/MemoryOS/tree/587ed7755c7aed179965792830ff1b5ad9a6fa92/memoryos-pypi)，按 Apache 2.0 分发，见 vendor/LICENSE。保留上游核心 Python 文件，省略示例与安装清单。

本项目修改了 vendor/memoryos.py 的构造函数以注入支持缓存和重试的模型客户端，并让并行画像分析失败时向上抛错。vendor/retriever.py 在检索线程失败时同样抛错，避免缺失记忆的样本被标为成功。适配代码在本目录 __init__.py。未修改短期迁移、主题合并、热度触发和检索排序算法。
