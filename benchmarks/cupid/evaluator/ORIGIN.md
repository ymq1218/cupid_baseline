# CUPID 评测来源

基于 [kixlab/CUPID 的 a8560ca](https://github.com/kixlab/CUPID/tree/a8560cab293ae98be4fe260689d58bddf96b51ef)，MIT 许可见本目录 LICENSE。复用了本机已有的 CUPID 导入适配。

- preference_decomposer.py、preference_matcher.py、response_judger.py 和 result.py 对应上游 synthesis/modules、evaluation/modules 和 evaluation/pipeline。使用包内相对导入。保留上游解析工具和五份 YAML 模板。
- generation.py 对接本项目的模型客户端，检查清单非空、匹配项索引、标签与评分范围。使用通用 LLM 匹配提示，同一个 Gemini 模型承担评估。未使用微调版 PrefMatcher。
- 上级 tasks.py 将 MemoryOS 检索结果按会话与轮次顺序放入 interaction_log。偏好推断与回答生成分别调用。评分阶段按照官方流程分解偏好，双向匹配清单，并评估回答的对齐程度。输入来自内存中的单题记录，使用上游的统计与计算函数汇总。
