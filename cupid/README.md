# A-MEM 在 CUPID 上的偏好推断

从 baseline 仓库根目录运行。默认读取仓库内的 data/cupid.jsonl，覆盖 252 位用户、756 道题。三类情境各 252 题。模型、协议和本地编码器沿用根目录的 .env，安装依赖见[项目说明](../README.md)。在线调用按网关实际用量计费。网关会收到所需的公开历史、请求和用于评分的参考偏好与清单。

~~~powershell
$py = 'D:\software\anaconda\envs\baseline-memorybank\python.exe'
& $py -X utf8 cupid/run_amem.py --workers 8
~~~

再次运行同一命令即可跨日续跑。数据、模型、检索参数、版本和样本范围决定结果目录。并发数随时可以在下次启动时调整。进程锁防止多个任务同时写入同一个输出根目录。更换输出根目录可用 `--out`。只做小规模检查可加 `--people 1`，限制本次网络请求量可加 `--budget 30`，只读模型缓存可加 `--replay`。请求遇到 429 或 503 时自动放慢，暂时失败的题留待本轮结束后重试。鉴权失败等不可恢复的接口错误会停止运行。

## 文件与进度

- `logs/A-mem-cupid-YYYY-MM-DD.log` 按启动日追加，日期采用本机年月日。日志保留各线程的题号、写入进度、请求、缓存命中、重试和分数。
- `results/cache/` 缓存模型响应，`results/vectors/` 按编码器和输入内容缓存 float32 向量。各题独立维护记忆，相同输入可复用计算结果。
- `results/A-mem-cupid-0-252-<配置摘要>/manifest.json` 在启动、每题结束和退出时记录状态、进度、错误与当前微平均。强制终止后以已落盘的逐题结果为准。
- `cases/0000/` 等目录按原数据从 0 开始的行号编号。每写完一段会话便原子替换 `vectors.npz`，其中 state 包含笔记和演化次数，vectors 是按会话排列的记忆向量。检索完成后追加当前查询向量 query、余弦相似度 cosine 和从 1 开始的会话排序 ranking。可用 numpy.load(path, allow_pickle=False) 读取。
- `memory.json` 保留排名、相似度、选中会话和实际输入上下文。`prediction.json` 保存当前请求与推断偏好。`result.json` 保存题号、用户、情境、请求、推断、参考、双向匹配理由、计数和三项分数。中断后跳过已有结果，未完成题从最近一次成功写入处恢复。
- 全部完成后才生成 `summary.json`。正式报告需同时确认 manifest.json 的 status 为 complete、completed 等于 total，且 failed 为空。

~~~powershell
$run = Get-ChildItem .\cupid\results -Directory -Filter 'A-mem-cupid-0-252-*' |
  Sort-Object LastWriteTime -Descending | Select-Object -First 1
Get-Content "$($run.FullName)\manifest.json" -Raw
& $py -X utf8 cupid/verify.py $run.FullName
~~~

离线核验脚本检查题号、预测与参考、清单匹配、向量、相似度、检索排名和分数。全量通过后生成 per_question.csv。可追加 `--reference <可比实验目录>` 对比同一批题、同一模型与网关下的已完成实验，输出 comparison.json。差值单位为百分点。请确认对照实验使用相同的评测提示与口径。

## 指标与实现

任务仅评估偏好推断。使用 [CUPID 原始提示与统计函数](../benchmarks/cupid/evaluator/ORIGIN.md)，普通 LLM 双向匹配，模型由 LLM_MODEL 指定。预测阶段仅使用历史对话和当前请求。评分阶段再读取参考。完整覆盖、部分覆盖、未覆盖各记 1、0.5、0 分。每个分组独立累计检查项，分母为零时记 0。

| 指标 | 计算方式 | 对比目标 |
|---|---|---|
| Precision | 预测清单被参考偏好覆盖的得分之和 / 预测项总数 | 提升，减少错误推断 |
| Recall | 参考清单被推断偏好覆盖的得分之和 / 参考项总数 | 持平或提升，保留有效偏好 |
| F1 | 2 × Precision × Recall / (Precision + Recall) | 提升，平衡准确性与覆盖度 |

首次运行给出绝对值。单次结果无法证明提升。全体与 consistent、contrastive、changing 分别按微平均报告。

A-MEM 代码取自本机 AgenticMemory 的 memory_layer_robust.py、memory_layer.py 和 llm_text_parsers.py，保留 [MIT 许可](amem/LICENSE)。每段会话写一条笔记，按时间顺序执行关键词提取、邻居检索和演化。最多写入 8 条，达不到原实现的 100 次演化整库重建阈值。适配层复用项目请求客户端与共享的本地 SentenceTransformer，失败时保留断点。最终按余弦相似度选出前 3 条，按会话时间顺序交给 CUPID 偏好推断提示。可用 `--top-k` 调整。

## MemoryBank 基准

从 baseline 根目录运行。首次只需建库一次，后续更换 Top-K 时只执行对应的 eval 命令。全量运行时按提示输入 YES。试跑可在每条命令末尾都加上 `--people 1`。

~~~powershell
$py = 'D:\software\anaconda\envs\baseline-memorybank\python.exe'
& $py -X utf8 cupid/run_memorybank.py --stage build --workers 8
& $py -X utf8 cupid/run_memorybank.py --stage eval --workers 8 --top-k 3
& $py -X utf8 cupid/run_memorybank.py --stage eval --workers 8 --top-k 5
~~~

- `build` 仅处理历史会话，把摘要、画像、遗忘后保留的候选和候选向量存入 `results/MemoryBank-store-<偏移>-<人数>-<摘要>/cases/<题号>/` 下的 `bank.json` 和 `index.npz`。建库与 Top-K、当前请求和参考答案无关。中断后重复相同命令即可续建。
- `eval` 要求记忆库已完整建好。首次检索把查询向量及全部候选的余弦分数保存到 `results/MemoryBank-search/`。更改 Top-K（1 至 8）时直接复用这些分数，重新选取会话并进行偏好推断与评分。未命中缓存的模型调用仍会产生费用。
- 默认的 `all` 先补齐记忆库再评测。相同实验的所有阶段应保持相同的输出根目录、样本范围、历史数据和模型配置。并发数可以调整。记忆库由多组结果共用，离线核验时需保留它和评测目录之间的相对位置。

[MemoryBank 适配脚本](run_memorybank.py) 使用 MemoryBank-SiliconFriend 的英文提示和首次检索时的遗忘机制，保留[上游许可](MemoryBank-LICENSE.txt)。每题独立建库，只读取历史对话。CUPID 没有实际时间戳，按会话顺序模拟第 1 至 8 天，第 9 天查询。每段生成摘要和用户特征，再分别汇总为跨会话摘要和用户画像。每题建库有 18 次生成，已有缓存可复用。每次成功即更新 bank.json。

每轮问答的初始记忆强度为 1，经过 t 天后的保留概率为 exp(-t/5)。使用种子 42 和历史内容摘要确定随机序列。同一会话的问答全部遗忘时，其会话摘要也退出检索。每题仅查询一次，召回后的强化不会传递到其他题。

为和 A-MEM 对齐，使用同一编码器和余弦相似度。以每段会话中保留的问答或摘要的最高相似度排序，取前 3 个不同会话，每段取最佳命中，按时间顺序排列。候选不足时仅返回现有命中。另附遗忘前生成的跨会话摘要与用户画像，不计入 Top-K。memory.json 中 documents 和 cosine 按候选文档对应，ranking 和 selected 使用从 1 开始的会话编号。

输出位于 `results/MemoryBank-cupid-0-252-k<K>-<配置摘要>/`，沿用 A-MEM 的推断、评分、分组微平均和离线核验流程。将上文核验命令的目录筛选条件按 K 值改为 `MemoryBank-cupid-0-252-k3-*` 即可。
