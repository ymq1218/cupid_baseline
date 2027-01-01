# CUPID 基线实验

[A-MEM × CUPID 全量偏好评测](cupid/README.md) 使用独立入口，支持逐题保存、向量缓存和断点续跑。

以下为 MemoryOS × CUPID 的运行说明。记忆整理、偏好推断、回答生成和评分均使用 `gemini-3-flash-preview`。向量编码在本机使用 `all-MiniLM-L6-v2`。默认只跑首位用户的三个条件。

## 本机运行

从 baseline 目录打开 PowerShell。本机已配置 .env 和 CUPID 数据路径，沿用装有 FAISS 和 Sentence Transformers 的 Python 3.11 环境。

~~~powershell
$py = 'D:\software\anaconda\envs\baseline-memorybank\python.exe'
& $py -X utf8 run.py --benchmark cupid --baseline memoryos --people 1 --workers 3 --budget 260
~~~

- 当天重跑相同命令会自动跳过已经完成的样本。跨日续跑时追加 `--resume`，选择最近一次配置和数据均匹配的实验。也可以用 `--date 2026-12-22` 指定原日期。这两个选项互斥。
- `--replay` 只使用本地文件，缺失模型缓存会报错。复查最近一次同配置运行可用 `& $py -X utf8 run.py --people 1 --resume --replay`。
- `--people` 表示用户数，`--offset` 是按首次出现顺序跳过的用户数。全量为 `--people 252`，共 756 条。可用 `--offset 1 --people 1` 单独跑第二位用户。
- `--workers` 控制样本并发数，默认 1。MemoryOS 在达到热度阈值时会并行处理画像和知识。相同日期、模型和方法目录使用进程锁，避免并发写入。
- `--budget` 限制本次启动的模型网络请求总数，包含重试，默认不限。达到预算会保存已有进度并返回非零退出码。模型调用按实际使用计费，建议分批执行。
- 想独立重复实验时换用新的 `--out` 根目录。更换网关、协议、嵌入模型或数据会自动分开实验。修改算法或提示时请增加 run.py 中的配置版本号或更换输出根目录。

## 文件和恢复方式

~~~text
results/cupid/gemini-3-flash-preview_memoryos_YYYY-MM-DD/
  cache/                           单次模型调用的校验后回复和用量
  offset0_people1_<配置摘要>/
    manifest.json                  参数、样本行号、完成状态、请求计数
    run.log                        追加式日志，含时间、线程、调用阶段和重试
    cases/0491/memory.json         本题检索结果及短期记忆
    cases/0491/prediction.json     当前问题、预测偏好和生成回答
    cases/0491/score.json          参考、双向检查项匹配和生成评分
    summary.json                   汇总及三种条件分组指标
~~~

每个 JSON 文件先写临时文件，再原子替换。重启时先检查逐题评分、预测和记忆文件。若在写入记忆阶段中断，则从第一轮按顺序重建该题的临时记忆库，通过请求内容缓存复用已经成功的模型回复。只有全部样本评分完成才生成汇总。报告结果时检查 manifest 中的 status 为 complete。进程被强制终止时，本次请求计数可能尚未刷新，可查 run.log。

## 评测口径

- 使用 [CUPID](https://github.com/kixlab/CUPID) 的 consistent、contrastive 和 changing 三种情境，每位用户各一题。预测阶段只提供当前请求和八段历史的 role、content。每题独立创建 MemoryOS 实例，各情境不共享记忆状态。
- 使用 [MemoryOS](https://github.com/BAI-LAB/MemoryOS) 的 add_memory 与 retrieve_context。每对问答写入一页。最后一条用户反馈单独写入，无回答处标注缺失，防止上游迁移时丢弃。用相对会话序号和轮次生成从 2000-01-01 开始的占位时间。默认短期容量 10、检索队列容量 7、主题合并阈值 0.6、热度阈值 5。
- 将短期对话、检索页、画像和检索知识交给 CUPID 的两份任务提示，独立推断偏好和生成回答。这样避免 MemoryOS 示例回答提示的 30 词限制。任务适配与模型替换会影响结果。
- 预测落盘后再读取参考。使用 CUPID 的偏好分解、双向匹配和回答评审模板。完整、部分和未覆盖分别记 1、0.5 和 0。按检查项累计计算微平均 Precision、Recall、F1，生成分取 1 至 10 分的算术平均。评测使用同一 Gemini 模型，和使用 GPT 裁判或专用 PrefMatcher 的结果应分开报告。
- 代码来源、许可及修改见 [MemoryOS 说明](baselines/memoryos/ORIGIN.md) 和 [CUPID 说明](benchmarks/cupid/evaluator/ORIGIN.md)。

## 新环境配置

Python 推荐 3.11。在新克隆的目录执行下列命令，已有 .env 时请保留该文件。

~~~powershell
python -m pip install -r requirements.txt
if (-not (Test-Path .env)) { Copy-Item .env.example .env }
python -X utf8 -m unittest discover -s tests -v
~~~

在 .env 填入 LLM_API_KEY。可用进程变量 CUPID_API_KEY 临时覆盖。默认网关为 https://api.agicto.cn/v1，LLM_PROTOCOL=messages 使用 /messages。OpenAI 兼容网关可设为 chat。网关会接收选中样本的历史、当前请求和评分阶段的参考内容。首次使用嵌入模型时需要下载权重，已有本地缓存可设置 HF_HUB_OFFLINE=1。数据路径 CUPID_DATA 相对项目根目录解析，命令行 `--data` 可直接指定 JSONL。

仓库已包含完整的 CUPID 测试集 `data/cupid.jsonl`，共 756 条样本。克隆后默认可直接读取，无需额外下载或安装 DuckDB。数据来源、版本、许可和校验值见 [数据说明](data/README.md)。

如需重新下载并转换，使用 [Kim 等人的 CUPID 测试集](https://huggingface.co/datasets/kixlab/CUPID)（CC BY 4.0）。转换脚本会校验固定版本的 SHA-256。

~~~powershell
python -m pip install duckdb
New-Item -ItemType Directory -Force data
curl.exe -fsSL 'https://huggingface.co/datasets/kixlab/CUPID/resolve/f6e5fdae9b31f2b400d6ceb281a6a6760cc00309/test.parquet' -o data/test.parquet
python benchmarks/cupid/prepare.py data/test.parquet data/cupid.jsonl
~~~

## 扩展实验

- `benchmarks/<名称>/` 实现 sample、inputs、predict、score、summarize，负责数据、任务提示和指标。
- `baselines/<名称>/` 实现 prepare 和 retrieve，负责记忆构建与检索。当前 CUPID 渲染器读取 recent、recalled 两组对话页，以及可选的 profile、user_knowledge 和 assistant_knowledge。
- 在 run.py 的 BENCHMARKS 或 BASELINES 字典注册模块路径。共用模型请求、缓存与存储逻辑位于 core/client.py。默认输出按 benchmark 分目录。
- Git 跟踪 CUPID 测试集和数据说明，忽略本机 .env、其他临时数据及 results。自定义输出目录建议放在 results 下，避免提交模型回复。
