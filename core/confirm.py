from urllib.parse import urlsplit


def confirm_full_run(args, config, rows, out, data):
    if config["benchmark"] != "cupid" or len(rows) < 756:
        return
    url = urlsplit(config["base_url"])
    if url.username or url.password or url.query or url.fragment:
        raise SystemExit("请使用不含凭据和查询参数的网关地址。")
    if getattr(args, "stage", None) == "build":
        filename = "index.npz"
    elif config["baseline"] in ("A-mem", "RAG", "MemoryBank"):
        filename = "result.json"
    else:
        filename = "score.json"
    finished = sum(1 for _ in (out / "cases").glob(f"*/{filename}"))
    mode = "离线回放" if args.replay else "在线调用，可能产生费用"
    budget = args.budget if args.budget is not None else "不限"
    print(f"\n{config['baseline']} × CUPID 全量配置（{mode}）")
    print(f"模型 {config['model']}  协议 {config['protocol']}  网关 {config['base_url']}")
    print(f"向量模型 {config['embedding']}  并发 {args.workers}  请求上限 {budget}")
    if "top_k" in config:
        print(f"Top-K {config['top_k']}")
    print(f"数据 {data.resolve()}\n输出 {out.resolve()}")
    print(f"用户 {args.people}  总题数 {len(rows)}  已保存 {finished}  剩余 {len(rows)-finished}")
    try:
        answer = input("输入 YES 确认本次全量运行，其他输入取消 > ")
    except (EOFError, KeyboardInterrupt, OSError):
        answer = ""
    if answer.strip() != "YES":
        raise SystemExit("已取消，未启动全量任务。")
