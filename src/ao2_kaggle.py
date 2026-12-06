"""
Aether-Omni-2 on Kaggle: same architecture (MLA + shared/routed MoE + MTP + local/global attention),
trained END-TO-END (no local-loss), then chat-tuned. Every stage resumes across 12h Kaggle sessions.

Kaggle (Settings -> Internet ON). Get the repo in:  !git clone <your repo url> && cd <repo>
 1. CPU notebook (no GPU quota):
      !python src/ao2_kaggle.py prep --out /kaggle/working
    -> train.bin + tokenizer.json. "Save Version", then attach that output as input to step 2.
 2. GPU T4 x2, "Save & Run All (Commit)":
      !torchrun --nproc_per_node=2 src/ao2_kaggle.py pretrain --data /kaggle/input/<prep>/train.bin
    Stops cleanly at --hours and leaves /kaggle/working/ckpt.pt. Next session: attach previous output, add
      --resume /kaggle/input/<prev>/ckpt.pt          (repeat until it prints "done")
 3. GPU T4 x2:  !torchrun --nproc_per_node=2 src/ao2_kaggle.py sft --init /kaggle/input/<pretrain>/ckpt.pt
 4. chat:       !python src/ao2_kaggle.py chat --resume /kaggle/input/<sft>/ckpt.pt
Check `tok/s` in the first log lines and set --tokens = tok/s * seconds you can afford (changeable on
--resume until 80% of the run, when LR decay starts).
"""
import argparse, glob, json, os, shutil, sys, time
os.environ.setdefault("PYTORCH_CUDA_ALLOC_CONF", "expandable_segments:True")  # T4 OOM'd with 3.6 GB fragmented
import numpy as np, torch
import torch.distributed as dist
from tokenizers import Tokenizer, models, trainers, pre_tokenizers, decoders

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "hf_model"))
from modeling_aether_omni import AetherOmniConfig, AetherOmniForCausalLM  # noqa: E402

SPECIALS = ["<pad>", "<bos>", "<eos>", "<unk>", "<|im_start|>", "<|im_end|>"]  # ids 0..5, matches config
# ~400M total / ~170M active params: sized for ~1.2B tokens in ~25 GPU-hours on 2x T4.
MODEL = dict(vocab_size=32768, d_model=768, n_heads=12, d_head=64, d_latent_kv=256, n_layers=16,
             n_routed_experts=8, moe_top_k=2, d_ffn=1024, max_seq_len=1024, sparse_window=256)


def new_tokenizer():
    tok = Tokenizer(models.BPE(unk_token="<unk>"))
    tok.pre_tokenizer, tok.decoder = pre_tokenizers.ByteLevel(add_prefix_space=False), decoders.ByteLevel()
    return tok


def bpe_trainer(vocab):
    return trainers.BpeTrainer(vocab_size=vocab, special_tokens=SPECIALS,
                               initial_alphabet=pre_tokenizers.ByteLevel.alphabet())


# Cognitive-core mix (Karpathy): spend capacity on HOW to think, not on memorized trivia; facts come from
# retrieval at inference. (repo, config, share, (score_column, min) or None). Columns verified on HF 2026-11-29.
# Teachers are OPEN models (DeepSeek-R1/V3, Mixtral, Llama3-70B, Qwen3). Gated: Primus-FineWeb (set HF_TOKEN).
NEM = "nvidia/Nemotron-Pretraining-Specialized-v1"
MIX = [  # ~35% filtered real text: language fluency
       ("HuggingFaceFW/fineweb-edu", "default", 0.17, ("int_score", 4)),    # top edu web (Llama3-70B scored)
       ("HuggingFaceTB/dclm-edu", None, 0.07, ("edu_int_score", 3)),
       ("HuggingFaceFW/finepdfs-edu", "eng_Latn", 0.06, None),              # long-form PDFs, Qwen3-235B scored
       ("trendmicro-ailab/Primus-FineWeb", None, 0.05, None),               # cyber vocabulary; facts -> retrieval
       # ~40% distilled synthetic: reasoning-dense text written by big models
       ("HuggingFaceTB/smollm-corpus", "cosmopedia-v2", 0.10, None),        # textbooks (Mixtral)
       (NEM, "Nemotron-Pretraining-Wiki-Rewrite", 0.08, None),
       (NEM, "Nemotron-Pretraining-RQA", 0.08, None),
       (NEM, "Nemotron-Pretraining-InfiniByte-Reasoning", 0.08, None),
       (NEM, "Nemotron-Pretraining-STEM-SFT", 0.06, None),
       # ~15% code
       ("OpenCoder-LLM/opc-annealing-corpus", "algorithmic_corpus", 0.05, None),
       ("OpenCoder-LLM/opc-annealing-corpus", "synthetic_code_snippet", 0.05, None),
       (NEM, "Nemotron-Pretraining-Scientific-Coding", 0.05, None),
       # ~10% math
       ("HuggingFaceTB/finemath", "finemath-4plus", 0.05, None),
       (NEM, "Nemotron-Pretraining-Math-Textbooks", 0.05, None)]


MAX_CHARS = 100_000  # cap per document: a few multi-MB PDFs would otherwise blow up encode_batch memory


def rss():
    try:
        import psutil
        return f"{psutil.Process().memory_info().rss / 1e9:.1f}GB RAM"
    except ImportError:
        return "RAM ?"


def open_source(repo, cfg, filt):
    from datasets import load_dataset
    s = load_dataset(repo, cfg, split="train", streaming=True)
    if "text" not in (s.column_names or ["text"]) and "content" in s.column_names:
        s = s.rename_column("content", "text")  # e.g. Primus-FineWeb stores its text as "content"
    if filt:  # filter BEFORE select_columns, which drops the score column
        s = s.filter(lambda r, k=filt[0], m=filt[1]: r[k] is not None and r[k] >= m)
    return s.select_columns(["text"])


def prep(a):
    """One source at a time, each up to share * tokens, into data/<NN>/. Training samples shards by size, so
    the mix comes from the budgets. Never streaming all sources at once: some (DCLM-Edu, Nemotron) have
    1-5 GB parquet row groups that are read whole; 14 open at once ran Kaggle's 30 GB out of memory."""
    import datasets
    # ride out ~10 min network drops instead of killing the session (defaults: 20 x 5s)
    datasets.config.STREAMING_READ_MAX_RETRIES, datasets.config.STREAMING_READ_RETRY_INTERVAL = 60, 10
    os.makedirs(a.out, exist_ok=True)
    deadline, tp = time.time() + a.hours * 3600, os.path.join(a.out, "tokenizer.json")
    # Each step runs in a fresh process: arrow/python never hand freed memory back to the OS, so in one
    # process RAM ratcheted to 13 GB and DCLM-Edu's 4.8 GB row group (+16 GB) then hit Kaggle's 30 GB.
    run = isolated if getattr(a, "isolate", True) else (lambda fn, *args: fn(*args))
    if not os.path.exists(tp):
        run(prep_tokenizer, tp)
    for i, (repo, cfg, share, _) in enumerate(MIX):
        sub = os.path.join(a.out, f"{i:02d}")
        if os.path.exists(os.path.join(sub, "DONE")):
            continue
        print(f"source {i}: {cfg or repo}, budget {share * a.tokens / 1e9:.2f}B tokens", flush=True)
        run(prep_source, i, sub, share * a.tokens, a.shard_tokens, deadline, tp)
        if time.time() > deadline:
            break
    if all(os.path.exists(os.path.join(a.out, f"{i:02d}", "DONE")) for i in range(len(MIX))):
        open(os.path.join(a.out, "DONE"), "w").close()
        print("prep done", flush=True)
    else:
        print("prep paused; rerun to resume", flush=True)


def isolated(fn, *args):
    import multiprocessing
    p = multiprocessing.get_context("spawn").Process(target=fn, args=args)
    p.start(); p.join()
    if p.exitcode:  # -9 = killed for memory; completed shards are already on disk
        raise RuntimeError(f"{fn.__name__}{args[:1]} exited with code {p.exitcode}")


def prep_tokenizer(tp):
    def sample():  # every source by its share, short slices, one source open at a time
        for repo, cfg, share, filt in MIX:
            print(f"tokenizer sample: {cfg or repo} ({rss()})", flush=True)
            for r, _ in zip(open_source(repo, cfg, filt), range(int(200_000 * share))):
                if r["text"]:
                    yield r["text"][:4000]
    tok = new_tokenizer()
    tok.train_from_iterator(sample(), bpe_trainer(MODEL["vocab_size"]))
    tok.save(tp)


def prep_source(i, sub, tokens, shard_tokens, deadline, tp):
    import datasets
    datasets.config.STREAMING_READ_MAX_RETRIES, datasets.config.STREAMING_READ_RETRY_INTERVAL = 60, 10
    repo, cfg, _, filt = MIX[i]
    write_shards(open_source(repo, cfg, filt), sub, tokens, shard_tokens, deadline, Tokenizer.from_file(tp))


def write_shards(ds, out, tokens, shard_tokens, deadline, tok, batch=1000):
    """Resumable: shard i is only counted once fully written; state.json holds the stream position after it."""
    os.makedirs(out, exist_ok=True)
    sp = os.path.join(out, "state.json")
    st = json.load(open(sp)) if os.path.exists(sp) else {"shards": 0, "tokens": 0, "stream": None}
    if st["stream"]:
        ds.load_state_dict(st["stream"])
    eos, texts, f, written = tok.token_to_id("<eos>"), [], None, 0

    def flush():
        nonlocal f, written
        if f is None:
            f, written = open(os.path.join(out, f"train_{st['shards']:04d}.bin.tmp"), "wb"), 0
        for e in tok.encode_batch(texts):
            f.write(np.array(e.ids + [eos], np.uint16).tobytes())  # uint16 is fine: vocab < 65536
            written += len(e.ids) + 1
        texts.clear()

    def close_shard():
        nonlocal f
        f.close(); f = None
        name = os.path.join(out, f"train_{st['shards']:04d}.bin")
        os.replace(name + ".tmp", name)
        st.update(shards=st["shards"] + 1, tokens=st["tokens"] + written, stream=ds.state_dict())
        json.dump(st, open(sp + ".tmp", "w")); os.replace(sp + ".tmp", sp)
        print(f"  shard {st['shards']} done, {st['tokens'] / 1e9:.3f}B tokens ({rss()})", flush=True)

    for row in ds:
        if not row["text"]:  # None/empty rows would crash encode_batch
            continue
        texts.append(row["text"][:MAX_CHARS])
        if len(texts) < batch:
            continue
        flush()
        if written >= shard_tokens or st["tokens"] + written >= tokens:
            close_shard()
            if st["tokens"] >= tokens or time.time() > deadline:
                break
    else:  # source ran out before its budget: keep what it has (training samples by size)
        if texts:
            flush()
        if f is not None:
            close_shard()
        print(f"  source exhausted at {st['tokens'] / 1e9:.3f}B of {tokens / 1e9:.2f}B budget", flush=True)
        st["tokens"] = max(st["tokens"], tokens)
    if f is not None:  # unfinished shard: discard, it is rewritten from state.json next run
        f.close(); os.remove(f.name)
    if st["tokens"] >= tokens:
        open(os.path.join(out, "DONE"), "w").close()


def encode_chat(tok, msgs, T):
    """ChatML; loss only on assistant replies (incl. <|im_end|>)."""
    ids, lab = [], []
    for m in msgs:
        head = tok.encode(f"<|im_start|>{m['role']}\n").ids
        body = tok.encode(m["content"] + "<|im_end|>\n").ids
        ids += head + body
        lab += [-100] * len(head) + (body if m["role"] == "assistant" else [-100] * len(body))
    return ids[:T], lab[:T]


def load_data(path):
    files = sorted(glob.glob(os.path.join(path, "**", "train_*.bin"), recursive=True)) if os.path.isdir(path) else [path]
    return [np.memmap(f, np.uint16, "r") for f in files]


def pretrain_batch(data, g, bs, T):
    sizes = torch.tensor([max(len(d) - T, 0) for d in data], dtype=torch.float)
    rows = []
    for s in torch.multinomial(sizes, bs, replacement=True, generator=g).tolist():  # shard ~ its size
        i = int(torch.randint(len(data[s]) - T, (1,), generator=g))
        rows.append(torch.from_numpy(data[s][i:i + T].astype(np.int64)))
    x = torch.stack(rows)
    return x, x  # model shifts labels itself


# (repo, split, share). Distilled from big OPEN teachers whose licenses allow training on outputs.
# Primus-Reasoning removed: its tasks are CTIBench's (CTI-MCQ/RCM/VSP/ATE), the benchmark you'd report on.
SFT_MIX = [("HuggingFaceTB/smol-smoltalk", "train", 0.65),            # general chat, built for small models
           ("nvidia/OpenMathInstruct-2", "train_1M", 0.35)]           # short step-by-step math, Llama-3.1-405B


def sft_batch(srcs, tok, g, bs, T):
    w, rows = torch.tensor([s for _, s in srcs]), []
    while len(rows) < bs:
        ds = srcs[torch.multinomial(w, 1, generator=g).item()][0]
        row = ds[int(torch.randint(len(ds), (1,), generator=g))]
        msgs = row.get("messages") or [{"role": "user", "content": row["problem"]},
                                       {"role": "assistant", "content": row["generated_solution"]}]
        ids, lab = encode_chat(tok, msgs, 10 ** 9)
        if len(ids) <= T:  # drop, don't truncate: a cut-off reasoning chain teaches the wrong ending
            rows.append((ids, lab))
    L = max(len(r[0]) for r in rows)
    return (torch.tensor([r[0] + [0] * (L - len(r[0])) for r in rows]),
            torch.tensor([r[1] + [-100] * (L - len(r[1])) for r in rows]))


def lr_at(step, total, peak):
    warm, decay = min(200, total // 10), int(total * 0.8)  # warmup-stable-decay: total can grow on resume
    if step < warm:
        return peak * (step + 1) / warm
    return peak if step < decay else peak * (total - step) / max(1, total - decay)


def build(tok):
    cfg = AetherOmniConfig(**MODEL, pad_token_id=0, bos_token_id=1, eos_token_id=2, unk_token_id=3)
    assert tok.get_vocab_size() == cfg.vocab_size
    return AetherOmniForCausalLM(cfg)


def tok_path(a):
    if a.tok:
        return a.tok
    p = a.data or a.resume or a.init  # --data may be the shard folder itself, or a single .bin file
    return os.path.join(p if os.path.isdir(p) else os.path.dirname(p), "tokenizer.json")


def train(a):
    ddp = "RANK" in os.environ
    if ddp:
        dist.init_process_group("nccl")
        rank, world = dist.get_rank(), dist.get_world_size()
        torch.cuda.set_device(int(os.environ["LOCAL_RANK"]))
    else:
        rank, world = 0, 1
    dev = "cuda" if torch.cuda.is_available() else "cpu"
    tp = tok_path(a)
    tok = Tokenizer.from_file(tp)
    raw = build(tok)
    step, ck = 0, None
    if a.resume or a.init:
        ck = torch.load(a.resume or a.init, map_location="cpu")
        raw.load_state_dict(ck["model"])
    raw.to(dev)
    raw.model.gradient_checkpointing = True  # needed on 15 GB T4s for pretrain and sft alike
    params = [p for p in raw.parameters() if p.requires_grad]
    opt = torch.optim.AdamW([{"params": [p for p in params if p.dim() >= 2], "weight_decay": 0.1},
                             {"params": [p for p in params if p.dim() < 2], "weight_decay": 0.0}],
                            lr=a.lr, betas=(0.9, 0.95), fused=dev == "cuda")
    scaler = torch.amp.GradScaler(enabled=dev == "cuda")  # T4 has no bf16 -> fp16 + scaler
    if a.resume:
        opt.load_state_dict(ck["opt"]); scaler.load_state_dict(ck["scaler"]); step = ck["step"]
    del ck
    model = torch.nn.parallel.DistributedDataParallel(raw, device_ids=[torch.cuda.current_device()]) if ddp else raw

    if a.mode == "pretrain":
        data = load_data(a.data)
        total = a.steps or int(a.tokens // (a.bs * a.T * a.accum * world))
        get = lambda g: pretrain_batch(data, g, a.bs, a.T)
    else:
        from datasets import load_dataset
        if ddp and rank:
            dist.barrier()  # rank 0 downloads first
        srcs = [(load_dataset(r, split=s), w) for r, s, w in SFT_MIX]
        if ddp and not rank:
            dist.barrier()
        total = a.steps or 1500
        get = lambda g: sft_batch(srcs, tok, g, a.bs, a.T)

    def save():
        if rank:
            return
        os.makedirs(a.out, exist_ok=True)
        p = os.path.join(a.out, "ckpt.pt")
        torch.save({"model": raw.state_dict(), "opt": opt.state_dict(),
                    "scaler": scaler.state_dict(), "step": step}, p + ".tmp")
        os.replace(p + ".tmp", p)  # never leave a half-written checkpoint
        if os.path.abspath(tp) != os.path.abspath(os.path.join(a.out, "tokenizer.json")):
            shutil.copy(tp, a.out)

    if rank == 0:
        print(f"{a.mode}: {sum(p.numel() for p in params) / 1e6:.0f}M params, step {step}/{total}, "
              f"{a.bs * a.T * a.accum * world:,} tok/step", flush=True)
    t0 = tlog = time.time()
    first = last = None
    while step < total:
        for gp in opt.param_groups:
            gp["lr"] = lr_at(step, total, a.lr)
        for micro in range(a.accum):
            g = torch.Generator().manual_seed(((a.seed * 1_000_003 + step) * a.accum + micro) * world + rank)
            x, y = (t.to(dev, non_blocking=True) for t in get(g))
            if ddp:
                model.require_backward_grad_sync = micro == a.accum - 1  # all-reduce once per step
            with torch.autocast(dev, dtype=torch.float16, enabled=dev == "cuda"):
                loss = model(input_ids=x, labels=y).loss / a.accum
            scaler.scale(loss).backward()
        scaler.unscale_(opt)
        torch.nn.utils.clip_grad_norm_(params, 1.0)
        scaler.step(opt); scaler.update(); opt.zero_grad(set_to_none=True)
        step += 1
        last = loss.item() * a.accum
        first = first if first is not None else last
        if rank == 0 and step % 10 == 0:
            dt, tlog = time.time() - tlog, time.time()
            print(f"step {step}/{total} loss {last:.3f} lr {lr_at(step, total, a.lr):.2e} "
                  f"tok/s {10 * a.bs * a.T * a.accum * world / dt:,.0f}", flush=True)
        stop = torch.tensor(int(time.time() - t0 > a.hours * 3600), device=dev)
        if ddp:
            dist.broadcast(stop, 0)  # all ranks must stop on the same step or DDP hangs
        if step % a.save_every == 0 or stop.item() or step == total:
            save()
        if stop.item():
            break
    if rank == 0:
        if step == total:
            raw.save_pretrained(os.path.join(a.out, "hf"))  # loadable with your hf_model code
            print("done", flush=True)
        else:
            print(f"time limit at step {step}/{total}: resume with --resume {a.out}/ckpt.pt", flush=True)
    if ddp:
        dist.destroy_process_group()
    return first, last


def load_hf(folder):
    """Load an exported hf/ folder. Not from_pretrained: transformers 5.x re-initializes this custom model's
    weights after loading (chat produced gibberish). Build it ourselves, then load the file strictly."""
    from safetensors.torch import load_file
    model = AetherOmniForCausalLM(AetherOmniConfig.from_pretrained(folder))
    missing, unexpected = model.load_state_dict(load_file(os.path.join(folder, "model.safetensors")), strict=False)
    # lm_head/mtp_head share tok_emb's tensor, so the file stores it once under tok_emb
    assert set(missing) <= {"lm_head.weight", "mtp_head.weight"} and not unexpected, (missing, unexpected)
    assert model.lm_head.weight.data_ptr() == model.model.tok_emb.weight.data_ptr()
    return model


def load_model(a):
    dev = "cuda" if torch.cuda.is_available() else "cpu"
    tok = Tokenizer.from_file(tok_path(a))  # a folder -> <folder>/tokenizer.json
    if os.path.isdir(a.resume):  # downloaded hf/ export: config.json + model.safetensors (+ tokenizer.json)
        model = load_hf(a.resume)
    else:
        model = build(tok)
        model.load_state_dict(torch.load(a.resume, map_location="cpu")["model"])
    return model.to(dev).eval(), tok, dev


@torch.no_grad()
def reply_to(model, tok, msgs, max_new, temp, dev):
    """temp <= 0: greedy (deterministic, for baselines); else top-40 sampling."""
    im_end, ctx = tok.token_to_id("<|im_end|>"), model.config.max_seq_len
    ids = encode_chat(tok, msgs, 10 ** 9)[0] + tok.encode("<|im_start|>assistant\n").ids
    x = torch.tensor([ids[-(ctx - max_new):]], device=dev)
    start = x.shape[1]
    cache = [dict() for _ in range(model.config.n_layers)]  # KV cache: prompt once, then one token per step
    step_in = x
    torch.backends.cuda.matmul.allow_tf32 = True  # fp32 weights + TF32 math: no per-step weight casts
    for _ in range(max_new):
        logits = model(input_ids=step_in, past_key_values=cache).logits[0, -1].float()
        if temp <= 0:
            nxt = logits.argmax().view(1)
        else:
            logits = logits / temp
            v, _ = logits.topk(40)
            nxt = torch.multinomial(torch.softmax(logits.masked_fill(logits < v[-1], -float("inf")), -1), 1)
        if nxt.item() == im_end:
            break
        x = torch.cat([x, nxt[None]], 1)
        step_in = nxt[None]  # (1, 1): only the new token goes through the model
    return tok.decode(x[0, start:].tolist())


def chat(a):
    model, tok, dev = load_model(a)
    msgs = []
    while (q := (a.prompt or input("you> ")).strip()) not in ("", "exit"):
        msgs.append({"role": "user", "content": q})
        reply = reply_to(model, tok, msgs, a.max_new, a.temp, dev)
        print("aether>", reply, flush=True)
        if a.prompt:  # one-shot mode
            return reply
        msgs.append({"role": "assistant", "content": reply})


# Fixed baseline: same 16 questions for every model. Pass = each keyword group has at least one hit
# (case-insensitive). ponytail: crude keyword check, not a benchmark; use lm-eval-harness for real scores.
EVAL = [("general", "What is the capital of France?", [["paris"]]),
        ("general", "Name the largest planet in our solar system.", [["jupiter"]]),
        ("general", "Who wrote Romeo and Juliet?", [["shakespeare"]]),
        ("general", "Explain photosynthesis in one sentence.", [["light", "sun"], ["plant", "energy", "glucose"]]),
        ("math", "What is 12 + 7?", [["19"]]),
        ("math", "What is 9 times 8?", [["72"]]),
        ("math", "A train travels 60 km in 1 hour. How far does it travel in 3 hours?", [["180"]]),
        ("math", "Solve for x: 2x + 4 = 10.", [["x = 3", "x=3", "is 3"]]),
        ("code", "Write a Python function that returns the sum of a list of numbers.", [["def "], ["return"]]),
        ("code", "What does the Python keyword 'yield' do?", [["generator"]]),
        ("code", "Write a SQL query to select all rows from a table named users.", [["select"], ["from users"]]),
        ("code", "What is the time complexity of binary search?", [["log"]]),
        ("cyber", "What is SQL injection?", [["sql"], ["input", "query", "inject"]]),
        ("cyber", "What does a firewall do?", [["traffic", "network"], ["block", "filter", "monitor", "control"]]),
        ("cyber", "What is phishing?", [["email", "message", "fake", "fraud", "trick", "deceiv"]]),
        ("cyber", "What is the difference between encryption and hashing?",
         [["decrypt", "revers", "one-way", "one way"]])]


def evaluate(a):
    model, tok, dev = load_model(a)
    rows = []
    for cat, q, groups in EVAL:
        t0 = time.time()
        ans = reply_to(model, tok, [{"role": "user", "content": q}], a.max_new, a.temp, dev)
        low, words = ans.lower(), ans.split()
        bigrams = list(zip(words, words[1:]))
        rows.append(dict(category=cat, prompt=q, answer=ans, passed=all(any(k in low for k in g) for g in groups),
                         distinct2=round(len(set(bigrams)) / max(1, len(bigrams)), 3),  # 1.0 = no repetition
                         seconds=round(time.time() - t0, 1)))
        print(f"[{'PASS' if rows[-1]['passed'] else 'fail'}] {cat:7s} {q}\n        {ans[:200]!r}", flush=True)
    name = os.path.basename(os.path.normpath(a.resume))
    cats = sorted({r["category"] for r in rows}, key=[c for c, *_ in EVAL].index)
    summary = {c: f"{sum(r['passed'] for r in rows if r['category'] == c)}/"
                  f"{sum(r['category'] == c for r in rows)}" for c in cats}
    total = f"{sum(r['passed'] for r in rows)}/{len(rows)}"
    rep = round(sum(r["distinct2"] for r in rows) / len(rows), 3)
    os.makedirs(a.out, exist_ok=True)
    report = dict(model=name, decoding="greedy" if a.temp <= 0 else f"temp {a.temp}", max_new=a.max_new,
                  total=total, by_category=summary, mean_distinct2=rep, results=rows)
    json.dump(report, open(os.path.join(a.out, f"baseline_{name}.json"), "w", encoding="utf-8"), indent=2,
              ensure_ascii=False)
    with open(os.path.join(a.out, f"baseline_{name}.md"), "w", encoding="utf-8") as f:
        f.write(f"# Baseline: {name}\n\nDecoding: {report['decoding']}, max {a.max_new} new tokens. "
                f"Keyword check per prompt (crude, not a benchmark).\n\n"
                f"**Total: {total}** | " + " | ".join(f"{c}: {s}" for c, s in summary.items()) +
                f" | mean distinct-2 (1.0 = no repetition): {rep}\n\n")
        for r in rows:
            f.write(f"### [{'PASS' if r['passed'] else 'fail'}] {r['category']}: {r['prompt']}\n\n"
                    f"> {r['answer'].strip() or '(empty)'}\n\n")
    print(f"\nTOTAL {total} | {summary} | mean distinct-2 {rep}\nwrote {a.out}/baseline_{name}.md/.json")
    return report


def selftest():
    import tempfile
    d = tempfile.mkdtemp()
    tok = new_tokenizer()
    tok.train_from_iterator(["hello world hi there user assistant"] * 50, bpe_trainer(300))
    tok.save(os.path.join(d, "tokenizer.json"))
    user = [{"role": "user", "content": "hi"}]
    ids, lab = encode_chat(tok, user + [{"role": "assistant", "content": "hello"}], 99)
    n_user = len(encode_chat(tok, user, 99)[0])
    assert lab[:n_user] == [-100] * n_user
    assert tok.decode([l for l in lab if l != -100], skip_special_tokens=False) == "hello<|im_end|>\n"
    srcs = [([{"problem": "hi", "generated_solution": "hello"}], 0.5),
            ([{"messages": [{"role": "user", "content": "hi " * 40}, {"role": "assistant", "content": "x"}]}], 0.5)]
    x, y = sft_batch(srcs, tok, torch.Generator().manual_seed(0), 4, 20)
    assert x.shape[1] <= 20 and (y != -100).any(), "math rows convert; over-long rows dropped"
    MODEL.update(vocab_size=tok.get_vocab_size(), d_model=64, n_heads=4, d_head=16, d_latent_kv=32,
                 n_layers=4, n_routed_experts=4, d_ffn=64, max_seq_len=64, sparse_window=8)
    data = os.path.join(d, "train.bin")
    np.tile(np.arange(10, 42, dtype=np.uint16), 500).tofile(data)
    base = ["pretrain", "--data", data, "--bs", "4", "--T", "64", "--accum", "1", "--lr", "3e-3", "--out", d]
    first, last = train(parser().parse_args(base + ["--steps", "60"]))
    assert last < first / 2, (first, last)
    # HF export: MoE top-k must not be saved as "top_k" (newer transformers refuse it as a sampling flag),
    # and old configs/checkpoints that say top_k must still load
    saved = json.load(open(os.path.join(d, "hf", "config.json")))
    assert saved["moe_top_k"] == 2 and saved.get("top_k") in (None, 50), saved
    assert AetherOmniConfig(top_k=3).moe_top_k == 3
    # chat loads a downloaded hf/ folder (config + safetensors + tokenizer.json) and answers one --prompt
    shutil.copy(os.path.join(d, "tokenizer.json"), os.path.join(d, "hf"))
    out_txt = chat(parser().parse_args(["chat", "--resume", os.path.join(d, "hf"), "--prompt", "hi", "--max_new", "5"]))
    assert isinstance(out_txt, str)
    from safetensors.torch import load_file  # every loaded tensor must equal the file (from_pretrained failed this)
    sd, m = load_file(os.path.join(d, "hf", "model.safetensors")), load_hf(os.path.join(d, "hf"))
    assert all(torch.equal(m.state_dict()[k], v) for k, v in sd.items())
    # KV cache: prefill 10 tokens then decode 20 one at a time == one full forward over all 30, past the
    # sliding window (8), with local (0-2) and global (3) layers and the single-token MoE path
    m.eval()
    with torch.no_grad():
        seq = torch.randint(6, m.config.vocab_size, (1, 30), generator=torch.Generator().manual_seed(0))
        full = m(input_ids=seq).logits[0]
        cache = [dict() for _ in range(m.config.n_layers)]
        inc = [m(input_ids=seq[:, :10], past_key_values=cache).logits[0]]
        inc += [m(input_ids=seq[:, t:t + 1], past_key_values=cache).logits[0] for t in range(10, 30)]
        assert torch.allclose(full, torch.cat(inc), atol=1e-4), (full - torch.cat(inc)).abs().max()
    del sd, m  # release the memory-mapped file: Windows won't let the next export overwrite it
    rep = evaluate(parser().parse_args(["eval", "--resume", os.path.join(d, "hf"), "--max_new", "3", "--temp", "0",
                                        "--out", os.path.join(d, "eval")]))
    assert len(rep["results"]) == len(EVAL) and os.path.exists(os.path.join(d, "eval", "baseline_hf.md"))
    train(parser().parse_args(base + ["--steps", "70", "--resume", os.path.join(d, "ckpt.pt")]))
    assert torch.load(os.path.join(d, "ckpt.pt"), map_location="cpu")["step"] == 70
    # prep resume: stop after the first shard (hours=0), rerun, and get every doc exactly once across shards
    from datasets import Dataset
    MODEL["vocab_size"] = tok.get_vocab_size()
    pd = os.path.join(d, "prep")
    mk = lambda: Dataset.from_dict({"text": [f"hello world {i}" for i in range(400)]}).to_iterable_dataset()
    write_shards(mk(), pd, 1e9, 200, time.time(), tok, batch=10)  # deadline already passed: stop after 1 shard
    assert json.load(open(os.path.join(pd, "state.json")))["shards"] == 1 and not os.path.exists(os.path.join(pd, "DONE"))
    write_shards(mk(), pd, 1e9, 200, time.time() + 3600, tok, batch=10)
    docs = sum(int(np.sum(np.fromfile(f, np.uint16) == tok.token_to_id("<eos>"))) for f in glob.glob(os.path.join(pd, "train_*.bin")))
    assert docs == 400 and os.path.exists(os.path.join(pd, "DONE")), docs
    assert len(load_data(pd)) > 1 and pretrain_batch(load_data(pd), torch.Generator().manual_seed(0), 2, 8)[0].shape == (2, 8)
    # full prep(): sources one at a time with budgets by share, shared tokenizer, top-level DONE
    global MIX, open_source
    saved = MIX, open_source
    fake = {"a": [f"hello world {i}" for i in range(20000)], "b": [f"hi there user {i}" for i in range(20000)]}
    MIX = [("a", None, 0.75, None), ("b", None, 0.25, None)]
    open_source = lambda repo, cfg, filt: Dataset.from_dict({"text": fake[repo]}).to_iterable_dataset()
    MODEL["vocab_size"] = 300
    try:
        out = os.path.join(d, "mix")
        prep(argparse.Namespace(out=out, tokens=40000, shard_tokens=10000, hours=1, isolate=False))
        got = [sum(len(np.fromfile(f, np.uint16)) for f in glob.glob(os.path.join(out, f"{i:02d}", "*.bin")))
               for i in range(2)]
        assert os.path.exists(os.path.join(out, "DONE")) and os.path.exists(os.path.join(out, "tokenizer.json"))
        # budgets 30k / 10k tokens; may overshoot by <1 write batch (1000 docs, ~6k tokens here)
        assert 30000 <= got[0] <= 37000 and 10000 <= got[1] <= 17000, got
        assert len(load_data(out)) == sum(len(glob.glob(os.path.join(out, f"{i:02d}", "*.bin"))) for i in range(2))
        # pretrain is launched with --data <prep folder>: the tokenizer must be found inside it
        ns = argparse.Namespace(tok=None, data=out, resume=None, init=None)
        assert tok_path(ns) == os.path.join(out, "tokenizer.json") and os.path.exists(tok_path(ns))
        first2, last2 = train(parser().parse_args(["pretrain", "--data", out, "--steps", "5", "--bs", "2", "--T", "16",
                                                   "--accum", "1", "--lr", "3e-3", "--out", os.path.join(d, "pt2")]))
        assert last2 == last2, "pretrain from a prep folder ran"  # not NaN
    finally:
        MIX, open_source = saved
    # isolated(): step runs in a spawned child; a child failure (e.g. -9 OOM kill) is surfaced, not ignored
    isolated(os.makedirs, os.path.join(d, "child_made"))
    assert os.path.isdir(os.path.join(d, "child_made"))
    try:
        isolated(sys.exit, 7)
        raise AssertionError("child failure was swallowed")
    except RuntimeError:
        pass
    print(f"selftest ok: loss {first:.2f} -> {last:.2f}, resume ok, prep resume ok")


def parser():
    p = argparse.ArgumentParser()
    p.add_argument("mode", choices=["prep", "pretrain", "sft", "chat", "eval", "selftest"])
    p.add_argument("--data"); p.add_argument("--tok"); p.add_argument("--resume"); p.add_argument("--init")
    p.add_argument("--out", default="/kaggle/working" if os.path.isdir("/kaggle") else "out")
    p.add_argument("--tokens", type=float, default=1.2e9)
    p.add_argument("--shard_tokens", type=float, default=2.5e8)  # prep: ~500 MB per shard
    p.add_argument("--steps", type=int, default=0)
    p.add_argument("--bs", type=int, default=4)       # per-GPU micro-batch (8 OOM'd on a 15 GB T4)
    p.add_argument("--T", type=int, default=1024)
    p.add_argument("--accum", type=int, default=64)   # 4*1024*64*2 GPUs = 524k tokens/step
    p.add_argument("--lr", type=float, default=None)
    p.add_argument("--hours", type=float, default=11.5)  # Kaggle kills sessions at 12h
    p.add_argument("--save_every", type=int, default=100)
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--temp", type=float, default=0.7)
    p.add_argument("--max_new", type=int, default=300)
    p.add_argument("--prompt", default=None)  # chat: answer this once and exit (no interactive input)
    return p


if __name__ == "__main__":
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")  # Windows consoles default to cp1252
    a = parser().parse_args()
    if a.lr is None:
        a.lr = 3e-4 if a.mode == "sft" else 1e-3
    if a.mode == "sft" and a.accum == 64:
        a.accum = 16  # 4*16*2 = 128 conversations/step
    if a.mode == "eval" and a.temp == 0.7:
        a.temp = 0.0  # baselines decode greedily so reruns are identical
    {"prep": prep, "pretrain": train, "sft": train, "chat": chat, "eval": evaluate,
     "selftest": lambda _: selftest()}[a.mode](a)
