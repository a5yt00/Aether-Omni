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
import argparse, os, shutil, sys, time
import numpy as np, torch
import torch.distributed as dist
from tokenizers import Tokenizer, models, trainers, pre_tokenizers, decoders

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "hf_model"))
from modeling_aether_omni import AetherOmniConfig, AetherOmniForCausalLM  # noqa: E402

SPECIALS = ["<pad>", "<bos>", "<eos>", "<unk>", "<|im_start|>", "<|im_end|>"]  # ids 0..5, matches config
# ~400M total / ~170M active params: sized for ~1.2B tokens in ~25 GPU-hours on 2x T4.
MODEL = dict(vocab_size=32768, d_model=768, n_heads=12, d_head=64, d_latent_kv=256, n_layers=16,
             n_routed_experts=8, top_k=2, d_ffn=1024, max_seq_len=1024, sparse_window=256)


def new_tokenizer():
    tok = Tokenizer(models.BPE(unk_token="<unk>"))
    tok.pre_tokenizer, tok.decoder = pre_tokenizers.ByteLevel(add_prefix_space=False), decoders.ByteLevel()
    return tok


def bpe_trainer(vocab):
    return trainers.BpeTrainer(vocab_size=vocab, special_tokens=SPECIALS,
                               initial_alphabet=pre_tokenizers.ByteLevel.alphabet())


# (repo, config, share). All stream with inline "text". Primus is gated: accept terms on HF, set HF_TOKEN.
MIX = [("HuggingFaceFW/fineweb-edu", "sample-10BT", 0.55),            # educational web: the backbone
       ("HuggingFaceTB/smollm-corpus", "cosmopedia-v2", 0.10),         # synthetic textbooks, big win at small scale
       ("trendmicro-ailab/Primus-FineWeb", None, 0.15),                # cybersecurity-filtered FineWeb (2.57B tok)
       ("OpenCoder-LLM/opc-annealing-corpus", "algorithmic_corpus", 0.08),      # real code from Stack v2
       ("OpenCoder-LLM/opc-annealing-corpus", "synthetic_code_snippet", 0.07),  # clean synthetic code
       ("HuggingFaceTB/finemath", "finemath-4plus", 0.05)]             # math reasoning


def prep(a):
    from datasets import load_dataset, interleave_datasets
    os.makedirs(a.out, exist_ok=True)
    srcs = [load_dataset(r, c, split="train", streaming=True).select_columns(["text"]) for r, c, _ in MIX]
    ds = interleave_datasets(srcs, probabilities=[w for *_, w in MIX], seed=0)
    tok = new_tokenizer()
    tok.train_from_iterator((r["text"] for r, _ in zip(ds, range(300_000))), bpe_trainer(MODEL["vocab_size"]))
    tok.save(os.path.join(a.out, "tokenizer.json"))
    eos, n = tok.token_to_id("<eos>"), 0
    with open(os.path.join(a.out, "train.bin"), "wb") as f:  # uint16 is fine: vocab < 65536
        for batch in ds.iter(batch_size=2000):
            for e in tok.encode_batch(batch["text"]):
                f.write(np.array(e.ids + [eos], np.uint16).tobytes()); n += len(e.ids) + 1
            print(f"{n / 1e9:.3f}B tokens", flush=True)
            if n >= a.tokens:
                break


def encode_chat(tok, msgs, T):
    """ChatML; loss only on assistant replies (incl. <|im_end|>)."""
    ids, lab = [], []
    for m in msgs:
        head = tok.encode(f"<|im_start|>{m['role']}\n").ids
        body = tok.encode(m["content"] + "<|im_end|>\n").ids
        ids += head + body
        lab += [-100] * len(head) + (body if m["role"] == "assistant" else [-100] * len(body))
    return ids[:T], lab[:T]


def pretrain_batch(data, g, bs, T):
    ix = torch.randint(len(data) - T, (bs,), generator=g).tolist()
    x = torch.stack([torch.from_numpy(data[i:i + T].astype(np.int64)) for i in ix])
    return x, x  # model shifts labels itself


# (repo, split, share). Distilled from big OPEN teachers whose licenses allow training on outputs.
SFT_MIX = [("HuggingFaceTB/smol-smoltalk", "train", 0.60),            # general chat, built for small models
           ("nvidia/OpenMathInstruct-2", "train_1M", 0.35),           # short step-by-step math, Llama-3.1-405B
           ("trendmicro-ailab/Primus-Reasoning", "train", 0.05)]      # cyber reasoning (o1/R1), gated, 4k rows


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
    return a.tok or os.path.join(os.path.dirname(a.data or a.resume or a.init), "tokenizer.json")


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
    raw.model.gradient_checkpointing = a.mode == "pretrain"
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
        data = np.memmap(a.data, np.uint16, "r")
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


@torch.no_grad()
def chat(a):
    dev = "cuda" if torch.cuda.is_available() else "cpu"
    tok = Tokenizer.from_file(tok_path(a))
    model = build(tok)
    model.load_state_dict(torch.load(a.resume, map_location="cpu")["model"])
    model.to(dev).eval()
    im_end, msgs = tok.token_to_id("<|im_end|>"), []
    # ponytail: no KV cache, full recompute per token; fine for chat-length replies, add a cache if slow.
    while (q := input("you> ").strip()) not in ("", "exit"):
        msgs.append({"role": "user", "content": q})
        ids = encode_chat(tok, msgs, 10 ** 9)[0] + tok.encode("<|im_start|>assistant\n").ids
        x = torch.tensor([ids[-(MODEL["max_seq_len"] - a.max_new):]], device=dev)
        start = x.shape[1]
        for _ in range(a.max_new):
            with torch.autocast(dev, dtype=torch.float16, enabled=dev == "cuda"):
                logits = model(input_ids=x).logits[0, -1].float() / a.temp
            v, _ = logits.topk(40)
            nxt = torch.multinomial(torch.softmax(logits.masked_fill(logits < v[-1], -float("inf")), -1), 1)
            if nxt.item() == im_end:
                break
            x = torch.cat([x, nxt[None]], 1)
        reply = tok.decode(x[0, start:].tolist())
        print("aether>", reply)
        msgs.append({"role": "assistant", "content": reply})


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
    train(parser().parse_args(base + ["--steps", "70", "--resume", os.path.join(d, "ckpt.pt")]))
    assert torch.load(os.path.join(d, "ckpt.pt"))["step"] == 70
    print(f"selftest ok: loss {first:.2f} -> {last:.2f}, resume ok")


def parser():
    p = argparse.ArgumentParser()
    p.add_argument("mode", choices=["prep", "pretrain", "sft", "chat", "selftest"])
    p.add_argument("--data"); p.add_argument("--tok"); p.add_argument("--resume"); p.add_argument("--init")
    p.add_argument("--out", default="/kaggle/working" if os.path.isdir("/kaggle") else "out")
    p.add_argument("--tokens", type=float, default=1.2e9)
    p.add_argument("--steps", type=int, default=0)
    p.add_argument("--bs", type=int, default=8)       # per-GPU micro-batch; lower it (and raise --accum) on OOM
    p.add_argument("--T", type=int, default=1024)
    p.add_argument("--accum", type=int, default=32)   # 8*1024*32*2 GPUs = 524k tokens/step
    p.add_argument("--lr", type=float, default=None)
    p.add_argument("--hours", type=float, default=11.5)  # Kaggle kills sessions at 12h
    p.add_argument("--save_every", type=int, default=100)
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--temp", type=float, default=0.7)
    p.add_argument("--max_new", type=int, default=300)
    return p


if __name__ == "__main__":
    a = parser().parse_args()
    if a.lr is None:
        a.lr = 3e-4 if a.mode == "sft" else 1e-3
    if a.mode == "sft" and a.accum == 32:
        a.accum = 8  # 8*8*2 = 128 conversations/step
    {"prep": prep, "pretrain": train, "sft": train, "chat": chat, "selftest": lambda _: selftest()}[a.mode](a)
