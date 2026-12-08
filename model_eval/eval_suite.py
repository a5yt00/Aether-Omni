"""Comprehensive quality, capability, and efficiency evaluation suite:
Aether-Omni-2 (394M PyTorch + GGUF F16/Q4_K_M) + local cached references
(SmolLM2-360M / Qwen2.5-0.5B if cached, plus Llama-3.2-1B-Instruct 4-bit).

Usage:
    python model_eval/eval_suite.py
"""

import ast
import gc
import json
import math
import os
import re
import socket
import subprocess
import sys
import time
import urllib.request
from typing import Dict, List, Optional

import torch
import torch.nn.functional as F
from tokenizers import Tokenizer
from transformers import AutoModelForCausalLM, AutoTokenizer

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
sys.path.insert(0, os.path.join(ROOT, "hf_model"))
sys.path.insert(0, os.path.join(ROOT, "src"))
sys.path.insert(0, HERE)

import ao2_kaggle  # noqa: E402
from tasks import (  # noqa: E402
    BPB_TEXTS,
    CODING_TASKS,
    CYBER_TASKS,
    GENERAL_TASKS,
    INSTRUCTION_TASKS,
    MATH_TASKS,
)

AETHER_DIR = os.path.join(ROOT, "models", "aether-sft")
LLAMA_SERVER = os.path.join(ROOT, "tools", "llama.cpp", "llama-server.exe")
AETHER_SYSTEM_PROMPT = (
    "You are Aether, a small, helpful AI assistant. You answer questions about "
    "technology, cybersecurity, programming and science clearly and briefly."
)


def clear_cuda():
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()
        torch.cuda.reset_peak_memory_stats()


# ──────────────────────────────────────────────────────────────
# SCORING HELPERS
# ──────────────────────────────────────────────────────────────
def extract_python_code(text: str) -> str:
    m = re.search(r"```(?:python)?\s*\n(.*?)```", text, flags=re.DOTALL | re.IGNORECASE)
    if m:
        return m.group(1).strip()
    lines = text.splitlines()
    for i, ln in enumerate(lines):
        if ln.lstrip().startswith(("def ", "import ", "from ", "class ")):
            return "\n".join(lines[i:]).strip()
    return text.strip()


def run_python_tests(code: str, tests: str):
    safe_builtins = {
        "abs": abs, "all": all, "any": any, "bin": bin, "bool": bool,
        "chr": chr, "dict": dict, "divmod": divmod, "enumerate": enumerate,
        "filter": filter, "float": float, "format": format, "hash": hash,
        "hex": hex, "id": id, "int": int, "isinstance": isinstance,
        "iter": iter, "len": len, "list": list, "map": map, "max": max,
        "min": min, "next": next, "oct": oct, "ord": ord, "pow": pow,
        "range": range, "repr": repr, "reversed": reversed, "round": round,
        "set": set, "slice": slice, "sorted": sorted, "str": str, "sum": sum,
        "tuple": tuple, "type": type, "zip": zip,
        "AssertionError": AssertionError, "ValueError": ValueError,
        "TypeError": TypeError, "IndexError": IndexError, "KeyError": KeyError,
    }
    env = {"__builtins__": safe_builtins, "math": math}
    try:
        ast.parse(code)
    except SyntaxError as e:
        return False, f"SyntaxError: {e}"
    try:
        exec(code, env)
        exec(tests, env)
        return True, None
    except Exception as e:
        return False, f"{type(e).__name__}: {e}"


def extract_number(text: str):
    boxed = re.findall(r"\\boxed\{([^}]*)\}", text)
    if boxed:
        nums = re.findall(r"-?\d+(?:\.\d+)?", boxed[-1].replace(",", ""))
        if nums:
            return float(nums[-1])
    m = re.findall(r"(?:answer is|=)\s*\$?(-?\d+(?:\.\d+)?)", text.replace(",", ""), flags=re.IGNORECASE)
    if m:
        return float(m[-1])
    nums = re.findall(r"-?\d+(?:\.\d+)?", text.replace(",", ""))
    return float(nums[-1]) if nums else None


def check_instruction(text: str, check_kind: str):
    s = text.strip()
    if check_kind == "json":
        try:
            obj = json.loads(s)
            ok = isinstance(obj, dict) and obj.get("language") == "Python" and obj.get("year") == 1991 and len(obj) == 2
            return ok, None if ok else f"Unexpected JSON: {obj}"
        except Exception as e:
            return False, f"Invalid JSON ({e})"
    elif check_kind == "bullets3":
        lines = [ln.strip() for ln in s.splitlines() if ln.strip()]
        ok = len(lines) == 3 and all(ln.startswith("- ") for ln in lines)
        return ok, None if ok else f"Got {len(lines)} lines"
    elif check_kind == "oneword_yes":
        ok = s.lower().rstrip(".") == "yes"
        return ok, None if ok else f"Expected 'Yes', got {s!r}"
    elif check_kind == "sql_all_users":
        low = re.sub(r"\s+", " ", s.replace("`", "").replace(";", "").lower()).strip()
        low = low.removeprefix("sql").strip()
        ok = ("select *" in low and "from users" in low and "where" not in low)
        return ok, None if ok else f"SQL check failed: {s!r}"
    elif check_kind == "csv_1_5":
        cleaned = re.sub(r"\s+", "", s)
        ok = cleaned == "1,2,3,4,5"
        return ok, None if ok else f"Got {s!r}"
    elif check_kind == "upper_hello":
        ok = s == s.upper() and "HELLO" in s and "WORLD" in s and len(s.splitlines()) == 1
        return ok, None if ok else f"Got {s!r}"
    return False, "unknown check"


def distinct_n(text: str, n: int = 2) -> float:
    words = text.split()
    if len(words) < n:
        return 1.0
    grams = [tuple(words[i : i + n]) for i in range(len(words) - n + 1)]
    return len(set(grams)) / len(grams)


# ──────────────────────────────────────────────────────────────
# MODEL ADAPTERS
# ──────────────────────────────────────────────────────────────
class AetherRunner:
    def __init__(self, device="cuda", system_prompt: Optional[str] = None):
        label = " +SysPrompt" if system_prompt else ""
        self.name = f"Aether-Omni-2 394M (PyTorch{label})"
        self.short = f"Aether-2 394M{label}"
        self.device = device
        self.system_prompt = system_prompt
        self.tok = Tokenizer.from_file(os.path.join(AETHER_DIR, "tokenizer.json"))
        self.model = ao2_kaggle.load_hf(AETHER_DIR).to(device).eval()
        self.total_params = sum(p.numel() for p in {id(p): p for p in self.model.parameters()}.values())
        cfg = self.model.config
        inactive_experts = (cfg.n_routed_experts - cfg.moe_top_k) * cfg.n_layers * (3 * cfg.d_model * cfg.d_ffn)
        self.active_params = self.total_params - inactive_experts

    @torch.no_grad()
    def generate(self, prompt: str, max_new: int = 200):
        msgs = []
        if self.system_prompt:
            msgs.append({"role": "system", "content": self.system_prompt})
        msgs.append({"role": "user", "content": prompt})
        t0 = time.perf_counter()
        ans = ao2_kaggle.reply_to(self.model, self.tok, msgs, max_new, 0.0, self.device)
        torch.cuda.synchronize()
        dt = time.perf_counter() - t0
        n_toks = len(self.tok.encode(ans).ids)
        return ans, n_toks, dt

    @torch.no_grad()
    def measure_ttft(self, prompt_len: int = 128) -> float:
        x = torch.randint(6, 30000, (1, prompt_len), device=self.device)
        cache = [dict() for _ in range(self.model.config.n_layers)]
        _ = self.model(input_ids=x, past_key_values=cache)
        torch.cuda.synchronize()
        cache = [dict() for _ in range(self.model.config.n_layers)]
        t0 = time.perf_counter()
        _ = self.model(input_ids=x, past_key_values=cache)
        torch.cuda.synchronize()
        return round((time.perf_counter() - t0) * 1000.0, 2)

    @torch.no_grad()
    def compute_bpb(self, texts: List[str]) -> float:
        total_nats = 0.0
        total_bytes = 0
        for txt in texts:
            ids = self.tok.encode(txt).ids
            if len(ids) < 2:
                continue
            x = torch.tensor([ids], device=self.device)
            logits = self.model(input_ids=x).logits[0, :-1].float()
            targets = x[0, 1:]
            total_nats += F.cross_entropy(logits, targets, reduction="sum").item()
            total_bytes += len(txt.encode("utf-8"))
        return total_nats / (total_bytes * math.log(2.0))

    @torch.no_grad()
    def analyze_architecture(self, texts: List[str]) -> Dict:
        cfg = self.model.config
        layer_counts = [torch.zeros(cfg.n_routed_experts) for _ in range(cfg.n_layers)]
        hooks = []

        def make_hook(li):
            def fn(_mod, _inp, out):
                _, topk_i = torch.topk(out, k=cfg.moe_top_k, dim=-1)
                bc = torch.bincount(topk_i.reshape(-1).cpu(), minlength=cfg.n_routed_experts).float()
                layer_counts[li] += bc
            return fn

        for li, blk in enumerate(self.model.model.blocks):
            hooks.append(blk.moe.router.register_forward_hook(make_hook(li)))

        total_t1_nll, total_t2_nll, total_t1_toks, total_t2_toks = 0.0, 0.0, 0, 0
        t1_hits, t2_hits, mtp_draft_matches = 0, 0, 0
        for txt in texts:
            ids = self.tok.encode(txt).ids
            if len(ids) < 4:
                continue
            x = torch.tensor([ids], device=self.device)
            hidden = self.model.model(input_ids=x)
            l1 = self.model.lm_head(hidden)[0].float()
            l2 = self.model.mtp_head(F.gelu(self.model.mtp_proj(hidden)))[0].float()

            t1 = x[0, 1:]
            t2 = x[0, 2:]
            total_t1_nll += F.cross_entropy(l1[:-1], t1, reduction="sum").item()
            total_t2_nll += F.cross_entropy(l2[:-2], t2, reduction="sum").item()
            total_t1_toks += len(t1)
            total_t2_toks += len(t2)

            p1 = l1[:-1].argmax(-1)
            p2 = l2[:-2].argmax(-1)
            t1_hits += (p1 == t1).sum().item()
            t2_hits += (p2 == t2).sum().item()
            mtp_draft_matches += (p2 == p1[1:]).sum().item()

        for h in hooks:
            h.remove()

        # Verify incremental KV cache matches full forward pass across sliding window boundary (T=300 > 256)
        seq = torch.randint(6, cfg.vocab_size, (1, 300), device=self.device, generator=torch.Generator(device=self.device).manual_seed(0))
        full_logits = self.model(input_ids=seq).logits[0]
        cache = [dict() for _ in range(cfg.n_layers)]
        inc = [self.model(input_ids=seq[:, :200], past_key_values=cache).logits[0]]
        for t in range(200, 300):
            inc.append(self.model(input_ids=seq[:, t : t + 1], past_key_values=cache).logits[0])
        kv_max_diff = (full_logits - torch.cat(inc, dim=0)).abs().max().item()

        entropies = []
        max_ent = math.log2(cfg.n_routed_experts)
        min_util = 1.0
        for c in layer_counts:
            p = c / c.sum().clamp(min=1.0)
            ent = -sum(float(pi) * math.log2(float(pi)) for pi in p if pi > 0)
            entropies.append(round(ent, 3))
            min_util = min(min_util, float(p.min()))

        mha_kv_bytes = 2 * cfg.n_layers * cfg.n_heads * cfg.d_head * 2
        mla_latent_bytes = cfg.n_layers * cfg.d_latent_kv * 2
        cached_kv_bytes = 2 * cfg.n_layers * cfg.n_heads * cfg.d_head * 2

        return {
            "total_params": self.total_params,
            "active_params": self.active_params,
            "moe_mean_entropy_bits": round(sum(entropies) / len(entropies), 3),
            "moe_max_entropy_bits": round(max_ent, 3),
            "moe_min_expert_share": round(min_util, 4),
            "moe_layer_entropies": entropies,
            "t1_ppl": round(math.exp(total_t1_nll / total_t1_toks), 2),
            "t2_ppl": round(math.exp(total_t2_nll / total_t2_toks), 2),
            "t1_top1_acc": round(t1_hits / total_t1_toks, 4),
            "t2_top1_acc": round(t2_hits / total_t2_toks, 4),
            "mtp_lm_agreement": round(mtp_draft_matches / total_t2_toks, 4),
            "kv_cache_max_diff_300tok": round(kv_max_diff, 6),
            "mha_kv_bytes_per_tok": mha_kv_bytes,
            "mla_latent_bytes_per_tok": mla_latent_bytes,
            "mla_kv_savings_pct": round((1.0 - mla_latent_bytes / mha_kv_bytes) * 100.0, 1),
            "runtime_cached_kv_bytes_per_tok": cached_kv_bytes,
        }


class LlamaCppRunner:
    """Runs Aether GGUF exports via tools/llama.cpp/llama-server.exe."""

    def __init__(self, gguf_path: str, short: str, total_params: int = 394_000_000, active_params: int = 170_000_000):
        self.name = f"{short} ({os.path.basename(gguf_path)})"
        self.short = short
        self.gguf_path = gguf_path
        self.total_params = total_params
        self.active_params = active_params

        s = socket.socket()
        s.bind(("127.0.0.1", 0))
        self.port = s.getsockname()[1]
        s.close()

        self.proc = subprocess.Popen(
            [
                LLAMA_SERVER,
                "-m", gguf_path,
                "--host", "127.0.0.1",
                "--port", str(self.port),
                "-c", "1024",
                "-ngl", "99",
            ],
            stdout=subprocess.DEVNULL,
            stderr=subprocess.DEVNULL,
        )
        deadline = time.time() + 30
        while time.time() < deadline:
            try:
                with urllib.request.urlopen(f"http://127.0.0.1:{self.port}/health", timeout=1) as r:
                    if r.status == 200:
                        break
            except Exception:
                time.sleep(0.25)
        else:
            self.close()
            raise RuntimeError("llama-server failed to start")

    def generate(self, prompt: str, max_new: int = 200):
        chat_prompt = f"<|im_start|>user\n{prompt}<|im_end|>\n<|im_start|>assistant\n"
        payload = json.dumps({
            "prompt": chat_prompt,
            "n_predict": max_new,
            "temperature": 0.0,
            "top_k": 1,
            "repeat_penalty": 1.0,
            "stop": ["<|im_end|>"],
        }).encode("utf-8")
        req = urllib.request.Request(
            f"http://127.0.0.1:{self.port}/completion",
            data=payload,
            headers={"Content-Type": "application/json"},
        )
        t0 = time.perf_counter()
        with urllib.request.urlopen(req, timeout=60) as resp:
            data = json.loads(resp.read().decode("utf-8"))
        dt = time.perf_counter() - t0
        ans = data.get("content", "")
        timings = data.get("timings", {})
        n_toks = timings.get("predicted_n") or len(ans.split())
        pred_ms = timings.get("predicted_ms")
        gen_dt = (pred_ms / 1000.0) if pred_ms else dt
        return ans, int(n_toks), gen_dt

    def measure_ttft(self, prompt_len: int = 128) -> Optional[float]:
        return None

    def compute_bpb(self, texts: List[str]) -> Optional[float]:
        return None

    def close(self):
        if self.proc.poll() is None:
            self.proc.terminate()
            try:
                self.proc.wait(timeout=5)
            except subprocess.TimeoutExpired:
                self.proc.kill()


class HFRunner:
    def __init__(self, repo_id: str, short: str, device="cuda"):
        self.name = repo_id
        self.short = short
        self.device = device
        self.tok = AutoTokenizer.from_pretrained(repo_id, local_files_only=True)
        self.model = AutoModelForCausalLM.from_pretrained(
            repo_id, local_files_only=True, device_map="auto"
        ).eval()
        if hasattr(self.model, "generation_config") and self.model.generation_config is not None:
            self.model.generation_config.max_length = None
            self.model.generation_config.temperature = None
            self.model.generation_config.top_p = None
            self.model.generation_config.top_k = None
        # Count logical parameters (for 4-bit bnb, look at config/weights if packed)
        n_p = 0
        for p in self.model.parameters():
            if hasattr(p, "quant_state") and p.quant_state is not None:
                n_p += int(p.quant_state.shape.numel())
            else:
                n_p += p.numel()
        self.total_params = n_p
        self.active_params = n_p

    @torch.no_grad()
    def generate(self, prompt: str, max_new: int = 200):
        msgs = [{"role": "user", "content": prompt}]
        text = self.tok.apply_chat_template(msgs, tokenize=False, add_generation_prompt=True)
        inp = self.tok(text, return_tensors="pt").to(self.device)
        t0 = time.perf_counter()
        out = self.model.generate(
            **inp,
            max_new_tokens=max_new,
            do_sample=False,
            pad_token_id=self.tok.eos_token_id,
        )
        torch.cuda.synchronize()
        dt = time.perf_counter() - t0
        gen_ids = out[0, inp["input_ids"].shape[1] :]
        ans = self.tok.decode(gen_ids, skip_special_tokens=True)
        return ans, int(gen_ids.shape[0]), dt

    @torch.no_grad()
    def measure_ttft(self, prompt_len: int = 128) -> float:
        x = torch.randint(10, min(10000, self.tok.vocab_size), (1, prompt_len), device=self.device)
        _ = self.model(input_ids=x, use_cache=True)
        torch.cuda.synchronize()
        t0 = time.perf_counter()
        _ = self.model(input_ids=x, use_cache=True)
        torch.cuda.synchronize()
        return round((time.perf_counter() - t0) * 1000.0, 2)

    @torch.no_grad()
    def compute_bpb(self, texts: List[str]) -> float:
        total_nats = 0.0
        total_bytes = 0
        for txt in texts:
            ids = self.tok.encode(txt, add_special_tokens=False)
            if len(ids) < 2:
                continue
            x = torch.tensor([ids], device=self.device)
            logits = self.model(input_ids=x).logits[0, :-1].float()
            targets = x[0, 1:]
            total_nats += F.cross_entropy(logits, targets, reduction="sum").item()
            total_bytes += len(txt.encode("utf-8"))
        return total_nats / (total_bytes * math.log(2.0))


# ──────────────────────────────────────────────────────────────
# EVALUATION DRIVER
# ──────────────────────────────────────────────────────────────
def evaluate_model(runner) -> Dict:
    print("\n" + "=" * 72)
    print(f"  EVALUATING: {runner.name}")
    print(f"  Params: {runner.total_params/1e6:.1f}M total / {runner.active_params/1e6:.1f}M active")
    print("=" * 72)

    _, _, _ = runner.generate("Hello!", max_new=16)
    torch.cuda.reset_peak_memory_stats()

    total_gen_toks = 0
    total_gen_sec = 0.0
    distinct2_scores = []
    details = {"coding": [], "math": [], "general": [], "cyber": [], "instruction": []}

    # 1. Functional Coding
    code_pass = 0
    for task in CODING_TASKS:
        ans, nt, dt = runner.generate(task["prompt"], max_new=160)
        total_gen_toks += nt
        total_gen_sec += dt
        distinct2_scores.append(distinct_n(ans, 2))
        code = extract_python_code(ans)
        ok, err = run_python_tests(code, task["tests"])
        code_pass += int(ok)
        details["coding"].append({"id": task["id"], "passed": ok, "error": err, "answer": ans})
    print(f"  [Coding Pass@1]    {code_pass}/{len(CODING_TASKS)} ({100*code_pass/len(CODING_TASKS):.1f}%)")

    # 2. Math & Reasoning
    math_pass = 0
    for task in MATH_TASKS:
        ans, nt, dt = runner.generate(task["prompt"], max_new=140)
        total_gen_toks += nt
        total_gen_sec += dt
        distinct2_scores.append(distinct_n(ans, 2))
        pred = extract_number(ans)
        ok = pred is not None and abs(pred - task["answer"]) < 1e-6
        math_pass += int(ok)
        details["math"].append({"id": task["id"], "passed": ok, "pred": pred, "expected": task["answer"], "answer": ans})
    print(f"  [Math Exact]       {math_pass}/{len(MATH_TASKS)} ({100*math_pass/len(MATH_TASKS):.1f}%)")

    # 3. General Factuality
    gen_pass = 0
    for task in GENERAL_TASKS:
        ans, nt, dt = runner.generate(task["prompt"], max_new=100)
        total_gen_toks += nt
        total_gen_sec += dt
        distinct2_scores.append(distinct_n(ans, 2))
        low = ans.lower()
        ok = any(k in low for k in task["must_any"]) and not any(f in low for f in task["forbid"])
        gen_pass += int(ok)
        details["general"].append({"id": task["id"], "passed": ok, "answer": ans})
    print(f"  [General QA]       {gen_pass}/{len(GENERAL_TASKS)} ({100*gen_pass/len(GENERAL_TASKS):.1f}%)")

    # 4. Cybersecurity QA & Remediation
    cyber_pass = 0
    for task in CYBER_TASKS:
        ans, nt, dt = runner.generate(task["prompt"], max_new=160)
        total_gen_toks += nt
        total_gen_sec += dt
        distinct2_scores.append(distinct_n(ans, 2))
        if task["type"] == "remediation":
            code = extract_python_code(ans)
            low = code.lower()
            try:
                ast.parse(code)
                syntax_ok = True
            except SyntaxError:
                syntax_ok = False
            req_any_ok = all(any(opt in low for opt in grp) for grp in task["required_any"])
            req_all_ok = all(req in low for req in task["required_all"])
            forb_ok = not any(fb in low for fb in task["forbidden"])
            ok = syntax_ok and req_any_ok and req_all_ok and forb_ok
            details["cyber"].append({"id": task["id"], "passed": ok, "syntax_ok": syntax_ok, "answer": ans})
        else:
            low = ans.lower()
            ok = all(any(k in low for k in grp) for grp in task["must_groups"]) and not any(
                f in low for f in task["forbid"]
            )
            details["cyber"].append({"id": task["id"], "passed": ok, "answer": ans})
        cyber_pass += int(ok)
    print(f"  [Cyber & SecFix]   {cyber_pass}/{len(CYBER_TASKS)} ({100*cyber_pass/len(CYBER_TASKS):.1f}%)")

    # 5. Instruction Following
    inst_pass = 0
    for task in INSTRUCTION_TASKS:
        ans, nt, dt = runner.generate(task["prompt"], max_new=100)
        total_gen_toks += nt
        total_gen_sec += dt
        distinct2_scores.append(distinct_n(ans, 2))
        ok, err = check_instruction(ans, task["check"])
        inst_pass += int(ok)
        details["instruction"].append({"id": task["id"], "passed": ok, "error": err, "answer": ans})
    print(f"  [Instruction]      {inst_pass}/{len(INSTRUCTION_TASKS)} ({100*inst_pass/len(INSTRUCTION_TASKS):.1f}%)")

    bpb = runner.compute_bpb(BPB_TEXTS)
    ttft_ms = runner.measure_ttft(128)
    peak_vram_mb = torch.cuda.max_memory_allocated() / 1024**2
    tok_s = total_gen_toks / max(total_gen_sec, 1e-6)
    mean_d2 = sum(distinct2_scores) / len(distinct2_scores)

    total_tasks = len(CODING_TASKS) + len(MATH_TASKS) + len(GENERAL_TASKS) + len(CYBER_TASKS) + len(INSTRUCTION_TASKS)
    total_pass = code_pass + math_pass + gen_pass + cyber_pass + inst_pass

    bpb_s = f"{bpb:.3f}" if bpb is not None else "N/A"
    print(
        f"  [OVERALL]          {total_pass}/{total_tasks} ({100*total_pass/total_tasks:.1f}%) | "
        f"BPB={bpb_s} | Distinct-2={mean_d2:.3f} | {tok_s:.1f} tok/s"
    )

    return {
        "name": runner.name,
        "short": runner.short,
        "total_params_m": round(runner.total_params / 1e6, 1),
        "active_params_m": round(runner.active_params / 1e6, 1),
        "scores": {
            "coding": f"{code_pass}/{len(CODING_TASKS)}",
            "coding_pct": round(100 * code_pass / len(CODING_TASKS), 1),
            "math": f"{math_pass}/{len(MATH_TASKS)}",
            "math_pct": round(100 * math_pass / len(MATH_TASKS), 1),
            "general": f"{gen_pass}/{len(GENERAL_TASKS)}",
            "general_pct": round(100 * gen_pass / len(GENERAL_TASKS), 1),
            "cyber": f"{cyber_pass}/{len(CYBER_TASKS)}",
            "cyber_pct": round(100 * cyber_pass / len(CYBER_TASKS), 1),
            "instruction": f"{inst_pass}/{len(INSTRUCTION_TASKS)}",
            "instruction_pct": round(100 * inst_pass / len(INSTRUCTION_TASKS), 1),
            "overall": f"{total_pass}/{total_tasks}",
            "overall_pct": round(100 * total_pass / total_tasks, 1),
        },
        "bpb": round(bpb, 3) if bpb is not None else None,
        "mean_distinct2": round(mean_d2, 3),
        "decode_tok_per_sec": round(tok_s, 1),
        "ttft_128tok_ms": ttft_ms,
        "peak_vram_mb": round(peak_vram_mb, 1) if peak_vram_mb > 0 else None,
        "details": details,
    }


def write_markdown_report(output: Dict):
    results = output["models"]
    arch_diag = output["aether_diagnostics"]
    gpu_name = output["gpu"]

    md = [
        "# Model Quality & Function Comparison: Aether-Omni-2 (394M)",
        "",
        f"Evaluated deterministically (`greedy` decoding) on `{gpu_name}` across **44 functional tasks** and tokenizer-agnostic **Bits-Per-Byte (BPB)**.",
        "",
        "## Side-by-Side Comparison",
        "",
        "| Model | Total / Active Params | Overall (44) | Coding (12) | Math (10) | General (8) | Cyber & SecFix (8) | Instruction (6) | BPB (lower=better) | Distinct-2 | Decode tok/s | TTFT (128t) |",
        "|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for m in results:
        s = m["scores"]
        bpb_s = f"{m['bpb']:.3f}" if m["bpb"] is not None else "N/A"
        ttft_s = f"{m['ttft_128tok_ms']:.1f} ms" if m["ttft_128tok_ms"] is not None else "N/A"
        md.append(
            f"| **{m['short']}** | {m['total_params_m']}M / {m['active_params_m']}M | "
            f"**{s['overall']} ({s['overall_pct']}%)** | "
            f"{s['coding']} ({s['coding_pct']}%) | "
            f"{s['math']} ({s['math_pct']}%) | "
            f"{s['general']} ({s['general_pct']}%) | "
            f"{s['cyber']} ({s['cyber_pct']}%) | "
            f"{s['instruction']} ({s['instruction_pct']}%) | "
            f"{bpb_s} | {m['mean_distinct2']:.3f} | {m['decode_tok_per_sec']:.1f} | {ttft_s} |"
        )

    md += [
        "",
        "## Aether-Omni-2 (394M) Architecture & Function Diagnostics",
        f"- **MoE Gating Health (8 routed experts, top-2):** Mean entropy **{arch_diag['moe_mean_entropy_bits']} / {arch_diag['moe_max_entropy_bits']} bits**, minimum expert share `{arch_diag['moe_min_expert_share']*100:.1f}%`",
        f"- **MTP Head (`t+2`):** `t+1` PPL = `{arch_diag['t1_ppl']}` (top-1 acc `{arch_diag['t1_top1_acc']*100:.1f}%`) | `t+2` PPL = `{arch_diag['t2_ppl']}` (top-1 acc `{arch_diag['t2_top1_acc']*100:.1f}%`) | MTP-to-LM speculative draft agreement = `{arch_diag['mtp_lm_agreement']*100:.1f}%`",
        f"- **KV Cache Consistency (`T=300` > `window=256`):** max logit diff between incremental KV cache and full forward = `{arch_diag['kv_cache_max_diff_300tok']:.2e}`",
        f"- **MLA Latent Compression:** `{arch_diag['mla_latent_bytes_per_tok']} B/tok` latent vs `{arch_diag['mha_kv_bytes_per_tok']} B/tok` standard MHA (**{arch_diag['mla_kv_savings_pct']}%** theoretical savings; note runtime cache currently stores post-RoPE K/V at `{arch_diag['runtime_cached_kv_bytes_per_tok']} B/tok`)",
        "",
        "## Sample Task Outputs",
        "",
    ]

    sample_ids = [
        ("coding", "code_two_sum"),
        ("coding", "code_factorial"),
        ("coding", "code_valid_parens"),
        ("math", "math_linear"),
        ("general", "gen_romeo"),
        ("cyber", "sec_sqli_fix"),
        ("instruction", "inst_json"),
    ]
    for cat, tid in sample_ids:
        md.append(f"### `{tid}`")
        for m in results:
            item = next(r for r in m["details"][cat] if r["id"] == tid)
            status = "PASS" if item["passed"] else "FAIL"
            ans = item["answer"].replace("\n", " ").strip()[:220]
            md.append(f"- **{m['short']} [{status}]:** `{ans}`")
        md.append("")

    with open(os.path.join(HERE, "COMPARISON_REPORT.md"), "w", encoding="utf-8") as f:
        f.write("\n".join(md))


def rescore_saved():
    path = os.path.join(HERE, "eval_results.json")
    with open(path, encoding="utf-8") as f:
        output = json.load(f)
    tmap = {t["id"]: t["tests"] for t in CODING_TASKS}
    for m in output["models"]:
        c_pass = 0
        for r in m["details"]["coding"]:
            ok, err = run_python_tests(extract_python_code(r["answer"]), tmap[r["id"]])
            r["passed"] = ok
            r["error"] = err
            c_pass += int(ok)
        m["scores"]["coding"] = f"{c_pass}/{len(CODING_TASKS)}"
        m["scores"]["coding_pct"] = round(100 * c_pass / len(CODING_TASKS), 1)
        tot = sum(int(r["passed"]) for cat in m["details"] for r in m["details"][cat])
        m["scores"]["overall"] = f"{tot}/44"
        m["scores"]["overall_pct"] = round(100 * tot / 44, 1)
        print(m["short"], m["scores"])
    with open(path, "w", encoding="utf-8") as f:
        json.dump(output, f, indent=2, ensure_ascii=False)
    write_markdown_report(output)


def main():
    if "--rescore" in sys.argv:
        rescore_saved()
        return

    assert torch.cuda.is_available(), "CUDA GPU required"
    props = torch.cuda.get_device_properties(0)
    print(f"GPU: {props.name} ({props.total_memory / 1024**3:.2f} GB)")

    incremental = "--incremental" in sys.argv
    existing_path = os.path.join(HERE, "eval_results.json")
    results = []
    arch_diag = None
    if incremental and os.path.exists(existing_path):
        with open(existing_path, encoding="utf-8") as f:
            prev = json.load(f)
        results = prev.get("models", [])
        arch_diag = prev.get("aether_diagnostics")
    done_names = {m["name"] for m in results}

    def save_reports():
        order = {
            "Aether-Omni-2 394M (PyTorch)": 0,
            "HuggingFaceTB/SmolLM2-360M-Instruct": 1,
            "Qwen/Qwen2.5-0.5B-Instruct": 2,
            "unsloth/llama-3.2-1b-instruct-unsloth-bnb-4bit": 3,
        }
        ordered = sorted(results, key=lambda m: order.get(m["name"], 99))
        output = {
            "gpu": props.name,
            "aether_diagnostics": arch_diag,
            "models": ordered,
        }
        with open(existing_path, "w", encoding="utf-8") as f:
            json.dump(output, f, indent=2, ensure_ascii=False)
        write_markdown_report(output)

    # 1. Aether-Omni-2 394M (PyTorch, full FP32) + internal diagnostics
    if "Aether-Omni-2 394M (PyTorch)" not in done_names or arch_diag is None:
        aether = AetherRunner("cuda", system_prompt=None)
        arch_diag = aether.analyze_architecture(BPB_TEXTS)
        print("\n--- Aether-Omni-2 Architectural Diagnostics ---")
        print(json.dumps(arch_diag, indent=2))
        if "Aether-Omni-2 394M (PyTorch)" not in done_names:
            results.append(evaluate_model(aether))
        save_reports()
        del aether
        clear_cuda()

    # 2. Same-size / local HuggingFace models if cached (skip cleanly if offline/not cached)
    for repo_id, short in [
        ("HuggingFaceTB/SmolLM2-360M-Instruct", "SmolLM2-360M"),
        ("Qwen/Qwen2.5-0.5B-Instruct", "Qwen2.5-0.5B"),
        ("unsloth/llama-3.2-1b-instruct-unsloth-bnb-4bit", "Llama-3.2-1B-4bit (ref)"),
    ]:
        if repo_id in done_names:
            print(f"\n[CACHED RESULT] Skipping already-evaluated {repo_id}")
            continue
        try:
            r = HFRunner(repo_id, short, "cuda")
            results.append(evaluate_model(r))
            save_reports()
            del r
            clear_cuda()
        except Exception as e:
            print(f"\n[SKIP] {repo_id} not available locally ({type(e).__name__})")

    save_reports()

    md = [
        "# Model Quality & Function Comparison: Aether-Omni-2 (394M)",
        "",
        f"Evaluated deterministically (`greedy` decoding) on `{props.name}` across **44 functional tasks** and tokenizer-agnostic **Bits-Per-Byte (BPB)**.",
        "",
        "## Side-by-Side Comparison",
        "",
        "| Model | Total / Active Params | Overall (44) | Coding (12) | Math (10) | General (8) | Cyber & SecFix (8) | Instruction (6) | BPB (lower=better) | Distinct-2 | Decode tok/s | TTFT (128t) |",
        "|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for m in results:
        s = m["scores"]
        bpb_s = f"{m['bpb']:.3f}" if m["bpb"] is not None else "N/A"
        ttft_s = f"{m['ttft_128tok_ms']:.1f} ms" if m["ttft_128tok_ms"] is not None else "N/A"
        md.append(
            f"| **{m['short']}** | {m['total_params_m']}M / {m['active_params_m']}M | "
            f"**{s['overall']} ({s['overall_pct']}%)** | "
            f"{s['coding']} ({s['coding_pct']}%) | "
            f"{s['math']} ({s['math_pct']}%) | "
            f"{s['general']} ({s['general_pct']}%) | "
            f"{s['cyber']} ({s['cyber_pct']}%) | "
            f"{s['instruction']} ({s['instruction_pct']}%) | "
            f"{bpb_s} | {m['mean_distinct2']:.3f} | {m['decode_tok_per_sec']:.1f} | {ttft_s} |"
        )

    md += [
        "",
        "## Aether-Omni-2 (394M) Architecture & Function Diagnostics",
        f"- **MoE Gating Health (8 routed experts, top-2):** Mean entropy **{arch_diag['moe_mean_entropy_bits']} / {arch_diag['moe_max_entropy_bits']} bits**, minimum expert share `{arch_diag['moe_min_expert_share']*100:.1f}%`",
        f"- **MTP Head (`t+2`):** `t+1` PPL = `{arch_diag['t1_ppl']}` (top-1 acc `{arch_diag['t1_top1_acc']*100:.1f}%`) | `t+2` PPL = `{arch_diag['t2_ppl']}` (top-1 acc `{arch_diag['t2_top1_acc']*100:.1f}%`) | MTP-to-LM speculative draft agreement = `{arch_diag['mtp_lm_agreement']*100:.1f}%`",
        f"- **KV Cache Consistency (`T=300` > `window=256`):** max logit diff between incremental KV cache and full forward = `{arch_diag['kv_cache_max_diff_300tok']:.2e}`",
        f"- **MLA Latent Compression:** `{arch_diag['mla_latent_bytes_per_tok']} B/tok` latent vs `{arch_diag['mha_kv_bytes_per_tok']} B/tok` standard MHA (**{arch_diag['mla_kv_savings_pct']}%** theoretical savings; note runtime cache currently stores post-RoPE K/V at `{arch_diag['runtime_cached_kv_bytes_per_tok']} B/tok`)",
        "",
        "## Sample Task Outputs",
        "",
    ]

    sample_ids = [
        ("coding", "code_two_sum"),
        ("coding", "code_valid_parens"),
        ("math", "math_linear"),
        ("general", "gen_romeo"),
        ("cyber", "sec_sqli_fix"),
        ("instruction", "inst_json"),
    ]
    for cat, tid in sample_ids:
        md.append(f"### `{tid}`")
        for m in results:
            item = next(r for r in m["details"][cat] if r["id"] == tid)
            status = "PASS" if item["passed"] else "FAIL"
            ans = item["answer"].replace("\n", " ").strip()[:220]
            md.append(f"- **{m['short']} [{status}]:** `{ans}`")
        md.append("")

    with open(os.path.join(HERE, "COMPARISON_REPORT.md"), "w", encoding="utf-8") as f:
        f.write("\n".join(md))

    print("\nSaved model_eval/eval_results.json and model_eval/COMPARISON_REPORT.md")


if __name__ == "__main__":
    main()
