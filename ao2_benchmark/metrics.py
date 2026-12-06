# Metrics Implementation for Aether-Omni-2 Benchmark
import time
import math
import torch
import torch.nn as nn
import torch.nn.functional as F
import ast
import numpy as np

# --- MoE Gating Tracker Hook ---
class RouterTracker:
    def __init__(self, layer_idx, n_experts, top_k):
        self.layer_idx = layer_idx
        self.n_experts = n_experts
        self.top_k = top_k
        self.expert_selections = []
        self.hook_handle = None

    def hook_fn(self, module, input, output):
        # output is the router logits of shape (B, T, n_experts)
        logits = output
        # Calculate top_k indices selected
        _, topk_i = torch.topk(logits, k=min(self.top_k, self.n_experts), dim=-1)
        flat_i = topk_i.view(-1).detach().cpu().tolist()
        self.expert_selections.extend(flat_i)

    def register(self, router_module):
        self.hook_handle = router_module.register_forward_hook(self.hook_fn)

    def remove(self):
        if self.hook_handle is not None:
            self.hook_handle.remove()

    def get_entropy(self):
        if not self.expert_selections:
            return 0.0
        counts = [0] * self.n_experts
        for idx in self.expert_selections:
            if 0 <= idx < self.n_experts:
                counts[idx] += 1
        total = sum(counts)
        if total == 0:
            return 0.0
        probs = [c / total for c in counts]
        entropy = -sum(p * math.log2(p) for p in probs if p > 0)
        return entropy

    def get_utilization_distribution(self):
        if not self.expert_selections:
            return [0.0] * self.n_experts
        counts = [0] * self.n_experts
        for idx in self.expert_selections:
            if 0 <= idx < self.n_experts:
                counts[idx] += 1
        total = sum(counts)
        return [c / total for c in counts] if total > 0 else [0.0] * self.n_experts


# --- Metric calculation functions ---

@torch.no_grad()
def compute_perplexity(model, texts, tokenizer, device, max_len=256):
    model.eval()
    
    # Get config variables
    cfg = model.config if hasattr(model, "config") else model.cfg
    vocab_size = cfg.vocab_size if hasattr(cfg, "vocab_size") else cfg["vocab_size"]
    pad_id = cfg.pad_id if hasattr(cfg, "pad_id") else cfg["pad_id"]
    bos_id = tokenizer.token_to_id("<bos>")
    eos_id = tokenizer.token_to_id("<eos>")
    
    total_loss_t1 = 0.0
    total_loss_t2 = 0.0
    total_tokens = 0
    
    for t in texts:
        enc = tokenizer.encode(t)
        ids = [bos_id] + enc.ids + [eos_id]
        if len(ids) < 4:
            continue
        ids = ids[:max_len + 2]
        
        # Format targets for t+1 and t+2
        x  = torch.tensor([ids[:-2]], device=device)
        t1 = torch.tensor([ids[1:-1]], device=device)
        t2 = torch.tensor([ids[2:]], device=device)
        
        logits_t1, logits_t2, _ = model(x)
        
        # Loss t+1
        loss_t1 = F.cross_entropy(logits_t1.view(-1, vocab_size), t1.view(-1), ignore_index=pad_id)
        # Loss t+2 (MTP)
        loss_t2 = F.cross_entropy(logits_t2.view(-1, vocab_size), t2.view(-1), ignore_index=pad_id)
        
        n_toks = len(ids) - 2
        total_loss_t1 += loss_t1.item() * n_toks
        total_loss_t2 += loss_t2.item() * n_toks
        total_tokens += n_toks
        
    avg_loss_t1 = total_loss_t1 / max(total_tokens, 1)
    avg_loss_t2 = total_loss_t2 / max(total_tokens, 1)
    
    ppl_t1 = math.exp(avg_loss_t1)
    ppl_t2 = math.exp(avg_loss_t2)
    
    return {
        "ppl_t1": ppl_t1,
        "ppl_t2": ppl_t2,
        "loss_t1": avg_loss_t1,
        "loss_t2": avg_loss_t2
    }


def evaluate_generation(model, prompts, tokenizer, device, is_code=False, max_new_tokens=100, temperature=0.85):
    # Get config variables
    cfg = model.config if hasattr(model, "config") else model.cfg
    bos_id = tokenizer.token_to_id("<bos>")
    eos_id = tokenizer.token_to_id("<eos>")
    
    results = []
    total_tokens_generated = 0
    total_generation_time = 0.0
    
    # Enable router tracking hook
    n_experts = cfg.n_routed_experts if hasattr(cfg, "n_routed_experts") else cfg["n_routed_experts"]
    top_k = (cfg.moe_top_k if hasattr(cfg, "moe_top_k")  # AetherOmniConfig
             else cfg.top_k if hasattr(cfg, "top_k") else cfg["top_k"])
    trackers = []
    for i, blk in enumerate(model.blocks):
        tracker = RouterTracker(i, n_experts, top_k)
        tracker.register(blk.moe.router)
        trackers.append(tracker)
        
    for p_item in prompts:
        prompt_text = f"### Instruction:\n{p_item['instruction']}\n### Response:\n"
        enc = tokenizer.encode(prompt_text)
        input_ids = torch.tensor([[bos_id] + enc.ids], dtype=torch.long, device=device)
        
        # Generation benchmark
        t_start = time.perf_counter()
        out = model.generate(input_ids, max_new=max_new_tokens, temperature=temperature, eos_id=eos_id)
        t_end = time.perf_counter()
        
        generated_tokens = out[0].tolist()[input_ids.shape[1]:]
        generated_text = tokenizer.decode(generated_tokens)
        
        num_tokens = len(generated_tokens)
        gen_time = t_end - t_start
        
        total_tokens_generated += num_tokens
        total_generation_time += gen_time
        
        # Category metrics
        score_details = {}
        if is_code:
            # Code validation: check if syntax is valid
            try:
                ast.parse(generated_text)
                syntax_valid = True
            except SyntaxError:
                # Sometimes output contains markdown fences or text, try cleaning it
                cleaned = generated_text
                if "```python" in cleaned:
                    cleaned = cleaned.split("```python")[1].split("```")[0]
                elif "```" in cleaned:
                    cleaned = cleaned.split("```")[1].split("```")[0]
                try:
                    ast.parse(cleaned)
                    syntax_valid = True
                except SyntaxError:
                    syntax_valid = False
            score_details["syntax_valid"] = syntax_valid
            
        # Keyword coverage check
        matched_keywords = [kw for kw in p_item["keywords"] if kw.lower() in generated_text.lower()]
        keyword_coverage = len(matched_keywords) / len(p_item["keywords"])
        score_details["keyword_coverage"] = keyword_coverage
        score_details["matched_keywords"] = matched_keywords
        
        results.append({
            "prompt_id": p_item["id"],
            "prompt": p_item["instruction"],
            "category": p_item["category"],
            "output": generated_text,
            "tokens_generated": num_tokens,
            "time_taken_sec": gen_time,
            "tokens_per_sec": num_tokens / max(gen_time, 1e-5),
            "score_details": score_details
        })
        
    # Read router entropy before detaching
    layer_entropies = [tr.get_entropy() for tr in trackers]
    layer_utilizations = [tr.get_utilization_distribution() for tr in trackers]
    
    # Detach hooks
    for tr in trackers:
        tr.remove()
        
    return {
        "results": results,
        "avg_throughput": total_tokens_generated / max(total_generation_time, 1e-5),
        "total_tokens_generated": total_tokens_generated,
        "layer_entropies": layer_entropies,
        "layer_utilizations": layer_utilizations
    }


@torch.no_grad()
def measure_hardware_throughput(model, seq_len=128, batch_size=1, device="cpu", n_runs=20):
    model.eval()
    cfg = model.config if hasattr(model, "config") else model.cfg
    vocab_size = cfg.vocab_size if hasattr(cfg, "vocab_size") else cfg["vocab_size"]
    
    x = torch.randint(1, vocab_size, (batch_size, seq_len), device=device)
    
    # Warmup
    for _ in range(3):
        model(x)
        
    if device == "cuda":
        torch.cuda.synchronize()
        
    start_time = time.perf_counter()
    for _ in range(n_runs):
        model(x)
    if device == "cuda":
        torch.cuda.synchronize()
    elapsed = time.perf_counter() - start_time
    
    # TTFT measurement (first token projection)
    t_start = time.perf_counter()
    model(x[:, :1])
    if device == "cuda":
        torch.cuda.synchronize()
    ttft = (time.perf_counter() - t_start) * 1000.0  # ms
    
    tokens_sec = (n_runs * seq_len * batch_size) / elapsed
    
    # VRAM profiling
    vram_mb = 0.0
    if device == "cuda":
        vram_mb = torch.cuda.max_memory_allocated(device) / (1024 ** 2)
        
    return {
        "throughput_tokens_sec": tokens_sec,
        "ttft_ms": ttft,
        "vram_mb": vram_mb
    }


def analyze_mla_cache_savings(model):
    cfg = model.config if hasattr(model, "config") else model.cfg
    
    d_model = cfg.d_model if hasattr(cfg, "d_model") else cfg["d_model"]
    n_heads = cfg.n_heads if hasattr(cfg, "n_heads") else cfg["n_heads"]
    d_head = cfg.d_head if hasattr(cfg, "d_head") else cfg["d_head"]
    d_latent_kv = cfg.d_latent_kv if hasattr(cfg, "d_latent_kv") else cfg["d_latent_kv"]
    
    # Multi-head Attention Cache Size per token (standard MHA):
    # K Cache: n_heads * d_head
    # V Cache: n_heads * d_head
    # Total per token = 2 * n_heads * d_head = 2 * d_model
    mha_cache_per_token = 2 * n_heads * d_head
    
    # Multi-head Latent Attention (MLA) Cache Size per token:
    # Instead of caching key and value projections, MLA caches the compressed KV latent state:
    # c_kv: d_latent_kv
    # plus the decoupled key/rope component (in full MLA, some rope part is cached. 
    # In our POC model, Rotary is applied to Q & K but not directly cached separately in generation, 
    # but theoretically MLA cache contains: d_latent_kv + d_head (for the decoupled RoPE keys)).
    # Let's use the theoretical formula: d_latent_kv + d_head
    mla_cache_per_token = d_latent_kv + d_head
    
    savings = 1.0 - (mla_cache_per_token / mha_cache_per_token)
    
    return {
        "mha_bytes_per_token": mha_cache_per_token * 2,  # assuming float16
        "mla_bytes_per_token": mla_cache_per_token * 2,  # assuming float16
        "compression_ratio": mha_cache_per_token / mla_cache_per_token,
        "savings_percentage": savings * 100.0
    }


# --- Speculative Decoding Engine using MTP (t+2 prediction) ---

@torch.no_grad()
def simulate_speculative_decoding(model, prompt, tokenizer, device, max_new=60, temp=0.85):
    model.eval()
    cfg = model.config if hasattr(model, "config") else model.cfg
    
    bos_id = tokenizer.token_to_id("<bos>")
    eos_id = tokenizer.token_to_id("<eos>")
    vocab_size = cfg.vocab_size if hasattr(cfg, "vocab_size") else cfg["vocab_size"]
    max_seq_len = cfg.max_seq_len if hasattr(cfg, "max_seq_len") else cfg["max_seq_len"]
    
    enc = tokenizer.encode(prompt)
    
    # 1. Standard Autoregressive Baseline Run
    start_ids = torch.tensor([[bos_id] + enc.ids], dtype=torch.long, device=device)
    t_start = time.perf_counter()
    ar_out = model.generate(start_ids.clone(), max_new=max_new, temperature=temp, eos_id=eos_id)
    t_end = time.perf_counter()
    ar_gen_tokens = ar_out[0].tolist()[start_ids.shape[1]:]
    ar_time = t_end - t_start
    ar_throughput = len(ar_gen_tokens) / max(ar_time, 1e-5)
    
    # 2. Speculative Decoding Simulation using MTP
    spec_ids = torch.tensor([[bos_id] + enc.ids], dtype=torch.long, device=device)
    
    accepted_count = 0
    total_proposals = 0
    spec_steps = 0
    
    t_start_spec = time.perf_counter()
    
    # Initial forward pass to boot draft proposals
    idx = spec_ids[:, -max_seq_len:]
    logits_t1, logits_t2, _ = model(idx)
    
    # Sample first token from LM head (t+1)
    probs_t1 = F.softmax(logits_t1[:, -1, :] / max(temp, 1e-5), dim=-1)
    y_next = torch.multinomial(probs_t1, 1) # (1, 1)
    
    # Sample second token from MTP head (t+2)
    probs_t2 = F.softmax(logits_t2[:, -1, :] / max(temp, 1e-5), dim=-1)
    y_mtp = torch.multinomial(probs_t2, 1) # (1, 1)
    
    # Append the first verified token
    spec_ids = torch.cat([spec_ids, y_next], dim=1)
    
    tokens_generated_spec = 1
    
    while tokens_generated_spec < max_new:
        if spec_ids[0, -1].item() == eos_id or y_mtp.item() == eos_id:
            break
            
        spec_steps += 1
        total_proposals += 1
        
        # Save previous MTP probabilities for acceptance check
        prev_p_mtp = probs_t2[0, y_mtp.item()].item()
        
        # Verification Pass: Run model on sequence + draft token (which is y_mtp)
        # We append the proposed y_mtp to see what the base model predicts
        test_ids = torch.cat([spec_ids, y_mtp], dim=1)
        idx_test = test_ids[:, -max_seq_len:]
        
        logits_verify_t1, logits_verify_t2, _ = model(idx_test)
        
        # Distribution of LM head at position corresponding to verifying y_mtp
        # Index -2 because test_ids ends with y_mtp, so index -2 is the token before it (y_next)
        p_verify_dist = F.softmax(logits_verify_t1[0, -2, :] / max(temp, 1e-5), dim=-1)
        p_verify_val = p_verify_dist[y_mtp.item()].item()
        
        # Speculative Acceptance Check
        accepted = False
        if temp < 1e-5:
            # Greedy verification
            best_token = p_verify_dist.argmax().item()
            if y_mtp.item() == best_token:
                accepted = True
        else:
            # Probability-ratio verification
            ratio = p_verify_val / max(prev_p_mtp, 1e-9)
            if random_check(ratio):
                accepted = True
                
        if accepted:
            # Proposal ACCEPTED!
            accepted_count += 1
            spec_ids = torch.cat([spec_ids, y_mtp], dim=1)
            tokens_generated_spec += 1
            
            # Now we sample new candidates from the verification pass outputs
            # Verify pass had input test_ids (which contains accepted y_mtp).
            # The next token (LM) is at index -1
            probs_t1 = F.softmax(logits_verify_t1[:, -1, :] / max(temp, 1e-5), dim=-1)
            y_next = torch.multinomial(probs_t1, 1)
            
            # MTP proposal is at index -1
            probs_t2 = F.softmax(logits_verify_t2[:, -1, :] / max(temp, 1e-5), dim=-1)
            y_mtp = torch.multinomial(probs_t2, 1)
            
            spec_ids = torch.cat([spec_ids, y_next], dim=1)
            tokens_generated_spec += 1
        else:
            # Proposal REJECTED!
            # Sample alternative token from adjusted distribution
            if temp < 1e-5:
                # Greedy fallback
                fallback_token = p_verify_dist.argmax().item()
            else:
                # Adjusted sampling distribution
                adj_dist = torch.clamp(p_verify_dist - probs_t2[0], min=0.0)
                if adj_dist.sum() > 1e-9:
                    adj_dist = adj_dist / adj_dist.sum()
                    fallback_token = torch.multinomial(adj_dist, 1).item()
                else:
                    fallback_token = torch.multinomial(p_verify_dist, 1).item()
                    
            y_fallback = torch.tensor([[fallback_token]], dtype=torch.long, device=device)
            spec_ids = torch.cat([spec_ids, y_fallback], dim=1)
            tokens_generated_spec += 1
            
            # Since we failed, we have to run a new forward pass to get new proposals
            idx = spec_ids[:, -max_seq_len:]
            logits_t1, logits_t2, _ = model(idx)
            
            # Sample next token and MTP draft
            probs_t1 = F.softmax(logits_t1[:, -1, :] / max(temp, 1e-5), dim=-1)
            y_next = torch.multinomial(probs_t1, 1)
            
            probs_t2 = F.softmax(logits_t2[:, -1, :] / max(temp, 1e-5), dim=-1)
            y_mtp = torch.multinomial(probs_t2, 1)
            
            spec_ids = torch.cat([spec_ids, y_next], dim=1)
            tokens_generated_spec += 1
            
    t_end_spec = time.perf_counter()
    spec_time = t_end_spec - t_start_spec
    
    spec_tokens = spec_ids[0].tolist()[enc.ids.__len__() + 1:]
    spec_throughput = len(spec_tokens) / max(spec_time, 1e-5)
    
    speedup = spec_throughput / max(ar_throughput, 1e-5)
    accept_rate = accepted_count / max(total_proposals, 1)
    
    return {
        "ar_tokens_generated": len(ar_gen_tokens),
        "ar_time_sec": ar_time,
        "ar_throughput_tps": ar_throughput,
        "spec_tokens_generated": len(spec_tokens),
        "spec_time_sec": spec_time,
        "spec_throughput_tps": spec_throughput,
        "speedup_factor": speedup,
        "acceptance_rate": accept_rate,
        "total_proposals": total_proposals,
        "accepted_proposals": accepted_count
    }

def random_check(val):
    return torch.rand(1).item() <= val


# --- Real-world Benchmarks: Functional and Secure Remediation ---

def extract_python_code(text):
    if "```python" in text:
        text = text.split("```python")[1].split("```")[0]
    elif "```" in text:
        text = text.split("```")[1].split("```")[0]
    return text.strip()


def execute_safely(code, test_code):
    safe_builtins = {
        'abs': abs, 'all': all, 'any': any, 'bin': bin, 'bool': bool,
        'chr': chr, 'dict': dict, 'divmod': divmod, 'enumerate': enumerate,
        'filter': filter, 'float': float, 'format': format, 'hash': hash,
        'hex': hex, 'id': id, 'int': int, 'isinstance': isinstance,
        'issubclass': issubclass, 'iter': iter, 'len': len, 'list': list,
        'map': map, 'max': max, 'min': min, 'next': next, 'object': object,
        'oct': oct, 'ord': ord, 'pow': pow, 'print': print, 'range': range,
        'repr': repr, 'reversed': reversed, 'round': round, 'set': set,
        'slice': slice, 'sorted': sorted, 'str': str, 'sum': sum,
        'tuple': tuple, 'type': type, 'zip': zip,
        'AssertionError': AssertionError, 'ValueError': ValueError,
        'TypeError': TypeError, 'IndexError': IndexError, 'KeyError': KeyError,
        'NameError': NameError, 'ZeroDivisionError': ZeroDivisionError
    }
    
    import math
    restricted_globals = {
        "__builtins__": safe_builtins,
        "math": math
    }
    local_namespace = {}
    
    try:
        # Run function definition code
        exec(code, restricted_globals, local_namespace)
        # Run test assertion code
        exec(test_code, restricted_globals, local_namespace)
        return True, None
    except Exception as e:
        return False, str(e)


def evaluate_functional_correctness(model, tasks, tokenizer, device, max_new_tokens=100, temperature=0.85):
    bos_id = tokenizer.token_to_id("<bos>")
    eos_id = tokenizer.token_to_id("<eos>")
    
    results = []
    passed_count = 0
    
    for task in tasks:
        prompt = f"### Instruction:\n{task['instruction']}\n### Response:\n"
        enc = tokenizer.encode(prompt)
        input_ids = torch.tensor([[bos_id] + enc.ids], dtype=torch.long, device=device)
        
        out = model.generate(input_ids, max_new=max_new_tokens, temperature=temperature, eos_id=eos_id)
        generated_tokens = out[0].tolist()[input_ids.shape[1]:]
        generated_text = tokenizer.decode(generated_tokens)
        
        extracted_code = extract_python_code(generated_text)
        
        passed, err_msg = execute_safely(extracted_code, task["test_code"])
        if passed:
            passed_count += 1
            
        results.append({
            "task_id": task["id"],
            "instruction": task["instruction"],
            "output": generated_text,
            "extracted_code": extracted_code,
            "passed": passed,
            "error_message": err_msg
        })
        
    pass_rate = passed_count / len(tasks) if tasks else 0.0
    return {
        "results": results,
        "pass_rate": pass_rate,
        "passed_count": passed_count,
        "total_count": len(tasks)
    }


def evaluate_secure_remediation(model, tasks, tokenizer, device, max_new_tokens=100, temperature=0.85):
    bos_id = tokenizer.token_to_id("<bos>")
    eos_id = tokenizer.token_to_id("<eos>")
    
    results = []
    passed_count = 0
    
    for task in tasks:
        prompt = f"### Instruction:\n{task['instruction']}\n### Response:\n"
        enc = tokenizer.encode(prompt)
        input_ids = torch.tensor([[bos_id] + enc.ids], dtype=torch.long, device=device)
        
        out = model.generate(input_ids, max_new=max_new_tokens, temperature=temperature, eos_id=eos_id)
        generated_tokens = out[0].tolist()[input_ids.shape[1]:]
        generated_text = tokenizer.decode(generated_tokens)
        
        extracted_code = extract_python_code(generated_text)
        
        # Verify safety rules
        failed_checks = []
        checks = task["remediation_checks"]
        
        # 1. Required patterns must be present
        for req in checks["required"]:
            if req.lower() not in extracted_code.lower():
                failed_checks.append(f"Missing required pattern: '{req}'")
                
        # 2. Forbidden patterns must NOT be present
        for forb in checks["forbidden"]:
            if forb.lower() in extracted_code.lower():
                failed_checks.append(f"Contains forbidden pattern: '{forb}'")
                
        passed = (len(failed_checks) == 0)
        if passed:
            passed_count += 1
            
        results.append({
            "task_id": task["id"],
            "instruction": task["instruction"],
            "output": generated_text,
            "extracted_code": extracted_code,
            "passed": passed,
            "failed_checks": failed_checks
        })
        
    pass_rate = passed_count / len(tasks) if tasks else 0.0
    return {
        "results": results,
        "pass_rate": pass_rate,
        "passed_count": passed_count,
        "total_count": len(tasks)
    }
