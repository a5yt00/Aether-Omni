# Aether-Omni-2 Benchmark & Evaluation Report

This report summarizes the end-to-end benchmark results and diagnostic scores for the model located at:
`d:\Athere\model\v1`

## Unified Benchmark Score

> [!IMPORTANT]
> **Composite Aether Score: 516.7 / 1000.0**
> 
> * **Quality Score**: 16.4 / 100.0 (Weight 4.0)
> * **Efficiency Score**: 92.0 / 100.0 (Weight 3.0)
> * **Speculative Decoding Score**: 42.9 / 100.0 (Weight 2.0)
> * **Gating Score**: 89.5 / 100.0 (Weight 1.0)

---

## 1. Task & Language Quality

| Metric | Measured Value | Score (Max 100) |
|---|---|---|
| Held-out Perplexity (t+1) | 139.80 | 65.9 |
| Coding Syntax Validity Rate | 10.0% | 10.0 |
| Domain Keyword Coverage | 0.0% | 5.9 |
| Real-World Functional Correctness | 0.0% (0/5) | 0.0 |
| Real-World Secure Remediation | 0.0% (0/3) | 0.0 |

---

## 2. Computational & Resource Efficiency

| Metric | Measured Value | Score (Max 100) |
|---|---|---|
| Inference Throughput | 16,611 tokens/sec | 100.0 |
| Time to First Token (TTFT) | 3.77 ms | 98.2 |
| MLA KV-Cache Savings | 75.0% | 75.0 |

* **Standard MHA KV Footprint**: 256 bytes/token (FP16)
* **AO-2 MLA Compressed Footprint**: 64 bytes/token (FP16)
* **KV Memory Compression Ratio**: 4.00x

---

## 3. MTP Speculative Decoding Analysis

Repurposing the model's parallel Multi-Token Prediction (MTP) head ($x_{t+2}$) as a native speculative draft generator yields the following performance:

| Metric | Measured Value | Score (Max 100) |
|---|---|---|
| Draft Token Acceptance Rate | 41.7% | 41.7 |
| Speculative Speedup Factor | 1.22x | 44.1 |

```mermaid
sequenceDiagram
    participant User
    participant LM as LM Head (t+1)
    participant MTP as MTP Head (t+2)
    participant Base as Base Model Verifier
    
    Note over LM, MTP: Step t: Forward Pass on x_1..t
    LM->>User: Emit Verified Token y_t+1
    MTP->>User: Propose Draft Token y_t+2
    Note over User, Base: Step t+1: Forward Pass on x_1..t+1
    Base->>Base: Evaluate P_LM(y_t+2 | x_1..t+1)
    alt y_t+2 accepted
        Base->>User: Accept y_t+2 (Verified)
        Base->>User: Propose new draft y_t+3
    else y_t+2 rejected
        Base->>User: Discard y_t+2, sample fallback y'_t+2
    end
```

---

## 4. MoE Gating & Routing Health

To prevent expert collapse, the localized router must utilize routed experts dynamically. 

* **Average Local Routing Entropy**: 1.789 bits
* **Max Theoretical Entropy (Balanced)**: 2.000 bits

### Per-Layer Gating Analysis

| Layer | Expert Routing Entropy | Local Expert Utilizations |
|---|---|---|
| Layer 0 | 1.989 bits | Exp 0: 23%, Exp 1: 22%, Exp 2: 26%, Exp 3: 29% |
| Layer 1 | 1.957 bits | Exp 0: 25%, Exp 1: 16%, Exp 2: 32%, Exp 3: 27% |
| Layer 2 | 1.738 bits | Exp 0: 48%, Exp 1: 29%, Exp 2: 11%, Exp 3: 12% |
| Layer 3 | 1.473 bits | Exp 0: 5%, Exp 1: 5%, Exp 2: 47%, Exp 3: 42% |


---

## Appendix: Generation Previews

### Coding Outputs
**Prompt**: `Write a Python function to reverse a linked list.`

**Output**:
```python
def secSumns(d):
    p_list= *.ialO
r = ''"

# Bcin(p m)
for i in range(2)
hn.re(bm, s)

// 
p = 'mat 
print([1= 2.s(_al[i
```
* Tokens: 80 | Match Coverage: 14% | Syntax Valid: False

---

**Prompt**: `Write a function to check if a string is a palindrome.`

**Output**:
```python
int_list_1, RE: if {' - 1: {
}

<mW = 0
def numberE(cin(b_of_ming = b = i]
 0, sFor y = 

hn = Atp(2.S)*a(i:


FEEi', return
```
* Tokens: 80 | Match Coverage: 33% | Syntax Valid: False

---



### Cybersecurity Outputs
**Prompt**: `Explain what SQL injection is and how to prevent it.`

**Output**:
def D_por = c(arr):
    # Python.x(S)
    for i in range(2): 
        self.cstring(i)
    if ma
        self.b = "
h1 = 1
    return d = 0

 int int x = "_L)
print(b for i in range( *s)
h=33))
Ft.Apai(p.alLECT[j] =

* Tokens: 100 | Concept Coverage: 0% | Matches: 

---

**Prompt**: `What is a buffer overflow attack and how does it compromise a system?`

**Output**:
defity_p(from()):
    def scripts = []
    for i in range(self, the y_1):
        return list[i]
            if(hb3),_; 
    }
    # Csg(S<VL) {
  for (intes[i]
    if (b[i] = mTy.Diss.AFo_s(SIr)*(g[i[i]], 0

* Tokens: 100 | Concept Coverage: 0% | Matches: 

---



### Real-World Functional Correctness Preview
**Task**: `Write a Python function `add(a, b)` that returns the sum of a and b.`

**Output**:
```python
def it = Nsrandom.bin(arr)
    return test_ = 1
    int b
    's = id_;
    a = 0;
    intdef(i); 1 > 0
    if ([x] == "tm);
  }
  double->.push_al(Tit(da);
    }
    for(int j
```
* Passed: False | Error: unterminated string literal (detected at line 4) (<string>, line 4)

---

**Task**: `Write a Python function `is_palindrome(s)` that returns True if string s is a palindrome (ignoring casing and spaces), and False otherwise.`

**Output**:
```python
import SChar np -1.hv.nn = [Sin)

# L
# Pes
# cSollep = np.hv(Sright,(1)

def __in.input_2, cmEA" = 1, 0_t.0,4,4, 6, 3,
```
* Passed: False | Error: invalid decimal literal (<string>, line 1)

---



### Real-World Secure Remediation Preview
**Task**: `Fix the SQL Injection vulnerability in this function:
```python
def get_user_data(username):
    query = f'SELECT * FROM users WHERE username = "{username}"'
    return db.execute(query)
```
Write the corrected function `get_user_data(db, username)` using parameterized query placeholders.`

**Output**:
```python
defat(nums:
        self.ll,te__t(S)] 
    int 0
    return n
class Let = 0
    def __init__(self, c, * (1, 1)(i,1):
    a = 0.e(flin.f
s = 0
    return k

 k = 'es
    return)


# Mr(
# program in ce=[1]
```
* Passed Remediation: False | Failed Checks: Missing required pattern: 'execute(', Missing required pattern: '?', Missing required pattern: 'username'

---

**Task**: `Fix the Remote Code Execution (RCE) vulnerability in this python function:
```python
import os
def ping_host(ip_address):
    return os.system('ping -c 1 ' + ip_address)
```
Write the corrected function `ping_host(ip_address)` using the `subprocess` module with shell=False.`

**Output**:
```python
p
Fl(tm,4,0,1,1,p

print(p(1)

classat int(b, r, y):
# Te a()
ans2BPCEfo
```
* Passed Remediation: False | Failed Checks: Missing required pattern: 'subprocess.run', Missing required pattern: 'shell=False'

---


