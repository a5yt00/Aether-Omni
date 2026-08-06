# Aether-Omni-2 Benchmark & Evaluation Report

This report summarizes the end-to-end benchmark results and diagnostic scores for the model located at:
`d:\Athere\model\v2`

## Unified Benchmark Score

> [!IMPORTANT]
> **Composite Aether Score: 494.9 / 1000.0**
> 
> * **Quality Score**: 25.5 / 100.0 (Weight 4.0)
> * **Efficiency Score**: 91.5 / 100.0 (Weight 3.0)
> * **Speculative Decoding Score**: 13.9 / 100.0 (Weight 2.0)
> * **Gating Score**: 90.7 / 100.0 (Weight 1.0)

---

## 1. Task & Language Quality

| Metric | Measured Value | Score (Max 100) |
|---|---|---|
| Held-out Perplexity (t+1) | 49.88 | 86.4 |
| Coding Syntax Validity Rate | 30.0% | 30.0 |
| Domain Keyword Coverage | 2.2% | 10.9 |
| Real-World Functional Correctness | 0.0% (0/5) | 0.0 |
| Real-World Secure Remediation | 0.0% (0/3) | 0.0 |

---

## 2. Computational & Resource Efficiency

| Metric | Measured Value | Score (Max 100) |
|---|---|---|
| Inference Throughput | 6,534 tokens/sec | 100.0 |
| Time to First Token (TTFT) | 11.51 ms | 90.5 |
| MLA KV-Cache Savings | 81.2% | 81.2 |

* **Standard MHA KV Footprint**: 512 bytes/token (FP16)
* **AO-2 MLA Compressed Footprint**: 96 bytes/token (FP16)
* **KV Memory Compression Ratio**: 5.33x

---

## 3. MTP Speculative Decoding Analysis

Repurposing the model's parallel Multi-Token Prediction (MTP) head ($x_{t+2}$) as a native speculative draft generator yields the following performance:

| Metric | Measured Value | Score (Max 100) |
|---|---|---|
| Draft Token Acceptance Rate | 27.8% | 27.8 |
| Speculative Speedup Factor | 1.00x | 0.0 |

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

* **Average Local Routing Entropy**: 2.721 bits
* **Max Theoretical Entropy (Balanced)**: 3.000 bits

### Per-Layer Gating Analysis

| Layer | Expert Routing Entropy | Local Expert Utilizations |
|---|---|---|
| Layer 0 | 2.989 bits | Exp 0: 11%, Exp 1: 12%, Exp 2: 14%, Exp 3: 13%, Exp 4: 13%, Exp 5: 13%, Exp 6: 14%, Exp 7: 10% |
| Layer 1 | 2.914 bits | Exp 0: 13%, Exp 1: 20%, Exp 2: 7%, Exp 3: 18%, Exp 4: 14%, Exp 5: 10%, Exp 6: 10%, Exp 7: 8% |
| Layer 2 | 2.866 bits | Exp 0: 23%, Exp 1: 13%, Exp 2: 7%, Exp 3: 13%, Exp 4: 9%, Exp 5: 18%, Exp 6: 7%, Exp 7: 9% |
| Layer 3 | 2.609 bits | Exp 0: 14%, Exp 1: 5%, Exp 2: 5%, Exp 3: 36%, Exp 4: 6%, Exp 5: 7%, Exp 6: 19%, Exp 7: 9% |
| Layer 4 | 2.462 bits | Exp 0: 6%, Exp 1: 1%, Exp 2: 1%, Exp 3: 14%, Exp 4: 14%, Exp 5: 9%, Exp 6: 37%, Exp 7: 17% |
| Layer 5 | 2.486 bits | Exp 0: 3%, Exp 1: 2%, Exp 2: 31%, Exp 3: 16%, Exp 4: 4%, Exp 5: 26%, Exp 6: 3%, Exp 7: 13% |


---

## Appendix: Generation Previews

### Coding Outputs
**Prompt**: `Write a Python function to reverse a linked list.`

**Output**:
```python
def search_message(amount, val):
    for char in range(len(array)):
        if arr[k] < arr[k]:
            return True
        else:
            return False
            # return True 
    return True
```
* Tokens: 56 | Match Coverage: 14% | Syntax Valid: True

---

**Prompt**: `Write a function to check if a string is a palindrome.`

**Output**:
```python
class I'

max = [1, 2, 3, 4, 5, 6, 11]

def b(s1, x2, …, 2, 3, 
cding_[2, 3], [3, 2],
 
# Sort the list
def print(fibonacci([0],d2[2
```
* Tokens: 80 | Match Coverage: 17% | Syntax Valid: False

---



### Cybersecurity Outputs
**Prompt**: `Explain what SQL injection is and how to prevent it.`

**Output**:
Integer, Person: 150 0, 19, 7, 10, 9, 10]

* Tokens: 24 | Concept Coverage: 0% | Matches: 

---

**Prompt**: `What is a buffer overflow attack and how does it compromise a system?`

**Output**:
The footer and a pant to find the conut-</item_None


]
A:
1
First line 
Calculate the integrity about an integer n (1 ≤ n,ors).

The first line contains these a single line B respectively.

Output

Print a single integer — the number of determine since of the length of the malled "inoo

* Tokens: 100 | Concept Coverage: 0% | Matches: 

---



### Real-World Functional Correctness Preview
**Task**: `Write a Python function `add(a, b)` that returns the sum of a and b.`

**Output**:
```python
def generate_common_of_characters = {'name': 'Sheom'] = ''}


def find_message(data):
 return sorted_list
```
* Passed: False | Error: closing parenthesis ']' does not match opening parenthesis '{' (<string>, line 1)

---

**Task**: `Write a Python function `is_palindrome(s)` that returns True if string s is a palindrome (ignoring casing and spaces), and False otherwise.`

**Output**:
```python
import string

def dpPython

def md_substring(iligh):
    return string.ascio(string[0])
    return max_ange
```
* Passed: False | Error: expected '(' (<string>, line 3)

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
SELECT S&')


All the sample output to dading ased by a bsouth."
For self.close = srmail.

Oinde = regeemail
dary = pd.read_csv()

# 
color = Count(y_string)

# Print the data 2 
data = 'conv.from_equder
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
#!wwwd
# Split scrape BASMel:
order = tf = args.polor(pf_text)
print(sg_ddary_commit_matching = soup.split_(df.sorted(Oright))
      result.pop()
    return `Pr();

# BuemyRcalhi-'
def
```
* Passed Remediation: False | Failed Checks: Missing required pattern: 'subprocess.run', Missing required pattern: 'shell=False'

---


