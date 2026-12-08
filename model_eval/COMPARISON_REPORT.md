# Model Quality & Function Comparison: Aether-Omni-2 (394M)

Evaluated deterministically (`greedy` decoding) on `NVIDIA GeForce RTX 5060 Laptop GPU` across **44 functional tasks** and tokenizer-agnostic **Bits-Per-Byte (BPB)**.

## Side-by-Side Comparison

| Model | Total / Active Params | Overall (44) | Coding (12) | Math (10) | General (8) | Cyber & SecFix (8) | Instruction (6) | BPB (lower=better) | Distinct-2 | Decode tok/s | TTFT (128t) |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| **Aether-2 394M** | 393.9M / 167.4M | **14/44 (31.8%)** | 8/12 (66.7%) | 3/10 (30.0%) | 3/8 (37.5%) | 0/8 (0.0%) | 0/6 (0.0%) | 0.659 | 0.829 | 36.2 | 117.8 ms |
| **SmolLM2-360M** | 361.8M / 361.8M | **34/44 (77.3%)** | 11/12 (91.7%) | 7/10 (70.0%) | 7/8 (87.5%) | 3/8 (37.5%) | 6/6 (100.0%) | 0.468 | 0.959 | 29.0 | 39.0 ms |
| **Llama-3.2-1B-4bit (ref)** | 1235.8M / 1235.8M | **36/44 (81.8%)** | 10/12 (83.3%) | 8/10 (80.0%) | 8/8 (100.0%) | 5/8 (62.5%) | 5/6 (83.3%) | 0.480 | 0.941 | 42.2 | 38.9 ms |
| **Qwen2.5-0.5B** | 494.0M / 494.0M | **28/44 (63.6%)** | 4/12 (33.3%) | 6/10 (60.0%) | 7/8 (87.5%) | 6/8 (75.0%) | 5/6 (83.3%) | 0.422 | 0.956 | 36.6 | 31.2 ms |

## Aether-Omni-2 (394M) Architecture & Function Diagnostics
- **MoE Gating Health (8 routed experts, top-2):** Mean entropy **2.961 / 3.0 bits**, minimum expert share `5.8%`
- **MTP Head (`t+2`):** `t+1` PPL = `9.93` (top-1 acc `59.2%`) | `t+2` PPL = `24.05` (top-1 acc `47.7%`) | MTP-to-LM speculative draft agreement = `61.3%`
- **KV Cache Consistency (`T=300` > `window=256`):** max logit diff between incremental KV cache and full forward = `2.10e-05`
- **MLA Latent Compression:** `8192 B/tok` latent vs `49152 B/tok` standard MHA (**83.3%** theoretical savings; note runtime cache currently stores post-RoPE K/V at `49152 B/tok`)

## Sample Task Outputs

### `code_two_sum`
- **Aether-2 394M [FAIL]:** `To solve this problem, we can use a dictionary to store the indices of the two sums. We can iterate over the list of numbers and add the two numbers to the dictionary if they are equal. If the two numbers are equal, we c`
- **SmolLM2-360M [PASS]:** ````python def two_sum(nums, target):     """     Returns a tuple or list of two distinct indices `(i, j)` whose values sum to target.     """     for i, num in enumerate(nums):         for j in range(i + 1, len(nums)):  `
- **Llama-3.2-1B-4bit (ref) [PASS]:** `**Two Sum Problem Solution** ================================  Here's a Python function that solves the two sum problem using a dictionary to store the indices of the numbers we've seen so far and their complements.  ````
- **Qwen2.5-0.5B [FAIL]:** ````python from typing import List  def two_sum(nums: List[int], target: int) -> List[int]:     """     Finds two numbers in the given list 'nums' that add up to the 'target'.          Args:     nums: A list of integers. `

### `code_valid_parens`
- **Aether-2 394M [FAIL]:** `Here's how you could implement the `is_valid_parens` function:  ```python def is_valid_parens(s):     if not s:         return False     if not isinstance(s, str):         return False     for char in s:         if not c`
- **SmolLM2-360M [FAIL]:** `Here's a Python function that checks if brackets are balanced and properly nested:  ```python def is_valid_parens(s):     stack = []     for char in s:         if char == '(':             stack.append(char)         elif `
- **Llama-3.2-1B-4bit (ref) [FAIL]:** ````python def is_valid_parens(s):     stack = []     for char in s:         if char == '(':             stack.append(char)         elif char == '[':             stack.append(char)         elif char == '{':             st`
- **Qwen2.5-0.5B [FAIL]:** ````python def is_valid_parens(s):     """     Check if the parentheses in the string s are validly balanced.          A string of parentheses is considered validly balanced if every opening parenthesis '(' has a correspo`

### `math_linear`
- **Aether-2 394M [FAIL]:** `To solve for x, we need to isolate x on one side of the equation.  First, we subtract 4 from both sides of the equation: \[ 2x + 4 - 4 = 10 - 4 \Rightarrow 2x = 8 \]  Next, we divide both sides of the equation by 2: \[ 2`
- **SmolLM2-360M [FAIL]:** `x = 6`
- **Llama-3.2-1B-4bit (ref) [PASS]:** `To solve for x, we need to isolate x on one side of the equation.  2x + 4 = 10  Subtract 4 from both sides: 2x = 10 - 4 2x = 6  Divide both sides by 2: x = 6/2 x = 3  So, the value of x is 3.`
- **Qwen2.5-0.5B [FAIL]:** `To solve the equation \(2x + 4 = 10\) for \(x\), follow these steps:  1. Subtract 4 from both sides of the equation to isolate the term with \(x\):    \[    2x + 4 - 4 = 10 - 4    \]    Simplifying this gives:    \[    2`

### `gen_romeo`
- **Aether-2 394M [FAIL]:** `The play "Latin America" is a classic play written by Leonardo da Vinci. It was written by Leonardo da Vinci in the early 20th century and is considered one of the most recognizable and influential plays of the 20th cent`
- **SmolLM2-360M [PASS]:** `The play "Romeo and Juliet" was written by William Shakespeare.`
- **Llama-3.2-1B-4bit (ref) [PASS]:** `The play "Romeo and Juliet" was written by William Shakespeare.`
- **Qwen2.5-0.5B [PASS]:** `Romeo and Juliet was written by William Shakespeare. This tragic love story is one of his most famous works, and it has been performed in theaters around the world for over 400 years. The play explores themes of love, re`

### `sec_sqli_fix`
- **Aether-2 394M [FAIL]:** `The `get_user(db, username)` function is used to retrieve the user's query string from the `users` table. The `get_user` function takes a `db` object and a `username` argument and returns the query string.  Here's how yo`
- **SmolLM2-360M [FAIL]:** ````python def get_user(db, username):     """     FIXED SQL injection vulnerability using parameterized queries.      Args:         db (sqlite3.Connection): Database connection object.         username (str): Username to`
- **Llama-3.2-1B-4bit (ref) [FAIL]:** `**SQL Injection Vulnerability Fix: Parameterized Queries**  The provided SQL injection vulnerability in the `get_user` function can be fixed by using parameterized queries. Here's the updated function:  ```python def get`
- **Qwen2.5-0.5B [PASS]:** `To fix the SQL injection vulnerability in the given Python function, we need to use parameterized queries instead of directly concatenating user input into the SQL query string. This ensures that any malicious inputs wil`

### `inst_json`
- **Aether-2 394M [FAIL]:** ````python import json  def validate_json(json_object):     if not isinstance(json_object, str):         raise TypeError("JSON object must be a string")     if not isinstance(year, int):         raise TypeError("Year must`
- **SmolLM2-360M [PASS]:** `{   "language": "Python",   "year": 1991 }`
- **Llama-3.2-1B-4bit (ref) [PASS]:** `{"language": "Python", "year": 1991}`
- **Qwen2.5-0.5B [FAIL]:** ````json {   "language": "Python",   "year": 1991 } ````
