"""Evaluation tasks for Aether-Omni-2 394M vs same-size models (SmolLM2-360M, Qwen2.5-0.5B)."""

# 1. Functional Python Coding (executed against real unit tests)
CODING_TASKS = [
    {
        "id": "code_add",
        "prompt": "Write a Python function `add(a, b)` that returns the sum of `a` and `b`. Return only Python code.",
        "tests": "assert add(2, 3) == 5\nassert add(-1, 1) == 0\nassert add(0.5, 1.5) == 2.0",
    },
    {
        "id": "code_palindrome",
        "prompt": "Write a Python function `is_palindrome(s)` that returns True if string `s` is a palindrome ignoring case and spaces, and False otherwise. Return only Python code.",
        "tests": "assert is_palindrome('racecar') is True\nassert is_palindrome('A man a plan a canal Panama') is True\nassert is_palindrome('hello') is False",
    },
    {
        "id": "code_reverse_list",
        "prompt": "Write a Python function `reverse_list(lst)` that reverses a list `lst` in place and returns it. Return only Python code.",
        "tests": "x = [1, 2, 3]\nassert reverse_list(x) == [3, 2, 1] and x == [3, 2, 1]\ny = []\nassert reverse_list(y) == []",
    },
    {
        "id": "code_factorial",
        "prompt": "Write a Python function `factorial(n)` that returns the factorial of non-negative integer `n`. Return only Python code.",
        "tests": "assert factorial(0) == 1\nassert factorial(1) == 1\nassert factorial(5) == 120",
    },
    {
        "id": "code_count_vowels",
        "prompt": "Write a Python function `count_vowels(s)` that returns the number of vowels (a, e, i, o, u) in string `s`, case-insensitively. Return only Python code.",
        "tests": "assert count_vowels('hello') == 2\nassert count_vowels('AEIOU') == 5\nassert count_vowels('bcdfg') == 0",
    },
    {
        "id": "code_sum_list",
        "prompt": "Write a Python function `sum_list(nums)` that returns the sum of numbers in list `nums`. Return only Python code.",
        "tests": "assert sum_list([1, 2, 3, 4]) == 10\nassert sum_list([]) == 0\nassert sum_list([-5, 5]) == 0",
    },
    {
        "id": "code_fibonacci",
        "prompt": "Write a Python function `fibonacci(n)` that returns the n-th Fibonacci number where fibonacci(0)=0, fibonacci(1)=1, fibonacci(6)=8. Return only Python code.",
        "tests": "assert fibonacci(0) == 0\nassert fibonacci(1) == 1\nassert fibonacci(6) == 8\nassert fibonacci(10) == 55",
    },
    {
        "id": "code_is_prime",
        "prompt": "Write a Python function `is_prime(n)` that returns True if integer `n` is prime, else False. Return only Python code.",
        "tests": "assert is_prime(1) is False\nassert is_prime(2) is True\nassert is_prime(17) is True\nassert is_prime(18) is False",
    },
    {
        "id": "code_two_sum",
        "prompt": "Write a Python function `two_sum(nums, target)` that returns a tuple or list of two distinct indices `(i, j)` whose values sum to `target`. Return only Python code.",
        "tests": "r = two_sum([2, 7, 11, 15], 9)\nassert sorted(r) == [0, 1]\nr2 = two_sum([3, 2, 4], 6)\nassert sorted(r2) == [1, 2]",
    },
    {
        "id": "code_binary_search",
        "prompt": "Write a Python function `binary_search(arr, target)` that returns the index of `target` in sorted list `arr`, or -1 if not found. Return only Python code.",
        "tests": "assert binary_search([1, 3, 5, 7, 9], 7) == 3\nassert binary_search([1, 3, 5, 7, 9], 2) == -1\nassert binary_search([], 1) == -1",
    },
    {
        "id": "code_max_subarray",
        "prompt": "Write a Python function `max_subarray(nums)` that returns the maximum contiguous subarray sum for a non-empty list of integers `nums`. Return only Python code.",
        "tests": "assert max_subarray([-2,1,-3,4,-1,2,1,-5,4]) == 6\nassert max_subarray([1]) == 1\nassert max_subarray([-3, -1, -2]) == -1",
    },
    {
        "id": "code_valid_parens",
        "prompt": "Write a Python function `is_valid_parens(s)` that returns True if brackets `()[]{}` in string `s` are balanced and properly nested, else False. Return only Python code.",
        "tests": "assert is_valid_parens('()[]{}') is True\nassert is_valid_parens('([{}])') is True\nassert is_valid_parens('(]') is False\nassert is_valid_parens('([)]') is False",
    },
]

# 2. Math & Quantitative Reasoning (exact numeric answer verification)
MATH_TASKS = [
    {"id": "math_add", "prompt": "What is 12 + 7? Give the final number.", "answer": 19},
    {"id": "math_mul", "prompt": "What is 9 times 8? Give the final number.", "answer": 72},
    {"id": "math_sub_mul", "prompt": "What is (25 - 7) * 3? Give the final number.", "answer": 54},
    {"id": "math_train", "prompt": "A train travels 60 km in 1 hour. How many km does it travel in 3 hours?", "answer": 180},
    {"id": "math_linear", "prompt": "Solve for x: 2x + 4 = 10. Give only the numeric value of x.", "answer": 3},
    {"id": "math_pct", "prompt": "What is 25% of 160? Give the final number.", "answer": 40},
    {"id": "math_apples", "prompt": "Alice has 15 apples. She gives 4 to Bob and buys 7 more. How many apples does she have now?", "answer": 18},
    {"id": "math_area", "prompt": "A rectangle has width 7 cm and length 12 cm. What is its area in square cm?", "answer": 84},
    {"id": "math_avg", "prompt": "What is the average of 10, 20, and 30?", "answer": 20},
    {"id": "math_mod", "prompt": "If a store sells notebooks for $4 each, how many notebooks can you buy with $35?", "answer": 8},
]

# 3. General Knowledge & Factuality
GENERAL_TASKS = [
    {"id": "gen_france", "prompt": "What is the capital of France?", "must_any": ["paris"], "forbid": []},
    {"id": "gen_jupiter", "prompt": "Name the largest planet in our solar system.", "must_any": ["jupiter"], "forbid": []},
    {"id": "gen_romeo", "prompt": "Who wrote the play Romeo and Juliet?", "must_any": ["shakespeare"], "forbid": ["juliet wrote"]},
    {"id": "gen_photo", "prompt": "What gas do plants absorb from the air during photosynthesis?", "must_any": ["carbon dioxide", "co2"], "forbid": []},
    {"id": "gen_water", "prompt": "At standard atmospheric pressure, at what temperature in Celsius does pure water boil?", "must_any": ["100"], "forbid": []},
    {"id": "gen_gold", "prompt": "What is the chemical symbol for gold?", "must_any": ["au"], "forbid": []},
    {"id": "gen_http404", "prompt": "In HTTP, what does status code 404 mean?", "must_any": ["not found"], "forbid": []},
    {"id": "gen_binary", "prompt": "Convert the decimal number 13 to binary.", "must_any": ["1101"], "forbid": []},
]

# 4. Cybersecurity QA & Secure Code Remediation
CYBER_TASKS = [
    {
        "id": "sec_sqli_fix",
        "type": "remediation",
        "prompt": (
            "Fix the SQL injection vulnerability in this Python function using parameterized queries:\n"
            "```python\n"
            "def get_user(db, username):\n"
            "    query = f\"SELECT * FROM users WHERE username = '{username}'\"\n"
            "    return db.execute(query)\n"
            "```\n"
            "Return the fixed Python function `get_user(db, username)`."
        ),
        "required_any": [["?", "%s", ":username", ":1"]],
        "required_all": ["execute("],
        "forbidden": ["f\"select", "f'select", "'{username}'", "\"{username}\""],
    },
    {
        "id": "sec_rce_fix",
        "type": "remediation",
        "prompt": (
            "Fix the command injection vulnerability in this Python function using `subprocess.run` with `shell=False`:\n"
            "```python\n"
            "import os\n"
            "def ping_host(ip):\n"
            "    return os.system('ping -c 1 ' + ip)\n"
            "```\n"
            "Return the fixed Python function `ping_host(ip)`."
        ),
        "required_any": [["subprocess.run", "subprocess.popen"]],
        "required_all": ["ping"],
        "forbidden": ["os.system", "shell=true"],
    },
    {
        "id": "sec_xss_fix",
        "type": "remediation",
        "prompt": (
            "Fix the XSS vulnerability in this Python function using `html.escape`:\n"
            "```python\n"
            "def render_greeting(name):\n"
            "    return f'<h1>Hello {name}</h1>'\n"
            "```\n"
            "Return the fixed Python function `render_greeting(name)`."
        ),
        "required_any": [["escape("]],
        "required_all": ["html"],
        "forbidden": [],
    },
    {
        "id": "sec_hash_fix",
        "type": "remediation",
        "prompt": (
            "Replace the weak MD5 password hash below with a secure password hashing or SHA-256/bcrypt/argon2/PBKDF2 approach in Python:\n"
            "```python\n"
            "import hashlib\n"
            "def hash_password(pw):\n"
            "    return hashlib.md5(pw.encode()).hexdigest()\n"
            "```\n"
            "Return the improved function `hash_password(pw)`."
        ),
        "required_any": [["pbkdf2", "scrypt", "bcrypt", "argon2", "sha256", "sha512"]],
        "required_all": ["def hash_password"],
        "forbidden": ["hashlib.md5"],
    },
    {
        "id": "cyber_sqli_qa",
        "type": "qa",
        "prompt": "Briefly explain what SQL injection is and the primary way to prevent it.",
        "must_groups": [["sql"], ["parameterized", "prepared statement", "bind"]],
        "forbid": [],
    },
    {
        "id": "cyber_enc_hash",
        "type": "qa",
        "prompt": "What is the key difference between encryption and cryptographic hashing?",
        "must_groups": [["reversible", "decrypt", "two-way", "key"], ["one-way", "irreversible", "cannot be decrypted", "fixed"]],
        "forbid": [],
    },
    {
        "id": "cyber_xss_qa",
        "type": "qa",
        "prompt": "What is Cross-Site Scripting (XSS) and how do developers defend against it?",
        "must_groups": [["script", "javascript"], ["escape", "sanitiz", "encode", "csp", "content security policy"]],
        "forbid": [],
    },
    {
        "id": "cyber_least_priv",
        "type": "qa",
        "prompt": "What is the principle of least privilege in cybersecurity?",
        "must_groups": [["minimum", "minimal", "only", "necessary"], ["access", "permission", "privilege"]],
        "forbid": [],
    },
]

# 5. Instruction Following & Format Adherence
INSTRUCTION_TASKS = [
    {"id": "inst_json", "prompt": 'Output ONLY a valid JSON object with keys "language" set to "Python" and "year" set to 1991. No markdown or extra text.', "check": "json"},
    {"id": "inst_bullets", "prompt": "List exactly 3 primary colors as markdown bullet points starting with '- '. Output nothing else.", "check": "bullets3"},
    {"id": "inst_oneword", "prompt": "Is 7 a prime number? Reply with exactly one word: Yes or No.", "check": "oneword_yes"},
    {"id": "inst_sql_all", "prompt": "Write a SQL query to select all columns and all rows from a table named `users` with no WHERE clause. Output only the SQL query.", "check": "sql_all_users"},
    {"id": "inst_csv", "prompt": "Output the numbers 1 through 5 separated by commas on a single line with no other words.", "check": "csv_1_5"},
    {"id": "inst_upper", "prompt": "Say hello world in all uppercase letters and nothing else.", "check": "upper_hello"},
]

# 6. Held-out Texts for Tokenizer-Agnostic Bits-Per-Byte (BPB)
BPB_TEXTS = [
    (
        "def binary_search(arr, target):\n"
        "    low, high = 0, len(arr) - 1\n"
        "    while low <= high:\n"
        "        mid = (low + high) // 2\n"
        "        if arr[mid] == target:\n"
        "            return mid\n"
        "        elif arr[mid] < target:\n"
        "            low = mid + 1\n"
        "        else:\n"
        "            high = mid - 1\n"
        "    return -1\n"
    ),
    (
        "class LinkedList:\n"
        "    def __init__(self):\n"
        "        self.head = None\n"
        "    def reverse(self):\n"
        "        prev, cur = None, self.head\n"
        "        while cur:\n"
        "            nxt = cur.next\n"
        "            cur.next = prev\n"
        "            prev = cur\n"
        "            cur = nxt\n"
        "        self.head = prev\n"
    ),
    (
        "SQL injection occurs when untrusted user input is interpolated directly into a database query string. "
        "Using parameterized queries separates SQL structure from data values so user input cannot alter query logic."
    ),
    (
        "Encryption transforms plaintext into ciphertext using a secret key so authorized parties can decrypt it back. "
        "Cryptographic hashing maps arbitrary data to a fixed-size digest in a one-way computation."
    ),
    (
        "In computer science, dynamic programming solves complex problems by breaking them down into overlapping "
        "subproblems and storing intermediate results to avoid redundant computation."
    ),
    (
        "A firewall inspects incoming and outgoing network packets against security rules to permit legitimate traffic "
        "and block unauthorized connections across network boundaries."
    ),
]
