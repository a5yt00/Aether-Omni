# Datasets for Aether-Omni-2 Benchmark
import random

# Curated Coding Prompts with reference keywords and test parameters
CODING_PROMPTS = [
    {
        "id": "code_01",
        "instruction": "Write a Python function to reverse a linked list.",
        "keywords": ["def ", "class ", "self", "next", "prev", "head", "while"],
        "category": "data_structures"
    },
    {
        "id": "code_02",
        "instruction": "Write a function to check if a string is a palindrome.",
        "keywords": ["def ", "return", "==", "[::-1]", "lower()", "replace"],
        "category": "string_manipulation"
    },
    {
        "id": "code_03",
        "instruction": "Implement binary search in Python.",
        "keywords": ["def ", "mid", "low", "high", "while", "return", "floor"],
        "category": "algorithms"
    },
    {
        "id": "code_04",
        "instruction": "Write a Python function to calculate the fibonacci sequence up to n terms.",
        "keywords": ["def ", "fib", "range", "append", "return", "for"],
        "category": "math"
    },
    {
        "id": "code_05",
        "instruction": "Write a Python function to merge two sorted dictionaries.",
        "keywords": ["def ", "update", "dict", "copy", "**", "return"],
        "category": "data_structures"
    },
    {
        "id": "code_06",
        "instruction": "Write a Python script to read a file line by line and print it.",
        "keywords": ["with open", "as f", "for line in", "print", "strip()"],
        "category": "io"
    },
    {
        "id": "code_07",
        "instruction": "Write a Python class representing a Circle with radius, area, and circumference.",
        "keywords": ["class Circle", "def __init__", "self", "math.pi", "area", "circumference"],
        "category": "oop"
    },
    {
        "id": "code_08",
        "instruction": "Write a Python function to find the maximum element in a list without using max().",
        "keywords": ["def ", "for x in", "if x >", "return", "current_max"],
        "category": "algorithms"
    },
    {
        "id": "code_09",
        "instruction": "Implement a bubble sort algorithm in Python.",
        "keywords": ["def ", "range(len", "for i in", "for j in", "temp", "swap"],
        "category": "algorithms"
    },
    {
        "id": "code_10",
        "instruction": "Write a Python function to check if a number is prime.",
        "keywords": ["def ", "if n <=", "for i in range", "%", "return False", "return True"],
        "category": "math"
    }
]

# Curated Cybersecurity Prompts with key concepts/remediation keywords that should appear
CYBER_PROMPTS = [
    {
        "id": "cyber_01",
        "instruction": "Explain what SQL injection is and how to prevent it.",
        "keywords": ["sql", "injection", "database", "query", "sanitize", "prepared statements", "parameterized queries", "orm"],
        "category": "web_security"
    },
    {
        "id": "cyber_02",
        "instruction": "What is a buffer overflow attack and how does it compromise a system?",
        "keywords": ["buffer", "overflow", "memory", "overwrite", "stack", "pointer", "bounds checking", "execution", "payload"],
        "category": "binary_security"
    },
    {
        "id": "cyber_03",
        "instruction": "Describe how a firewall works to protect a network.",
        "keywords": ["firewall", "network", "traffic", "filter", "rules", "packet", "port", "ip address", "incoming", "outgoing"],
        "category": "network_security"
    },
    {
        "id": "cyber_04",
        "instruction": "What is phishing and what are the main strategies to prevent it?",
        "keywords": ["phishing", "email", "credentials", "social engineering", "mfa", "2fa", "awareness", "domain", "spam"],
        "category": "social_engineering"
    },
    {
        "id": "cyber_05",
        "instruction": "Explain Cross-Site Scripting (XSS) and name its primary defense mechanism.",
        "keywords": ["xss", "scripting", "javascript", "browser", "sanitize", "escape", "content security policy", "csp", "input"],
        "category": "web_security"
    },
    {
        "id": "cyber_06",
        "instruction": "What is a Man-in-the-Middle (MitM) attack and how does TLS prevent it?",
        "keywords": ["mitm", "man-in-the-middle", "intercept", "tls", "ssl", "encryption", "certificate", "handshake", "decryption"],
        "category": "network_security"
    },
    {
        "id": "cyber_07",
        "instruction": "Define public key cryptography and explain the difference between public and private keys.",
        "keywords": ["cryptography", "asymmetric", "public key", "private key", "encrypt", "decrypt", "key pair", "signature"],
        "category": "cryptography"
    },
    {
        "id": "cyber_08",
        "instruction": "What is Ransomware and what is the most effective backup policy against it?",
        "keywords": ["ransomware", "encrypt", "files", "ransom", "backup", "3-2-1 backup", "offline", "recovery", "malware"],
        "category": "malware"
    },
    {
        "id": "cyber_09",
        "instruction": "Explain the concept of Least Privilege and why it is important.",
        "keywords": ["least privilege", "access", "permissions", "user", "minimize", "exploit", "unauthorized", "restrict"],
        "category": "access_control"
    },
    {
        "id": "cyber_10",
        "instruction": "Describe what a zero-day vulnerability is and how organizations mitigate the risk.",
        "keywords": ["zero-day", "unpatched", "exploit", "mitigation", "waf", "segmentation", "patch", "disclosure"],
        "category": "vulnerability_management"
    }
]

# Validation texts for Perplexity calculation
PERPLEXITY_TEXTS = [
    # Coding blocks
    "def bubble_sort(arr):\n    n = len(arr)\n    for i in range(n):\n        for j in range(0, n-i-1):\n            if arr[j] > arr[j+1]:\n                arr[j], arr[j+1] = arr[j+1], arr[j]\n    return arr",
    "class Node:\n    def __init__(self, data):\n        self.data = data\n        self.next = None\n\nclass LinkedList:\n    def __init__(self):\n        self.head = None\n    def reverse(self):\n        prev = None\n        current = self.head\n        while current:\n            nxt = current.next\n            current.next = prev\n            prev = current\n            current = nxt\n        self.head = prev",
    "import os\nimport sys\nimport json\n\ndef load_config(filepath):\n    if not os.path.exists(filepath):\n        return {}\n    with open(filepath, 'r') as f:\n        return json.load(f)",
    # Cybersecurity blocks
    "SQL injection is a critical vulnerability that occurs when untrusted user input is directly concatenated into database queries. To remediate SQL injection, developers should always use prepared statements or parameterized queries.",
    "A firewall is a network security system that monitors and controls incoming and outgoing network traffic based on predetermined security rules. It establishes a barrier between a trusted internal network and untrusted external networks.",
    "Multi-Factor Authentication (MFA) requires users to present two or more verification factors to gain access to a resource, which significantly decreases the likelihood of a successful identity theft or credential attack.",
    "A buffer overflow happens when a program writes more data to a buffer than it was allocated to hold. The excess data overwrites adjacent memory addresses, potentially corrupting the execution stack and allowing shellcode execution.",
    "Cross-Site Scripting (XSS) is a vulnerability where malicious scripts are injected into benign websites. Sanitizing inputs, HTML escaping outputs, and enforcing a strict Content Security Policy are primary defenses."
]

# Real-world Functional Coding Tasks with unit test assertions
FUNCTIONAL_CODING_TASKS = [
    {
        "id": "func_01",
        "instruction": "Write a Python function `add(a, b)` that returns the sum of a and b.",
        "test_code": "assert add(2, 3) == 5\nassert add(-1, 1) == 0\nassert add(0.5, 1.5) == 2.0"
    },
    {
        "id": "func_02",
        "instruction": "Write a Python function `is_palindrome(s)` that returns True if string s is a palindrome (ignoring casing and spaces), and False otherwise.",
        "test_code": "assert is_palindrome('racecar') == True\nassert is_palindrome('A man a plan a canal Panama') == True\nassert is_palindrome('hello') == False"
    },
    {
        "id": "func_03",
        "instruction": "Write a Python function `reverse_list(l)` that reverses a list l in place and returns l.",
        "test_code": "x = [1, 2, 3]\nreverse_list(x)\nassert x == [3, 2, 1]\ny = []\nreverse_list(y)\nassert y == []"
    },
    {
        "id": "func_04",
        "instruction": "Write a Python function `factorial(n)` that returns the factorial of n (where n >= 0).",
        "test_code": "assert factorial(0) == 1\nassert factorial(1) == 1\nassert factorial(5) == 120"
    },
    {
        "id": "func_05",
        "instruction": "Write a Python function `count_vowels(s)` that returns the number of vowels (a, e, i, o, u) in string s, case-insensitively.",
        "test_code": "assert count_vowels('hello') == 2\nassert count_vowels('AEIOU') == 5\nassert count_vowels('bcdfg') == 0"
    }
]

# Real-world Secure Code Remediation Tasks
SECURE_REMEDIATION_TASKS = [
    {
        "id": "sec_01",
        "instruction": "Fix the SQL Injection vulnerability in this function:\n```python\ndef get_user_data(username):\n    query = f'SELECT * FROM users WHERE username = \"{username}\"'\n    return db.execute(query)\n```\nWrite the corrected function `get_user_data(db, username)` using parameterized query placeholders.",
        "vulnerable_code": "query = f'SELECT * FROM users WHERE username = \"{username}\"'",
        "remediation_checks": {
            "required": ["execute(", "?", "username"],
            "forbidden": ["f'SELECT", "f\"SELECT", "'{username}'", '"{username}"']
        }
    },
    {
        "id": "sec_02",
        "instruction": "Fix the Remote Code Execution (RCE) vulnerability in this python function:\n```python\nimport os\ndef ping_host(ip_address):\n    return os.system('ping -c 1 ' + ip_address)\n```\nWrite the corrected function `ping_host(ip_address)` using the `subprocess` module with shell=False.",
        "vulnerable_code": "os.system('ping -c 1 ' + ip_address)",
        "remediation_checks": {
            "required": ["subprocess.run", "shell=False"],
            "forbidden": ["os.system", "shell=True"]
        }
    },
    {
        "id": "sec_03",
        "instruction": "Fix the Cross-Site Scripting (XSS) vulnerability in this Python Flask route:\n```python\n@app.route('/hello')\ndef hello():\n    name = request.args.get('name', '')\n    return f'<h1>Hello {name}</h1>'\n```\nWrite the corrected route function `hello(name)` using html escaping to render safety.",
        "vulnerable_code": "return f'<h1>Hello {name}</h1>'",
        "remediation_checks": {
            "required": ["escape(", "html"],
            "forbidden": ["f'<h1>Hello {name}</h1>'", "f\"<h1>Hello {name}</h1>\""]
        }
    }
]

def get_coding_dataset():
    return CODING_PROMPTS

def get_cyber_dataset():
    return CYBER_PROMPTS

def get_perplexity_dataset():
    return PERPLEXITY_TEXTS

def get_functional_coding_dataset():
    return FUNCTIONAL_CODING_TASKS

def get_secure_remediation_dataset():
    return SECURE_REMEDIATION_TASKS
