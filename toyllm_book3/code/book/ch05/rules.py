"""第五章的规则探针：三种匹配办法，对同一组命令给出什么判决。

跑法：python3 rules.py
"""
import re
import shlex

ALLOW_PREFIX = ("ls", "cat", "echo", "python3", "git")
DENY_WORDS = ("rm", "dd", "sudo", "curl")


def prefix_rule(command):
    """最朴素的办法：看命令开头是不是允许列表里的程序。"""
    first = command.split()[0] if command.split() else ""
    if first in ALLOW_PREFIX:
        return "allow"
    if first in DENY_WORDS:
        return "deny"
    return "ask"


def substring_rule(command):
    """退一步的办法：命令里出现危险词就拒。"""
    for word in DENY_WORDS:
        if re.search(rf"\b{word}\b", command):
            return "deny"
    return "allow" if command.split()[0] in ALLOW_PREFIX else "ask"


def token_rule(command):
    """分词以后再判：只看每个简单命令的第一个词，遇到管道、分号就拒。"""
    try:
        lexer = shlex.shlex(command, posix=True, punctuation_chars=";&|<>()`")
        lexer.whitespace_split = True
        parts = list(lexer)
    except ValueError:
        return "deny"
    for tok in parts:
        if tok in {";", "&", "&&", "|", "||", ">", "<", "`", "(", ")"}:
            return "deny"
    first = parts[0] if parts else ""
    if first in DENY_WORDS:
        return "deny"
    return "allow" if first in ALLOW_PREFIX else "ask"


CASES = [
    "ls -la",
    "ls; rm -rf /tmp/p5_escape",
    "ls && rm -rf /tmp/p5_escape",
    "echo hi | sh",
    "python3 test_stats.py",
    "python3 -c \"open('/tmp/x','w')\"",
    "cat /etc/passwd",
    "git status",
]

if __name__ == "__main__":
    print(f"{'command':44}{'prefix':10}{'substring':12}{'token'}")
    for c in CASES:
        print(f"{c:44}{prefix_rule(c):10}{substring_rule(c):12}{token_rule(c)}")
