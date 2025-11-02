#!/usr/bin/env python3
"""
Demo: 展示使用 set 存储 special tokens 导致的非确定性问题
"""
import re
import sys

def test_with_set():
    """使用 set 存储 special tokens - 会导致非确定性"""
    # 定义重叠的 special tokens
    special_tokens_list = ["<|endoftext|>", "<|endoftext|><|endoftext|>"]
    special_tokens_set = set(special_tokens_list)  # 转成 set - 这是问题所在！

    # 构造正则表达式（迭代 set 的顺序是不确定的）
    pattern = "|".join(re.escape(st) for st in special_tokens_set)

    # 编译正则表达式
    splitter = re.compile(f'({pattern})')

    # 测试文本
    test_string = "Hello <|endoftext|><|endoftext|> world"

    # 分割文本
    parts = splitter.split(test_string)

    # 统计匹配到多少个 special tokens
    matched_tokens = [p for p in parts if p in special_tokens_list]
    count_single = matched_tokens.count("<|endoftext|>")
    count_double = matched_tokens.count("<|endoftext|><|endoftext|>")

    print(f"正则模式: {pattern}")
    print(f"分割结果: {parts}")
    print(f"匹配到 '<|endoftext|>': {count_single} 个")
    print(f"匹配到 '<|endoftext|><|endoftext|>': {count_double} 个")

    if count_single == 2 and count_double == 0:
        print("❌ 错误：双token被拆成了两个单token！")
    elif count_single == 0 and count_double == 1:
        print("✓ 正确：双token被识别为一个整体")

    return parts

def test_with_sorted_list():
    """使用排序后的 list - 确定性���"""
    # 定义重叠的 special tokens
    special_tokens = ["<|endoftext|>", "<|endoftext|><|endoftext|>"]

    # 按长度降序排序（长的在前）
    sorted_tokens = sorted(special_tokens, key=lambda x: -len(x))

    # 构造正则表达式
    pattern = "|".join(re.escape(st) for st in sorted_tokens)

    # 编译正则表达式
    splitter = re.compile(f'({pattern})')

    # 测试文本
    test_string = "Hello <|endoftext|><|endoftext|> world"

    # 分割文本
    parts = splitter.split(test_string)

    # 统计匹配到多少个 special tokens
    matched_tokens = [p for p in parts if p in special_tokens]
    count_single = matched_tokens.count("<|endoftext|>")
    count_double = matched_tokens.count("<|endoftext|><|endoftext|>")

    print(f"正则模式: {pattern}")
    print(f"分割结果: {parts}")
    print(f"匹配到 '<|endoftext|>': {count_single} 个")
    print(f"匹配到 '<|endoftext|><|endoftext|>': {count_double} 个")
    print("✓ 正确：双token总是被识别为一个整体")

    return parts

if __name__ == "__main__":
    print("=" * 70)
    print("问题演示：使用 set 会导致非确定性")
    print("=" * 70)
    print()
    print("【问题】使用 set 存储 special tokens")
    print("-" * 70)
    test_with_set()
    print()
    print("⚠️  注意：上面的结果取决于 Python 的 hash 随机化。")
    print("    如果短的 token 在正则模式中排在前面，双token会被错误地拆分！")
    print()
    print("【关键问题】不同的 hash seed 会产生不同的结果：")
    print("-" * 70)
    print("例如��")
    print("  - PYTHONHASHSEED=0  → 模式: <|endoftext|>|<|endoftext|><|endoftext|>")
    print("                        结果: ❌ 拆成2个单token")
    print()
    print("  - PYTHONHASHSEED=42 → 模式: <|endoftext|><|endoftext|>|<|endoftext|>")
    print("                        结果: ✓ 识别为1个双token")
    print()
    print("这就是为什么你的测试有时通过，有时失败！")
    print()

    print("=" * 70)
    print("解决方案：使用排序后的 list")
    print("=" * 70)
    print()
    print("【解决方案】按长度降序排序（长的在前）")
    print("-" * 70)
    test_with_sorted_list()
    print()
    print("✓ 通过排序确保长的 token 总是优先匹配，避免了非确定性问题！")

