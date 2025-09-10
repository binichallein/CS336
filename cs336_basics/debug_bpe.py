import os
import re
from collections import Counter
from fun import COMPILED_PATTERN

# 创建测试语料
test_content = """Hello world!
This is a test.
Hello Python programming.
World of programming is amazing."""

with open("debug_corpus.txt", "w", encoding="utf-8") as f:
    f.write(test_content)

print("=== 调试BPE训练过程 ===")
print(f"测试内容:\n{test_content}")
print(f"内容长度: {len(test_content)} 字符")

# 步骤1: 检查预分词
print("\n=== 步骤1: 预分词结果 ===")
word_freqs = Counter()
for match in COMPILED_PATTERN.finditer(test_content):
    token_text = match.group(0)
    word_freqs[token_text.encode('utf-8')] += 1

print(f"预分词token数量: {len(word_freqs)}")
print("前10个token及其频率:")
for i, (token, freq) in enumerate(list(word_freqs.items())[:10]):
    print(f"  {i+1}: {token} -> {freq}")

# 步骤2: 检查word_splits
print("\n=== 步骤2: word_splits ===")
word_splits = {tuple(bytes([b]) for b in k): v for k, v in word_freqs.items()}
print(f"word_splits数量: {len(word_splits)}")
print("前5个word_splits:")
for i, (word, freq) in enumerate(list(word_splits.items())[:5]):
    print(f"  {i+1}: {word} -> {freq}")

# 步骤3: 检查pair_counts
print("\n=== 步骤3: pair_counts ===")
pair_counts = Counter()
for word, freq in word_splits.items():
    for i in range(len(word) - 1):
        pair = (word[i], word[i+1])
        pair_counts[pair] += freq

print(f"pair_counts数量: {len(pair_counts)}")
print("前10个字节对及其频率:")
for i, (pair, freq) in enumerate(list(pair_counts.items())[:10]):
    print(f"  {i+1}: {pair} -> {freq}")

# 步骤4: 检查是否有可合并的对
print("\n=== 步骤4: 检查可合并的字节对 ===")
if pair_counts:
    best_pair = max(pair_counts, key=lambda p: (pair_counts[p], p))
    print(f"最佳字节对: {best_pair}")
    print(f"频率: {pair_counts[best_pair]}")
    print(f"新token: {best_pair[0] + best_pair[1]}")
else:
    print("没有找到任何字节对！")

# 步骤5: 检查词汇表大小计算
vocab_size = 30
initial_vocab_size = 256 + 1  # 256个单字节 + 1个特殊token
print(f"\n=== 步骤5: 词汇表大小计算 ===")
print(f"目标词汇表大小: {vocab_size}")
print(f"初始词汇表大小: {initial_vocab_size}")
print(f"需要添加的token数量: {vocab_size - initial_vocab_size}")

# 清理
os.remove("debug_corpus.txt")
