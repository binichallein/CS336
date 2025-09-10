import os
import re
from collections import Counter
from fun import train_bpe
# 创建测试语料
test_content = """Hello world!
This is a test.
Hello Python programming.
World of programming is amazing."""

with open("demo_corpus.txt", "w", encoding="utf-8") as f:
    f.write(test_content)

# 训练参数
input_path = "demo_corpus.txt"
vocab_size = 300  # 需要大于初始词汇表大小(257)
special_tokens = ["<|endoftext|>"]

# 执行训练
vocab, merges = train_bpe(input_path, vocab_size, special_tokens)

# 输出结果
print(f"最终词汇表大小: {len(vocab)}")
print(f"合并规则数量: {len(merges)}")
print("\n前20个合并规则:")
for i, merge in enumerate(merges[:30]):
    print(f"  {i+1}: {merge[0]} + {merge[1]} -> {merge[0] + merge[1]}")

print("\n词汇表中的一些token:")
for i in range(256, min(300, len(vocab))):
    print(f"  ID {i}: {vocab[i]}")

# 清理
os.remove("demo_corpus.txt")