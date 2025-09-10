from cs336_basics.bpe_basic import _train_bpe
from cs336_basics.bpe_base import get_stats

# 读取训练文本
with open('tests/fixtures/corpus.en', 'r') as f:
    text = f.read()

print("Text preview:", repr(text[:100]))
print("Text length:", len(text))

# 转换为字节
text_bytes = text.encode("utf-8")
ids = list(text_bytes)

print("First 20 bytes:", ids[:20])
print("Space byte (32) count:", ids.count(32))

# 计算统计信息
stats = get_stats(ids)
print("Total pairs:", len(stats))

# 找到最常见的pairs
sorted_pairs = sorted(stats.items(), key=lambda x: x[1], reverse=True)
print("Top 10 most common pairs:")
for i, (pair, count) in enumerate(sorted_pairs[:10]):
    print(f"  {i+1}. {pair} -> {count}")

# 检查空格相关的pairs
space_pairs = [(pair, count) for pair, count in stats.items() if 32 in pair]
print(f"\nPairs containing space (32): {len(space_pairs)}")
for pair, count in sorted(space_pairs, key=lambda x: x[1], reverse=True)[:5]:
    print(f"  {pair} -> {count}")

# 运行我们的训练
vocab, merges = _train_bpe(text, 260, ['<|endoftext|>'])
print(f"\nOur first 5 merges: {merges[:5]}") 