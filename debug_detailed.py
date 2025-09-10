from cs336_basics.bpe_basic import _train_bpe
from cs336_basics.bpe_base import get_stats
from tests.common import gpt2_bytes_to_unicode

# 读取训练文本
with open('tests/fixtures/corpus.en', 'r') as f:
    text = f.read()

print("Text preview:", repr(text[:100]))
print("Text length:", len(text))

# 获取GPT-2字节编码器
byte_encoder = gpt2_bytes_to_unicode()
byte_decoder = {v: k for k, v in byte_encoder.items()}

print(f"Space (32) -> {byte_encoder[32]} (unicode)")
print(f"t (116) -> {byte_encoder[116]} (unicode)")
print(f"e (101) -> {byte_encoder[101]} (unicode)")

# 转换为GPT-2 unicode字符
text_bytes = text.encode("utf-8")
unicode_chars = [byte_encoder[b] for b in text_bytes]

print(f"First 20 unicode chars: {unicode_chars[:20]}")

# 转换为vocab ID
vocab = {i: byte_encoder[i].encode('utf-8') for i in range(256)}
bytes_to_id = {v: k for k, v in vocab.items()}
ids = [bytes_to_id[uc.encode('utf-8')] for uc in unicode_chars]

print(f"First 20 IDs: {ids[:20]}")

# 计算统计信息
stats = get_stats(ids)
print("Total pairs:", len(stats))

# 找到最常见的pairs
sorted_pairs = sorted(stats.items(), key=lambda x: x[1], reverse=True)
print("Top 10 most common pairs:")
for i, (pair, count) in enumerate(sorted_pairs[:10]):
    # 将ID转换回unicode字符
    char1 = byte_encoder[bytes_to_id[byte_encoder[pair[0]].encode('utf-8')]]
    char2 = byte_encoder[bytes_to_id[byte_encoder[pair[1]].encode('utf-8')]]
    print(f"  {i+1}. {pair} ({char1} {char2}) -> {count}")

# 检查空格相关的pairs
space_id = bytes_to_id[byte_encoder[32].encode('utf-8')]
space_pairs = [(pair, count) for pair, count in stats.items() if space_id in pair]
print(f"\nPairs containing space (ID {space_id}): {len(space_pairs)}")
for pair, count in sorted(space_pairs, key=lambda x: x[1], reverse=True)[:5]:
    char1 = byte_encoder[bytes_to_id[byte_encoder[pair[0]].encode('utf-8')]]
    char2 = byte_encoder[bytes_to_id[byte_encoder[pair[1]].encode('utf-8')]]
    print(f"  {pair} ({char1} {char2}) -> {count}")

# 运行我们的训练
vocab, merges = _train_bpe(text, 260, ['<|endoftext|>'])
print(f"\nOur first 5 merges: {merges[:5]}")

# 检查参考实现期望的第一个merge
print(f"\nReference expects first merge: (b' ', b't')")
print(f"Our first merge: {merges[0]}")
print(f"Space byte: {ord(' ')}")
print(f"t byte: {ord('t')}")
print(f"Space unicode: {byte_encoder[32]}")
print(f"t unicode: {byte_encoder[116]}") 