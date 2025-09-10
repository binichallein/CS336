from tests.common import gpt2_bytes_to_unicode

# 获取GPT-2字节编码器
byte_encoder = gpt2_bytes_to_unicode()
byte_decoder = {v: k for k, v in byte_encoder.items()}

print("GPT-2 byte encoder:")
print(f"Space (32) -> '{byte_encoder[32]}'")
print(f"t (116) -> '{byte_encoder[116]}'")
print(f"e (101) -> '{byte_encoder[101]}'")

# 检查我们的vocab初始化
vocab = {i: byte_encoder[i].encode('utf-8') for i in range(256)}

print(f"\nOur vocab:")
print(f"ID 32: {vocab[32]} (should be space)")
print(f"ID 116: {vocab[116]} (should be t)")
print(f"ID 101: {vocab[101]} (should be e)")

# 检查反向映射
bytes_to_id = {v: k for k, v in vocab.items()}
print(f"\nReverse mapping:")
print(f"Space bytes {vocab[32]}: ID {bytes_to_id[vocab[32]]}")
print(f"t bytes {vocab[116]}: ID {bytes_to_id[vocab[116]]}")
print(f"e bytes {vocab[101]}: ID {bytes_to_id[vocab[101]]}")

# 检查参考vocab
print(f"\nReference vocab from file:")
with open('tests/fixtures/train-bpe-reference-vocab.json', 'r') as f:
    import json
    ref_vocab = json.load(f)

print(f"Reference vocab size: {len(ref_vocab)}")
print(f"Reference vocab keys: {list(ref_vocab.keys())[:10]}")

# 检查参考vocab中的关键字符
for char in [' ', 't', 'e', 'Ġ']:
    if char in ref_vocab:
        print(f"'{char}' -> ID {ref_vocab[char]}")
    else:
        print(f"'{char}' -> not found in reference vocab") 