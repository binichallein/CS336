from tests.common import gpt2_bytes_to_unicode

# 获取GPT-2字节编码
b2u = gpt2_bytes_to_unicode()
b2u_rev = {v: k for k, v in b2u.items()}

# 读取参考实现的第一个merge
with open('tests/fixtures/train-bpe-reference-merges.txt') as f:
    first_line = f.readline().strip()

print(f'First merge: {first_line}')
tokens = first_line.split()
print(f'Token1: {repr(tokens[0])} -> byte {b2u_rev[tokens[0]]}')
print(f'Token2: {repr(tokens[1])} -> byte {b2u_rev[tokens[1]]}')

# 检查我们的实现
from cs336_basics.bpe_basic import _train_bpe
vocab, merges = _train_bpe('tests/fixtures/corpus.en', 260, ['<|endoftext|>'])
print(f'Our first merge: {merges[0]}') 