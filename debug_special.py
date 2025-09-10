from cs336_basics.bpe_basic import _train_bpe

# 读取训练文本
with open('tests/fixtures/corpus.en', 'r') as f:
    text = f.read()

print("Original text length:", len(text))
print("Original text preview:", repr(text[:100]))

# 检查是否包含特殊token
special_tokens = ["<|endoftext|>"]
for token in special_tokens:
    if token in text:
        print(f"Found {token} in text")
    else:
        print(f"Not found {token} in text")

# 移除特殊token
processed_text = text
for special_token in special_tokens:
    processed_text = processed_text.replace(special_token, "")

print("Processed text length:", len(processed_text))
print("Processed text preview:", repr(processed_text[:100]))

# 运行训练
vocab, merges = _train_bpe(text, 260, special_tokens)
print(f"First 5 merges: {merges[:5]}")

# 检查vocab中的特殊token
print(f"Vocab size: {len(vocab)}")
for token in special_tokens:
    token_bytes = token.encode('utf-8')
    found = False
    for vid, vbytes in vocab.items():
        if vbytes == token_bytes:
            print(f"Special token {token} -> ID {vid}")
            found = True
            break
    if not found:
        print(f"Special token {token} not found in vocab") 