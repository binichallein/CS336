from fun import train_bpe, BPETokenizer
import time

def main():
    start = time.time()
    vocab, merges = train_bpe(
        input_path="/mnt/data/kaiwen/cs336/assignment1-basics/data/TinyStoriesV2-GPT4-train.txt",
        vocab_size=10000,
        special_tokens=["<|endoftext|>"],
    )

    end = time.time()
    print(f"Time taken: {end - start} seconds")
    print(f"Vocab size: {len(vocab)}")
    print(f"Merges count: {len(merges)}")
            
    # 测试分词器
    tokenizer = BPETokenizer(vocab, merges, ["<|endoftext|>"])
    test_text = "Hello world <|endoftext|>"
    encoded = tokenizer.encode(test_text)
    decoded = tokenizer.decode(encoded)
    print(f"Test: '{test_text}' -> {encoded} -> '{decoded}'")
    
    # 找到最长的token
    longest_token = max(vocab.values(), key=len)
    print(f"Longest token: {longest_token} (length: {len(longest_token)} bytes)")
    
    # 序列化词汇表和合并规则到磁盘
    import pickle
    with open("bpe_vocab.pkl", "wb") as f:
        pickle.dump(vocab, f)
    with open("bpe_merges.pkl", "wb") as f:
        pickle.dump(merges, f)
    print("Vocabulary and merges saved to disk.")

if __name__ == "__main__":
    main()