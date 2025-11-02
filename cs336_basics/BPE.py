import os
import regex as re
from collections import Counter
from typing import List, Dict, Tuple, BinaryIO, Any
from multiprocessing import Pool

# ==================== 全局变量和正则表达式 (与之前相同) ====================
PAT = r"""'(?:[sdmt]|ll|ve|re)| ?\p{L}+| ?\p{N}+| ?[^\s\p{L}\p{N}]+|\s+(?!\S)|\s+"""
COMPILED_PATTERN = re.compile(PAT)

# ==================== 全局辅助函数 (用于多进程) ====================
worker_file_path = None

def init_worker(file_path: str):
    """初始化工作进程的全局变量"""
    global worker_file_path
    worker_file_path = file_path

def process_chunk(start_end: Tuple[int, int]) -> Dict[bytes, int]:
    """处理文件块并返回词频统计"""
    start, end = start_end
    freqs = Counter()
    global worker_file_path
    with open(worker_file_path, 'rb') as f:
        f.seek(start)
        chunk_bytes = f.read(end - start)
    chunk_str = chunk_bytes.decode('utf-8', errors='ignore')
    
    # 重要：确保特殊token不会被正则表达式分割
    # 我们需要先处理特殊token，然后再进行正则分词
    for match in COMPILED_PATTERN.finditer(chunk_str):
        token_text = match.group(0)
        # 特殊token应该作为一个整体统计
        freqs[token_text.encode('utf-8')] += 1
    return freqs

def get_pair_freqs(word_splits: Dict[Tuple[bytes, ...], int]) -> Dict[Tuple[bytes, bytes], int]:
    """获取相邻对的频率统计 - 高性能版本"""
    pair_freqs = {}
    for word, freq in word_splits.items():
        for i in range(len(word) - 1):
            pair = (word[i], word[i+1])
            pair_freqs[pair] = pair_freqs.get(pair, 0) + freq
    return pair_freqs

def merge_pair(word_split: Tuple[bytes, ...], pair: Tuple[bytes, bytes], new_token: bytes) -> Tuple[bytes, ...]:
    """合并指定的字节对 - 高性能版本"""
    if len(word_split) < 2:
        return word_split
    
    new_word = []
    i = 0
    while i < len(word_split):
        if i < len(word_split) - 1 and word_split[i] == pair[0] and word_split[i+1] == pair[1]:
            new_word.append(new_token)
            i += 2
        else:
            new_word.append(word_split[i])
            i += 1
    return tuple(new_word)

def find_chunk_boundaries(
    file: BinaryIO,
    desired_num_chunks: int,
    split_special_token: bytes
) -> list[int]:
    """
    Chunk the file into parts that can be counted independently.
    May return fewer chunks if the boundaries end up overlapping.
    """
    assert isinstance(split_special_token, bytes), (
        "Must represent special token as a bytestring"
    )

    # Get total file size in bytes
    file.seek(0, os.SEEK_END)
    file_size = file.tell()
    file.seek(0)

    chunk_size = file_size // desired_num_chunks

    # Initial guesses for chunk boundary locations, uniformly spaced
    # Chunks start on previous index, don't include last index
    chunk_boundaries = [i * chunk_size for i in range(desired_num_chunks + 1)]
    chunk_boundaries[-1] = file_size

    mini_chunk_size = 4096  # Read ahead by 4k bytes at a time

    for bi in range(1, len(chunk_boundaries) - 1):
        initial_position = chunk_boundaries[bi]
        file.seek(initial_position)  # Start at boundary guess
        while True:
            mini_chunk = file.read(mini_chunk_size)  # Read a mini chunk

            # If EOF, this boundary should be at the end of the file
            if mini_chunk == b"":
                chunk_boundaries[bi] = file_size
                break

            # Find the special token in the mini chunk
            found_at = mini_chunk.find(split_special_token)
            if found_at != -1:
                chunk_boundaries[bi] = initial_position + found_at
                break
            initial_position += mini_chunk_size

    # Make sure all boundaries are unique, but might be fewer than desired_num_chunks
    return sorted(set(chunk_boundaries))

# ==================== BPETokenizer 类 (核心实现) ====================

class BPETokenizer:
    def __init__(self, vocab: Dict[int, bytes], merges: List[Tuple[bytes, bytes]], special_tokens: List[str] | None = None):
        self.vocab = vocab
        # 创建反向词汇表，用于从字节快速查找ID
        self.byte_to_id = {v: k for k, v in vocab.items()}
        
        # 将合并规则存储在字典中，以便快速查找
        # key是(token1, token2)，value是合并的优先级(越早合并，优先级越高)
        self.merges = {pair: i for i, pair in enumerate(merges)}
        
        # self.special_tokens = set(special_tokens) if special_tokens else set()//unsure order of sp caused by set
        self.special_tokens = sorted(special_tokens, key=lambda x: (-len(x), x)) if special_tokens else []
        
        # 预编译用于分割特殊令牌的正则表达式
        if self.special_tokens:
            special_pattern = "|".join(re.escape(st) for st in self.special_tokens)
            self.special_splitter = re.compile(f'({special_pattern})')

    def encode(self, text: str) -> List[int]:
        """将文本编码为token ID列表。"""
        tokens = []
        if self.special_tokens:
            # 1. 首先按特殊令牌分割文本
            parts = self.special_splitter.split(text)
        else:
            parts = [text]

        for part in parts:
            if not part:
                continue
            
            # 2. 检查当前部分是否是特殊令牌
            if part in self.special_tokens:
                token_id = self.byte_to_id[part.encode('utf-8')]
                tokens.append(token_id)
                continue

            # 3. 对普通文本部分进行预分词
            pre_tokens = re.findall(COMPILED_PATTERN, part)
            
            for pre_token_str in pre_tokens:
                pre_token_bytes = pre_token_str.encode('utf-8')
                
                # 4. 将预令牌拆分为单字节序列
                byte_split = [bytes([b]) for b in pre_token_bytes]
                
                # 5. 迭代应用合并规则
                while len(byte_split) > 1:
                    # 找到当前序列中优先级最高的合并对
                    best_pair = self._find_best_merge_pair(byte_split)
                    if best_pair is None:
                        break # 没有更多可合并的了
                    
                    # 执行合并
                    first, second = best_pair
                    new_split = []
                    i = 0
                    while i < len(byte_split):
                        if i < len(byte_split) - 1 and (byte_split[i], byte_split[i+1]) == (first, second):
                            new_split.append(first + second)
                            i += 2
                        else:
                            new_split.append(byte_split[i])
                            i += 1
                    byte_split = new_split
                
                # 6. 将最终的token序列转换为ID
                tokens.extend(self.byte_to_id[b] for b in byte_split)
                
        return tokens

    def _find_best_merge_pair(self, byte_split: List[bytes]) -> Tuple[bytes, bytes] | None:
        """在给定的字节序列中找到优先级最高的合并对。"""
        best_pair = None
        min_rank = float('inf')
        
        for i in range(len(byte_split) - 1):
            pair = (byte_split[i], byte_split[i+1])
            if pair in self.merges:
                rank = self.merges[pair]
                if rank < min_rank:
                    min_rank = rank
                    best_pair = pair
        return best_pair

    def decode(self, ids: List[int]) -> str:
        """将token ID列表解码为文本。"""
        token_bytes = b"".join(self.vocab[i] for i in ids)
        # 使用 errors='replace' 来处理可能出现的无效UTF-8序列
        return token_bytes.decode('utf-8', errors='replace')

    def encode_iterable(self, text_iterable):
        """
        Memory-efficient encoding that yields token IDs one at a time from an iterable of text.
        This is useful for processing large files without loading everything into memory.
        """
        for line in text_iterable:
            # Process the line as-is, including newlines
            yield from self.encode(line)


# ==================== 接口函数 ====================



def train_bpe(
    input_path: str | os.PathLike,
    vocab_size: int,
    special_tokens: list[str],
    **kwargs,
) -> tuple[dict[int, bytes], list[tuple[bytes, bytes]]]:
    """训练一个BPE分词器并返回其词汇表和合并规则。"""
    
    # --- 训练逻辑 (与之前基本相同) ---
    if not os.path.exists(input_path): raise FileNotFoundError(f"Input file not found: {input_path}")
    
    
    # 步骤 1: 初始化词汇表
    vocab = {i: bytes([i]) for i in range(256)}
    current_id = 256
    for token_str in special_tokens:
        vocab[current_id] = token_str.encode("utf-8")
        current_id += 1

    # 步骤 2: 单进程预分词，正确处理特殊token
    word_freqs = Counter()
    with open(input_path, 'r', encoding='utf-8') as f:
        content = f.read()
        
    # 首先按特殊token分割文本
    if special_tokens:
        special_pattern = "|".join(re.escape(st) for st in special_tokens)
        parts = re.split(f'({special_pattern})', content)
    else:
        parts = [content]
    
    for part in parts:
        if not part:
            continue
        # 如果是特殊token，跳过（不参与BPE训练）
        if part in special_tokens:
            continue
        # 对普通文本进行预分词
        for match in COMPILED_PATTERN.finditer(part):
            token_text = match.group(0)
            word_freqs[token_text.encode('utf-8')] += 1

    # 步骤 3: BPE合并 (高效版本，避免重复计算)
    word_splits = {tuple(bytes([b]) for b in k): v for k, v in word_freqs.items()}
    merges = []
    
    # 初始化pair计数
    pair_counts = Counter()
    for word, freq in word_splits.items():
        for i in range(len(word) - 1):
            pair = (word[i], word[i+1])
            pair_counts[pair] += freq
    
    for _ in range(vocab_size - len(vocab)):
        if not pair_counts:
            break
            
        # 找最频繁的对，tie-breaking用字典序更大的
        best_pair = max(pair_counts, key=lambda p: (pair_counts[p], p))
        if pair_counts[best_pair] == 0:
            break
            
        new_token = best_pair[0] + best_pair[1]
        
        # 添加到词汇表
        vocab[current_id] = new_token
        merges.append(best_pair)
        current_id += 1
        
        # 超高效更新：原地修改，减少内存分配
        # 从pair_counts中移除best_pair
        del pair_counts[best_pair]
        
        # 只处理包含best_pair的词
        words_to_update = []
        for word, freq in word_splits.items():
            if best_pair[0] in word and best_pair[1] in word:
                # 快速检查是否真的包含相邻的best_pair
                for i in range(len(word) - 1):
                    if word[i] == best_pair[0] and word[i+1] == best_pair[1]:
                        words_to_update.append((word, freq))
                        break
        
        # 更新包含best_pair的词
        for old_word, freq in words_to_update:
            # 从word_splits中移除旧词
            del word_splits[old_word]
            
            # 从pair_counts中减去旧词的贡献
            for i in range(len(old_word) - 1):
                old_pair = (old_word[i], old_word[i+1])
                pair_counts[old_pair] -= freq
                if pair_counts[old_pair] <= 0:
                    del pair_counts[old_pair]
            
            # 生成新词
            new_word = []
            i = 0
            while i < len(old_word):
                if i < len(old_word) - 1 and old_word[i] == best_pair[0] and old_word[i+1] == best_pair[1]:
                    new_word.append(new_token)
                    i += 2
                else:
                    new_word.append(old_word[i])
                    i += 1
            
            new_word_tuple = tuple(new_word)
            word_splits[new_word_tuple] = freq
            
            # 向pair_counts中添加新词的贡献
            for i in range(len(new_word) - 1):
                new_pair = (new_word[i], new_word[i+1])
                pair_counts[new_pair] += freq

    return (vocab, merges)

# ==================== 接口函数 (与测试兼容) ====================

def run_train_bpe(
    input_path: str | os.PathLike,
    vocab_size: int,
    special_tokens: list[str],
    **kwargs,
) -> tuple[dict[int, bytes], list[tuple[bytes, bytes]]]:
    """训练接口，兼容测试"""
    return train_bpe(input_path, vocab_size, special_tokens, **kwargs)

def get_tokenizer(
    vocab: dict[int, bytes],
    merges: list[tuple[bytes, bytes]], 
    special_tokens: list[str] | None = None
) -> BPETokenizer:
    """获取tokenizer实例"""
    return BPETokenizer(vocab, merges, special_tokens)

# ==================== 主程序入口 (测试新接口) ====================

if __name__ == "__main__":
    # --- 准备测试环境 ---
    TINYSTORIES_VALID_PATH = "dummy_corpus_for_refactor_test.txt"
    with open(TINYSTORIES_VALID_PATH, "w", encoding="utf-8") as f:
        f.write("A tokenizer test. The tokenizer should encode this text correctly. "
                "lowest newest <|endoftext|> another section.")
    
    my_special_tokens = ["<|endoftext|>"]
    TARGET_VOCAB_SIZE = 300

    # 1. 测试训练接口 `run_train_bpe`
    print("--- 1. Testing run_train_bpe ---")
    trained_vocab, trained_merges = run_train_bpe(
        input_path=TINYSTORIES_VALID_PATH,
        vocab_size=TARGET_VOCAB_SIZE,
        special_tokens=my_special_tokens
    )
    print(f"Training complete. Vocab size: {len(trained_vocab)}, Merges found: {len(trained_merges)}")

    # 2. 测试获取分词器实例的接口 `get_tokenizer`
    print("\n--- 2. Testing get_tokenizer ---")
    tokenizer = get_tokenizer(
        vocab=trained_vocab,
        merges=trained_merges,
        special_tokens=my_special_tokens
    )
    print("Tokenizer instance created successfully.")

    # 3. 测试分词器的 encode 和 decode 功能
    print("\n--- 3. Testing tokenizer functionality ---")
    test_text = "This is the lowest test with a special token <|endoftext|>!"
    print(f"Original text: '{test_text}'")
    
    encoded_ids = tokenizer.encode(test_text)
    print(f"Encoded IDs: {encoded_ids}")
    
    decoded_text = tokenizer.decode(encoded_ids)
    print(f"Decoded text: '{decoded_text}'")
    
    print(f"\nVerification: Original and decoded texts match? -> {test_text == decoded_text}")

    # --- 清理环境 ---
    os.remove(TINYSTORIES_VALID_PATH)
    print("\nDeleted dummy test file.")