"""
W2 骨架：BPE tokenizer（字节级，能处理中文）

为什么要字节级：任何字符串都能用 UTF-8 编码成字节，永远不会出现 UNK。
词汇表 = 256 个基础字节 + 学到的合并规则。

验收：
    assert decode(encode(s)) == s     # 对中英文都成立
    print(len(tokenizer.vocab))        # 合并 500 次后应该是 756

参考：Karpathy minbpe（写完再看）
"""

from collections import Counter


def get_stats(ids: list[int], counts: dict | None = None) -> dict:
    """统计相邻 pair 的出现次数，比如 [1,2,3,1,2] -> {(1,2):2, (2,3):1, (3,1):1}"""
    counts = {} if counts is None else counts
    # TODO: 遍历 zip(ids, ids[1:])，累加 counts[(a, b)]
    for element in zip(ids, ids[1:]):
        if element not in counts:
            counts[element] = 0

        counts[element] += 1

    return counts

def merge(ids: list[int], pair: tuple[int, int], new_id: int) -> list[int]:
    """把 ids 里所有 pair 替换成 new_id。注意：从左往右扫，不要用 str.replace。"""
    out = []
    i = 0
    # TODO: 双指针扫描。命中 pair 时 append new_id 并 i += 2，否则 append ids[i] 并 i += 1
    while i < len(ids):
        if i+1 < len(ids) and ids[i] == pair[0] and ids[i+1] == pair[1]:
            out.append(new_id)
            i += 2
        else:
            out.append(ids[i])
            i += 1

    return out


class BPETokenizer:
    def __init__(self):
        self.merges: dict[tuple[int, int], int] = {}
        self.vocab: dict[int, bytes] = {i: bytes([i]) for i in range(256)}

    def train(self, text: str, vocab_size: int, verbose: bool = False):
        """从语料里学 merges，直到 vocab 大小达到 vocab_size。"""
        assert vocab_size >= 256
        num_merges = vocab_size - 256
        ids = list(text.encode("utf-8"))

        for i in range(num_merges):
            stats = get_stats(ids)
            if not stats:
                break
            # TODO 1: 找出出现次数最多的 pair（用 max(stats, key=stats.get)）
            # TODO 2: new_id = 256 + i，记录下来
            # TODO 3: ids = merge(ids, pair, new_id)
            # TODO 4: verbose 时打印进度（每 100 次一行）
            pair = max(stats, key=stats.get)
            new_id = 256 + i

            ids = merge(ids, pair, new_id)

            self.merges[pair] = new_id
            self.vocab[new_id] = self.vocab[pair[0]] + self.vocab[pair[1]]

            if verbose and i % 100 == 0:
                print(f"merge {pair} -> {new_id}")

        print(f"[bpe] 训练完成，词表大小 {len(self.vocab)}")

    def encode(self, text: str) -> list[int]:
        """把文本编码成 token id。核心：按 merge 的先后顺序合并。"""
        ids = list(text.encode("utf-8"))
        # TODO: 不断在 ids 里找「merge 优先级最高（rank 最小）」的 pair 合并，
        #       直到没有任何 pair 在 merges 里。每次只合并一个 pair，简单但正确。
        while len(ids) >= 2:
            stats = get_stats(ids)
            pair = min(stats, key=lambda p: self.merges.get(p, float("inf")))
            if pair not in self.merges:
                break
            ids = merge(ids, pair, self.merges[pair])
        return ids

    def decode(self, ids: list[int]) -> str:
        """token id -> 原始字符串。把每个 id 对应的 bytes 拼起来再 utf-8 解码。"""
        # TODO
        back = b''.join(self.vocab[tid] for tid in ids)
        return back.decode("utf-8", errors="replace")


if __name__ == "__main__":
    text = (
        "hello world, 你好世界。DeepSeek 的技术报告里有很多关于 MoE 和 MLA 的细节。"
        "the quick brown fox jumps over the lazy dog. " * 20
    )
    tok = BPETokenizer()
    tok.train(text, vocab_size=756, verbose=True)

    for s in ["hello world", "你好世界", "DeepSeek MoE"]:
        ids = tok.encode(s)
        back = tok.decode(ids)
        print(f"{s!r} -> {ids[:12]}{'...' if len(ids) > 12 else ''} -> {back!r}")
        assert back == s, f"往返失败: {s!r} != {back!r}"

    print("[PASS] 往返测试通过")
