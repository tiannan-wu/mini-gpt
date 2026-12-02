"""字节级 BPE tokenizer。

按字节切分而非字符，所以任何输入都能编码，不会出现 UNK。词表 = 256 个基础字节
+ 学到的 merge 规则。纯 Python：无张量、无形状、无 GPU。

自检在文件末尾：get_stats/merge 的手算对照、中英文往返、词表 756、压缩率 2.95x。
"""

from collections import Counter



def get_stats(ids: list[int], counts: dict | None = None) -> dict:
    """统计相邻 pair 的出现次数。

    get_stats([1,2,3,1,2]) -> {(1,2): 2, (2,3): 1, (3,1): 1}

    counts 传入已有字典时在其上累加（训练时复用，不必每次重建）。
    n 个元素产生 n-1 个相邻对。
    """
    dic = {} if counts is None else counts
    for pair in zip(ids, ids[1:]):
        dic[pair] = dic.get(pair, 0) + 1
    return dic


def merge(ids: list[int], pair: tuple[int, int], new_id: int) -> list[int]:
    """把 ids 中所有 pair 替换成 new_id。

    merge([1,2,3,1,2], (1,2), 9) -> [9, 3, 9]

    从左往右双指针扫描，命中后跳两步，因此不会重叠：
    [5,5,5] 合并 (5,5) 得到 [9,5]。
    """
    out = []
    cont = 0
    while cont < len(ids):
        if cont + 1 < len(ids) and (ids[cont],ids[cont+1]) == pair:
            out.append(new_id)
            cont += 2
        else:
            out.append(ids[cont])
            cont += 1
    return  out


class BPETokenizer:
    def __init__(self):
        self.merges: dict[tuple[int, int], int] = {}
        self.vocab: dict[int, bytes] = {i: bytes([i]) for i in range(256)}

    def train(self, text: str, vocab_size: int, verbose: bool = False):
        """从语料学 merges，直到词表达到 vocab_size。

        每轮：统计相邻对 -> 合并出现最多的那一对 -> 记录 merges[pair] 和
        vocab[new_id] = vocab[a] + vocab[b]。拼字节这一步是 decode 能还原的前提。
        """
        assert vocab_size >= 256
        num_merges = vocab_size - 256
        ids = list(text.encode("utf-8"))

        for i in range(num_merges):
            stats = get_stats(ids)

            if not stats:
                break

            pair = max(stats, key=stats.get)

            new_id = i + 256

            ids = merge(ids, pair, new_id)

            self.merges[pair] = new_id
            self.vocab[new_id] = self.vocab[pair[0]] + self.vocab[pair[1]]

        print(f"[bpe] 训练完成，词表大小 {len(self.vocab)}")

    def encode(self, text: str) -> list[int]:
        """文本 -> token id。

        反复合并"优先级最高"的相邻对，直到没有可合并的。优先级 = merges 的插入顺序
        （先学到的先合并），靠 min(can_merge, key=can_merge.get) 取出。
        """
        ids = list(text.encode("utf-8"))
        out = []
        while len(ids) >= 2:
            stats = get_stats(ids)

            can_merge = {}
            for pair in stats:
                if pair not in self.merges:
                    continue
                can_merge[pair] = self.merges[pair]


            if not can_merge:
                break

            fs_merge = min(can_merge, key=can_merge.get)

            ids = merge(ids, fs_merge, self.merges[fs_merge])

        return ids

    def decode(self, ids: list[int]) -> str:
        """token id -> 原始字符串。

        必须把所有 id 的字节拼完再 decode：一个 token 可能只是某个汉字的部分 UTF-8
        字节，单独解码会失败。errors="replace" 只是兜底。
        """
        return b''.join(self.vocab[i] for i in ids).decode("utf-8",errors="replace")

# ============================================================== 验收
if __name__ == "__main__":
    print("=" * 60)
    print("① get_stats")
    print("=" * 60)
    got = get_stats([1, 2, 3, 1, 2])
    want = {(1, 2): 2, (2, 3): 1, (3, 1): 1}
    print(f"  get_stats([1,2,3,1,2]) = {got}")
    assert got == want, f"应该是 {want}"
    print("  通过")

    print()
    print("=" * 60)
    print("② merge")
    print("=" * 60)
    assert merge([1, 2, 3, 1, 2], (1, 2), 9) == [9, 3, 9], "基本合并"
    assert merge([5, 5, 5], (5, 5), 9) == [9, 5], "不能重叠（从左往右吃前两个）"
    assert merge([5, 5, 5, 5], (5, 5), 9) == [9, 9], "四个相同应该合成两个"
    assert merge([1, 2], (3, 4), 9) == [1, 2], "没有命中就不动"
    print("  [9,3,9] / [9,5] / [9,9] / 原样  全部通过")

    print()
    print("=" * 60)
    print("③ 训练 + 往返")
    print("=" * 60)
    # 用真实语料（Python 源码），多样性足够支撑 500 次 merge
    # 注意：如果语料高度重复（比如同一句话 × 20），merge 会很快用尽，
    #       实际词表大小会小于请求值 —— 这是个真实存在的坑
    text = open("data/train_4m.txt", encoding="utf-8").read(300_000)
    print(f"  训练语料: {len(text):,} 字符 / {len(text.encode('utf-8')):,} 字节")
    tok = BPETokenizer()
    tok.train(text, vocab_size=756, verbose=False)

    assert len(tok.vocab) == 756, f"词表应该是 756，你的是 {len(tok.vocab)}"
    print(f"  词表大小: {len(tok.vocab)}  正确")

    # 注意 "你好世界" 没在 Python 语料里出现过，但 byte-level 也能编码
    for s in ["hello world", "你好世界", "DeepSeek MoE", "a\nb\tc", "def foo(): return 1"]:
        ids = tok.encode(s)
        back = tok.decode(ids)
        print(f"  {s!r:>18} -> {len(ids):>3} 个 token -> {back!r}")
        assert back == s, f"往返失败: {s!r} != {back!r}"
    print("  往返通过（中英文 + 控制字符）")

    print()
    print("=" * 60)
    print("④ 压缩率")
    print("=" * 60)
    raw = len(text.encode("utf-8"))
    n_tok = len(tok.encode(text))
    print(f"  原始字节数: {raw:,}")
    print(f"  token 数  : {n_tok:,}")
    print(f"  压缩率    : {raw / n_tok:.2f}x   （每个 token 平均 {raw/n_tok:.2f} 个字节）")
    assert n_tok < raw, "压缩率必须 < 1（token 数应该少于字节数）"
    print("  通过")

    print()
    print("=" * 60)
    print("全部通过")
    print("=" * 60)
