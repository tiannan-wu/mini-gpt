"""
W2 练习：从零写 BPE（字节级，能处理中文）

为什么字节级：任何字符串都能 encode 成 UTF-8 字节，永远不会出现 UNK。
词表 = 256 个基础字节 + 学到的合并规则。

和 attention 不同，BPE 全是【纯 Python 逻辑】：
  没有张量、没有形状、没有 GPU
  只有字典、列表、两次扫描（统计 / 合并）
  → 所以它比 attention 简单得多，但也更容易在细节上翻车

验收（脚本会自动跑）：
  ① get_stats 的结果和手算一致
  ② merge 从左往右、不重叠
  ③ encode/decode 往返正确（中英文都测）
  ④ 合并 500 次后词表大小 = 756
  ⑤ 压缩率 < 1（encode 后长度小于原始字节数）

卡 15 分钟 → 看 bpe_skeleton.py；看完关掉自己重写。
"""

from collections import Counter

from sympy.codegen.cnodes import sizeof


def get_stats(ids: list[int], counts: dict | None = None) -> dict:
    """统计【相邻 pair】的出现次数。

    输入：[1, 2, 3, 1, 2]
    输出：{(1,2): 2, (2,3): 1, (3,1): 1}

    要点：
        ① 数的是【相邻两个】组成的元组，不是单个元素
        ② counts 参数是为了【累积】——训练时要一遍遍扫描，可以复用同一个字典
           如果传入 None 就新建一个
        ③ 长度 n 的列表有 n-1 个相邻对（不是 n 个）

    自问：为什么不数单个 token 的频率？
          （提示：merge 是"把两个合成一个"，需要知道哪两个经常挨在一起）
    """
    # TODO（3 行）
    dic = {} if counts is None else counts
    for pair in zip(ids, ids[1:]):
        dic[pair] = dic.get(pair, 0) + 1
    return dic


def merge(ids: list[int], pair: tuple[int, int], new_id: int) -> list[int]:
    """把 ids 里所有 pair 替换成 new_id。

    输入：ids=[1,2,3,1,2], pair=(1,2), new_id=9
    输出：[9, 3, 9]

    要点：
        ① 用【双指针从左往右】扫，命中就跳两步，没命中就挪一步
        ② 不能重叠：ids=[5,5,5], pair=(5,5) 应该得到 [9, 5]（先吃前两个）
        ③ 不能用字符串替换的思路（ids 是整数列表）

    自问：为什么从左往右而不是从右往左？结果会不一样吗？
          （提示：[5,5,5] 从右往左会得到 [5,9]）
    """
    # TODO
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
        """从语料里学 merges，直到词表达到 vocab_size。

        循环 num_merges = vocab_size - 256 次，每次：
            ① stats = get_stats(ids)              统计当前所有相邻对
            ② 找出出现次数最多的那一对               ← 用 max(stats, key=...)
            ③ new_id = 256 + i                    新 token 的编号
            ④ ids = merge(ids, pair, new_id)      把这一对合并掉
            ⑤ 记录：merges[pair] = new_id
                     vocab[new_id] = vocab[pair[0]] + vocab[pair[1]]   ← 拼字节

        注意 ⑤ 的 vocab：每个 token 对应的【字节串】要拼起来，
             这样 decode 时才能把 id 还原成 bytes。

        自问：为什么每次只合并【一对】，而不是一次合并很多对？
              （提示：合并一对之后，相邻关系就变了，"第二频繁的"可能不再是同一个）
        """
        assert vocab_size >= 256
        num_merges = vocab_size - 256
        ids = list(text.encode("utf-8"))

        for i in range(num_merges):
            # TODO：上面 ①-⑤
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
        """把文本编码成 token id。

        初始：ids = 每个字节一个 int（长度 = UTF-8 字节数）
        然后：反复找"优先级最高"的相邻对合并，直到没有可合并的

        关键：什么叫"优先级最高"？
             merges 字典记录的是【合并的先后顺序】：
               先学的 pair 优先级高（应该先合并）
             Python 3.7+ 的 dict 保持插入顺序，所以可以直接用 key 的位置当优先级
             更明确的做法：另外存一个 rank 字典，rank 越小越优先

        流程：
            当 ids 长度 >= 2 时：
                ① 统计相邻对
                ② 在【所有能合并的对】里，找 rank 最小的那个
                ③ 合它
                ④ 重复
            直到没有可合并的对

        自问：为什么一次只合并一个 pair？（和 train 里同一个理由）
        自问：为什么不能"一次性把所有 merge 规则应用一遍"？
              （提示：应用一条规则后，序列变了，后面的规则可能作用在新 token 上）
        """
        ids = list(text.encode("utf-8"))
        # TODO
        out = []
        while len(ids) >= 2:
            stats = get_stats(ids)

            can_merge = {}
            for pair in stats:
                if pair not in self.merges:
                    continue
                can_merge[pair] = self.merges[pair]

            #can_merge = {pair: self.merges[pair] for pair in stats if pair in self.merges}

            if not can_merge:
                break

            fs_merge = min(can_merge, key=can_merge.get)

            ids = merge(ids, fs_merge, self.merges[fs_merge])

        return ids

    def decode(self, ids: list[int]) -> str:
        """token id -> 原始字符串。

        要点：
            ① 每个 id 在 self.vocab 里对应一段 bytes
            ② 全部拼起来得到完整的 bytes
            ③ 再 utf-8 解码

        注意：字节级 BPE 的一个 token 可能只是"半个汉字"（3 字节 UTF-8 中的一个），
             单独解码会失败。所以必须【全部拼完再解码】，不能逐个解码。
            用 errors="replace" 兜底（正常数据不会触发）。
        """
        # TODO（2 行）
        out = b''
        for i in ids:
            out += self.vocab[i]
        decoded = out.decode("utf-8", errors="replace")
        return decoded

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
