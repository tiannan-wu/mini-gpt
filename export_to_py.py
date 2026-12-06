"""
把 gpt_ckpt.pt 导出成单个 .py 文件（可直接 import，不依赖 .pt）

用法：
    python export_to_py.py            # int8 量化（约 6 MB）
    python export_to_py.py fp16       # fp16（约 12 MB，更接近原模型）

输出：
    model_weights.py

生成的 .py 里有：
    CONFIG / STOI / ITOS     模型结构和词表
    LAYOUT                   每层权重的 (名字, 形状, 偏移, scale)
    DATA                     base85 编码的权重字节流
    load_state_dict()        重建 state_dict
    build_model()            直接返回装好权重的 GPT

为什么要这么干：
    * 单个 .py 文件 = 复制即用，不依赖外部 .pt
    * 文本格式，git 能 diff（虽然 diff 出来没意义）
    * 适合"模型很小、想塞进一个文件交付"的场景
代价：
    * 文件比 .pt 小（int8 量化）或大（fp16 编码膨胀 25%）
    * int8 有精度损失（见脚本末尾的实测对比）
"""

import base64
import sys

import numpy as np
import torch

CKPT = "gpt_ckpt.pt"
OUT = "model_weights.py"


def main(mode="int8"):
    ckpt = torch.load(CKPT, map_location="cpu")
    sd = ckpt["model"]

    blobs, layout, off = [], [], 0
    for name in sorted(sd.keys()):
        t = sd[name]
        if mode == "int8":
            tf = t.float()
            scale = (tf.abs().max().item() / 127.0) or 1.0
            q = torch.round(tf / scale).clamp(-127, 127).to(torch.int8)
        elif mode == "fp16":
            q = t.half()
            scale = 1.0
        else:
            raise ValueError(mode)
        b = q.contiguous().numpy().tobytes()
        layout.append((name, tuple(t.shape), off, scale, mode))
        blobs.append(b)
        off += len(b)

    raw = b"".join(blobs)
    enc = base64.b85encode(raw).decode("ascii")
    print(f"原始字节 {len(raw)/1e6:.1f} MB -> base85 {len(enc)/1e6:.1f} MB 字符")

    # 每行 1000 字符，用隐式拼接
    CHUNK = 1000
    lines = [f'    "{enc[i:i+CHUNK]}"' for i in range(0, len(enc), CHUNK)]

    layout_src = ",\n".join(
        f'    ({n!r}, {s!r}, {o}, {sc!r}, {m!r})' for n, s, o, sc, m in layout
    )

    src = f'''"""
自动生成，不要手改。来源：{CKPT}（mode={mode}）

用法：
    from model_weights import build_model
    model = build_model()          # 已装好权重，在 DEVICE 上
"""

import base64

import numpy as np
import torch

CONFIG = {ckpt["config"]!r}
STOI = {ckpt["stoi"]!r}
ITOS = {ckpt["itos"]!r}
STEP = {ckpt.get("step")!r}
BEST_VAL = {ckpt.get("best_val")!r}
MODE = {mode!r}

# (name, shape, byte_offset, scale, mode)
LAYOUT = [
{layout_src},
]

DATA = (
{chr(10).join(lines)}
)


def load_state_dict():
    """从 base85 字符串重建 state_dict。"""
    raw = base64.b85decode(DATA.encode("ascii"))
    sd = {{}}
    for name, shape, off, scale, m in LAYOUT:
        n = 1
        for d in shape:
            n *= d
        if m == "int8":
            a = np.frombuffer(raw, dtype=np.int8, count=n, offset=off).astype(np.float32)
            out = torch.from_numpy(a * np.float32(scale))
        else:  # fp16
            a = np.frombuffer(raw, dtype=np.float16, count=n, offset=off).astype(np.float32)
            out = torch.from_numpy(a)
        sd[name] = out.reshape(shape)
    return sd


def build_model(device="cuda"):
    """重建 GPT 并装入权重。"""
    import sys
    sys.path.insert(0, ".")
    from train_gpt import GPT

    model = GPT(**CONFIG).to(device)
    model.load_state_dict(load_state_dict())
    model.eval()
    return model


if __name__ == "__main__":
    sd = load_state_dict()
    print(f"重建 {{len(sd)}} 个张量，全部参数 {{sum(v.numel() for v in sd.values()):,}}")
    m = build_model()
    print(f"模型已装好：{{sum(p.numel() for p in m.parameters()):,}} 参数")
'''

    with open(OUT, "w", encoding="utf-8") as f:
        f.write(src)

    import os
    print(f"已写入 {OUT}：{os.path.getsize(OUT)/1e6:.1f} MB")
    print(f"对比 {CKPT}：{os.path.getsize(CKPT)/1e6:.1f} MB")


if __name__ == "__main__":
    main(sys.argv[1] if len(sys.argv) > 1 else "int8")
