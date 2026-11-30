"""
用法：
    python -i repl_ready.py

作用：加载 gpt_ckpt.pt，然后进入 Python REPL，
       变量 m / stoi / itos 直接可用。

进 REPL 后可以随便玩：

    start = torch.tensor([[stoi['d']]], device=DEVICE)
    out = m.generate(start, 200)
    print("".join(itos[int(i)] for i in out[0].tolist()))

    # 或者一次试多个 prompt
    for p in ["def ", "class ", "    return "]:
        s = torch.tensor([[stoi[c] for c in p]], device=DEVICE)
        print("=" * 20, repr(p))
        print("".join(itos[int(i)] for i in m.generate(s, 100)[0].tolist()))

    # 看单个权重
    m.lm_head.weight.shape
    m.lm_head.weight[0, :5]
"""

import torch

from train_gpt import GPT, DEVICE

ckpt = torch.load("gpt_ckpt.pt", map_location=DEVICE)

m = GPT(**ckpt["config"]).to(DEVICE)
m.load_state_dict(ckpt["model"])
m.eval()

stoi, itos = ckpt["stoi"], ckpt["itos"]
n_params = sum(p.numel() for p in m.parameters())

print(f"就绪：{n_params:,} 参数 · step {ckpt['step']} · best val {ckpt['best_val']:.4f}")
print("可用变量：m（模型）· stoi · itos · ckpt · DEVICE")
print()
print("试这个：")
print("  start = torch.tensor([[stoi['d']]], device=DEVICE)")
print("  print(''.join(itos[int(i)] for i in m.generate(start, 150)[0].tolist()))")
print()
