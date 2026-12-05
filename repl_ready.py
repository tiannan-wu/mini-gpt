"""加载 checkpoint 并进入 REPL（python -i repl_ready.py）。

起来之后 m / stoi / itos / ckpt / DEVICE 都在作用域里，
启动时会打印几个可直接粘贴的例子。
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
