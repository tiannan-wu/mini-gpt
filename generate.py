"""
加载训练好的模型，交互式生成。

用法：
    python generate.py                 # 默认读 gpt_ckpt.pt，每次生成 300 token
    python generate.py my.pt 500       # 指定 checkpoint 和生成长度

输入：
    回车      → 用默认 prompt "def "
    q         → 退出
    其他文本  → 作为 prompt（只能用词表里的字符）
"""

import pathlib
import sys

import torch

from train_gpt import GPT, DEVICE


def main(ckpt_path="gpt_ckpt.pt", n_tokens=300):
    ckpt = torch.load(ckpt_path, map_location=DEVICE)
    cfg = ckpt["config"]

    model = GPT(**cfg).to(DEVICE)          # 用存下来的配置重建结构
    model.load_state_dict(ckpt["model"])
    model.eval()

    stoi, itos = ckpt["stoi"], ckpt["itos"]
    n_params = sum(p.numel() for p in model.parameters())

    print(f"已加载 {ckpt_path}")
    print(f"  参数 {n_params/1e6:.2f}M · vocab {cfg['vocab_size']} · "
          f"step {ckpt.get('step', '?')} · best val {ckpt.get('best_val', float('nan')):.4f}")
    print(f"  词表里的字符: {''.join(itos[i] for i in range(min(60, len(itos))))!r} ...")
    print("\n  回车 = 用 'def ' · save = 保存上一次生成 · q = 退出")

    out_dir = pathlib.Path("generated")
    out_dir.mkdir(exist_ok=True)
    idx = len(list(out_dir.glob("*.py"))) + 1
    last_text, last_prompt = "", ""

    while True:
        try:
            prompt = input("\nprompt> ")
        except (EOFError, KeyboardInterrupt):
            print()
            break

        if prompt.strip().lower() == "q":
            break
        if not prompt:
            prompt = "def "

        if prompt.strip().lower() == "save":
            if not last_text:
                print("  [跳过] 还没有生成过内容")
            else:
                f = out_dir / f"{idx:03d}.py"
                header = (
                    f"# prompt = {last_prompt!r}\n"
                    f"# model  = gpt_ckpt.pt (step {ckpt.get('step', '?')}, best val {ckpt.get('best_val', 0):.4f})\n"
                    f"# note   = 模型生成，语法大概不对；PyCharm 的红波浪线就是证据\n"
                    f"# {'-' * 60}\n"
                )
                f.write_text(header + last_text, encoding="utf-8")
                print(f"  [已保存] {f}")
                idx += 1
            continue

        bad = [c for c in prompt if c not in stoi]
        if bad:
            print(f"  [跳过] 这些字符不在词表里: {bad}")
            continue

        start = torch.tensor([[stoi[c] for c in prompt]],
                             dtype=torch.long, device=DEVICE)
        out = model.generate(start, n_tokens)
        text = "".join(itos[int(i)] for i in out[0].tolist())
        print("\n" + text)
        last_text, last_prompt = text, prompt      # 等 save 命令再存


if __name__ == "__main__":
    args = sys.argv[1:]
    path = args[0] if args else "gpt_ckpt.pt"
    n = int(args[1]) if len(args) > 1 else 300
    main(path, n)
