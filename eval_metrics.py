"""
给训练好的 GPT 打三个指标（W2 起每个项目都要有）

    ① top-1 accuracy   —— 下一个字符猜对率（局部指标）
    ② top-5 accuracy   —— 猜对率的前 5 覆盖
    ③ 语法合法率        —— 生成样本能被 ast.parse 解析的比例（任务级指标）

为什么要三个一起看：
    局部指标会给你虚假信心。
    W2 实测：top-1 = 69.9%，但 30 个样本里 0 个语法合法。
    -> 只报 accuracy 等于自欺。

用法：
    python eval_metrics.py                    # 默认 gpt_ckpt.pt, 30 个语法样本
    python eval_metrics.py ckpt.pt 50         # 指定 checkpoint 和样本数
    python eval_metrics.py ckpt.pt 50 400     # 再生成长度 400
"""

import ast
import sys
import time

import torch

from train_gpt import GPT, DEVICE, load_data, get_batch, DATA_PATH, VAL_PATH, VOCAB_PATH


def topk_accuracy(model, val, n_batches=20):
    """逐字符预测的 top-1 / top-5 准确率"""
    t1 = t5 = n = 0.0
    with torch.no_grad():
        for _ in range(n_batches):
            x, y = get_batch(val)
            logits, _ = model(x, y)
            t1 += (logits.argmax(-1) == y).float().mean().item()
            t5 += (logits.topk(5, -1).indices == y.unsqueeze(-1)).any(-1).float().mean().item()
            n += 1
    return t1 / n, t5 / n


def syntax_rate(model, stoi, itos, prompts, n_per, n_tokens):
    """生成样本，统计 ast.parse 通过率 + 错误类型分布"""
    ok, total, errs = 0, 0, {}
    t0 = time.time()
    for p in prompts:
        start = torch.tensor([[stoi[c] for c in p]], dtype=torch.long, device=DEVICE)
        for _ in range(n_per):
            with torch.no_grad():
                out = model.generate(start, n_tokens)
            text = p + "".join(itos[int(i)] for i in out[0][len(p):].tolist())
            total += 1
            try:
                ast.parse(text)
                ok += 1
            except SyntaxError as e:
                key = str(e).split("(")[0].strip()[:32] or type(e).__name__
                errs[key] = errs.get(key, 0) + 1
    return ok, total, errs, time.time() - t0


def main(ckpt_path="gpt_ckpt.pt", n_per_prompt=10, n_tokens=200):
    torch.manual_seed(0)          # 固定采样，否则每次跑出来的语法率会抖
    ckpt = torch.load(ckpt_path, map_location=DEVICE)
    model = GPT(**ckpt["config"]).to(DEVICE)
    model.load_state_dict(ckpt["model"])
    model.eval()

    stoi, itos = ckpt["stoi"], ckpt["itos"]
    _, _, _, val = load_data(DATA_PATH, VAL_PATH, VOCAB_PATH)   # 用固定 val，和训练一致
    V = len(stoi)

    print(f"模型：{ckpt_path}  ({sum(p.numel() for p in model.parameters()):,} 参数)")
    print(f"     step {ckpt.get('step', '?')}  best val {ckpt.get('best_val', float('nan')):.4f}")
    print()

    # ① ②
    t1, t5 = topk_accuracy(model, val)
    print("=== 局部指标（逐字符预测）===")
    print(f"  top-1 accuracy : {t1:>7.2%}   随机猜 {1/V:.2%}   ({t1/(1/V):.1f}×)")
    print(f"  top-5 accuracy : {t5:>7.2%}   随机猜 {5/V:.2%}   ({t5/(5/V):.1f}×)")
    print()

    # ③
    prompts = ["def ", "class ", "import ", "    return ", "if "]
    ok, total, errs, sec = syntax_rate(model, stoi, itos, prompts, n_per_prompt, n_tokens)

    print(f"=== 任务级指标（生成 {len(prompts)*n_per_prompt} 个样本，每个 {n_tokens} 字符）===")
    print(f"  语法合法率 : {ok}/{total} = {ok/total:.1%}      ({sec:.0f} 秒)")
    print()
    print("  [换算成分类指标]（把『语法正确』当正类）：")
    print(f"     Precision = {ok}/{total} = {ok/total:.1%}")
    print(f"     Recall    = {ok}/{total} = {ok/total:.1%}")
    print("     -> F1 = 0（两个都是 0）")

    if errs:
        print()
        print("  最常见的语法错误：")
        for k, c in sorted(errs.items(), key=lambda x: -x[1])[:5]:
            print(f"    {c:>3} 次  {k}")

    print()
    print("=== 结论 ===")
    print(f"  局部看起来 {t1:.0%} 准确，任务级却是 {ok/total:.0%} 可用。")
    print("  只报 loss 或 accuracy，会高估模型能力。")


if __name__ == "__main__":
    args = sys.argv[1:]
    path = args[0] if args else "gpt_ckpt.pt"
    per = int(args[1]) if len(args) > 1 else 10
    ntok = int(args[2]) if len(args) > 2 else 200
    main(path, per, ntok)
