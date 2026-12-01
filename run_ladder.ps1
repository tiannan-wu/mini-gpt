# 数据阶梯重跑（修正早停阈值后）
# 用法：  .\run_ladder.ps1
# 预计：  三段各 ~30 分钟（EVAL_ITERS 从 50 提到 200，评测变慢）

cd $PSScriptRoot
$env:STEPS = "12000"      # 三段用同一个 LR 调度，才可比

foreach ($d in @("train_4m", "train_25m", "train_100m")) {
    $env:DATA = "data/$d.txt"
    Write-Host "`n===================== $d =====================" -ForegroundColor Cyan
    "q" | & "D:\DeepSeek-AI-Plan\.venv\Scripts\python.exe" train_gpt.py
}

Write-Host "`n全部跑完。checkpoint: gpt_ckpt_train_{4m,25m,100m}.pt" -ForegroundColor Green
