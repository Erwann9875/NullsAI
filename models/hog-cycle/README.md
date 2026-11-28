# Hog 2.6 policy

This is the policy used for the 16-deck CRForge benchmark. It won 196 of 384 held-out simulator games (51.0%). The preceding tower policy won 173 on the same hands and seats. Giant beatdown improved from 0 to 7 wins out of 24 and air beatdown from 2 to 18. The other 336 games kept the same outcomes. [Results by deck](../../results/beatdown/README.md) · [Evaluation data](../../results/beatdown/evaluation.json)

`best_model.pt` is the upstream v4.4.2 checkpoint. `selected.pt` contains the 69 policy tensors from the fitted NullsAI checkpoint. The runner also loads the adjacent placement and defense tables, rollout head, and strategy settings. [Upstream project at the tested revision](https://github.com/cochon123/clash-royale-ai/tree/5609f61a10621ea5afb8669dfb787d6c6fde3cfe)

For a fresh checkout, follow the runner's local setup and place the model assets in its default directory. From the repository root in PowerShell, run

```powershell
New-Item -ItemType Directory -Force .runtime/models | Out-Null
Copy-Item -Path models/hog-cycle/*.pt, models/hog-cycle/*.npz, models/hog-cycle/*.json -Destination .runtime/models
```

The beatdown expert uses the compiled `PublicBoard` forecast. The full-match setup gives the JDK 21 build command and the CRForge simulator and table requirements. [Runner setup](../../memory_runner/USAGE.md#local-setup) · [Forecast build](../../memory_runner/USAGE.md#train-and-run-the-full-match-policy)
