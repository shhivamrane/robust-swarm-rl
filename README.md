# robust-swarm-rl

**Does l_inf robustness protect drone swarms from realistic GPS spoofing? A threat-model mismatch study.**

Work in progress. A small PPO drone swarm in gym-pybullet-drones is hardened with standard l_inf defences (noise augmentation, PGD adversarial training, SA-PPO-style regularisation) and then evaluated against physically realistic, rate-limited GPS-spoofing ramps and a Byzantine neighbour, with a detector to measure how stealthy each attack is.

- Research background and threat parameters: [RESEARCH.md](RESEARCH.md)
- Milestones and progress: [PLAN.md](PLAN.md)

Setup, results and reproduction instructions will be added as milestones complete.

## Running on Kaggle

Training runs on free Kaggle CPU kernels, one kernel per (config, seed). The launcher
packs the current repo code into each kernel, so nothing has to be pushed to GitHub first.

```bash
pip install -e ".[kaggle]"          # the Kaggle CLI, in the project venv
kaggle auth login                   # one-time browser login
python scripts/kaggle_launch.py --build-wheel --username <you>   # once, ~30 min on Kaggle
python scripts/kaggle_status.py --watch 300                       # wait for sr-build-wheel: complete
python scripts/kaggle_launch.py configs/smoke.yaml                # ~10 min incl. install
python scripts/kaggle_status.py --watch 120
python scripts/kaggle_fetch.py                                    # -> results/runs/<run>/
```

Then `python scripts/kaggle_launch.py configs/baseline.yaml` for the 5-seed baseline.
`kaggle/README.md` explains the two kernel types.

### Troubleshooting

- **Authentication.** `kaggle auth login` (browser) is easiest. Alternatives: an API token
  from kaggle.com/settings/api saved to `~/.kaggle/access_token`, or `KAGGLE_API_TOKEN` in
  the environment. A legacy `~/.kaggle/kaggle.json` also works. The launcher needs your
  username once (`--username`), then remembers it in `results/kaggle/manifest.json`.
- **"Internet is disabled" or pip can't download.** The kernels need internet
  (`enable_internet: true` is set). Kaggle only allows it after you verify a phone number
  on your account (Settings → Phone verification). Open the kernel page and check the
  Internet toggle in the right panel.
- **W&B.** Add `WANDB_API_KEY` under Add-ons → Secrets in the Kaggle editor. Kernels
  created through the API may not have the secret attached; open the kernel once, tick the
  secret, and later versions keep it. Without the secret, runs log offline and you upload
  them afterwards with `python scripts/kaggle_fetch.py --wandb-sync`. Training is unaffected.
- **PyBullet build errors / slow setup.** If a kernel log says `no prebuilt PyBullet wheel
  attached`, it is compiling PyBullet itself (~20 min extra). Check that `sr-build-wheel`
  finished with status `complete` and that its `wheels/BUILD_INFO.json` says Python 3.13.
  Then relaunch. Locally on Windows, compiling needs Visual Studio Build Tools (C++ workload).
- **12 h limit and `--resume`.** Kaggle stops a kernel after 12 h. Runs use
  `time_limit_h: 11`, so they checkpoint and exit cleanly before that. A run that stopped
  early has `"complete": false` in `results/runs/<run>/status.json`. Fetch it, then run
  `python scripts/kaggle_launch.py <sweep>.yaml --resume --seeds <s>`. The launcher packs the
  fetched checkpoint into the new kernel version and training continues from there.
- **Kernel failed (`error`).** `kaggle_fetch.py` still downloads what exists. The full log
  is in `results/runs/<run>/kaggle/*.log`, and `kernel_info.json` has the install details
  and timings.
- **Too many kernels at once.** Kaggle allows **5 concurrent batch CPU sessions** per account. Pushing more fails with "Maximum batch CPU session count of 5 reached", and the launcher reports `[fail]`. Use `kaggle_launch.py <sweep>.yaml --max-active 5` to queue: it waits for a free slot before each push. Runs already running or complete are skipped, so re-running the same command is safe.
