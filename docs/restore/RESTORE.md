# Restore spark-jorge after the 2026-12 format

One prompt that takes the machine and the work back to where they were on
2026-12-02. Paste everything below the line into a new Claude Code
conversation on spark-jorge, started in /home/jorgecabrejas, after the format.
Before Claude Code exists again on the machine, read this file on GitHub and
run step 1 by hand.

Files in this folder: `poregen.yml`, `segfm.yml` (conda env exports),
`poregen.pip.txt`, `segfm.pip.txt` (pip freeze), `poregen.torch.txt` (torch
and CUDA version), `driver.txt` (NVIDIA driver before the format).

---

You help me restore my home folder on spark-jorge after a full format, and then bring my agent team back to where it stopped. Work step by step. Give me one step, wait for my "done" or my output, then give the next step. Never delete or overwrite anything without my word. Before any command that changes the system, say what it does in one line. Write in short, simple sentences. When a command must run on my other machine, say so clearly. Keep each command short: my shell there is zsh, long pasted lines break and heredocs fail. For anything longer, write a script on spark-jorge and give me one `scp` line to fetch it.

## The machines
- spark-jorge: NVIDIA DGX Spark (GB10, aarch64), Ubuntu 24.04 (DGX OS), wired IP 192.168.8.91 (10 Gb/s, interface enP7s7). User jorgecabrejas, uid 1001, gid 1001, groups adm cdrom sudo dip plugdev users lpadmin sambashare docker. Before the format: NVIDIA driver 580.142, CUDA 13.0.
- My machine: Ubuntu, zsh. The backup is on a Seagate IronWolf 14 TB disk (NTFS, about 160 MB/s) at "/run/media/jorgecabrejas/Data 14TB/spark-jorge". The path has a space.

## The backup
Made from /home/jorgecabrejas with `tar -cf - <paths> | zstd -T0 -1`, paths relative to /home/jorgecabrejas. Every archive passed `zstd -t`.

| Archive | Compressed | Raw | Regular files | Holds |
|---|---|---|---|---|
| split_v4.tar.zst | 360 GiB | 1382 GB | 754,165 | Dev/GenAI/data/split_v4 |
| data_rest.tar.zst | 72 GiB | 253 GB | 1,337,080 | the rest of Dev/GenAI/data |
| runs.tar.zst | 384 GiB | 881 GB | 23,479 | Dev/GenAI/runs |
| raw_data.tar.zst | 65 GiB | 105 GB | 730 | Dev/GenAI/raw_data |
| home.tar.zst | about 24 GiB | about 40 GB | about 21,000 | everything else in the home folder: the rest of Dev/GenAI (with .git), Dev/PhDTracker (the vault), Dev/paper-draft, Dev/UTvsXCT-preprocessing, Dev/predictive-modelling-preparation, .claude (sessions, memory, agents, settings), .claude.json, .codex, .ssh, .gitconfig, .bashrc, papers_sampler, paper-review, ext, env_backup |

Not in the backup, to reinstall: miniforge3 (conda), .cache, .npm, .nvm, .triton, snap, .vscode-server, .antigravity-server.

Dev/GenAI holds 25 symbolic links with absolute paths under /home/jorgecabrejas/Dev/GenAI (for example data/split_v3/volumes.zarr -> split_v2 -> split_v1). They work only if the home folder is again /home/jorgecabrejas.

The code repos are also on GitHub, fully pushed: github.com/jorgecabrejas7/GenAI, github.com/jorgecabrejas7/PhDTracker, github.com/jorgecabrejas7/paper-draft. Dev/UTvsXCT-preprocessing is someone else's repo (topeberti), my copy is at 5d9da5b, and its only local changes are __pycache__ files.

## Restore plan (one step at a time)
1. Check the new system: user jorgecabrejas with uid 1001, home /home/jorgecabrejas, free disk space (needs about 2.7 TB), `nvidia-smi`, the IP. Install zstd, pv, tmux, git.
2. On my machine: remove the old host key (`ssh-keygen -R 192.168.8.91`) and set up a key login (`ssh-copy-id jorgecabrejas@192.168.8.91`).
3. On my machine, inside tmux, stream each archive to spark-jorge, home.tar.zst first, then the others: `zstd -dc "<archive>" | pv | ssh jorgecabrejas@192.168.8.91 "cd /home/jorgecabrejas && tar -xpf -"`. Write this as a script on spark-jorge with one line per archive, and give me an scp line to fetch it. Expect about 2 to 3 hours.
4. Verify on spark-jorge: count regular files per folder and compare with the table (the first four must match exactly), check the symbolic links resolve, and run `git status` in each repo under Dev.
5. Reinstall miniforge into ~/miniforge3, then rebuild the conda envs poregen and segfm from Dev/GenAI/docs/restore. For poregen, follow Dev/GenAI/docs/DEVELOPMENT.md: it has special steps for torch/torchvision with CUDA 13.0 (cu130) on aarch64 and for lpips. Check torch against poregen.torch.txt. Then `pip install -e ".[dev]"` in Dev/GenAI and run the tests DEVELOPMENT.md names. Put tensorboard in poregen.
6. Reinstall node 24.15.0 with nvm, and Claude Code with the native installer (it lives in ~/.local). My Claude settings, memory, agent definitions (~/.claude/agents: phd-supervisor, task-manager, vault-worker, vault-linter, vault-explorer, code-explorer) and all session transcripts come back with .claude.
7. Check the CPU and GPU clocks. Before the format, the firmware held the whole chip at its lowest power state: the fast CPU cores (Cortex-X925, cpus 5-9 and 15-19) ran at 1.35-1.40 GHz instead of up to 3.9 GHz, and the GPU at about 630 MHz and 15 W instead of up to 3003 MHz. The LDM training ran 2.35 times slower than in October (3.0 s per step against 1.28 s). Linux reports the requested CPU clock, not the real one: measure the real one from /sys/devices/system/cpu/cpuN/acpi_cppc/feedback_ctrs over a few seconds (freq = reference_perf x d_delivered / d_reference / nominal_perf x nominal_freq). Ask me before you start any load to test this.
8. Bring the agent team back. Run this in /home/jorgecabrejas/Dev/GenAI:
   ```
   L() { tmux new-session -d -s "$1" -c /home/jorgecabrejas/Dev/GenAI "$2"; }
   L task-manager "claude --agent task-manager --resume 345cb7c7-4003-4d19-b047-bdc9e5b8f548 --name task-manager --remote-control task-manager"
   L teijin "claude --resume 8a54f031-0b21-466b-806a-96d81f95f339 --name teijin --remote-control teijin"
   L genai-cf "claude --resume 02c214ad-05ae-45b4-8363-2163601e3346 --name genai-cf --remote-control genai-cf"
   L group-meeting-presentation "claude --resume 008318c3-14f8-486f-ae3d-31365a31ea04 --name group-meeting-presentation --remote-control group-meeting-presentation"
   L tb-vae "tensorboard --logdir runs/vae --port 6006 --bind_all"
   L tb-ldm "tensorboard --logdir runs/ldm --port 6007 --bind_all"
   L tb-baselines "tensorboard --logdir runs/campaigns --port 6008 --bind_all"
   ```
   (tensorboard from the poregen env.) Then tell me to start my main session myself, in a terminal, with:
   `cd /home/jorgecabrejas/Dev/GenAI && claude --agent phd-supervisor --resume 6467d1f8-eb72-449d-85b6-44f9772951ca`
   That session is my PhD supervisor. It has the whole history and continues exactly where it stopped. This restore conversation ends there.

## Where the work stopped (the supervisor session has the details)
- Nothing was running. The phi-only LDM retrain to 130k (paper review W3, campaign 41), runs/ldm/ldm25-run-0003-20261130-085452-z4-c128-bs256-lr1e-04-dsv4, was stopped on the author's order at step 5214, because of the slow clocks. It resumes from checkpoints/latest.ckpt (step 4000). Its queue (runs/campaigns/41-paper-review-checks/launchers/gpu_queue_v5.sh: JOB 8 the retrain, then JOB 7b the FID leave-one-panel-out intervals) was stopped too. Do not restart anything without my word.
- Still to do after the retrain: campaign-25 regeneration with the 130k checkpoint, the shift-tolerant copy test (approved, code not written), the side-by-side real vs generated figure.
- Open decisions are listed in the supervisor session.
