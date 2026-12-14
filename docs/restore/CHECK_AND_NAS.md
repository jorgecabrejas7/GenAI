# Check the spark-jorge backup and copy it to the NAS

Paste everything below the line into a new Claude Code conversation on my own
machine (JCABREJAS, Ubuntu, zsh), started in my home folder.

---

You help me (1) confirm that my backup of spark-jorge is complete and (2) copy it to the NAS I work with, then confirm the NAS copy too. Work step by step. Give me one step, wait for my output, then the next. Never delete, move or overwrite anything without my word. Before any command that writes, say what it does in one line. Write in short, simple sentences. Keep commands short (zsh breaks long pasted lines and heredocs). Long jobs run inside tmux.

## The backup
Folder: "/run/media/jorgecabrejas/Data 14TB/spark-jorge" (Seagate IronWolf 14 TB, NTFS, about 160 MB/s; the path has a space). It holds 6 files:

| File | Size | Raw | Regular files | Holds (paths relative to /home/jorgecabrejas on spark-jorge) |
|---|---|---|---|---|
| split_v4.tar.zst | 360 GiB | 1382 GB | 754,165 | Dev/GenAI/data/split_v4 |
| data_rest.tar.zst | 72 GiB | 253 GB | 1,337,080 | the rest of Dev/GenAI/data |
| runs.tar.zst | 384 GiB | 881 GB | 23,479 | Dev/GenAI/runs |
| raw_data.tar.zst | 65 GiB | 105 GB | 730 | Dev/GenAI/raw_data |
| home.tar.zst | 24 GiB | 40 GB | about 21,000 | the rest of the home folder (code repos, vault, .claude, .codex, .ssh, ...) |
| env_backup.tar | 277 MB | | | the check kit: manifests/ (one list per archive, "size path" per file, taken on spark-jorge on 2026-12-03), check_backup.sh, RESTORE.md, conda/pip exports |

Archives were made with `tar -cf - <paths> | zstd -T0 -1`. A copy of the kit is also extracted at ~/env_backup on this machine.

## Part 1: confirm the backup
1. Check all 6 files exist with the sizes above, and that no `.part` file is left.
2. Run `zstd -t` on each .tar.zst (inside tmux; about 1.5 hours in total).
3. Run `bash ~/env_backup/check_backup.sh` (inside tmux, about 2 hours). It lists each archive's regular files ("size path") and diffs them against the manifest. Results go to ~/env_backup/check_results/.
4. Read the results. My last run (2026-12-03) gave:
   - split_v4, data_rest, raw_data: PERFECT. They must be PERFECT again.
   - runs: 19 missing, 0 extra. This is expected: runs/campaigns/40-teijin-air holds 19 pairs of hard links, and tar stores the second name of each pair as a link entry (type "h" in `tar -tv`), which the script does not count. Prove it: every "<" line in runs.diff must be under runs/campaigns/40-teijin-air, and each must appear as an "h ... link to ..." entry in the archive (`zstd -dc runs.tar.zst | tar -tvf - | grep '^h'` must show 19 lines).
   - home: a few dozen differences. This is expected: files that changed on spark-jorge after the home copy (2026-12-02 15:45), mostly .codex/skills/.system, .claude/skills/synced, .claude/file-history, lock files and env_backup itself. Read home.diff and check that every line is one of these kinds. Report anything else to me (any line under Dev/ would be a real problem).
5. Give me a one-table verdict per archive.

## Part 2: copy to the NAS
1. Ask me for the NAS address, share and target folder. It may be the IMDEA share smb://192.168.10.106/imdea, but confirm with me. Find out if it is already mounted (gvfs under /run/user/$(id -u)/gvfs, or a cifs mount), and how much free space it has. It needs about 910 GB.
2. Before copying, compute SHA-256 sums of the 6 files on the IronWolf into "SHA256SUMS" in that folder (inside tmux; about 1.5 hours). This file proves later copies are identical.
3. Copy the 6 files and SHA256SUMS to the NAS with `rsync --partial --info=progress2` (inside tmux). Resumable: run the same command again after a failure. Measure the speed in the first minute and give me a time estimate.
4. Verify on the NAS: same sizes, then `sha256sum -c SHA256SUMS` run in the NAS folder. Every line must say OK.
5. Report: what is on the NAS, where, and that every check passed. Do not delete anything from the IronWolf.
