# Contributing

This is a solo CMPE-249 course project. The author is **Quoc Dung Lam**. Perception, ROS 2, Eval, and Docs are workstreams in this repository, not additional student authors.

**All commits are made from Quoc’s GitHub account.** Do not commit under a shared, assistant, or helper identity. Assistants may prepare files on a branch; the commit and the pull request are opened from Quoc’s account. Role branches and reviewed PRs still apply, as described below.

## Git identity (set this before the first commit)

On every machine used to commit (WSL, the MSI, a laptop), set the local repo to Quoc’s GitHub-recognized name and email — the email on the GitHub account, or the `users.noreply.github.com` address from GitHub → Settings → Emails.

```bash
git config --local user.name "Quoc Dung Lam"
git config --local user.email "YOUR_GITHUB_NOREPLY_OR_ACCOUNT_EMAIL"

# Confirm before you commit:
git config --get user.name
git config --get user.email
```

Use `--local` (not `--global`) if other work on the same machine should keep a different identity. Never rewrite `main` history after work has been based on it.

## Branch model

- `main` — protected. No direct pushes. Merge only through a PR with at least one approving review. Do not require CI status checks until a workflow actually exists (otherwise merges would be stuck). Do not rewrite `main` history after other branches have been based on it.
- Workstream branches, long-lived until after the 19 November 2026 talk, then shorter feature branches:
  - `feat/perception`
  - `feat/ros2`
  - `feat/eval`
  - `feat/docs` — paper, slides, README, video scripts (this is the docs workstream branch; do not use `docs/paper`)
- Integration branches as needed, for example `integ/nov19-demo`.

Create a workstream branch from an up-to-date `main`:

```bash
git fetch origin
git checkout main
git pull
git checkout -b feat/docs
```

After 19 November, prefer short branches such as `feat/eval/val-metrics` branched from `main`, still prefixed by the workstream.

## Pull requests

- One PR, one main concern.
- Title with the workstream prefix: `perception:`, `ros2:`, `eval:`, or `docs:`.
- At least one review before merge (not a direct push to `main`). Perception and ROS 2 workstreams must review each other’s interface PRs (topic contract, `predict()` API, message conventions).
- The PR body must state what changed, how to test, and any 8 GB VRAM notes (the template asks for this).
- Do not merge broken launch files onto `main` after 16 November 2026.
- Prefer small, daily commits and PRs over one dump on 1 December 2026.

## Conventional commits

Write commit messages as `type(scope): short summary`, in the imperative mood.

Types: `feat`, `fix`, `docs`, `chore`, `refactor`, `test`, `perf`, `ci`.

Scopes: `perception`, `ros2`, `eval`, `paper`, `slides`, `video`, `readme`, `github`.

Examples:

- `feat(ros2): publish Detection3DArray`
- `feat(perception): wrap pillar predict() API`
- `docs(paper): add failure analysis`
- `docs(readme): document topic contract`
- `chore(github): add issue templates`

## What does not go in git

Checkpoints (`*.pth`, `*.pt`, `*.onnx`, `*.engine`) and nuScenes blobs stay **out of git**. Git LFS only if a tiny weight file is really needed, and only after an explicit decision. Record download URLs and SHA256 hashes in the README. Rosbags and colcon `build/`, `install/`, and `log/` are gitignored.

## Project tracking

Milestones M1–M6, labels, and the project board are created by `docs/setup_github.sh` once `gh` is authenticated as Quoc. The remote is already decided: a **private** repo named `cmpe249-centerpoint-ros2` under Quoc’s personal GitHub account. Pass that account as `--owner`. The script does not add collaborators and does not make commits. Issue and PR templates live under `.github/`.
