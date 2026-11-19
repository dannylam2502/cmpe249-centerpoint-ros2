# GitHub setup

This document is for turning the local tree at `/workspace/cmpe249/cmpe249-centerpoint-ros2` into the **private** GitHub repository already decided for this project:

- **Owner:** Quoc Dung Lam’s **personal** GitHub account (pass the account username as `--owner`; the handle itself is whatever login Quoc uses)
- **Name:** `cmpe249-centerpoint-ros2`
- **Visibility:** private at creation. Do not make it public, and do not submit a Canvas link, without Quoc’s explicit sign-off.

Quoc is the sole author. The script does **not** invite collaborators. All commits must come from Quoc’s GitHub account.

**Do not run `setup_github.sh` until `gh` is authenticated as Quoc** (or as an account that can create a private repo under his personal user). This skeleton is intentionally not committed; the first commit should be made from his identity.

## Prerequisites

- GitHub CLI (`gh`) installed and authenticated: `gh auth login` (a repo `workflow` or `admin` scope is needed for branch protection; `project` scope is needed for the board).
- Permission to create a private repo under Quoc’s personal account.

## What the script does

`docs/setup_github.sh --owner <QUOC_GITHUB_USERNAME> [--repo cmpe249-centerpoint-ros2]` will, once authenticated:

1. Create the **private** repository `<owner>/cmpe249-centerpoint-ros2` if it does not already exist. It does **not** push this tree, does **not** make any commits, and does **not** add collaborators.
2. Create labels: `perception`, `ros2`, `eval`, `docs`, `blocked`, `gpu-needed`, `decision`.
3. Create milestones with due dates at the end of day America/Los_Angeles:
   - M1 Env & data — 2026-11-13
   - M2 Offline inference — 2026-11-15
   - M3 ROS pipeline — 2026-11-17
   - M4 Comparison + talk — 2026-11-19
   - M5 Full eval & figures — 2026-11-26
   - M6 Paper, repo, video — 2026-12-02
4. Create a GitHub Project (v2) titled “CMPE-249 CenterPoint ROS 2” and a single-select **Board** field with columns Backlog, Ready, In progress, In review, Blocked, Done. (GitHub’s default Status field is left alone; use the Board field for the project columns, or remap the default Status options by hand if you prefer one field.)
5. If `main` already exists on the remote, enable branch protection: no direct pushes, one approving review, no force-pushes. Required status checks are left unset until CI exists.
6. File the starter issues from `docs/starter_issues.md`, each with its label(s) and milestone.

The script is idempotent where it reasonably can be (it will skip labels, milestones, and issues whose titles already exist).

## What to do by hand after the script

- On the machine that will commit, set `git config --local user.name` / `user.email` to Quoc’s GitHub-recognized identity, as in [CONTRIBUTING.md](../CONTRIBUTING.md).
- Make the first commit from that identity (workstream work goes on `feat/perception`, `feat/ros2`, `feat/eval`, or `feat/docs`) and push `main`.
- Re-run the script with `--protect-only` if protection was skipped because `main` did not exist yet.
- Point the project board view at the **Board** field.
- Decide later, in the dedicated decision issue, when (if) the repo becomes public.

## Command

```bash
# From the repo root, after gh auth as Quoc:
./docs/setup_github.sh --owner QUOC_GITHUB_USERNAME
# equivalent:
./docs/setup_github.sh --owner QUOC_GITHUB_USERNAME --repo cmpe249-centerpoint-ros2
```

Dry-run (prints actions, changes nothing):

```bash
./docs/setup_github.sh --owner QUOC_GITHUB_USERNAME --dry-run
```

Do not run this script as part of scaffolding the local tree, and do not push from this scaffolding session.
