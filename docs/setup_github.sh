#!/usr/bin/env bash
# Create the private GitHub repo, labels, milestones, project board, branch
# protection, and starter issues for CMPE-249 CenterPoint + ROS 2.
#
# Do NOT run this until `gh` is authenticated as Quoc (personal account).
# The remote is already decided: PRIVATE repo cmpe249-centerpoint-ros2
# under Quoc's personal GitHub account. Pass that account as --owner.
#
# This script does not make git commits, does not push, and does not
# invite collaborators. All commits must come from Quoc's GitHub account.
#
# Usage:
#   ./docs/setup_github.sh --owner OWNER [--repo NAME] [--dry-run] [--protect-only]
set -euo pipefail

OWNER=""
REPO="cmpe249-centerpoint-ros2"
DRY_RUN=0
PROTECT_ONLY=0

usage() {
  cat <<EOF
Usage: $0 --owner OWNER [--repo NAME] [--dry-run] [--protect-only]

  --owner         Quoc's personal GitHub username (required).
                  Repo name defaults to the confirmed name cmpe249-centerpoint-ros2.
  --repo          Repository name (default: cmpe249-centerpoint-ros2)
  --dry-run       Print actions without calling the GitHub API
  --protect-only  Only apply branch protection on main (main must already exist)
EOF
  exit 2
}

while [[ $# -gt 0 ]]; do
  case "$1" in
    --owner) OWNER="${2:-}"; shift 2 ;;
    --repo) REPO="${2:-}"; shift 2 ;;
    --dry-run) DRY_RUN=1; shift ;;
    --protect-only) PROTECT_ONLY=1; shift ;;
    -h|--help) usage ;;
    *) echo "Unknown argument: $1" >&2; usage ;;
  esac
done

if [[ -z "$OWNER" ]]; then
  echo "error: --owner is required. Quoc's personal GitHub username is required." >&2
  usage
fi

FULL="${OWNER}/${REPO}"

# Resolve repo root (this file lives in docs/)
SCRIPT_DIR="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
ROOT="$(cd -- "${SCRIPT_DIR}/.." && pwd)"
ISSUES_FILE="${ROOT}/docs/starter_issues.md"

run() {
  if [[ "$DRY_RUN" -eq 1 ]]; then
    printf '[dry-run] '
    printf '%q ' "$@"
    printf '\n'
    return 0
  fi
  "$@"
}

need_gh() {
  if ! command -v gh >/dev/null 2>&1; then
    echo "error: gh is not installed" >&2
    exit 1
  fi
  if [[ "$DRY_RUN" -eq 1 ]]; then
    return 0
  fi
  if ! gh auth status >/dev/null 2>&1; then
    echo "error: gh is not authenticated. Run: gh auth login" >&2
    exit 1
  fi
}

# Milestone due dates: end of day America/Los_Angeles (PST, UTC-8, in Nov/Dec 2026).
# GitHub milestones expect an ISO-8601 timestamp.
declare -A MILESTONE_DUE=(
  ["M1 Env & data"]="2026-11-14T07:59:59Z"
  ["M2 Offline inference"]="2026-11-16T07:59:59Z"
  ["M3 ROS pipeline"]="2026-11-18T07:59:59Z"
  ["M4 Comparison + talk"]="2026-11-20T07:59:59Z"
  ["M5 Full eval & figures"]="2026-11-27T07:59:59Z"
  ["M6 Paper, repo, video"]="2026-12-03T07:59:59Z"
)

MILESTONE_TITLES=(
  "M1 Env & data"
  "M2 Offline inference"
  "M3 ROS pipeline"
  "M4 Comparison + talk"
  "M5 Full eval & figures"
  "M6 Paper, repo, video"
)

declare -A MILESTONE_DESC=(
  ["M1 Env & data"]="Ubuntu 22.04 + CUDA in WSL, Humble, nuScenes-mini on disk."
  ["M2 Offline inference"]="Pillar offline on mini; voxel attempt or FP16 fallback decision."
  ["M3 ROS pipeline"]="Boxes in RViz; both variants selectable in one launch file."
  ["M4 Comparison + talk"]="Comparison table, dry run, in-class talk, slides uploaded."
  ["M5 Full eval & figures"]="Val (or largest honest split) numbers, vector figures, failure analysis."
  ["M6 Paper, repo, video"]="Paper, public-when-approved repo, <=2 min video, Canvas package."
)

create_repo() {
  echo "==> Private repo ${FULL}"
  if [[ "$DRY_RUN" -eq 1 ]]; then
    echo "[dry-run] gh repo create ${FULL} --private --description ... (no push, no commit)"
    return 0
  fi
  if gh repo view "$FULL" >/dev/null 2>&1; then
    echo "    already exists, skipping create"
    return 0
  fi
  gh repo create "$FULL" --private \
    --description "CMPE-249: Real-Time 3D Object Detection for Autonomous Driving Using CenterPoint and ROS 2" \
    --disable-wiki
  echo "    created (empty, private). Add a remote and push after a commit from Quoc's account:"
  echo "      git remote add origin git@github.com:${FULL}.git"
  echo "    Do not invite collaborators. Do not push commits made under a shared or helper identity."
}

create_labels() {
  echo "==> Labels"
  local rows=(
    "perception|1d76db|Perception / model lead"
    "ros2|5319e7|ROS 2 / systems lead"
    "eval|006b75|Evaluation / experiments lead"
    "docs|0e8a16|Integration / docs lead (feat/docs branch)"
    "blocked|b60205|Work cannot proceed"
    "gpu-needed|fbca04|Needs a booked slot on the RTX 2070"
    "decision|d93f0b|Team decision that must be written down"
  )
  local row name color desc
  for row in "${rows[@]}"; do
    IFS='|' read -r name color desc <<<"$row"
    if [[ "$DRY_RUN" -eq 1 ]]; then
      echo "[dry-run] gh label create $name --color $color --repo $FULL"
      continue
    fi
    if gh label list --repo "$FULL" --json name --jq '.[].name' | grep -Fxq "$name"; then
      echo "    label exists: $name"
      continue
    fi
    gh label create "$name" --color "$color" --description "$desc" --repo "$FULL"
  done
}

create_milestones() {
  echo "==> Milestones"
  local title
  for title in "${MILESTONE_TITLES[@]}"; do
    local due="${MILESTONE_DUE[$title]}"
    local desc="${MILESTONE_DESC[$title]}"
    if [[ "$DRY_RUN" -eq 1 ]]; then
      echo "[dry-run] milestone '${title}' due ${due}"
      continue
    fi
    if gh api "repos/${FULL}/milestones" --jq '.[].title' | grep -Fxq "$title"; then
      echo "    milestone exists: $title"
      continue
    fi
    gh api "repos/${FULL}/milestones" -f title="$title" -f due_on="$due" -f description="$desc" >/dev/null
    echo "    created: $title"
  done
}

create_project() {
  echo "==> Project board (GitHub Projects v2)"
  local title="CMPE-249 CenterPoint ROS 2"
  if [[ "$DRY_RUN" -eq 1 ]]; then
    echo "[dry-run] gh project create --owner $OWNER --title '$title'"
    echo "[dry-run] field-create Board: Backlog, Ready, In progress, In review, Blocked, Done"
    return 0
  fi
  local existing
  existing="$(gh project list --owner "$OWNER" --limit 100 --format json \
    --jq ".projects[] | select(.title==\"${title}\") | .number" | head -n 1 || true)"
  local number
  if [[ -n "${existing}" ]]; then
    number="$existing"
    echo "    project already exists: #${number}"
  else
    number="$(gh project create --owner "$OWNER" --title "$title" --format json --jq '.number')"
    echo "    created project #${number}"
  fi
  if gh project field-create "$number" --owner "$OWNER" \
      --name "Board" \
      --data-type SINGLE_SELECT \
      --single-select-options "Backlog,Ready,In progress,In review,Blocked,Done"; then
    echo "    Board field created with the six team columns"
  else
    echo "    Board field may already exist, or the account lacks the project scope."
    echo "    If needed, add the columns by hand: Backlog, Ready, In progress, In review, Blocked, Done."
  fi
  echo "    Open the project, group the view by the Board field, and attach this repo."
}

protect_main() {
  echo "==> Branch protection on main"
  if [[ "$DRY_RUN" -eq 1 ]]; then
    echo "[dry-run] PUT repos/${FULL}/branches/main/protection (1 review, no force push, no required status checks yet)"
    return 0
  fi
  if ! gh api "repos/${FULL}/branches/main" >/dev/null 2>&1; then
    echo "    main does not exist on the remote yet. After the first commit from Quoc's account is pushed:"
    echo "      $0 --owner ${OWNER} --repo ${REPO} --protect-only"
    return 0
  fi
  # Required status checks are omitted until CI exists, otherwise merges would be stuck.
  gh api --method PUT "repos/${FULL}/branches/main/protection" \
    --input - >/dev/null <<'JSON'
{
  "required_status_checks": null,
  "enforce_admins": false,
  "required_pull_request_reviews": {
    "required_approving_review_count": 1,
    "dismiss_stale_reviews": true,
    "require_code_owner_reviews": false
  },
  "restrictions": null,
  "allow_force_pushes": false,
  "allow_deletions": false,
  "required_linear_history": false,
  "block_creations": false
}
JSON
  echo "    protection applied (1 approving review, no force-pushes, no required CI yet)"
}

create_issues() {
  echo "==> Starter issues from docs/starter_issues.md"
  if [[ ! -f "$ISSUES_FILE" ]]; then
    echo "error: missing $ISSUES_FILE" >&2
    exit 1
  fi
  if [[ "$DRY_RUN" -eq 1 ]]; then
    python3 - "$ISSUES_FILE" <<'ENDPY'
import sys, re
text = open(sys.argv[1], encoding="utf-8").read()
blocks = re.findall(r"<!-- issue\n(.*?)-->\n(.*?)<!-- /issue -->", text, flags=re.S)
print(f"[dry-run] would create {len(blocks)} issues")
for meta, _body in blocks:
    fields = {}
    for line in meta.splitlines():
        if ":" in line:
            k, v = line.split(":", 1)
            fields[k.strip()] = v.strip()
    print(f"  - ({fields.get('milestone','?')}) [{fields.get('labels','')}] {fields.get('title','')}")
ENDPY
    return 0
  fi

  python3 - "$FULL" "$ISSUES_FILE" <<'ENDPY'
import json, re, subprocess, sys

full, path = sys.argv[1], sys.argv[2]
text = open(path, encoding="utf-8").read()
blocks = re.findall(r"<!-- issue\n(.*?)-->\n(.*?)<!-- /issue -->", text, flags=re.S)

existing = set()
p = subprocess.run(
    ["gh", "issue", "list", "--repo", full, "--state", "all", "--limit", "500",
     "--json", "title", "--jq", ".[].title"],
    check=True, capture_output=True, text=True,
)
for line in p.stdout.splitlines():
    existing.add(line)

ms = json.loads(subprocess.check_output(
    ["gh", "api", f"repos/{full}/milestones", "--paginate"], text=True
) or "[]")
ms_map = {m["title"]: m["number"] for m in ms}

created = skipped = 0
for meta, body in blocks:
    fields = {}
    for line in meta.splitlines():
        if ":" in line:
            k, v = line.split(":", 1)
            fields[k.strip()] = v.strip()
    title = fields["title"]
    if title in existing:
        print(f"    exists: {title}")
        skipped += 1
        continue
    labels = [s.strip() for s in fields.get("labels", "").split(",") if s.strip()]
    milestone = fields.get("milestone", "")
    cmd = ["gh", "issue", "create", "--repo", full, "--title", title, "--body", body.strip()]
    for lab in labels:
        cmd.extend(["--label", lab])
    if milestone:
        if milestone not in ms_map:
            raise SystemExit(f"milestone not found on remote: {milestone}")
        cmd.extend(["--milestone", milestone])
    subprocess.run(cmd, check=True)
    print(f"    created: {title}")
    created += 1

print(f"    done: created {created}, skipped {skipped}")
ENDPY
}

need_gh
echo "Owner:  ${OWNER}"
echo "Repo:   ${FULL}"
echo "Root:   ${ROOT}"
if [[ "$DRY_RUN" -eq 1 ]]; then
  echo "Mode:   dry-run"
fi

if [[ "$PROTECT_ONLY" -eq 1 ]]; then
  protect_main
  exit 0
fi

create_repo
create_labels
create_milestones
create_project
protect_main
create_issues

echo
echo "Done. Next steps:"
echo "  1. Do not add collaborators. This is a solo repo under Quoc's personal account."
echo "  2. Set git config user.name / user.email to Quoc's GitHub identity and commit from feat/perception, feat/ros2, feat/eval, or feat/docs."
echo "  3. Push main once it has a commit from that account, then re-run with --protect-only if protection was skipped."
echo "  4. Keep the repo private until Quoc decides otherwise."
