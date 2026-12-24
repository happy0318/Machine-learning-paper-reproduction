#!/usr/bin/env bash
# Usage:
#   bash scripts/push_to_github.sh https://github.com/<user>/<repo>.git
set -e
REPO_URL="$1"
if [ -z "$REPO_URL" ]; then
  echo "Usage: bash scripts/push_to_github.sh <github-repo-url>"
  exit 1
fi
cd "$(dirname "$0")/.."
git init
git add .
git -c user.name="${GIT_USER_NAME:-happy0318}" -c user.email="${GIT_USER_EMAIL:-2217846430@qq.com}" commit -m "Complete Flow Matching (ICLR 2023) reproduction report, code and workflow" || true
git branch -M main
if ! git remote get-url origin >/dev/null 2>&1; then
  git remote add origin "$REPO_URL"
else
  git remote set-url origin "$REPO_URL"
fi
git push -u origin main
