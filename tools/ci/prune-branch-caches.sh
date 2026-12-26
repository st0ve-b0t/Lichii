#!/usr/bin/env bash
# Deletes Actions caches that a pull request or another branch than <branch> saved, once nothing has
# used them for <days>. No other branch can restore them, but they count towards the repository's
# 10 GB. The default branch's caches, which every branch restores, are left alone.
#
# usage: prune-branch-caches.sh <branch> <days>
set -euo pipefail

export PRUNE_KEEP_REF="refs/heads/$1" PRUNE_BEFORE
PRUNE_BEFORE=$(date -u -d "$2 days ago" +%Y-%m-%dT%H:%M:%SZ)
caches=$(gh cache list -R "$GITHUB_REPOSITORY" --limit 1000 --json id,key,ref,lastAccessedAt \
    --jq '.[] | select(.ref != env.PRUNE_KEEP_REF and .lastAccessedAt < env.PRUNE_BEFORE) | "\(.id) \(.ref) \(.key)"')
while read -r id ref key; do
    if [ -n "$id" ]; then
        echo "Deleting $key of $ref"
        gh cache delete -R "$GITHUB_REPOSITORY" "$id"
    fi
done <<< "$caches"
