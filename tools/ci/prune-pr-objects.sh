#!/usr/bin/env bash
# Deletes the objects that build-check kept for a pull request's next push (pr-objects-*) once no
# run has used them for <hours>. Without this they would fill the repository's 10 GB and evict the
# caches that every build restores.
#
# usage: prune-pr-objects.sh <hours>
set -euo pipefail

export PRUNE_BEFORE
PRUNE_BEFORE=$(date -u -d "$1 hours ago" +%Y-%m-%dT%H:%M:%SZ)
caches=$(gh cache list -R "$GITHUB_REPOSITORY" --limit 1000 --json id,key,lastAccessedAt \
    --jq '.[] | select((.key | startswith("pr-objects-")) and .lastAccessedAt < env.PRUNE_BEFORE) | "\(.id) \(.key)"')
while read -r id key; do
    if [ -n "$id" ]; then
        echo "Deleting $key"
        gh cache delete -R "$GITHUB_REPOSITORY" "$id"
    fi
done <<< "$caches"
