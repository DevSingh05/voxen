#!/bin/sh
# PreToolUse hook (Bash): refuses destructive shell commands for every agent.
# voxen rule: never delete anything; move it into archive/ instead (AGENTS.md).
cmd=$(jq -r '.tool_input.command // empty')
[ -z "$cmd" ] && exit 0

# Command words at a command position (start, after ; & | ( ` or a newline, or after sudo/xargs/env).
start='(^|[;&|(`]|\n|\b(sudo|xargs|env|exec|nohup|time)[[:space:]]+)[[:space:]]*'
if printf '%s' "$cmd" | grep -Eq "${start}(rm|rmdir|unlink|shred|srm|truncate)([[:space:]]|$)" \
  || printf '%s' "$cmd" | grep -Eq -- '-delete([[:space:]]|$)|-exec[[:space:]]+rm[[:space:]]' \
  || printf '%s' "$cmd" | grep -Eq 'git[[:space:]]+(reset[[:space:]]+--hard|clean|restore|checkout[[:space:]]+(--[[:space:]]|-f|\.)|stash[[:space:]]+(drop|clear)|branch[[:space:]]+-D|push[[:space:]].*(-f([[:space:]]|$)|--force))'
then
  echo "BLOCKED by voxen no-destroy hook: deleting or discarding is never allowed (rm, rmdir, unlink, truncate, find -delete, git reset --hard/clean/restore/checkout --, stash drop, force push). Move the file into /Users/devsingh/Developer/minecraft/archive/ and log it in archive/README.md, or leave temp files in the scratchpad. Do not try to work around this." >&2
  exit 2
fi
exit 0
