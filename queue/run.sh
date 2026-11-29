#!/usr/bin/env bash
# Claim-scale GPU queue. Runs queue/jobs.txt top to bottom.
#
#   bash queue/run.sh          # start, or resume after a crash or power cut
#
# - Resumable: a finished job (queue/state/<id>.done) is skipped. A job that was cut off mid-run
#   starts again from scratch. A failed job is logged, marked failed and skipped; the queue moves on.
#   RETRY_FAILED=1 retries failed jobs.
# - "seq" jobs get the GPU to themselves; up to PAR (default 2) consecutive "par" jobs run at once.
# - Every attempt has its own log: runs/queue/<id>.<UTC timestamp>.log (failed attempts are kept).
#   Events (start/ok/FAILED) are appended to runs/queue/events.log.
# - One-line status in queue/STATUS, also pushed to the `queue-status` branch (PUSH_STATUS=0 to turn
#   that off). From the laptop: git fetch -q origin queue-status && git show origin/queue-status:STATUS
# - Holds /tmp/gpu.lock for its whole lifetime, so ad hoc `flock /tmp/gpu.lock ...` commands wait.
set -uo pipefail
R="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
Q="$R/queue"; ST="$Q/state"; LG="$R/runs/queue"
JOBS="${JOBS:-$Q/jobs.txt}"; PAR="${PAR:-2}"
SW="$HOME/.queue-status"   # worktree of the queue-status branch
mkdir -p "$ST" "$LG"

exec 9>/tmp/gpu.lock
flock -n 9 || { echo "GPU lock held (another queue or job is running)"; exit 1; }
rm -f "$ST"/*.running   # leftovers from an interrupted run

now() { date -u +%FT%TZ; }
event() { echo "[$(now)] $*" >> "$LG/events.log"; }

push_status() {
  [[ "${PUSH_STATUS:-1}" == 1 ]] || return 0
  ( flock -w 120 8 || exit 0
    if [[ ! -d "$SW/.git" && ! -f "$SW/.git" ]]; then
      git -C "$R" worktree add -q --detach "$SW" && cd "$SW" && git checkout -q --orphan queue-status \
        && git rm -rqf . >/dev/null 2>&1
    fi
    cp "$Q/STATUS" "$SW/STATUS"; tail -n 40 "$LG/events.log" > "$SW/events_tail.log"
    cd "$SW" && git add STATUS events_tail.log \
      && { git commit -q --amend -m "queue status" 2>/dev/null || git commit -q -m "queue status"; } \
      && timeout 90 git push -qf origin queue-status
  ) 8>"$Q/.push.lock" >/dev/null 2>&1 & disown
}

status() {   # status <queue state word>
  ( flock 7
    total=$(grep -cEv '^\s*(#|$)' "$JOBS")
    done_n=$(ls "$ST" | grep -c '\.done$')
    failed=$(ls "$ST" | grep '\.failed$' | sed 's/\.failed$//' | tr '\n' ' ')
    running=$(ls "$ST" | grep '\.running$' | sed 's/\.running$//' | tr '\n' ' ')
    echo "$(now) | queue $1 | done $done_n/$total | running: ${running:-none} | failed: ${failed:-none}" > "$Q/STATUS"
  ) 7>"$Q/.status.lock"
  push_status
}

launch() {   # launch <id> <command>; runs in the background
  local id="$1" cmd="$2" log="$LG/$1.$(date -u +%Y%m%dT%H%M%SZ).log"
  touch "$ST/$id.running"; rm -f "$ST/$id.failed"
  event "start $id"; status running
  (
    t0=$(date +%s)
    { echo "# job: $id"; echo "# cmd: $cmd"; echo "# start: $(now)"; nvidia-smi --query-gpu=name,driver_version,memory.used --format=csv,noheader; } > "$log"
    bash -c "cd '$R' && $cmd" >> "$log" 2>&1 < /dev/null; rc=$?
    echo "# exit: $rc  elapsed: $(( $(date +%s) - t0 ))s  end: $(now)" >> "$log"
    if [[ $rc == 0 ]]; then touch "$ST/$id.done"; event "ok $id ($(( ($(date +%s) - t0) / 60 )) min)"
    else echo "$rc" > "$ST/$id.failed"; event "FAILED $id rc=$rc log=$(basename "$log")"; fi
    rm -f "$ST/$id.running"
    status running
  ) &
}

kill_tree() { local c; for c in $(pgrep -P "$1"); do kill_tree "$c"; done; kill "$1" 2>/dev/null; }
stop() { event "queue stopped (signal)"; for p in $(jobs -p); do kill_tree "$p"; done; wait; rm -f "$ST"/*.running; status stopped; exit 130; }
trap stop INT TERM HUP

event "queue start (PAR=$PAR)"; status running
while read -r id mode cmd <&3; do
  [[ -z "$id" || "$id" == \#* ]] && continue
  [[ -f "$ST/$id.done" ]] && continue
  [[ -f "$ST/$id.failed" && "${RETRY_FAILED:-0}" != 1 ]] && continue
  if [[ "$mode" == par ]]; then
    while (( $(jobs -rp | wc -l) >= PAR )); do wait -n; done
    launch "$id" "$cmd"
  else
    wait
    launch "$id" "$cmd"; wait
  fi
done 3< "$JOBS"
wait
event "queue finished"; status finished
sleep 5   # let the last status push start
