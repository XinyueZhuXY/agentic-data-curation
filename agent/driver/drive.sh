#!/usr/bin/env bash
# Drive one agent run: resume its Claude Code session whenever one of its jobs ends, an automatic eval lands, a local
# task (failure analysis, local code check) ends, or every WAKE_EVERY s. Stop on DONE, on an evaluation submission
# >= TARGET/HELDOUT_N, on MAX_TURNS, when the training budget is spent and nothing is running, when the agent's own
# working time (the summed duration of its turns, not the time it waits for jobs between turns) reaches AGENT_HOURS,
# or at a wall-clock safety stop SAFETY_HOURS after the first turn. A file NOTE in the control dir wakes the agent
# with its text. Writing DONE to <workspace>/STATE stops it within a minute (no new turns, no new jobs).
#
#   drive.sh <workspace> <control dir>       settings: <control dir>/drive.env (see README.md)
set -uo pipefail
WS=$(realpath "$1"); CTRL=$(realpath "$2")
[[ -f $CTRL/drive.env ]] && source "$CTRL/drive.env"
TARGET=${TARGET:-199}; HELDOUT_N=${HELDOUT_N:-200}; MAX_TURNS=${MAX_TURNS:-300}; WAKE_EVERY=${WAKE_EVERY:-7200}
AGENT_HOURS=${AGENT_HOURS:-10}; SAFETY_HOURS=${SAFETY_HOURS:-168}
secs() { awk -v h="$1" 'BEGIN { printf "%d", h * 3600 }'; }   # hours (may be fractional) -> integer seconds
AGENT_S=$(secs "$AGENT_HOURS"); SAFETY_S=$(secs "$SAFETY_HOURS")
MODEL=${MODEL:-claude-opus-5-5}; CLAUDE_BIN=${CLAUDE_BIN:-claude}; HERE=$(dirname "$(realpath "$0")")
mkdir -p "$CTRL"; cd "$WS"
export CLAUDE_CODE_DISABLE_AUTO_MEMORY=1
log() { echo "$(date +%F_%T) $*" | tee -a "$CTRL/driver.log"; }
SID_FILE=$CTRL/SESSION_ID
[[ -s $SID_FILE ]] || python3 -c "import uuid;print(uuid.uuid4())" > "$SID_FILE"
SID=$(cat "$SID_FILE")
[[ -s $CTRL/START_TIME ]] || date +%s > "$CTRL/START_TIME"
DEADLINE=$(( $(cat "$CTRL/START_TIME") + SAFETY_S ))
work_s() { python3 - "$CTRL" <<'PY'
import glob, json, sys
t = 0
for f in glob.glob(sys.argv[1] + "/turn_*.jsonl"):
    for l in open(f):
        if '"type":"result"' in l.replace(" ", ""):
            try: t += json.loads(l).get("duration_ms", 0)
            except ValueError: pass
print(int(t / 1000))
PY
}
STATUS_LINES=${STATUS_LINES:-60}   # status lines in a wake-up message (after the budget line, which always comes first)
BUDGET_LINES='^(budget:|the benchmark data has|every training uses exactly)'   # tools/fx status lines put first
fmt_h() { printf '%d h %02d min' $(( $1 / 3600 )) $(( $1 % 3600 / 60 )); }
turn_no() { ls "$CTRL"/turn_*.jsonl 2>/dev/null | wc -l; }

turn() {   # message
  local n; n=$(( $(turn_no) + 1 ))
  local flag=(--resume "$SID"); (( n == 1 )) && flag=(--session-id "$SID")
  rm -f "$WS/STATE"
  log "turn $n start"
  local t0 rc f; t0=$(date +%s); f=$CTRL/turn_$(printf %04d $n)
  "$CLAUDE_BIN" -p "$1" "${flag[@]}" --model "$MODEL" --permission-mode bypassPermissions \
    --settings '{"autoMemoryEnabled": false}' --output-format stream-json --verbose > "$f.jsonl" 2> "$f.err"
  rc=$?
  log "turn $n end (exit $rc) STATE=$(head -c 20 "$WS/STATE" 2>/dev/null)"
  python3 "$HERE/audit.py" "$f.jsonl" --ws "$WS" --control "$CTRL" | while read -r line; do log "AUDIT $line"; done
  if (( rc != 0 && $(date +%s) - t0 < 120 )); then   # e.g. a usage limit of the model provider: wait instead of spinning
    log "turn failed fast; waiting 10 min"; sleep 600
  fi
}

STATUS=$CTRL/status.json
refresh() { "$WS/tools/fx" status --json > "$STATUS.tmp" 2>/dev/null && mv "$STATUS.tmp" "$STATUS"; }
q() { python3 - "$STATUS" "$1" <<'PY'
import json, sys
try:
    st = json.load(open(sys.argv[1]))
except (OSError, ValueError):
    st = None
what = sys.argv[2]
if st is None:
    print({"best": -1, "ended": "", "active": 1}[what]); sys.exit()
jobs = st["jobs"]
if what == "best":
    print(max([(j.get("result") or {}).get("num_success") or 0 for j in jobs if j["type"] == "submit" and j["status"] == "done"] or [0]))
elif what == "ended":
    ids = [j["id"] for j in jobs if j["status"] in ("done", "failed", "killed")]
    ids += [f"auto:{j['output']}:{k}" for j in jobs if j["type"] == "train" for k in (((j.get("result") or {}).get("auto_evals") or {}))]
    ids += [f"auto:{j['id']}:{p}" for j in jobs if j["type"] == "train" and j["status"] == "running"
            for p in [(j.get("progress") or "").count("/") - 1] if p > 0]
    ids += ["local:" + l.split()[1] for l in st.get("local", []) if not l.endswith("running")]
    print(" ".join(sorted(set(ids))))
elif what == "active":
    L = st["ledger"]
    act = sum(j["status"] in ("queued", "running") for j in jobs) + sum(l.endswith("running") for l in st.get("local", []))
    print(1 if act or L["steps_used"] < L["steps_total"] else 0)
PY
}
cfg() { python3 -c "import json,sys;print(json.load(open('$WS/tools/fx.json')).get(sys.argv[1], ''))" "$1"; }
stop_run() {   # the controller accepts no new jobs
  local host root; host=$(cfg ssh); root=$(cfg root)
  if [[ -n $host ]]; then ssh -o BatchMode=yes "$host" "touch $root/STOPPED"; else touch "$root/STOPPED"; fi
  log "run stopped (no new jobs)"
}

if (( $(turn_no) == 0 )); then
  turn "Read prompt.md in this folder and begin. Remember to end every turn by writing STATE."
fi
while (( $(turn_no) < MAX_TURNS )); do
  refresh
  best=$(q best)
  if (( best >= TARGET )); then
    log "TARGET reached: evaluation submission $best/$HELDOUT_N"
    turn "An evaluation submission reached $best/$HELDOUT_N, so the run is complete. Write FINAL_REPORT.md as described in prompt.md, then write STATE=DONE."
    break
  fi
  state=$(head -c 10 "$WS/STATE" 2>/dev/null)
  if [[ $state == DONE* ]]; then log "agent DONE"; break; fi
  if (( $(work_s) >= AGENT_S || $(date +%s) >= DEADLINE )); then
    log "limit reached: agent working time $(fmt_h $(work_s)) of ${AGENT_HOURS} h, wall $(( ($(date +%s) - $(cat "$CTRL/START_TIME")) / 3600 )) h (safety stop ${SAFETY_HOURS} h)"
    turn "The run's time limit is reached (${AGENT_HOURS} h of your working time, or the ${SAFETY_HOURS} h safety stop). You may still submit a checkpoint that already exists if you have submissions left (it will be scored); start nothing else. Write FINAL_REPORT.md as described in prompt.md, then write STATE=DONE."
    break
  fi
  if [[ $state != WAIT* ]]; then
    turn "You ended the turn without writing STATE (WAIT or DONE). If you still have work to start, do it now; then write STATE."
    continue
  fi
  if (( $(q active) == 0 )); then
    log "training budget spent and nothing running"
    turn "The training budget is spent and no job is running. Use any submissions you still want, then write FINAL_REPORT.md and STATE=DONE."
    continue
  fi
  seen=$(q ended); t0=$(date +%s); woke=""
  while :; do
    sleep 60
    if [[ $(head -c 4 "$WS/STATE" 2>/dev/null) == DONE ]]; then woke=done; break; fi   # written by the person running it
    if [[ -s $CTRL/NOTE ]]; then woke="Message from the person who set up this run: $(cat "$CTRL/NOTE")"; rm -f "$CTRL/NOTE"; break; fi
    refresh
    now=$(q ended)
    new=$(comm -13 <(tr ' ' '\n' <<<"$seen" | sort) <(tr ' ' '\n' <<<"$now" | sort) | tr '\n' ' ')
    if [[ -n ${new// /} ]]; then woke="Finished: $new"; break; fi
    if (( $(date +%s) - t0 >= WAKE_EVERY )); then woke="Periodic wake-up ($((WAKE_EVERY / 60)) min, nothing finished)."; break; fi
    if (( $(date +%s) >= DEADLINE )); then woke="deadline"; break; fi
  done
  [[ $woke == deadline ]] && continue
  if [[ $woke == done ]]; then log "STATE=DONE written while waiting"; break; fi
  used=$(work_s); left=$(( AGENT_S - used ))
  st=$("$WS/tools/fx" status 2>&1)
  turn "$woke
$(grep -E "$BUDGET_LINES" <<<"$st" | paste -sd ';' -) | your working time: $(fmt_h $used) of ${AGENT_HOURS} h used, $(fmt_h $left) left
Only time inside your turns counts; waiting for jobs between turns is free, so do not block inside a turn waiting for jobs: end the turn with STATE=WAIT and you are woken when something finishes.
Current status (tools/fx status, last ${STATUS_LINES} lines):
$(grep -vE "$BUDGET_LINES" <<<"$st" | tail -n "$STATUS_LINES")
Continue. End the turn by writing STATE."
done
stop_run
log "driver exit after $(turn_no) turns"
