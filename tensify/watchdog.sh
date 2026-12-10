#!/bin/bash
# Stop round-3 runs whose tuning database got no new record for 40 minutes (simulator hang).
LOG=/work/runs/round3/watchdog.log
while true; do
  for pid in $(pgrep -f "python /work/tune_compare.py --out /work/runs/round3/"); do
    out=$(tr '\0' ' ' < /proc/$pid/cmdline | sed -E 's/.*--out ([^ ]*).*/\1/')
    db=$out/database_tuning_record.json
    start=$(stat -c %Y /proc/$pid)
    last=$start; [ -f $db ] && last=$(stat -c %Y $db)
    now=$(date +%s)
    if [ $((now - last)) -gt 2400 ] && [ $((now - start)) -gt 2400 ]; then
      echo "$(date +%m-%d_%H:%M) stalled $((now - last))s, stopping $out (pid $pid, $(wc -l < $db 2>/dev/null) records)" >> $LOG
      kill $pid
    fi
  done
  sleep 120
done
