#!/usr/bin/env bash
# Kills any previous engine, then starts a detached 1M q4_0 run whose log
# survives the OpenCode shell being cancelled by a server restart.
pkill -f 'build/strata' 2>/dev/null || true
sleep 2
: > /root/think-detached-1m.log
setsid bash /mnt/d/project/apex_harness/scripts/wsl_engine_1m_q4.sh >> /root/think-detached-1m.log 2>&1 < /dev/null &
echo $! > /root/think-detached-1m.pid
echo "detached pid $(cat /root/think-detached-1m.pid)"
