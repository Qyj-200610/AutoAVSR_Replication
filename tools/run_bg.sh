#!/usr/bin/env bash
# 在服务器后台启动训练：关掉本地电脑 / 断开 SSH 也不中断。
#
#   bash tools/run_bg.sh configs/vsr/vsr_lrs3_23h.py
#   bash tools/run_bg.sh configs/vsr/vsr_lrs3_23h.py vsr_23h
#   bash tools/run_bg.sh configs/vsr/vsr_lrs3_23h.py vsr_23h --resume
#
# 行为：优先用 tmux（可 attach 看输出）；没有 tmux 就 setsid+nohup。
# 日志固定落在 <repo>/logs/<name>_<时间>.log，即使进程被 kill 也能回看。
set -euo pipefail

if [ $# -lt 1 ]; then
  echo "用法: bash tools/run_bg.sh <config.py> [name] [-- 额外参数...]" >&2
  exit 1
fi

CONFIG=$1
shift

NAME=""
if [ $# -gt 0 ] && [ "${1#-}" = "$1" ]; then
  NAME=$1
  shift
fi
NAME=${NAME:-$(basename "$CONFIG" .py)}
EXTRA=("$@")

REPO_ROOT=$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)
LOG_DIR="$REPO_ROOT/logs"
mkdir -p "$LOG_DIR"
LOG="$LOG_DIR/${NAME}_$(date +%Y%m%d_%H%M%S).log"

CMD=(python -u tools/train.py "$CONFIG" "${EXTRA[@]}")
printf -v CMD_STR '%q ' "${CMD[@]}"

cd "$REPO_ROOT"

echo "仓库: $REPO_ROOT"
echo "配置: $CONFIG"
echo "日志: $LOG"

if command -v tmux >/dev/null 2>&1; then
  SESSION="avsr_${NAME}"
  if tmux has-session -t "$SESSION" 2>/dev/null; then
    echo "tmux 会话 $SESSION 已存在，换个 name 或先 tmux kill-session -t $SESSION" >&2
    exit 1
  fi
  tmux new-session -d -s "$SESSION" "cd '$REPO_ROOT' && ${CMD_STR}2>&1 | tee '$LOG'"
  echo "已启动 tmux 会话: $SESSION"
  echo "  看输出: tmux attach -t $SESSION   （断开: Ctrl-B 然后按 D）"
  echo "  看状态: tmux ls"
else
  setsid nohup "${CMD[@]}" >"$LOG" 2>&1 </dev/null &
  echo "没有 tmux，已用 setsid+nohup 启动，PID=$!"
  echo "  看输出: tail -f $LOG"
fi

echo "  TensorBoard: tensorboard --logdir $REPO_ROOT/work_dirs --port 6006 --bind_all"
