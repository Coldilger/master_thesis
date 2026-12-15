#!/bin/bash
#SBATCH --job-name=audit_rerun
#SBATCH --partition=medium_cpu
#SBATCH --cpus-per-task=4
#SBATCH --mem=32G
#SBATCH --time=03:00:00
#SBATCH --output=/home/3295540/thesis/notes/audit_rerun-%j.out
# Number audit before the 16.12.2026 meeting: rerun every analysis script
# from the raw episode results; afterwards `git diff` on the summaries they
# write shows whether any stored number differs from a fresh computation.
set -u
ulimit -t unlimited
PY=/home/3295540/.conda/envs/f1_vla_eval/bin/python
run() { echo "##### $1/$2"; (cd "$1" && timeout 3000 $PY "$2" > "/tmp/audit_$$.txt" 2>&1; echo "EXIT=$?"; tail -60 "/tmp/audit_$$.txt"); }
F=/home/3295540/F1-VLA/eval/bridge
for s in experiment11_nogenloss/analyze_exp11.py experiment2_oracle/analyze_exp2.py experiment6_7_swap/analyze_exp67.py experiment8_conflict/analyze_conflict_cl.py experiment9_scales/analyze_scales.py experiment12_eval/analyze_exp12.py experiment10_displace/analyze_pilot.py; do run $F/$(dirname $s) $(basename $s); done
M=/home/3295540/mimic-video/eval/bridge
for s in experiment11_backbone/analyze_exp11.py experiment2_oracle/analyze_exp2.py experiment6_7_swap/analyze_exp67.py experiment8_conflict/analyze_conflict.py experiment9_depth/analyze_closed_loop.py; do run $M/$(dirname $s) $(basename $s); done
L=/home/3295540/LDA-1B/eval
for s in robocasa/closed_loop/analyze_conflict.py robocasa/closed_loop/analyze_point10.py robocasa/experiment2_oracle/analyze_exp2.py robocasa/experiment6_7_swap/analyze_exp67.py bridge/experiment12_audit/analyze_closed_loop.py; do run $L/$(dirname $s) $(basename $s); done
for R in F1-VLA mimic-video LDA-1B; do echo "##### git diff $R"; (cd /home/3295540/$R && git status --short | grep -v "^??" | grep -v "internals/records"; git diff --stat | tail -20); done
