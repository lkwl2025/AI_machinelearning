#!/usr/bin/env bash
# Re-run every experiment in the report from the keypoints in data/ (no videos needed).
# Run from the repository root:  bash scripts/run_all.sh
# Takes about 10 minutes on a laptop CPU. Results go to results/ and checkpoints/.
set -e
PY=${PY:-python}

# --- test = p1, p4 (never in train/val) --------------------------------------
# E0~E2: train/val = YouTube only
$PY scripts/p2_create_dataset.py --test-subjects p1 p4
$PY scripts/p3_train.py --tag E0_baseline_test --model mlp --feature raw  --note "baseline MLP, raw coords, YouTube-only train"
$PY scripts/p3_train.py --tag E1_norm          --model mlp --feature norm --note "view normalisation"
$PY scripts/p3_train.py --tag E1_norm_s1       --model mlp --feature norm --seed 1 --note "seed repeat"
$PY scripts/p3_train.py --tag E1_norm_s2       --model mlp --feature norm --seed 2 --note "seed repeat"
$PY scripts/p3_train.py --tag E2_cnn_norm      --model cnn --feature norm --note "1D-CNN over time"
$PY scripts/p3_train.py --tag E2b_gru_norm     --model gru --feature norm --note "GRU over time"

# E3~E4: + self-filmed p2, p3 in train
$PY scripts/p2_create_dataset.py --test-subjects p1 p4 --include-self
for s in 42 1 2; do
  sfx=$([ "$s" = 42 ] && echo "" || echo "_s$s")
  $PY scripts/p3_train.py --tag E3_self_mlp_norm$sfx --model mlp --feature norm --seed $s --note "norm MLP + p2,p3 in train"
done
for s in 42 1 2; do
  $PY scripts/p3_train.py --tag E4_mirror_s$s --model mlp --feature norm --mirror --seed $s --note "left/right mirror augmentation"
done

# --- leave-one-subject-out: each person is the test set once ------------------
for p in p1 p2 p3 p4; do
  $PY scripts/p2_create_dataset.py --test-subjects $p --include-self
  $PY scripts/p3_train.py --tag LOSO_$p        --model mlp --feature norm          --note "LOSO"
  $PY scripts/p3_train.py --tag LOSO_mirror_$p --model mlp --feature norm --mirror --note "LOSO mirror"
done

# --- tables and figures --------------------------------------------------------
$PY scripts/p2_create_dataset.py --test-subjects p1 p4 --include-self   # leave the final split in data/dataset
$PY scripts/p5_analyze.py
$PY scripts/p6_report_figures.py
