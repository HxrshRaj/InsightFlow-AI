#!/usr/bin/env bash
# Fetch the three public datasets into fraud_risk/data/ (git-ignored, ~300 MB). No account or API key is needed.
#   creditcard.csv : ULB "Credit Card Fraud Detection" (Dal Pozzolo et al. 2015), copy hosted by TensorFlow
#   elliptic_*     : Elliptic Bitcoin dataset (Weber et al. 2019), copy hosted by PyTorch Geometric
#   german.data    : Statlog German Credit, UCI ML Repository
set -euo pipefail
D="$(cd "$(dirname "$0")" && pwd)/data"; mkdir -p "$D"
get() { [ -s "$D/$1" ] || curl -fsSL --retry 3 -o "$D/$1" "$2"; }
want="${1:-all}"
if [ "$want" = all ] || [ "$want" = german ]; then
  get german.data https://archive.ics.uci.edu/ml/machine-learning-databases/statlog/german/german.data
fi
if [ "$want" = all ] || [ "$want" = ulb ]; then
  get creditcard.csv https://storage.googleapis.com/download.tensorflow.org/data/creditcard.csv
fi
if [ "$want" = all ] || [ "$want" = elliptic ]; then
  for f in features edgelist classes; do
    get "elliptic_txs_$f.csv.zip" "https://data.pyg.org/datasets/elliptic/elliptic_txs_$f.csv.zip"
  done
fi
ls -l "$D"
