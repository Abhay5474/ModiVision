#!/bin/bash
# Render the synthetic pretraining lines in parts of 10,000. Finished parts are skipped, so it can be restarted.
set -e
corpus=$(find data/raw/corpora -name 'mr.wiki-filt.train.text.shuf.txt.gz' | head -1)
for seed in 0 1 2 3 4; do
  out=data/processed/synth-v1/part-$seed.parquet
  [ -f "$out" ] || python scripts/build_synth_cache.py --count 10000 --seed $seed --corpus "$corpus" --out "$out"
done
