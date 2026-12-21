"""Private scoring process for one frozen train probe."""
import argparse
from pathlib import Path
from .train_probe_pipeline import evaluate
from .timersi_full_history import DEFAULT_MAX_HISTORY_DAYS

def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--candidate', required=True); p.add_argument('--run', type=Path, required=True); p.add_argument('--cutoff', required=True)
    p.add_argument('--backbone', required=True); p.add_argument('--checkpoint', type=Path, required=True)
    p.add_argument('--output-dir', type=Path, required=True); p.add_argument('--max-history-days', type=int, default=DEFAULT_MAX_HISTORY_DAYS)
    a = p.parse_args()
    evaluate(a.run, a.cutoff, a.backbone, a.checkpoint, a.output_dir, candidate=a.candidate, max_history_days=a.max_history_days)

if __name__ == '__main__': main()
