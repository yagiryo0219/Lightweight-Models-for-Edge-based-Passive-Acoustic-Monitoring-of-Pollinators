import os
import re
import sys
import glob
import pandas as pd
import matplotlib.pyplot as plt

EOL = os.path.dirname(os.path.abspath(__file__))
DEFAULT_RESULTS_DIR = os.path.join(EOL, 'results', 'final', 'revision')

FOLDER_RE = re.compile(r'targetdomain_frac([\d.]+)_fold(\d+)')
SEED_RE = re.compile(r'seed_data_(\d+)')


def collect_results(results_dir):
    pattern = os.path.join(results_dir, '*targetdomain_frac*', 'seed_data_*', 'cross_dataset_results.csv')
    csv_paths = sorted(glob.glob(pattern))
    if not csv_paths:
        print(f'No matching cross_dataset_results.csv found under: {pattern}')
        return pd.DataFrame()

    rows = []
    for csv_path in csv_paths:
        experiment_folder = os.path.basename(os.path.dirname(os.path.dirname(csv_path)))
        seed_folder = os.path.basename(os.path.dirname(csv_path))

        m_folder = FOLDER_RE.search(experiment_folder)
        m_seed = SEED_RE.search(seed_folder)
        if not m_folder or not m_seed:
            print(f'  Skip (folder name did not match expected pattern): {csv_path}')
            continue

        fraction = float(m_folder.group(1))
        heldout_fold = int(m_folder.group(2))
        seed_data = int(m_seed.group(1))

        df = pd.read_csv(csv_path)
        df['fraction'] = fraction
        df['heldout_fold'] = heldout_fold
        df['seed_data'] = seed_data
        df['experiment_folder'] = experiment_folder
        rows.append(df)

    if not rows:
        return pd.DataFrame()
    return pd.concat(rows, ignore_index=True)


def plot_metric_vs_fraction(df, metric, stage, threshold, out_path):
    subset = df[(df['stage'] == stage) & (df['threshold'].astype(str) == str(threshold))]
    if subset.empty:
        print(f'  No rows for stage={stage}, threshold={threshold}; skipping plot for {metric}')
        return

    grouped = subset.groupby('fraction')[metric].agg(['mean', 'std', 'count']).reset_index()
    grouped = grouped.sort_values('fraction')

    plt.figure(figsize=(6, 4))
    plt.errorbar(grouped['fraction'], grouped['mean'], yerr=grouped['std'].fillna(0.0),
                 marker='o', capsize=3)
    plt.xlabel('Fraction of target-domain data added to training')
    plt.ylabel(metric)
    plt.title(f'{metric} vs. target-domain data fraction (stage={stage}, threshold={threshold})')
    plt.grid(True, alpha=0.3)
    plt.tight_layout()
    plt.savefig(out_path, dpi=300)
    plt.close()
    print(f'  Saved plot: {out_path}')


def main():
    results_dir = sys.argv[1] if len(sys.argv) > 1 else DEFAULT_RESULTS_DIR
    print(f'Scanning: {results_dir}')

    df = collect_results(results_dir)
    if df.empty:
        print('Nothing to aggregate.')
        sys.exit(1)

    out_csv = os.path.join(results_dir, 'target_domain_experiment_summary.csv')
    df.to_csv(out_csv, index=False)
    print(f'Combined summary CSV written to: {out_csv} ({len(df)} rows)')

    stage = 'original'
    threshold = df['threshold'].iloc[0] if 'threshold' in df.columns and not df.empty else '0.5'
    for metric in ['f1', 'precision', 'recall', 'accuracy', 'rocauc']:
        out_path = os.path.join(results_dir, f'target_domain_{metric}_vs_fraction.png')
        plot_metric_vs_fraction(df, metric, stage, threshold, out_path)


if __name__ == '__main__':
    main()
