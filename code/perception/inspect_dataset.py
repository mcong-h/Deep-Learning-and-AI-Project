"""Audit every image/label pair without training or changing source data."""
import argparse
import json
from dataset_utils import load_dataset, save_audit


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--data', required=True, help='Path to data.yaml')
    parser.add_argument('--data-root', help='Override dataset root if needed')
    parser.add_argument('--output-dir', default='results/dataset_audit')
    args = parser.parse_args()
    report = save_audit(load_dataset(args.data, args.data_root), args.output_dir, progress=True)
    print(json.dumps(report, indent=2))
    return 2 if report['status'] == 'fail' else 0


if __name__ == '__main__':
    raise SystemExit(main())
