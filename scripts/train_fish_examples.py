"""Rebuild the included fish heads using the normal grouped training pipeline."""

import argparse
import json
import sys
import tempfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from easy_classifiers.pipeline import save_result, split_manifest, train_one, write_json
from easy_classifiers.workspace import Workspace
from easy_classifiers.data import load_examples
from easy_classifiers.image_data import load_image_examples
from easy_classifiers.features import FrozenEncoder
from easy_classifiers.image_features import FrozenImageEncoder


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--cache-dir', type=Path, default=ROOT / '.cache')
    parser.add_argument('--offline', action='store_true')
    parser.add_argument('--out', type=Path, default=ROOT / 'artifacts')
    args = parser.parse_args()
    import torch
    torch.set_num_threads(2)
    for example_id, encoder_type, kind in [('fish-images', FrozenImageEncoder, 'dinov2'),
                                          ('fish-text', FrozenEncoder, 'modernbert')]:
        with tempfile.TemporaryDirectory() as temporary:
            workspace = Workspace(temporary)
            dataset = workspace.load_example(example_id)
            folder = workspace.dataset_folder(dataset['id'])
            rows = (load_image_examples(folder / 'data.json') if kind == 'dinov2'
                    else load_examples(folder / 'data.csv'))
            manifest, training, test = split_manifest(rows, 42, 0.2)
            encoder = encoder_type(cache_dir=args.cache_dir, offline=args.offline)
            artifact, report, predictions = train_one(kind, rows, training, test, encoder, seed=42)
            report['limitations'].append('Included demonstration dataset; not a production benchmark or fish identification guide.')
            if kind == 'modernbert':
                report['limitations'].append('These fish care messages are original synthetic examples, not real customer conversations or animal-care advice.')
            destination = args.out / example_id
            save_result(destination, artifact, report, predictions)
            write_json(destination / 'split.json', manifest)
            print(json.dumps({'example': example_id, 'train': len(training), 'test': len(test),
                              'accuracy': report['seed_metrics']['accuracy']}), flush=True)
            del encoder


if __name__ == '__main__':
    main()
