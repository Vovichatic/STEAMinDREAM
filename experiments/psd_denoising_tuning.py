"""Tune the full-wave convolutional DAE before scoring five seeds on the reserved split."""

import argparse
from concurrent.futures import ThreadPoolExecutor
from itertools import product
import json
import os
from pathlib import Path
import subprocess
import sys

import numpy as np

from psd_full_wave_ae import comparison, load_search, sha256
from psd_pooled_search import write_report


SEEDS = (42, 137, 271, 619, 911)
NOISE = (.5, 1., 2.)
TAIL = (1., 3., 6.)
HYBRID = 'features+embedding'
REFERENCE = 'features'
PILOT_EPOCHS = 6
FULL_EPOCHS = 20
LIGHTGBM_SEED = 42


def read_report(path):
    return json.loads(path.read_text(encoding='utf-8'))


def parameters(report):
    config = report['config']
    return config['extra_noise_rms_multiplier'], config['tail_weight']


def run_trial(args, digest, epochs, noise, tail, seed):
    out = args.work / f'e{epochs}_noise{noise:g}_tail{tail:g}_seed{seed}.json'
    if (epochs, noise, tail, seed) == (FULL_EPOCHS, 1., 1., LIGHTGBM_SEED):
        # The original run used exactly these settings, including both seeds.
        out = args.reference
    if not out.exists():
        command = [sys.executable, '-u', str(Path(__file__).with_name('psd_full_wave_denoising.py')),
                   '--features', str(args.features), '--waves', str(args.waves), '--out', str(out),
                   '--epochs', str(epochs), '--seed', str(seed), '--threads', str(args.threads),
                   '--noise-scale', str(noise), '--tail-weight', str(tail),
                   '--lightgbm-seed', str(LIGHTGBM_SEED), '--validation-only']
        env = dict(os.environ, OMP_NUM_THREADS=str(args.threads), MKL_NUM_THREADS=str(args.threads),
                   OPENBLAS_NUM_THREADS=str(args.threads))
        env['CUDA_VISIBLE_DEVICES'] = '-1'
        with out.with_suffix('.log').open('w', encoding='utf-8') as log:
            try:
                subprocess.run(command, stdout=log, stderr=subprocess.STDOUT, env=env, check=True)
            except subprocess.CalledProcessError as exc:
                raise RuntimeError(f'Failed trial. See {log.name}') from exc
    metrics = read_report(out)
    config = metrics['config']
    if (not metrics['finished'] or metrics['features_sha256'] != digest or parameters(metrics) != (noise, tail)
            or (config['epochs'], config['seed'], config['latent'], config['batch']) != (epochs, seed, 32, 256)
            or config.get('lightgbm_seed', config['seed']) != LIGHTGBM_SEED or config['device'] != 'cpu'):
        raise ValueError(f'Incompatible or unfinished validation run in {out}')
    cache = args.waves.parent / metrics['embedding_file']
    if not cache.is_file():
        raise FileNotFoundError(cache)
    val = metrics['validation'][HYBRID]['metrics']['ne213a']['low']
    print(f'{out.stem}: NE213A validation gamma {val["fp"]}, neutrons {val["tp"]}, '
          f'FPR95 {val["fpr95"]:.4f}', flush=True)
    return {'report': out.name, 'config': config, 'embedding_file': cache.name,
            'validation': metrics['validation'][HYBRID]}


def rank(trials, baseline_tp):
    validation = [row['validation'] for row in trials]
    weak = [row['metrics']['ne213a']['low'] for row in validation]
    tp = np.mean([row['tp'] for row in weak])
    fp = np.mean([row['fp'] for row in weak])
    criterion = np.mean([row['selection_objective'] for row in validation])
    return float(max(0., baseline_tp - tp)), float(fp), float(criterion)


def tune(args, digest, reference):
    baseline_tp = reference['validation'][REFERENCE]['metrics']['ne213a']['low']['tp']
    with ThreadPoolExecutor(max_workers=args.workers) as executor:
        trials = [executor.submit(run_trial, args, digest, PILOT_EPOCHS, noise, tail, SEEDS[0])
                  for noise, tail in product(NOISE, TAIL)]
        pilot = sorted((trial.result() for trial in trials), key=lambda row: rank([row], baseline_tp))
        finalists = [parameters(row) for row in pilot[:2]]
        print(f'Full-training finalists on validation: {finalists} across {SEEDS}', flush=True)
        futures = [[executor.submit(run_trial, args, digest, FULL_EPOCHS, noise, tail, seed) for noise, tail in finalists]
                   for seed in SEEDS]
        full = [[futures[i][j].result() for i in range(len(SEEDS))] for j in range(len(finalists))]
    full.sort(key=lambda group: rank(group, baseline_tp))
    return pilot, full


def operating_intervals(search, baseline, trials, scores):
    rng = np.random.default_rng(4082)
    intervals = {}
    for domain, detector in enumerate(('ne213a', 'maedgen')):
        test = search.test
        weak = (search.domain[test] == domain) & search.low[test]
        baseline_cut = baseline['metrics'][detector]['low']['threshold']
        seed_cuts = np.asarray([trial['test']['metrics'][detector]['low']['threshold'] for trial in trials])
        delta = (np.asarray(scores[1:])[:, weak] >= seed_cuts[:, None]).mean(axis=0)
        delta -= scores[0][weak] >= baseline_cut
        by_class = (delta[search.y[test][weak] == 0], delta[search.y[test][weak] == 1])
        intervals[detector] = {}
        for name, observed in zip(('fpr', 'tpr'), by_class):
            draws = rng.choice(observed, size=(2000, len(observed)), replace=True).mean(axis=1)
            intervals[detector][name] = np.quantile(draws, [.025, .975]).tolist()
    return intervals


def test(args, reference, chosen):
    args.seed = LIGHTGBM_SEED
    search = load_search(args)
    with np.load(args.features, allow_pickle=False) as features:
        keys = features['key'][features['split'] >= 0]
    predictions = {}
    baseline = comparison(search, REFERENCE, None, test=True, predictions=predictions)
    if baseline != reference['test'][REFERENCE]:
        raise ValueError('Recomputed baseline differs from the original test')
    scores = [predictions[REFERENCE]]
    for row in chosen:
        with np.load(args.waves.parent / row['embedding_file'], allow_pickle=False) as data:
            codes = data['codes']
            if (not np.array_equal(data['key'], keys) or codes.shape != (len(keys), row['config']['latent'])
                    or not np.isfinite(codes).all()):
                raise ValueError(f'Invalid embedding cache {row["embedding_file"]}')
        row['test'] = comparison(search, HYBRID, codes, test=True, predictions=predictions)
        scores.append(predictions[HYBRID])
        metrics = row['test']['metrics']['ne213a']['low']
        print(f'Seed {row["config"]["seed"]}: NE213A test gamma {metrics["fp"]}, neutrons {metrics["tp"]}', flush=True)
    np.savez_compressed(args.work / 'test_predictions.npz', key=keys[search.test],
                        baseline=scores[0], hybrid=scores[1:],
                        seeds=[row['config']['seed'] for row in chosen])
    return baseline, operating_intervals(search, baseline, chosen, scores)


def main(args):
    args.work.mkdir(parents=True, exist_ok=True)
    if args.out.exists():
        raise FileExistsError(args.out)
    digest = sha256(args.features)
    reference = read_report(args.reference)
    if not reference['finished'] or reference['features_sha256'] != digest:
        raise ValueError('Baseline report does not match this feature cache')
    pilot, full = tune(args, digest, reference)
    result = dict(features_sha256=digest, grid=dict(noise=NOISE, tail=TAIL, pilot_epochs=PILOT_EPOCHS,
                                                    full_epochs=FULL_EPOCHS, seeds=SEEDS),
                  baseline_validation=reference['validation'][REFERENCE], pilot=pilot,
                  finalists=[dict(noise=parameters(group[0])[0], tail=parameters(group[0])[1], trials=group)
                             for group in full],
                  selected=dict(noise=parameters(full[0][0])[0], tail=parameters(full[0][0])[1]),
                  selection_rule='Minimize validation neutron deficit versus baseline, then gamma count, then pooled '
                                 'objective. Average across all five seeds for finalists.',
                  finished=False)
    write_report(args.work / 'frozen_selection.json', result)
    print(f'Frozen from validation: {result["selected"]}. Scoring the reserved test.', flush=True)
    result['baseline_test'], result['operating_difference_event_bootstrap'] = test(args, reference, full[0])
    result['finished'] = True
    write_report(args.out, result)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--features', type=Path, required=True)
    parser.add_argument('--waves', type=Path, required=True)
    parser.add_argument('--reference', type=Path, required=True)
    parser.add_argument('--work', type=Path, required=True)
    parser.add_argument('--out', type=Path, required=True)
    parser.add_argument('--threads', type=int, default=4)
    parser.add_argument('--workers', type=int, default=4)
    args = parser.parse_args()
    if min(args.threads, args.workers) < 1:
        parser.error('--threads and --workers must be positive')
    main(args)
