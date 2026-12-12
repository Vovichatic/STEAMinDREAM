"""Test multi-seed CAEN augmentation against the existing competition model."""

import argparse
from pathlib import Path

import numpy as np
import pandas as pd
from threadpoolctl import threadpool_limits

from competition_refine import amplitude_and_scope, match_caen, read_sources
from competition_submission import ROOT, features, model_for, predict, sha256, write_json


RESULTS = ROOT / 'experiments/results'
SEEDS = (42, 137, 271)
METHODS = ('v3', 'mean', 'mean_weak', 'caen_weighted', 'blend')
LOW_AMPLITUDE = 900


def load_competition(data_path, prior_path, anchor_path):
    source = pd.read_csv(data_path)
    prior = pd.read_csv(prior_path)
    anchor = pd.read_csv(anchor_path)
    ids = source.id.to_numpy()
    if not np.array_equal(ids, np.arange(1, len(ids) + 1)):
        raise ValueError('Expected consecutive competition IDs')
    if not np.array_equal(ids, prior.id) or not np.array_equal(ids, anchor.id):
        raise ValueError('Competition and submission IDs must match in order')
    raw = source.iloc[:, 7:].to_numpy(dtype=np.float32)
    if raw.shape[1] != 496 or not np.isfinite(raw).all():
        raise ValueError('Expected 496 valid CAEN samples')
    duplicate = source.iloc[:, 7:].duplicated(keep=False).to_numpy()
    if not (prior.target.to_numpy()[duplicate] == -1).all():
        raise ValueError('Expected repeated competition records to be labelled -1')
    if not np.array_equal(prior.target == -1, anchor.target == -1):
        raise ValueError('Expected the same -1 assignments in v2 and v3')
    _, scope = amplitude_and_scope(raw, anchor.target.to_numpy())
    pedestal = np.median(raw[:, :80], axis=1)
    rms = raw[:, :80].std(axis=1)
    donor_mask = ~duplicate & scope & (pedestal > 15250) & (pedestal < 15285) & (rms >= 7) & (rms <= 15)
    donors = raw[donor_mask, :80]
    if len(donors) < 100:
        raise ValueError('Too few eligible CAEN noise windows')
    return raw, prior, scope & ~duplicate, donors


def fit(waves, labels, rows, donors, threads, fit_base=True):
    clean = features(waves[rows])['full']
    model = None
    if fit_base:
        model = model_for('lightgbm_full', threads, SEEDS[0])
        model.fit(clean, labels[rows])
    usable = rows[(labels[rows] >= 0) & (waves[rows].min(axis=1) > 160)]
    extra_labels = labels[usable]
    augmentation = []
    adapt = []
    for seed in SEEDS:
        shifted = match_caen(waves[usable], donors, seed + 2)
        augmented = features(shifted)['full']
        learner = model_for('lightgbm_full', threads, seed)
        learner.fit(np.concatenate((clean, augmented)), np.r_[labels[rows], extra_labels])
        augmentation.append(augmented)
        adapt.append(learner)
    weighted = model_for('lightgbm_full', threads, SEEDS[0])
    x = np.concatenate((clean, *augmentation))
    y = np.r_[labels[rows], np.tile(extra_labels, len(augmentation))]
    weights = np.r_[np.ones(len(rows)), np.full(len(y) - len(rows), 1.5)]
    weighted.fit(x, y, sample_weight=weights)
    return model, adapt, weighted


def scores_for(model, matrix):
    p = predict(model, matrix)[:, 1:]
    return p[:, 1] / np.maximum(p.sum(axis=1), 1e-12)


def classify(fitted, raw, original=None):
    base, adapt, weighted = fitted
    matrix = features(raw)['full']
    if original is None:
        original = base.classes_[predict(base, matrix).argmax(axis=1)]
    amplitude, scope = amplitude_and_scope(raw, original)
    per_model = np.array([scores_for(model, matrix) for model in adapt])
    averaged = per_model.mean(axis=0)
    shifted = scores_for(weighted, matrix)
    probabilities = {'v3': per_model[0], 'mean': averaged, 'mean_weak': averaged,
                     'caen_weighted': shifted, 'blend': (averaged + shifted) / 2}
    result = {name: np.where(scope, score >= .5, original).astype(np.int8)
              for name, score in probabilities.items()}
    result['mean_weak'] = np.where(amplitude <= LOW_AMPLITUDE, result['mean'], result['v3'])
    return result


def compare(fitted, raw, labels, donors, seeds):
    conditions = {'clean': raw}
    conditions.update({f'stress_{seed}': match_caen(raw, donors, seed) for seed in seeds})
    result = {}
    for kind, values in conditions.items():
        pred = classify(fitted, values)
        correct = pred['v3'] == labels
        result[kind] = {name: dict(
            n=len(labels), correct=int((target == labels).sum()),
            fixed=int(((target == labels) & ~correct).sum()),
            regressed=int(((target != labels) & correct).sum()),
        ) for name, target in pred.items()}
    return result


def deltas(results, method):
    return {name: values[method]['fixed'] - values[method]['regressed']
            for name, values in results.items()}


def select(folds):
    ranks = {}
    for method in METHODS:
        changes = [deltas(fold, method) for fold in folds.values()]
        ranks[method] = dict(
            shifted=[delta for fold in changes for name, delta in fold.items() if name != 'clean'],
            clean=[fold['clean'] for fold in changes],
        )
    eligible = [name for name, row in ranks.items() if sum(row['clean']) >= -2]
    selected = max(eligible, key=lambda name: (sum(ranks[name]['shifted']), sum(ranks[name]['clean']), name == 'v3'))
    return selected, ranks


def run(args):
    report_path = args.out.with_suffix('.json')
    if args.out.exists() or report_path.exists():
        raise FileExistsError('Use a new output name')
    waves, labels, datar, members = read_sources()
    raw, prior, scope, donors = load_competition(args.data, args.prior, args.anchor)
    donor_order = np.random.default_rng(SEEDS[0]).permutation(len(donors))
    pool_fit, pool_eval = donors[donor_order[::2]], donors[donor_order[1::2]]
    folds = {}
    print('CAEN donors', len(pool_fit), len(pool_eval), flush=True)
    with threadpool_limits(limits=args.threads):
        for number, (train, test) in enumerate(((members[0], members[1]), (members[1], members[0])), 1):
            fit_rows = np.flatnonzero(train & ~datar)
            test_rows = test & ~train & ~datar & (labels >= 0)
            models = fit(waves, labels, fit_rows, pool_fit, args.threads)
            fold = compare(models, waves[test_rows], labels[test_rows], pool_eval, (100 + number, 200 + number))
            folds[str(number)] = fold
            print('Source split', number, int(test_rows.sum()),
                  {name: deltas(fold, name) for name in METHODS[1:]}, flush=True)
        chosen, ranks = select(folds)
        print('Selected', chosen, ranks[chosen], flush=True)
        all_development = np.flatnonzero(~datar)
        holdout = datar & (labels >= 0)
        models = fit(waves, labels, all_development, pool_fit, args.threads)
        datar_results = compare(models, waves[holdout], labels[holdout], pool_eval, (112, 212, 312))
        confirmed = deltas(datar_results, chosen)
        print('DataR differences', confirmed, flush=True)
        eligible = (chosen != 'v3' and sum(ranks[chosen]['shifted']) > 0
                    and confirmed['clean'] >= -1
                    and sum(delta for key, delta in confirmed.items() if key != 'clean') > 0)

        report = dict(selected=chosen, promoted=eligible, source_split=folds, datar=datar_results,
                      selection=ranks, confirmation=confirmed, seeds=list(SEEDS),
                      data_sha256=sha256(args.data), prior_sha256=sha256(args.prior))
        if eligible:
            models = fit(waves, labels, np.arange(len(labels)), donors, args.threads, fit_base=False)
            prior_labels = prior.target.to_numpy()
            new = classify(models, raw[scope], original=prior_labels[scope])
            if not np.array_equal(new['v3'], prior_labels[scope]):
                raise ValueError('Recomputed v3 differs from the submitted reference')
            target = prior_labels.copy()
            target[scope] = new[chosen]
            output = pd.DataFrame({'id': prior.id, 'target': target})
            with args.out.open('x', encoding='utf-8', newline='') as stream:
                output.to_csv(stream, index=False, lineterminator=chr(10))
            if not pd.read_csv(args.out).equals(output):
                raise ValueError('CSV did not pass round-trip verification')
            report.update(
                changed=int((target != prior_labels).sum()),
                gamma_to_neutron=int(((prior_labels == 0) & (target == 1)).sum()),
                neutron_to_gamma=int(((prior_labels == 1) & (target == 0)).sum()),
                counts={str(cls): int((target == cls).sum()) for cls in (-1, 0, 1)},
                submission_sha256=sha256(args.out),
            )
        write_json(report_path, report)
        print('Report', report_path, 'promoted', eligible, 'changed', report.get('changed'), flush=True)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--data', type=Path, default=ROOT / 'export_full2.csv')
    parser.add_argument('--anchor', type=Path, default=RESULTS / 'submission_export_full2_v2.csv')
    parser.add_argument('--prior', type=Path, default=RESULTS / 'submission_export_full2_v3.csv')
    parser.add_argument('--out', type=Path, default=RESULTS / 'submission_export_full2_v4.csv')
    parser.add_argument('--threads', type=int, default=4)
    run(parser.parse_args())
