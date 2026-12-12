"""Validate noise-aware particle classifiers and refine the competition submission."""

import argparse
from pathlib import Path

import numpy as np
import pandas as pd
from lightgbm import LGBMClassifier
from scipy.ndimage import uniform_filter1d
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from threadpoolctl import threadpool_limits

from competition_submission import (
    ROOT, features, load_training, model_for, predict, sha256, write_json,
)
from psd_pooled_data import pulse_keys


BASE = ROOT / 'experiments/results/submission_export_full2_v2.csv'
REFERENCE = ROOT / 'data/measured/DataR_CH1_run136_6.csv'
COMPACT_MODELS = ('compact', 'compact_noise', 'boosted_noise')
FULL_MODELS = ('full_noise', 'full_caen')
SEED = 42


def pulse_data(raw):
    pedestal = np.median(raw[:, :80], axis=1)
    pulse = pedestal[:, None] - raw
    peak = pulse.argmax(axis=1)
    amplitude = pulse.max(axis=1)
    clipped = (raw.min(axis=1) <= 0)
    return pulse, pedestal, peak, amplitude, clipped


def compact_features(raw):
    pulse, _, _, amplitude, _ = pulse_data(raw)
    smoothed = uniform_filter1d(pulse[:, 90:116], size=3, axis=1)
    peak = 90 + smoothed.argmax(axis=1)
    offsets = np.arange(-8, 151)
    aligned = np.take_along_axis(pulse, peak[:, None] + offsets, axis=1)
    scale = np.maximum(smoothed.max(axis=1), 120)
    shape = aligned / scale[:, None]
    span = ((-8, -4), (-4, -2), (-2, 0), (0, 2), (2, 4), (4, 6), (6, 9),
            (9, 13), (13, 19), (19, 28), (28, 42), (42, 62), (62, 92), (92, 151))
    profile = np.column_stack([shape[:, 8 + lo:8 + hi].mean(axis=1) for lo, hi in span])
    charge = np.maximum(aligned[:, :100].sum(axis=1), 2 * scale)
    fractions = np.column_stack([aligned[:, 8 + lo:8 + hi].sum(axis=1) / charge
                                 for lo, hi in ((4, 42), (8, 42), (12, 42), (6, 70), (8, 92))])
    log_amp = np.log(np.maximum(amplitude, 120) / 1000)
    return np.column_stack((profile, fractions, log_amp, fractions * log_amp[:, None]))


def amplitude_and_scope(raw, target):
    _, _, peak, amplitude, clipped = pulse_data(raw)
    scope = ~clipped & (peak >= 97) & (peak <= 105) & (amplitude <= 6400) & (target >= 0)
    return amplitude, scope


def add_noise(raw, donors, seed):
    rng = np.random.default_rng(seed)
    n = len(raw)
    donors = donors - donors.mean(axis=1, keepdims=True)
    donor_std = np.maximum(donors.std(axis=1, keepdims=True), 1)
    pool = donors / donor_std
    new = np.zeros((n, 584), dtype=np.float32)
    weights = np.zeros(584, dtype=np.float32)
    window = np.ones(80, dtype=np.float32)
    window[:8] = np.arange(1, 9) / 9
    window[-8:] = window[:8][::-1]
    for start in range(0, 505, 72):
        new[:, start:start + 80] += pool[rng.integers(len(pool), size=n)] * window
        weights[start:start + 80] += window
    offsets = rng.integers(8, 65, size=n)[:, None] + np.arange(raw.shape[1])
    sampled = np.take_along_axis(new, offsets, axis=1) / weights[offsets]
    initial_std = raw[:, :80].std(axis=1)
    desired_std = donor_std[rng.integers(len(pool), size=n), 0]
    extra = np.sqrt(np.maximum(desired_std ** 2 - initial_std ** 2, 0))
    return raw + sampled * extra[:, None]


def matrix(waves):
    return np.vstack([compact_features(waves[start:start + 2048])
                         for start in range(0, len(waves), 2048)])


def lean_model(name, threads):
    if name == 'boosted_noise':
        return LGBMClassifier(
            n_estimators=360, learning_rate=.035, num_leaves=11, min_child_samples=35,
            colsample_bytree=.85, subsample=.9, subsample_freq=1, reg_lambda=6,
            n_jobs=threads, verbosity=-1, deterministic=True, force_col_wise=True, random_state=SEED,
        )
    return make_pipeline(StandardScaler(), LogisticRegression(C=.7, max_iter=500))


def match_caen(raw, donors, seed):
    shifted = add_noise(raw, donors, seed)
    quiet = raw.min(axis=1) > 160
    offsets = np.median(donors) - np.median(raw[quiet, :80], axis=1)
    shifted[quiet] += offsets[:, None]
    return shifted


def fit_candidates(waves, labels, rows, donors, threads, family):
    binary = rows[labels[rows] >= 0]
    baseline = model_for('lightgbm_full', threads, SEED)
    clean_full = features(waves[rows])['full']
    baseline.fit(clean_full, labels[rows])
    if family == 'full':
        clean_binary = waves[binary]
        usable = clean_binary.min(axis=1) > 160
        augmentation_rows = binary[usable]
        fit_binary = waves[augmentation_rows]
        noisy = add_noise(fit_binary, donors, SEED + 1)
        shifted = match_caen(fit_binary, donors, SEED + 2)
        noisy_full = features(noisy)['full']
        shifted_full = features(shifted)['full']
        fit_labels = np.r_[labels[rows], labels[augmentation_rows]]
        models = {}
        for name, augmentation in zip(FULL_MODELS, (noisy_full, shifted_full)):
            model = model_for('lightgbm_full', threads, SEED)
            model.fit(np.concatenate((clean_full, augmentation)), fit_labels)
            models[name] = model
        return baseline, models
    fit_waves = waves[binary]
    original = matrix(fit_waves)
    first_aug = matrix(add_noise(fit_waves, donors, SEED + 1))
    second_aug = matrix(add_noise(fit_waves, donors, SEED + 2))
    augmented = np.concatenate((original, first_aug, second_aug))
    models = {}
    for name in COMPACT_MODELS:
        model = lean_model(name, threads)
        if name == 'compact':
            model.fit(original, labels[binary])
        else:
            model.fit(augmented, np.tile(labels[binary], 3))
        models[name] = model
    return baseline, models


def candidates(models, raw, threads, full_features=None):
    if 'full_caen' in models:
        values = features(raw)['full'] if full_features is None else full_features
        scores = {}
        for name, model in models.items():
            probability = predict(model, values)
            scores[name] = probability[:, 2] / np.maximum(probability[:, 1:].sum(axis=1), 1e-12)
        return scores | {'ensemble': np.mean(list(scores.values()), axis=0)}
    values = matrix(raw)
    probabilities = {}
    for name, model in models.items():
        score = (model.booster_.predict(values, num_threads=threads)
                 if name == 'boosted_noise' else model.predict_proba(values)[:, 1])
        probabilities[name] = score
    return probabilities | {'ensemble': np.mean([probabilities[n] for n in ('compact_noise', 'boosted_noise')], axis=0)}


def variants(baseline, scores, amplitude, scope):
    result = {'baseline': baseline}
    for name, score_prob in scores.items():
        target = (score_prob >= .5).astype(np.int8)
        for limit in (550, 900, 1450, 6400):
            result[f'{name}@{limit}'] = np.where(scope & (amplitude <= limit), target, baseline)
    return result


def summarize(variants_by_name, y, amplitude, baseline):
    low = amplitude <= 900
    return {name: dict(
        correct=int((target == y).sum()), n=len(y),
        low_correct=int((target[low] == y[low]).sum()), low_n=int(low.sum()),
        changed=int((target != baseline).sum()),
    ) for name, target in variants_by_name.items()}


def evaluate(models, eval_waves, labels, threads):
    baseline, learners = models
    full_features = features(eval_waves)['full']
    prob = predict(baseline, full_features)
    base = baseline.classes_[prob.argmax(axis=1)]
    amp, scope = amplitude_and_scope(eval_waves, base)
    new = variants(base, candidates(learners, eval_waves, threads, full_features), amp, scope)
    return summarize(new, labels, amp, base)


def read_sources():
    paths = sorted(ROOT.glob('Неделя *Данные для ДЗ.csv'))
    waves, labels, keys, _ = load_training(paths)
    groups = []
    for path in paths:
        sheet = pd.read_csv(path)
        keys_in_file = set(pulse_keys(sheet.iloc[:, 2:].to_numpy(dtype=np.float32)))
        if keys_in_file not in groups:
            groups.append(keys_in_file)
    if len(groups) != 2:
        raise ValueError('Expected the two distinct course label sources')
    datar = pd.read_csv(REFERENCE, sep=';', skiprows=1, header=None)
    datar_keys = set(pulse_keys(datar.iloc[:, 6:].to_numpy(dtype=np.float32)))
    matched = np.array([key in datar_keys for key in keys])
    memberships = [np.array([key in group for key in keys]) for group in groups]
    return waves, labels, matched, memberships


def rank_variants(validation):
    candidate_names = next(iter(validation.values()))['matched_noise'].keys()
    ranked = {}
    for name in candidate_names:
        clean = [fold['clean'][name]['correct'] - fold['clean']['baseline']['correct']
                 for fold in validation.values()]
        noisy = [fold['matched_noise'][name]['correct'] - fold['matched_noise']['baseline']['correct']
                 for fold in validation.values()]
        ranked[name] = dict(clean_by_fold=clean, noisy_by_fold=noisy,
                            clean_delta=sum(clean), noisy_delta=sum(noisy))
    eligible = {name: delta for name, delta in ranked.items() if delta['clean_delta'] >= -2}
    selected = max(eligible, key=lambda name: (eligible[name]['noisy_delta'], eligible[name]['clean_delta'],
                                               name == 'baseline'))
    return selected, ranked


def run(args):
    out = args.out
    report_path = args.report or out.with_suffix('.json')
    if out.exists() or report_path.exists():
        raise FileExistsError('Use a new output filename')
    waves, labels, datar, members = read_sources()
    source = pd.read_csv(args.data)
    base = pd.read_csv(args.baseline)
    ids = source.id.to_numpy()
    if not np.array_equal(ids, np.arange(1, len(ids) + 1)) or not np.array_equal(ids, base.id):
        raise ValueError('Submission and source row IDs must match')
    raw_test = source.iloc[:, 7:].to_numpy(np.float32)
    if raw_test.shape[1] != 496 or not np.isfinite(raw_test).all():
        raise ValueError('Expected 496 numeric CAEN samples')
    duplicate = source.iloc[:, 7:].duplicated(keep=False).to_numpy()
    original = base.target.to_numpy()
    if not (original[duplicate] == -1).all():
        raise ValueError('Expected the repeat-adjusted submission as baseline')
    amp_test, scope_test = amplitude_and_scope(raw_test, original)
    ped = np.median(raw_test[:, :80], axis=1)
    rms = raw_test[:, :80].std(axis=1)
    donors = raw_test[~duplicate & scope_test & (ped > 15250) & (ped < 15285) &
                      (rms >= 7) & (rms <= 15), :80]
    if len(donors) < 100:
        raise ValueError('Too few CAEN pretrigger noise samples')
    donor_order = np.random.default_rng(SEED).permutation(len(donors))
    pool_fit, pool_eval = donors[donor_order[::2]], donors[donor_order[1::2]]
    results = {}
    stress = match_caen if args.family == 'full' else add_noise
    print('Noise donors', len(pool_fit), len(pool_eval), 'median RMS', float(np.median(donors.std(axis=1))),
          flush=True)
    with threadpool_limits(limits=args.threads):
        for fold, (train, test) in enumerate(((members[0], members[1]), (members[1], members[0])), 1):
            fit_rows = np.flatnonzero(train & ~datar)
            test_rows = np.flatnonzero(test & ~train & ~datar & (labels >= 0))
            fitted = fit_candidates(waves, labels, fit_rows, pool_fit, args.threads, args.family)
            results[str(fold)] = {
                'clean': evaluate(fitted, waves[test_rows], labels[test_rows], args.threads),
                'matched_noise': evaluate(fitted, stress(waves[test_rows], pool_eval, 100 + fold),
                                          labels[test_rows], args.threads),
            }
            print('Source split', fold, 'training', len(fit_rows), 'test', len(test_rows),
                  'clean baseline', results[str(fold)]['clean']['baseline'],
                  'noisy baseline', results[str(fold)]['matched_noise']['baseline'], flush=True)
        selected, rank = rank_variants(results)
        print('Selected by source splits', selected, rank[selected], flush=True)
        fitted = fit_candidates(waves, labels, np.flatnonzero(~datar), pool_fit, args.threads, args.family)
        held = datar & (labels >= 0)
        confirm = {
            'clean': evaluate(fitted, waves[held], labels[held], args.threads),
            'matched_noise': evaluate(fitted, stress(waves[held], pool_eval, 112),
                                      labels[held], args.threads),
        }
        confirmation_delta = {name: row[selected]['correct'] - row['baseline']['correct']
                              for name, row in confirm.items()}
        print('DataR correct-count differences', confirmation_delta, flush=True)
        promote = (
            selected != 'baseline' and rank[selected]['noisy_delta'] > 0
            and confirmation_delta['matched_noise'] > 0 and confirmation_delta['clean'] >= -2
        )
        report = dict(
            family=args.family, selection=selected, promoted=promote, rank=rank, source_split=results,
            datar_holdout=confirm,
            confirmation_delta=confirmation_delta, donor_fit=len(pool_fit), donor_validation=len(pool_eval),
            source_sha256=sha256(args.data), baseline_sha256=sha256(args.baseline),
        )
        if promote:
            _, lean = fit_candidates(waves, labels, np.arange(len(labels)), donors, args.threads, args.family)
            use = scope_test & ~duplicate
            local = variants(original[use], candidates(lean, raw_test[use], args.threads),
                             amp_test[use], np.ones(use.sum(), dtype=bool))
            target = original.copy()
            target[use] = local[selected]
            assert (target[duplicate] == -1).all()
            submission = pd.DataFrame({'id': ids, 'target': target})
            with out.open('x', encoding='utf-8', newline='') as stream:
                submission.to_csv(stream, index=False, lineterminator=chr(10))
            if not pd.read_csv(out).equals(submission):
                raise ValueError('Submission round-trip validation failed')
            changed = target != original
            report.update(
                submission_sha256=sha256(out), changed=int(changed.sum()),
                changed_gamma_to_neutron=int(((original == 0) & (target == 1)).sum()),
                changed_neutron_to_gamma=int(((original == 1) & (target == 0)).sum()),
                counts={str(cls): int((target == cls).sum()) for cls in (-1, 0, 1)},
            )
        write_json(report_path, report)
        print('Report', report_path, 'promoted', promote, 'changed', report.get('changed'), flush=True)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--data', type=Path, default=ROOT / 'export_full2.csv')
    parser.add_argument('--baseline', type=Path, default=BASE)
    parser.add_argument('--out', type=Path, default=ROOT / 'experiments/results/submission_export_full2_v3.csv')
    parser.add_argument('--threads', type=int, default=4)
    parser.add_argument('--family', choices=('full', 'compact'), default='full')
    parser.add_argument('--report', type=Path)
    run(parser.parse_args())
