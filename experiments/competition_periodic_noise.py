"""Fit and validate v6 using the periodic pickup measured in the CAEN export."""

import argparse
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.ndimage import gaussian_filter1d
from threadpoolctl import threadpool_limits

from competition_external import evaluation_matrix, external_data, test_data
from competition_maedgen import adapted_models, auxiliary
from competition_refine import match_caen, read_sources
from competition_submission import DATA, SUBMISSIONS, features, model_for, predict, sha256, write_json


V5 = SUBMISSIONS / 'decision5.csv'
SIDEBANDS = np.r_[0:81, 224:496]
FREQUENCIES = (.146, .0607, .0934, .4784, .1781, .0490)
AUGMENTATION_SEEDS = (51, 151, 251)
WEIGHT = .5


def periodic_basis():
    time = np.arange(496, dtype=np.float64)
    phases = 2 * np.pi * time[:, None] * np.array(FREQUENCIES)
    tones = np.empty((len(time), 2 * len(FREQUENCIES)))
    tones[:, ::2] = np.sin(phases)
    tones[:, 1::2] = np.cos(phases)
    trend = (time - 100) / 100
    late = time > 220
    # Independent quadratic trends keep the pulse tail from biasing the tone fit.
    trends = np.column_stack((np.ones(len(time)), trend, trend**2, trend * late, late, trend**2 * late))
    fit = np.linalg.pinv(np.column_stack((tones, trends))[SIDEBANDS])[:tones.shape[1]].T
    return tones, fit


TONES, TONE_FIT = periodic_basis()


def periodic_component(raw):
    return (raw[:, SIDEBANDS] @ TONE_FIT) @ TONES.T


def remove_periodic_noise(raw):
    return (raw - periodic_component(raw)).astype(np.float32)


def add_periodic_noise(raw, donors, seed):
    rng = np.random.default_rng(seed)
    sample = donors[rng.integers(len(donors), size=len(raw))]
    tone = periodic_component(sample)
    start = rng.integers(224, 496 - 224 + 1, len(raw))
    indices = start[:, None] + np.arange(224)
    residual = np.take_along_axis(sample - tone, indices, axis=1)
    residual -= gaussian_filter1d(residual, 8, axis=1)
    offset = np.median(donors[:, :80]) - np.median(raw[:, :80], axis=1)
    simulated = raw + offset[:, None] + tone
    simulated[:, :224] += residual
    return simulated.astype(np.float32)


def fit_denoised(waves, labels, rows, donors, threads):
    usable = rows[(labels[rows] >= 0) & (waves[rows].min(axis=1) > 160)]
    copies = [add_periodic_noise(waves[usable], donors, seed) for seed in AUGMENTATION_SEEDS]
    train = remove_periodic_noise(np.concatenate((waves[rows], *copies)))
    target = np.r_[labels[rows], np.tile(labels[usable], len(copies))]
    model = model_for('lightgbm_full', threads, 42)
    model.fit(features(train)['full'], target)
    return model


def denoised_score(raw, model):
    values = features(remove_periodic_noise(raw))['full']
    prob = predict(model, values)[:, 1:]
    return prob[:, 1] / np.maximum(prob.sum(axis=1), 1e-12)


def v5_score(raw, fitted, threads):
    base, shifted, _, _ = fitted
    shared, main, category, amplitude, scope = evaluation_matrix(raw, base, shifted, threads)
    expert = auxiliary(fitted, shared, amplitude, threads)['matched']
    score = (main + expert) / 2
    return score, np.where(scope, score >= .5, category), scope


def review_binary(waves, labels, datar, members, donors, external, maedgen, threads):
    order = np.random.default_rng(42).permutation(len(donors))
    training_donors, held_donors = donors[order[::2]], donors[order[1::2]]
    splits = (
        ('course_split_1', members[0] & ~datar, members[1] & ~members[0] & ~datar),
        ('course_split_2', members[1] & ~datar, members[0] & ~members[1] & ~datar),
        ('DataR', ~datar, datar),
    )
    reviews = {}
    for i, (name, train, held) in enumerate(splits):
        rows = np.flatnonzero(train)
        held = held & (labels >= 0)
        raw, target = waves[held], labels[held]
        v5, _ = adapted_models(waves, labels, rows, training_donors[:, :80], external, maedgen, threads)
        new = fit_denoised(waves, labels, rows, training_donors, threads)
        conditions = {
            'clean': raw,
            'stitched_noise': match_caen(raw, held_donors[:, :80], 110 + i),
            'periodic_noise_a': add_periodic_noise(raw, held_donors, 210 + i),
            'periodic_noise_b': add_periodic_noise(raw, held_donors, 310 + i),
        }
        reviews[name] = {}
        for condition, values in conditions.items():
            score, reference, scope = v5_score(values, v5, threads)
            blended = (1 - WEIGHT) * score + WEIGHT * denoised_score(values, new)
            result = np.where(scope, blended >= .5, reference)
            baseline_ok, result_ok = reference == target, result == target
            reviews[name][condition] = {
                'rows': len(target), 'v5_correct': int(baseline_ok.sum()),
                'v6_correct': int(result_ok.sum()),
                'fixed': int((~baseline_ok & result_ok).sum()),
                'regressed': int((baseline_ok & ~result_ok).sum()),
            }
        print(name, reviews[name], flush=True)
    return reviews


def plateau_adjustment(raw, repeated, target):
    zeros = (raw == 0).sum(axis=1)
    peak = raw.argmin(axis=1)
    # In this export the many repeated clipped waveforms begin at seven zeros.
    # Six zeros occur in both singleton and repeated groups of this export.
    return ~repeated & (target == -1) & (zeros >= 3) & (zeros <= 5) & (peak >= 97) & (peak <= 105)


def run(out, alias, threads):
    report_path = out.with_suffix('.json')
    if len({out.resolve(), alias.resolve(), report_path.resolve()}) != 3:
        raise ValueError('Provide distinct paths for the two submissions and the report')
    if any(path.exists() for path in (out, alias, report_path)):
        raise FileExistsError('Use fresh output paths for the submissions and report')
    test = test_data()
    raw, ids, scope = test['raw'], test['id'], test['scope']
    repeated = test['repeated']
    prior = pd.read_csv(V5)
    if not np.array_equal(prior.id, ids) or not np.isin(prior.target, [-1, 0, 1]).all():
        raise ValueError('Invalid v5 submission')
    target = prior.target.to_numpy()
    if np.any(target[repeated] != -1):
        raise ValueError('Expected v5 to mark all exact duplicates as -1')

    level = np.median(raw[:, :80], axis=1)
    amplitude = level - raw.min(axis=1)
    rms = raw[:, :80].std(axis=1)
    donors = raw[scope & (amplitude > 600) & (level > 15250) & (level < 15285) & (rms >= 7) & (rms <= 15)]
    if len(donors) < 100:
        raise ValueError('Too few eligible donor waveforms')
    waves, labels, datar, members = read_sources()
    external = external_data()
    maedgen = np.flatnonzero((external['group'] == 1) & (external['split'] < 2))
    review = review_binary(waves, labels, datar, members, donors, external, maedgen, threads)

    rows = np.arange(len(waves))
    v5, _ = adapted_models(waves, labels, rows, test['donors'], external, maedgen, threads)
    old_score, _, _ = v5_score(raw[scope], v5, threads)
    if not np.array_equal(old_score >= .5, target[scope]):
        raise ValueError('Recomputed v5 disagrees with the saved submission')
    new = fit_denoised(waves, labels, rows, donors, threads)
    new_score = denoised_score(raw[scope], new)
    result = target.copy()
    result[scope] = ((1 - WEIGHT) * old_score + WEIGHT * new_score >= .5).astype(result.dtype)
    clipped = plateau_adjustment(raw, repeated, target)
    result[clipped] = 0
    if np.any(result[repeated] != -1):
        raise ValueError('Changed a repeated waveform')

    frame = pd.DataFrame({'id': ids, 'target': result})
    payload = frame.to_csv(index=False, lineterminator='\n').encode('utf-8')
    for path in (out, alias):
        with path.open('xb') as stream:
            stream.write(payload)
    report = {
        'input_sha256': sha256(DATA),
        'v5_sha256': sha256(V5),
        'submission_sha256': sha256(out),
        'rows': len(ids), 'repeated_rows': int(repeated.sum()),
        'periodic_frequencies_cycles_per_sample': FREQUENCIES,
        'periodic_noise_donor_rows': len(donors), 'denoised_weight': WEIGHT,
        'binary_validation': review,
        'validation_scope': 'Binary course labels. Noise conditions reuse the same held-out impulses.',
        'plateau_adjustment': {
            'rows': int(clipped.sum()), 'from': -1, 'to': 0, 'zero_samples': [3, 5],
            'basis': 'Waveform structure in the unlabeled competition export. Competition labels unavailable.',
        },
        'changes': {
            f'{int(before)} -> {int(after)}': int(((target == before) & (result == after)).sum())
            for before, after in ((-1, 0), (0, 1), (1, 0))
        },
        'class_counts': {str(int(label)): int((result == label).sum()) for label in (-1, 0, 1)},
    }
    write_json(report_path, report)
    print('Submission', out, report['changes'], report['class_counts'], flush=True)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--out', type=Path, default=SUBMISSIONS / 'submission_export_full2_v6.csv')
    parser.add_argument('--alias', type=Path, default=SUBMISSIONS / 'decision6.csv')
    parser.add_argument('--threads', type=int, default=4)
    args = parser.parse_args()
    with threadpool_limits(limits=args.threads):
        run(args.out, args.alias, args.threads)
