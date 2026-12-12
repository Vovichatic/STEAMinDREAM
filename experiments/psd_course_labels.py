"""Compare charge integration and two LightGBM inputs against the course's labels."""

import argparse
from functools import partial
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split
from threadpoolctl import threadpool_limits

from psd_denoising_tuning import SEEDS
from psd_full_wave_ae import learn_embedding, normalize_full_waveforms, sha256
from psd_full_wave_denoising import ConvAutoencoder, PretriggerNoise
from psd_pooled_data import pulse_keys, representations
from psd_pooled_search import Search, write_report


ROOT = Path(__file__).resolve().parents[1]
CLASSES = {1: 'Гамма-квант', 2: 'Нейтрон', 3: 'Выброс', 4: 'Шум'}
GEOMETRY = (80, 90, 116, -1, 1, 1.)
SAMPLES = 496
PADDED = 512
DOMAINS = ('course_datar',)


def load_course(sources):
    frames = []
    columns = [f'V{i}' for i in range(1, SAMPLES + 3)]
    for source in sources:
        data = pd.read_csv(source)
        if list(data.columns) != columns or not data['V1'].map(CLASSES).eq(data['V2']).all():
            raise ValueError(f'Unexpected waveform or label format in {source}')
        waveforms = data.iloc[:, 2:].to_numpy(dtype=np.float32)
        if not np.isfinite(waveforms).all():
            raise ValueError(f'Nonfinite samples in {source}')
        wave_key = pd.Series(pulse_keys(waveforms), index=data.index, name='wave_key')
        frames.append(pd.concat((data, wave_key), axis=1))
    stacked = pd.concat(frames, ignore_index=True)
    if stacked.groupby('wave_key')['V1'].nunique().gt(1).any():
        raise ValueError('Duplicate waveforms have inconsistent labels')
    unique = stacked.drop_duplicates('wave_key').sort_values('wave_key')
    classes = {CLASSES[code]: int(count) for code, count in unique['V1'].value_counts().items()}
    binary = unique[unique['V1'].isin((1, 2))]
    return binary[columns[2:]].to_numpy(dtype=np.float32), binary['V1'].to_numpy() - 1, binary['wave_key'], classes


def split_course(keys, labels, reference):
    datar = pd.read_csv(reference, sep=';', skiprows=1, header=None).iloc[:, 6:].to_numpy(dtype=np.float32)
    if datar.shape[1] != SAMPLES or not np.isfinite(datar).all():
        raise ValueError(f'Unexpected DataR waveform format in {reference}')
    matched = np.isin(keys, pulse_keys(datar))
    remainder = np.flatnonzero(~matched)
    train, dev = train_test_split(remainder, test_size=.30, stratify=labels[remainder], random_state=42)
    validation, calibration = train_test_split(dev, test_size=.50, stratify=labels[dev], random_state=43)
    split = np.full(len(keys), 3, dtype=np.int8)
    split[train], split[validation], split[calibration] = 0, 1, 2
    if not np.array_equal(split == 3, matched) or len(np.unique(labels[matched])) != 2:
        raise ValueError('DataR test must contain both classes and use only exact matches')
    return split


def scored(search, scores):
    n_cal = len(search.calibration)
    metrics = search.report(search.test, scores[n_cal:], scores[:n_cal])[DOMAINS[0]]
    for name in ('all', 'low', 'lowest10'):
        row = metrics[name]
        if 'threshold' in row:
            tp, fp, neutrons = row['tp'], row['fp'], row['neutrons']
            row.update(accuracy=(tp + row['gammas'] - fp) / row['n'],
                       precision=tp / (tp + fp) if tp + fp else None,
                       f1=2 * tp / (tp + fp + neutrons) if tp + fp + neutrons else None)
    return metrics


def operating_intervals(search, reports, scores, *,
                        comparisons=(('features', 'charge_comparison'), ('features+embedding', 'features'))):
    n_cal = len(search.calibration)
    weak = search.low[search.test]
    groups = {'fpr': search.y[search.test][weak] == 0, 'tpr': search.y[search.test][weak] == 1}
    acceptance = {}
    for name, rows in reports.items():
        thresholds = np.asarray([report['low']['threshold'] for report in rows])
        accepted = np.asarray(scores[name])[:, n_cal:][:, weak] >= thresholds[:, None]
        acceptance[name] = accepted.mean(axis=0)
    rng = np.random.default_rng(4082)
    intervals = {}
    for method, baseline in comparisons:
        difference = acceptance[method] - acceptance[baseline]
        summary = {}
        for rate, mask in groups.items():
            values = difference[mask]
            sampled = rng.choice(values, size=(2000, len(values)), replace=True).mean(axis=1)
            summary[rate] = np.quantile(sampled, [.025, .975]).tolist()
        intervals[f'{method}_vs_{baseline}'] = summary
    return intervals


def prepare_course(args):
    raw, y, keys, classes = load_course(args.course)
    split = split_course(keys, y, args.datar)
    amplitude = np.median(raw[:, :GEOMETRY[0]], axis=1) - raw.min(axis=1)
    domain = np.zeros(len(y), dtype=np.int8)
    data = dict(y=y, domain=domain, split=split, **representations(raw, geometry=GEOMETRY))
    args.seed, args.iterations = 42, 1000
    search = Search(data, args, domains=DOMAINS, light=amplitude, light_units='ADC amplitude')
    return search, raw, keys, classes


def run(args):
    if args.out.exists():
        raise FileExistsError(args.out)
    search, raw, _, classes = prepare_course(args)
    data, y, domain = search.data, search.y, search.domain
    fit = np.r_[search.train, search.validation]
    evaluation = np.r_[search.calibration, search.test]
    weights = search.weights(fit, 0., 'poolbin')
    features = np.column_stack((data['shape_fft'], data['cc']))
    sets = {name: {'n': len(rows), 'neutrons': int(y[rows].sum()), 'low': int(search.low[rows].sum()),
                   'low_neutrons': int(y[rows][search.low[rows]].sum())}
            for name, rows in [('train', search.train), ('validation', search.validation),
                               ('calibration', search.calibration), ('test_datar', search.test)]}
    print('Partitions:', sets, flush=True)
    if sets['calibration']['low_neutrons'] < 20:
        raise ValueError('Need at least 20 weak calibration neutrons for the operating threshold')

    charge, chosen = search.baseline('cc', fit, evaluation)
    scores = {'charge_comparison': [charge], 'features': [], 'features+embedding': []}
    reports = {'charge_comparison': [scored(search, charge)], 'features': [], 'features+embedding': []}
    with threadpool_limits(limits=args.threads):
        scores['features'].append(search.fit_model('lgb23', features, fit, evaluation, weights))
    reports['features'].append(scored(search, scores['features'][0]))

    waveform, peak = normalize_full_waveforms(raw, GEOMETRY)
    signals = np.pad(waveform, ((0, 0), (0, PADDED - SAMPLES)))
    trials = []
    for seed in SEEDS:
        noise = PretriggerNoise(signals, domain, search.train, seed + 1, .5, domains=DOMAINS,
                                samples=(SAMPLES,), geometry=(GEOMETRY,))
        settings = SimpleNamespace(threads=args.threads, seed=seed, epochs=20, batch=64)
        codes, _, loss, config = learn_embedding(
            signals, domain, peak, search.train, np.arange(len(raw)), 32, 1., settings,
            model_factory=partial(ConvAutoencoder, width=PADDED), augment=noise,
            samples=(SAMPLES,), geometry=(GEOMETRY,),
        )
        hybrid = np.column_stack((features, codes))
        with threadpool_limits(limits=args.threads):
            pred = search.fit_model('lgb23', hybrid, fit, evaluation, weights)
        report = scored(search, pred)
        trials.append(dict(config=config, loss=loss))
        scores['features+embedding'].append(pred)
        reports['features+embedding'].append(report)
        print(f'AE seed {seed}: weak test FPR@95 = {report["low"]["fpr95"]:.5f}', flush=True)

    write_report(args.out, dict(
        sources=[{'file': p.name, 'sha256': sha256(p)} for p in [*args.course, args.datar]],
        classes=classes, split=sets, geometry=GEOMETRY, low_amplitude_cut=float(search.cut[0]),
        charge_window=chosen[DOMAINS[0]], features=features.shape[1],
        noise_rms_multiplier=.5, pretrigger_noise=noise.detail[DOMAINS[0]], ae_runs=trials,
        test=reports, weak_operating_difference_event_bootstrap=operating_intervals(search, reports, scores),
        labels='Course-provided classes. Assignment procedure and acquisition of unmatched records are unknown.',
        finished=True,
    ))


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--course', type=Path, nargs=2, required=True)
    parser.add_argument('--datar', type=Path, default=ROOT / 'data/measured/DataR_CH1_run136_6.csv')
    parser.add_argument('--out', type=Path, default=ROOT / 'experiments/results/course_labels_v1.json')
    parser.add_argument('--threads', type=int, default=8)
    args = parser.parse_args()
    if args.threads < 1:
        parser.error('--threads must be positive')
    run(args)
