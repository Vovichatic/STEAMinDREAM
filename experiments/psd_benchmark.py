"""Group-wise screening for measured pulses with or without external class labels."""

import argparse
import hashlib
import json
from pathlib import Path
from time import perf_counter

import numpy as np
import pandas as pd
from sklearn.linear_model import Ridge
from sklearn.metrics import average_precision_score, roc_auc_score, roc_curve
from sklearn.mixture import GaussianMixture
from sklearn.model_selection import GroupKFold
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from threadpoolctl import threadpool_limits

from psd_features import make_features, pulse_views
from psd_models import mixture_score, tabular_model, torch_score

ROOT = Path(__file__).resolve().parents[1]
PUBLIC = ROOT / 'data/external/maedgen_2022/raw'
PUBLIC_HASHES = {
    'Gamma': 'aa1c48cba0b02f8c1583406c2396554774e79ade8c30f5f3cd73baebccff406e',
    'Neutron': '71cff4bfacc5651e99ac22e2e062360a3f41bb7d8d13e81d18bcc7c67d6bd49d',
}
BASELINES = ('cc10', 'energy', 'logistic:noise')
STARTERS = ('cc4', 'cc8', 'cc16', 'cc24', 'cc40', 'cc64', 'gatti:wave', 'lda:wave',
            'logistic:shape', 'logistic:fft', 'ridge:ar', 'pca_svm:wave',
            'forest:full', 'extra:full', 'hist:shape_fft', 'cat4:full',
            'cat6:shape_fft', 'cnn:wave_multi', 'multi:wave_multi', 'gru:wave_multi',
            'mixture:shape', 'ae:wave_multi')


def file_hash(path):
    with path.open('rb') as source:
        return hashlib.file_digest(source, 'sha256').hexdigest()


def load_public():
    tables = []
    for prefix, expected in PUBLIC_HASHES.items():
        paths = list(PUBLIC.glob(f'{prefix}_*.csv'))
        if len(paths) != 1 or file_hash(paths[0]) != expected:
            raise ValueError(f'Expected one verified {prefix} CSV in {PUBLIC}')
        tables.append(pd.read_csv(paths[0]))
    frame = pd.concat(tables, ignore_index=True)
    waves = frame[[str(i) for i in range(496)]].to_numpy(float)
    indices = frame['event_index'].to_numpy()
    # Keep repeated indices together. These blocks are not acquisition-run IDs.
    unique_indices = np.unique(indices)
    blocks = 10 * np.searchsorted(unique_indices, indices) // len(unique_indices)
    return waves, np.array([f'block{i:02}' for i in blocks]), frame.label.to_numpy(), None, PUBLIC_HASHES


def load_npz(path):
    with np.load(path, allow_pickle=False) as data:
        waves = data['waveforms'].astype(float)
        groups = data['run_id'].astype(str)
        labels = data['label'] if 'label' in data.files else None
        energy = data['energy'] if 'energy' in data.files else None
    return waves, groups, labels, energy, {'npz': file_hash(path)}


def anchors(psd, light, train, seed):
    high = train[light[train] >= np.median(light[train])]
    estimator = GaussianMixture(n_components=2, n_init=10, reg_covar=1e-6,
                                random_state=seed).fit(psd[high, None])
    order = np.argsort(estimator.means_.ravel())
    posterior = estimator.predict_proba(psd[high, None])[:, order]
    assignment = posterior.argmax(axis=1)
    good = posterior.max(axis=1) >= 0.9
    bins = np.searchsorted(np.unique(np.quantile(light[high], [.2, .4, .6, .8])),
                           light[high], side='right')
    rng = np.random.default_rng(seed)
    selected = []
    for value in np.unique(bins):
        sides = [np.flatnonzero(good & (bins == value) & (assignment == k)) for k in range(2)]
        count = min(map(len, sides))
        selected.extend(rng.choice(side, count, replace=False) for side in sides)
    selected = np.concatenate(selected)
    if len(selected) < 40:
        raise ValueError('Too few PSD anchors with both components in overlapping light-output bands')
    return high[selected], assignment[selected]


def labelled_metrics(y, score):
    if np.unique(y).size < 2:
        return {'n': len(y), 'n_neutron': int(y.sum()), 'auc': None, 'ap': None, 'fpr_at_tpr95': None}
    fpr, tpr, _ = roc_curve(y, score, drop_intermediate=False)
    return {'n': len(y), 'n_neutron': int(y.sum()), 'auc': roc_auc_score(y, score),
            'ap': average_precision_score(y, score), 'fpr_at_tpr95': float(fpr[tpr >= .95].min())}


def tail_prediction_metrics(target, nuisance, score, train, evaluate, low):
    def error(features):
        # Conditioning uses only information available before the withheld tail.
        model = make_pipeline(StandardScaler(), Ridge(alpha=10.))
        model.fit(features[train], target[train])
        return np.mean((model.predict(features[evaluate]) - target[evaluate]) ** 2, axis=1)

    reference = error(nuisance)
    estimated = error(np.column_stack((nuisance, score)))
    result = {}
    for name, mask in (('all', np.ones(len(evaluate), dtype=bool)), ('low', low)):
        result[name] = {'n': int(mask.sum())}
        if mask.any():
            base = float(reference[mask].mean())
            fit = float(estimated[mask].mean())
            result[name].update(nuisance_mse=base, model_mse=fit,
                                relative_mse_gain=1 - fit / base if base > 0 else None)
    return result


def candidate_score(spec, bundles, physical, light, labels, train, evaluate, args):
    if spec.startswith('cc'):
        values = physical[f'cc_{int(spec[2:])}']
        return values[evaluate], None
    if spec == 'energy':
        return physical['positive_charge'][evaluate], None
    model, bundle = spec.split(':', maxsplit=1)
    features = bundles[bundle]
    orientation = labels[train] if labels is not None and np.unique(labels[train]).size == 2 else None
    if model == 'mixture':
        fitted = mixture_score(features[train], features[evaluate], args.seed, orientation)
        return fitted, None
    if model == 'ae':
        fitted = torch_score(model, features[train], orientation, features[evaluate],
                             args.seed, args.threads, args.epochs, args.device)
        return fitted, None
    if labels is None:
        training, target = anchors(physical['cc_10'], light, train, args.seed)
        n_anchors = len(training)
    else:
        training, target, n_anchors = train, labels[train], None
    if np.unique(target).size < 2:
        raise ValueError('The training fold contains only one class')
    if model == 'gatti':
        positive = np.maximum(features, 0)
        normalized = positive / np.maximum(positive.sum(axis=1, keepdims=True), 1e-12)
        gamma, neutron = [normalized[training[target == k]].mean(axis=0) for k in range(2)]
        denominator = neutron + gamma
        weight = (neutron - gamma) / np.maximum(denominator, max(.01 * denominator.max(), 1e-12))
        return normalized[evaluate] @ weight, n_anchors
    if model in ('cnn', 'multi', 'gru'):
        fitted = torch_score(model, features[training], target, features[evaluate],
                             args.seed, args.threads, args.epochs, args.device)
    else:
        estimator = tabular_model(model, args.seed, args.threads).fit(features[training], target)
        if hasattr(estimator, 'decision_function'):
            fitted = estimator.decision_function(features[evaluate])
        else:
            fitted = estimator.predict_proba(features[evaluate])[:, 1]
    return fitted, n_anchors


def parse_args():
    parser = argparse.ArgumentParser(description=__doc__)
    source = parser.add_mutually_exclusive_group(required=True)
    source.add_argument('--public', action='store_true')
    source.add_argument('--data', type=Path)
    parser.add_argument('--holdout', nargs='+', required=True)
    parser.add_argument('--models', nargs='+', default=list(STARTERS))
    parser.add_argument('--screen-report', type=Path, help='Evaluate the frozen winner on the reserved groups')
    parser.add_argument('--candidate', help='Freeze this screened candidate instead of the suggested winner')
    parser.add_argument('--out', type=Path, required=True)
    parser.add_argument('--pretrigger', type=int)
    parser.add_argument('--peak-search', type=int, default=48)
    parser.add_argument('--post', type=int, default=128)
    parser.add_argument('--tail-target', type=int, default=64)
    parser.add_argument('--polarity', type=int, choices=(-1, 1))
    parser.add_argument('--noise-floor', type=float)
    parser.add_argument('--low-max', type=float)
    parser.add_argument('--energy-unit', help='Units for the energy array, e.g. keVee')
    parser.add_argument('--folds', type=int, default=4)
    parser.add_argument('--threads', type=int, default=4)
    parser.add_argument('--epochs', type=int, default=35)
    parser.add_argument('--device', default='auto', choices=('auto', 'cpu', 'cuda'))
    parser.add_argument('--seed', type=int, default=42)
    return parser.parse_args()


def main(args):
    if args.candidate and not args.screen_report:
        raise ValueError('--candidate requires --screen-report')
    if args.out.exists():
        raise FileExistsError(args.out)
    waves, groups, labels, energy, hashes = load_public() if args.public else load_npz(args.data)
    if waves.ndim != 2 or not np.isfinite(waves).all() or groups.shape != (len(waves),):
        raise ValueError('Expected finite 2D waveforms and one run_id per row')
    if labels is not None and (labels.shape != groups.shape or not np.isin(labels, [0, 1]).all()):
        raise ValueError('label must be binary (0=gamma, 1=neutron); omit for unlabelled data')
    if energy is not None and (energy.shape != groups.shape or not np.isfinite(energy).all()
                               or not args.energy_unit):
        raise ValueError('Expected one finite energy per event and an explicit --energy-unit')
    if args.low_max is not None and not np.isfinite(args.low_max):
        raise ValueError('--low-max must be finite')
    if not set(args.holdout).issubset(set(groups)):
        raise ValueError(f'Unknown holdout group. Available: {sorted(set(groups))}')
    if np.any(groups == ''):
        raise ValueError('Empty run_id')
    fingerprints = {hashlib.sha256(row.tobytes()).digest() for row in waves}
    if len(fingerprints) != len(waves):
        raise ValueError('Exact duplicate waveforms found. Resolve duplicate groups before evaluation.')

    pretrigger = args.pretrigger if args.pretrigger is not None else (20 if args.public else 80)
    polarity = args.polarity if args.polarity is not None else (1 if args.public else -1)
    noise_floor = args.noise_floor if args.noise_floor is not None else (.024414 if args.public else 1.)
    if (pretrigger < 16 or args.peak_search < 3 or args.peak_search + 1 >= args.post
            or args.post < 65 or args.tail_target < 12 or noise_floor <= 0
            or args.threads < 1 or args.epochs < 1 or args.folds < 2
            or pretrigger + args.peak_search + args.post + args.tail_target - 1 > waves.shape[1]):
        raise ValueError('Invalid baseline, search or window geometry for the sample length')
    kwargs = dict(pretrigger=pretrigger, peak_search=args.peak_search, pre=12,
                  post=args.post, polarity=polarity)
    bundles, usable, physical = make_features(waves, noise_floor=noise_floor, **kwargs)
    light = energy if energy is not None else physical['positive_charge']
    nuisance = np.column_stack((np.log1p(physical['positive_charge']),
                                np.log1p(np.maximum(physical['amplitude'], 0)), bundles['noise']))
    tail = None
    if labels is None:
        full, _, full_usable, _ = pulse_views(waves, **{**kwargs, 'post': args.post + args.tail_target})
        usable &= full_usable
        withheld = full[:, 12 + args.post:] / np.maximum(physical['amplitude'], noise_floor)[:, None]
        tail = np.column_stack([window.mean(axis=1) for window in np.array_split(withheld, 4, axis=1)])
    unit = args.energy_unit if energy is not None else 'ADC-sample (prefix positive charge)'
    is_test = np.isin(groups, args.holdout)
    dev = np.flatnonzero(usable & ~is_test)
    config = {'hashes': hashes, 'holdout': sorted(args.holdout), 'seed': args.seed, 'folds': args.folds,
              'epochs': args.epochs, 'low_max': args.low_max, 'light_unit': unit, 'noise_floor': noise_floor,
              'threads': args.threads, 'device': args.device, 'tail_target': args.tail_target, **kwargs}
    candidates = list(dict.fromkeys((*BASELINES, *args.models)))
    if args.screen_report:
        frozen = json.loads(args.screen_report.read_text(encoding='utf-8'))
        if frozen.get('stage') != 'screen' or frozen.get('config') != config:
            raise ValueError('The screen and holdout configuration must match')
        selected = args.candidate or frozen.get('suggested_candidate')
        if selected is None or selected not in frozen['eligible_candidates']:
            raise ValueError('Choose an eligible candidate from the screening report')
        holdout = np.flatnonzero(usable & is_test)
        folds = [(dev, holdout[groups[holdout] == group]) for group in args.holdout]
        windows = {key: value for key, value in frozen['eligible_candidates'].items()
                   if key.startswith('cc')}
        strongest_window = ((min if labels is not None else max)(windows, key=windows.get)
                            if windows else 'cc10')
        candidates = list(dict.fromkeys((*BASELINES, strongest_window, selected)))
    else:
        folds = [(dev[a], dev[b]) for a, b in GroupKFold(args.folds).split(dev, groups=groups[dev])]

    report = {'stage': 'holdout' if args.screen_report else 'screen', 'config': config,
              'labelled': labels is not None, 'group_kind': 'index blocks, one export' if args.public else 'run_id',
              'coverage': {group: {'total': int((groups == group).sum()),
                                   'usable': int(((groups == group) & usable).sum())}
                           for group in sorted(set(groups))},
              'candidate_results': {}}
    for spec in candidates:
        rows = []
        report['candidate_results'][spec] = rows
        for fold, (train, evaluate) in enumerate(folds):
            if len(train) == 0 or len(evaluate) == 0:
                raise ValueError('A fold contains no usable pulses')
            threshold = args.low_max if args.low_max is not None else float(np.quantile(light[train], .25))
            low = light[evaluate] <= threshold
            result = {'fold': fold, 'groups': sorted(set(groups[evaluate])), 'low_max': threshold}
            rows.append(result)
            started = perf_counter()
            try:
                relevant = np.concatenate((train, evaluate)) if labels is None else evaluate
                score, count = candidate_score(spec, bundles, physical, light, labels, train, relevant, args)
                if labels is None:
                    local = np.arange(len(train))
                    predicted = np.arange(len(train), len(train) + len(evaluate))
                    result.update(tail_prediction_metrics(tail[relevant], nuisance[relevant], score,
                                                          local, predicted, low))
                    result['n_pseudo_anchors'] = count
                else:
                    result['all'] = labelled_metrics(labels[evaluate], score)
                    result['low'] = labelled_metrics(labels[evaluate][low], score[low])
            except (ValueError, KeyError, ImportError) as exc:
                result['error'] = str(exc)
            result['seconds'] = round(perf_counter() - started, 3)
        print(spec, json.dumps([row.get('low', row.get('error')) for row in rows],
                               ensure_ascii=False), flush=True)

    metric = 'fpr_at_tpr95' if labels is not None else 'relative_mse_gain'
    eligible = {}
    for spec, rows in report['candidate_results'].items():
        scores = [row.get('low', {}).get(metric) for row in rows]
        if all(value is not None for value in scores):
            eligible[spec] = float(np.mean(scores))
    report['eligible_candidates'] = eligible
    shortlist = {spec: score for spec, score in eligible.items() if spec not in ('energy', 'logistic:noise')}
    report['suggested_candidate'] = (None if not shortlist or args.screen_report else
                                     min(shortlist, key=shortlist.get) if labels is not None else
                                     max(shortlist, key=shortlist.get))
    args.out.parent.mkdir(parents=True, exist_ok=True)
    with args.out.open('x', encoding='utf-8') as output:
        json.dump(report, output, ensure_ascii=False, indent=2, allow_nan=False)


if __name__ == '__main__':
    options = parse_args()
    with threadpool_limits(limits=options.threads):
        main(options)
