"""Screen pooled classifiers, then evaluate frozen candidates on reserved data."""

import argparse
import hashlib
import json
import os
from pathlib import Path
from time import perf_counter

import numpy as np
from catboost import CatBoostClassifier
from sklearn.covariance import OAS
from sklearn.ensemble import ExtraTreesClassifier, HistGradientBoostingClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import average_precision_score, roc_auc_score, roc_curve
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from scipy.ndimage import uniform_filter1d
from threadpoolctl import threadpool_limits

from psd_models import torch_score
from psd_pooled_data import DOMAINS


def get_metrics(y, score, threshold=None):
    result = {'n': len(y), 'neutrons': int(y.sum()), 'gammas': int((1 - y).sum())}
    if len(np.unique(y)) == 2:
        fpr, tpr, _ = roc_curve(y, score, drop_intermediate=False)
        result.update(auc=roc_auc_score(y, score), ap=average_precision_score(y, score),
                      fpr95=float(fpr[tpr >= .95].min()))
    if threshold is not None:
        positive = score >= threshold
        tp, fp = int(np.sum(positive & (y == 1))), int(np.sum(positive & (y == 0)))
        result.update(threshold=float(threshold), tp=tp, fp=fp,
                      tpr=tp / result['neutrons'] if result['neutrons'] else None,
                      fpr=fp / result['gammas'] if result['gammas'] else None)
    return result


class Search:
    def __init__(self, data, args, *, domains=DOMAINS, light=None, light_units=None):
        self.data = data
        self.args = args
        self.domains = domains
        self.light_units = light_units
        self.y = data['y']
        self.domain = data['domain']
        self.split = data['split']
        self.train = np.flatnonzero(self.split == 0)
        self.weak = np.flatnonzero(self.split == -1)
        self.validation = np.flatnonzero(self.split == 1)
        self.calibration = np.flatnonzero(self.split == 2)
        self.test = np.flatnonzero(self.split == 3)
        self.light = np.where(np.isfinite(data['energy']), data['energy'], data['charge']) if light is None else light
        self.cut = np.array([np.quantile(self.light[self.train[self.domain[self.train] == d]], .25)
                             for d in range(len(self.domains))])
        self.low = self.light <= self.cut[self.domain]

    def baseline(self, name, fit_indices, score_indices):
        score = np.empty(len(score_indices))
        details = {}
        for d, domain in enumerate(self.domains):
            train = fit_indices[self.domain[fit_indices] == d]
            local = self.domain[score_indices] == d
            evaluate = score_indices[local]
            if name == 'charge' or name == 'noise':
                values = (self.light[:, None] if name == 'charge' else self.data['noise'])
                model = make_pipeline(StandardScaler(), LogisticRegression(C=.1))
                model.fit(values[train], self.y[train])
                score[local] = model.decision_function(values[evaluate])
                continue
            values = self.data['cc']
            starts = (4, 8, 12, 18, 26, 36)
            ends = (40, 72, 128, 160)
            # Window choice uses only screening validation, even on final refit.
            tuning = self.validation[(self.domain[self.validation] == d) & self.low[self.validation]]
            ranking = []
            for col in range(values.shape[1]):
                original_train = self.train[self.domain[self.train] == d]
                sign = 1 if roc_auc_score(self.y[original_train], values[original_train, col]) >= .5 else -1
                metric = get_metrics(self.y[tuning], sign * values[tuning, col])
                ranking.append((metric['fpr95'], -metric['auc'], col, sign))
            _, _, col, sign = min(ranking)
            score[local] = sign * values[evaluate, col]
            details[domain] = {'tail_start': starts[col % len(starts)],
                               'total_end': ends[col // len(starts)], 'sign': sign}
        return score, details

    def fit_model(self, name, X, train, evaluate, weights):
        args = self.args
        if name.startswith('lr'):
            c = {'lr': .1, 'lrsmall': .01, 'lrlarge': 1.}[name]
            model = make_pipeline(StandardScaler(), LogisticRegression(C=c, max_iter=1500))
            model.fit(X[train], self.y[train], logisticregression__sample_weight=weights)
            return model.decision_function(X[evaluate])
        if name.startswith('cb'):
            depth = int(name[2])
            learning_rate = .02 if name.endswith('slow') else .055 if name.endswith('fast') else .035
            model = CatBoostClassifier(depth=depth, iterations=args.iterations, learning_rate=learning_rate,
                                       l2_leaf_reg=6., thread_count=args.threads, verbose=False,
                                       task_type=args.cat_device, allow_writing_files=False,
                                       random_seed=args.seed)
        elif name.startswith('lgb'):
            from lightgbm import LGBMClassifier

            size, _, recipe = name[3:].partition('_')
            rate, leaf, regularization = {'': (.025, 35, 5.), 'slow': (.015, 50, 8.),
                                          'smooth': (.025, 85, 12.)}[recipe]
            model = LGBMClassifier(n_estimators=args.iterations, learning_rate=rate,
                                   num_leaves=int(size), min_child_samples=leaf,
                                   colsample_bytree=.8, subsample=.85, subsample_freq=1,
                                   reg_lambda=regularization, n_jobs=args.threads, verbosity=-1,
                                   deterministic=True, force_col_wise=True, random_state=args.seed)
            model.fit(X[train], self.y[train], sample_weight=weights)
            return model.booster_.predict(X[evaluate], num_threads=args.threads)
        elif name.startswith('hist'):
            model = HistGradientBoostingClassifier(max_iter=350 if name == 'hist15' else 500,
                                                   learning_rate=.04,
                                                   max_leaf_nodes=15 if name == 'hist15' else 24,
                                                   l2_regularization=3.,
                                                   early_stopping=False, random_state=args.seed)
        elif name == 'extra':
            model = ExtraTreesClassifier(n_estimators=260, min_samples_leaf=7, max_features=.65,
                                         n_jobs=args.threads, random_state=args.seed)
        elif name in ('cnn', 'multi', 'gru'):
            return torch_score(name, X[train], self.y[train], X[evaluate], args.seed, args.threads,
                               args.epochs, 'auto', weights)
        else:
            raise ValueError(f'Unknown model {name}')
        model.fit(X[train], self.y[train], sample_weight=weights)
        return model.predict_proba(X[evaluate])[:, 1]

    def matched_features(self, indices):
        """Fit charge-conditioned templates without looking at evaluation events."""
        values = self.data['wave'][:, 0, 8:110:2].astype(np.float64)
        output = np.empty((len(values), 12), dtype=np.float32)
        for d in range(len(self.domains)):
            local = np.flatnonzero(self.domain == d)
            train = indices[self.domain[indices] == d]
            x_train = values[train]
            log_light = np.log1p(np.maximum(self.light, 0))
            centers = np.quantile(log_light[train], [.1, .3, .5, .7, .9])
            bw = max(.16, float((centers[-1] - centers[0]) / 4.))
            reference = []
            for y in (0, 1):
                sel = self.y[train] == y
                a = x_train[sel]
                position = log_light[train[sel]]
                distance = (centers[None, :] - position[:, None]) / bw
                weights = np.exp(-.5 * np.minimum(np.abs(distance), 12) ** 2)
                mean = np.average(a, axis=0)
                reference.append((weights.T @ a + 18 * mean) / (weights.sum(axis=0)[:, None] + 18))

            def expected(x, source):
                return np.column_stack([np.interp(x, centers, source[:, j])
                                        for j in range(source.shape[1])])

            projections = [expected(log_light[train], ref) for ref in reference]
            resid = x_train - np.where(self.y[train, None] == 0, *projections)
            covariance = OAS().fit(resid).covariance_
            precision = np.linalg.inv(covariance + .1 * np.diag(np.diag(covariance)) + 1e-7 * np.eye(values.shape[1]))
            gamma, neutron = [expected(log_light[local], ref) for ref in reference]
            dg, dn = values[local] - gamma, values[local] - neutron
            features = []
            for start, end in ((0, 9), (9, 20), (20, 34), (34, 51)):
                a, b = dg[:, start:end], dn[:, start:end]
                features.extend([np.mean(a ** 2, axis=1) - np.mean(b ** 2, axis=1),
                                 (a - b).mean(axis=1) * ((a + b).mean(axis=1))])
            a = (dg @ precision * dg).mean(axis=1)
            b = (dn @ precision * dn).mean(axis=1)
            features.extend([a - b, np.log1p(a) - np.log1p(b),
                             np.mean(np.abs(dg) - np.abs(dn), axis=1),
                             np.mean((dg + dn) * (neutron - gamma), axis=1)])
            output[local] = np.column_stack(features)
        return output

    def compact_features(self):
        shape = self.data['wave'][:, 0, :]
        smooth = uniform_filter1d(shape, size=3, axis=1)
        columns = []
        for left, right in ((0, 10), (10, 16), (16, 24), (24, 36), (36, 54), (54, 88), (88, 130), (130, 170)):
            part = smooth[:, left:right]
            columns.extend([part.mean(axis=1), np.median(part, axis=1), part.std(axis=1),
                            (part[:, -1] - part[:, 0]) / (right - left)])
        positive = np.maximum(smooth[:, 10:], 0)
        cumulative = np.cumsum(positive, axis=1)
        for fraction in (.1, .25, .5, .75, .9):
            columns.append((cumulative >= fraction * cumulative[:, -1, None]).argmax(axis=1))
        spectrum = np.abs(np.fft.rfft(smooth, axis=1))
        for low, high in ((1, 3), (3, 6), (6, 12), (12, 24), (24, 50)):
            columns.append(spectrum[:, low:high].sum(axis=1) / np.maximum(spectrum[:, :1].ravel(), .03))
        return np.column_stack(columns)

    def weights(self, indices, strength, mode='pool'):
        y, domain, split = self.y[indices], self.domain[indices], self.split[indices]
        trusted = split >= 0
        weights = np.zeros(len(indices))
        for d in np.unique(domain):
            local = domain == d
            if mode.endswith('bin') and self.domains[d] != 'clyc':
                light = self.light[indices]
                edges = np.unique(np.quantile(light[local & trusted], [.10, .25, .45, .70, .90]))
                bands = np.searchsorted(edges, light, side='right')
                for cls in (0, 1):
                    for band in range(len(edges) + 1):
                        mask = local & (y == cls) & (bands == band)
                        for group, mass in ((mask & trusted, 1.), (mask & ~trusted, strength)):
                            count = group.sum()
                            weights[group] = mass / ((len(edges) + 1) * max(10, count))
                continue
            for cls in (0, 1):
                mask = local & (y == cls)
                strong_mask = mask & trusted
                weak_mask = mask & ~trusted
                weights[strong_mask] = 1 / max(1, strong_mask.sum())
                weights[weak_mask] = strength / max(1, weak_mask.sum())
            if self.domains[d] == 'clyc':
                weights[local] *= .35
        weights *= np.where(self.low[indices], 6. if mode == 'pool6' else 2.5, 1.)
        return weights / weights.mean()

    def candidate(self, spec, fit_indices, evaluate):
        if spec.startswith('blend:'):
            _, mode = spec.split(':')
            component_specs = (f'{mode}:lgb35:shape_fft', f'{mode}:lgb23:matched',
                               f'{mode}:lgb15:compact')
            scores = []
            for component in component_specs:
                score, _ = self.candidate(component, fit_indices, evaluate)
                bounded = np.clip(score, 1e-5, 1 - 1e-5)
                scores.append(np.log(bounded / (1 - bounded)))
            return np.mean(scores, axis=0), {'components': component_specs}
        if spec in ('charge', 'noise', 'cc'):
            return self.baseline(spec, fit_indices, evaluate)
        mode, name, view = spec.split(':')
        if view == 'matched':
            if not hasattr(self, 'matched'):
                self.matched = np.column_stack((self.data['shape_fft'], self.matched_features(fit_indices)))
            X = self.matched
        elif view in ('compact', 'compact_detector', 'compact_scale'):
            if not hasattr(self, 'compact'):
                self.compact = self.compact_features()
            X = self.compact
            if view == 'compact_detector':
                X = np.column_stack((X, np.eye(len(self.domains))[self.domain]))
            elif view == 'compact_scale':
                scale = self.data['scale'].copy()
                for d in range(len(self.domains)):
                    local = self.domain == d
                    indices = fit_indices[self.domain[fit_indices] == d]
                    median = np.median(scale[indices], axis=0)
                    q25, q75 = np.quantile(scale[indices], [.25, .75], axis=0)
                    scale[local] = (scale[local] - median) / np.maximum(q75 - q25, 1e-5)
                X = np.column_stack((X, scale))
        elif view not in ('conditioned', 'detector'):
            X = self.data[view]
        if view not in ('wave', 'conditioned', 'detector'):
            X = np.column_stack((X, self.data['cc']))
        if view in ('conditioned', 'detector'):
            if mode in ('local', 'transfer'):
                raise ValueError('Detector conditioning is available for pooled training')
            raw = self.data['shape_fft']
            one_hot = np.eye(len(self.domains), dtype=np.float32)[self.domain]
            interactions = ([raw * one_hot[:, d, None] for d in range(len(self.domains))]
                            if view == 'conditioned' else [])
            X = np.column_stack((raw, self.data['cc'], one_hot, *interactions))
        if mode == 'local':
            score = np.empty(len(evaluate))
            for d in range(len(self.domains)):
                train = fit_indices[self.domain[fit_indices] == d]
                mask = self.domain[evaluate] == d
                score[mask] = self.fit_model(name, X, train, evaluate[mask], self.weights(train, 0.))
            return score, {}
        if mode == 'transfer':
            if view == 'matched':
                raise ValueError('Charge-conditioned templates require labelled data from the evaluated detector')
            score = np.empty(len(evaluate))
            for d in range(len(self.domains)):
                train = fit_indices[self.domain[fit_indices] != d]
                mask = self.domain[evaluate] == d
                score[mask] = self.fit_model(name, X, train, evaluate[mask], self.weights(train, 0.))
            return score, {}
        strength = {'pool': 0., 'pool6': 0., 'poolbin': 0., 'weak': .15,
                    'weak50': .50, 'weakbin': .15}[mode]
        train = np.concatenate((fit_indices, self.weak)) if strength else fit_indices
        score = self.fit_model(name, X, train, evaluate, self.weights(train, strength, mode))
        return score, {}

    def report(self, evaluate, scores, calibration_scores=None):
        result = {}
        for d, name in enumerate(self.domains):
            result[name] = {'low_cut': float(self.cut[d]),
                            'units': self.light_units or ('keVee' if name == 'clyc' else 'ADC-sample integral')}
            for subset in ('all', 'low', 'lowest10'):
                train = self.train[self.domain[self.train] == d]
                limit = (float('inf') if subset == 'all' else self.cut[d] if subset == 'low'
                         else np.quantile(self.light[train], .10))
                mask = (self.domain[evaluate] == d) & (self.light[evaluate] <= limit)
                threshold = None
                if calibration_scores is not None:
                    cal = self.calibration
                    neutron = calibration_scores[(self.domain[cal] == d) & (self.y[cal] == 1) &
                                                 (self.light[cal] <= limit)]
                    if len(neutron) >= 20:
                        threshold = np.sort(neutron)[int(np.floor(.05 * len(neutron)))]
                result[name][subset] = get_metrics(self.y[evaluate][mask], scores[mask], threshold)
        return result


def objective(report):
    # CLYC uses shape-derived labels and has very few low-light neutrons.
    low = [report[name]['low']['fpr95'] for name in ('ne213a', 'maedgen')]
    all_ = [report[name]['all']['fpr95'] for name in ('ne213a', 'maedgen')]
    return float(.8 * np.mean(low) + .2 * np.mean(all_))


DEFAULTS = ['cc', 'charge', 'noise', 'local:lr:shape_fft', 'pool:lr:shape_fft',
            'local:cb6:shape_fft', 'pool:cb4:shape', 'pool:cb6:shape_fft',
            'pool:cb7:full', 'pool:hist:shape_fft', 'pool:extra:shape',
            'weak:cb6:shape_fft', 'weak50:cb6:shape_fft',
            'transfer:lr:shape_fft', 'transfer:cb6:shape_fft',
            'pool:multi:wave', 'weak:multi:wave']


def write_report(path, report):
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix('.tmp')
    tmp.write_text(json.dumps(report, indent=2, allow_nan=False), encoding='utf-8')
    tmp.replace(path)


def paired_intervals(search, predictions, winner, repeats=600):
    rng = np.random.default_rng(4082)
    result = {}
    for d in range(2):
        subset = (search.domain[search.test] == d) & search.low[search.test]
        y = search.y[search.test][subset]
        scores = {k: predictions[k][subset] for k in ('cc', winner)}
        by_class = [np.flatnonzero(y == cls) for cls in (0, 1)]
        values = []
        for _ in range(repeats):
            sample = np.concatenate([rng.choice(group, len(group), replace=True) for group in by_class])
            pair = []
            for score in scores.values():
                fpr, tpr, _ = roc_curve(y[sample], score[sample])
                pair.append(fpr[tpr >= .95].min())
            values.append(pair[1] - pair[0])
        result[DOMAINS[d]] = np.quantile(values, [.025, .975]).tolist()
    return result


def main(args):
    with args.data.open('rb') as file:
        digest = hashlib.file_digest(file, 'sha256').hexdigest()
    config = dict(data_sha256=digest, seed=args.seed, epochs=args.epochs,
                  iterations=args.iterations, cat_device=args.cat_device, threads=args.threads)
    with np.load(args.data, allow_pickle=False) as file:
        data = {key: file[key] for key in file.files}
    search = Search(data, args)
    if args.out.exists():
        raise FileExistsError(args.out)
    result = dict(config=config, stage='test' if args.freeze else 'screen', models={})
    if args.freeze:
        frozen = [json.loads(p.read_text(encoding='utf-8')) for p in [*args.freeze, *args.partial_screen]]
        if any(r['stage'] != 'screen' or r['config']['data_sha256'] != digest for r in frozen):
            raise ValueError('Final scoring requires completed screening reports on the same data')
        if not all(r.get('finished') for r in frozen[:len(args.freeze)]):
            raise ValueError('Use --partial-screen for reports from stopped screening runs')
        models = {}
        for report in frozen:
            for name, metrics in report['models'].items():
                if name not in models or metrics['selection_objective'] < models[name]['selection_objective']:
                    models[name] = metrics | {'fit_config': report['config']}
        champions = [min((n for n in models if n.removeprefix('blend:').startswith(prefix)),
                         key=lambda n: models[n]['selection_objective'], default=None)
                     for prefix in ('pool', 'weak', 'local:')]
        overall = min((n for n in champions if n), key=lambda n: models[n]['selection_objective'])
        transfer = min((n for n in models if n.startswith('transfer:')),
                       key=lambda n: models[n]['selection_objective'], default=None)
        candidates = list(dict.fromkeys(['cc', 'charge', 'noise', *(n for n in champions if n),
                                         *([transfer] if transfer else [])]))
        result.update(winner=overall, frozen_candidates=candidates)
        result['selection'] = {name: models[name]['selection_objective']
                               for name in candidates if name in models}
        train = np.concatenate((search.train, search.validation))
        evaluate = np.concatenate((search.calibration, search.test))
    else:
        candidates = args.models
        train, evaluate = search.train, search.validation
    predictions = {}
    for name in candidates:
        t = perf_counter()
        fit_config = models[name]['fit_config'] if args.freeze and name in models else config
        for option in ('seed', 'epochs', 'iterations', 'cat_device', 'threads'):
            setattr(args, option, fit_config[option])
        with threadpool_limits(limits=args.threads):
            score, details = search.candidate(name, train, evaluate)
        if args.freeze:
            cut = len(search.calibration)
            metrics = search.report(search.test, score[cut:],
                                    None if name.startswith('transfer:') else score[:cut])
            predictions[name] = score[cut:]
        else:
            metrics = search.report(evaluate, score)
        result['models'][name] = {'metrics': metrics, 'seconds': round(perf_counter() - t, 2),
                                  'selection_objective': objective(metrics), 'details': details,
                                  'fit_config': fit_config}
        print(name, round(objective(metrics), 5),
              {d: [metrics[d]['low'].get('fpr95'), metrics[d]['all'].get('fpr95')]
               for d in DOMAINS}, flush=True)
        write_report(args.out, result)
    if args.freeze:
        result['low_fpr95_difference_vs_cc_event_bootstrap'] = paired_intervals(
            search, predictions, result['winner'])
        predictions_path = args.out.with_name(args.out.stem + '_predictions.npz')
        np.savez(predictions_path, key=data['key'][search.test], label=search.y[search.test],
                 detector=search.domain[search.test], low=search.low[search.test], **predictions)
    result['finished'] = True
    write_report(args.out, result)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('data', type=Path)
    parser.add_argument('out', type=Path)
    parser.add_argument('--models', nargs='+', default=DEFAULTS)
    parser.add_argument('--freeze', type=Path, nargs='+')
    parser.add_argument('--partial-screen', type=Path, nargs='+', default=[],
                        help='Include completed trials from deliberately stopped screening runs')
    parser.add_argument('--threads', type=int, default=min(os.cpu_count() or 4, 12))
    parser.add_argument('--iterations', type=int, default=950)
    parser.add_argument('--epochs', type=int, default=24)
    parser.add_argument('--cat-device', choices=('GPU', 'CPU'), default='CPU')
    parser.add_argument('--seed', type=int, default=42)
    opts = parser.parse_args()
    main(opts)
