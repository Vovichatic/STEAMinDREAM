"""Select a three-class classifier by out-of-fold accuracy and export competition labels."""

import argparse
import hashlib
import itertools
import json
import os
from pathlib import Path

import numpy as np
import pandas as pd
from catboost import CatBoostClassifier
from lightgbm import LGBMClassifier
from scipy.ndimage import uniform_filter1d
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix
from sklearn.model_selection import StratifiedKFold
from threadpoolctl import threadpool_limits

from psd_features import robust_scale
from psd_pooled_data import pulse_keys, representations


ROOT = Path(__file__).resolve().parents[1]
COURSEWORK = ROOT / 'data/coursework'
DATA = ROOT / 'data/measured/export_full2.csv'
SUBMISSIONS = ROOT / 'solutions/competition'
CLASS_NAMES = {1: 'Гамма-квант', 2: 'Нейтрон', 3: 'Выброс', 4: 'Шум'}
TARGETS = np.array([-1, 0, 1])
GEOMETRY = (80, 90, 116, -1, 1, 1.)
MODELS = ('lightgbm_shape', 'lightgbm_full', 'catboost_full')


def sha256(file):
    with file.open('rb') as stream:
        return hashlib.file_digest(stream, 'sha256').hexdigest()


def load_training(sources):
    frames = []
    provenance = []
    columns = [f'V{i}' for i in range(1, 499)]
    for source in sources:
        frame = pd.read_csv(source)
        if list(frame.columns) != columns or not frame.V1.map(CLASS_NAMES).eq(frame.V2).all():
            raise ValueError(f'Unexpected labels or columns in {source}')
        waves = frame.iloc[:, 2:].to_numpy(dtype=np.float32)
        if not np.isfinite(waves).all():
            raise ValueError(f'Nonfinite waveform in {source}')
        frame = pd.concat((frame, pd.Series(pulse_keys(waves), name='wave_key')), axis=1)
        frames.append(frame)
        provenance.append(dict(file=source.name, sha256=sha256(source), rows=len(frame)))
    joined = pd.concat(frames, ignore_index=True)
    if joined.groupby('wave_key').V1.nunique().gt(1).any():
        raise ValueError('The same waveform has conflicting course labels')
    unique = joined.drop_duplicates('wave_key').sort_values('wave_key')
    original = unique.V1.to_numpy()
    labels = np.where(original == 1, 0, np.where(original == 2, 1, -1))
    return unique[columns[2:]].to_numpy(np.float32), labels, unique.wave_key.to_numpy(), provenance


def features(waves):
    base_parts, full_parts = [], []
    for first in range(0, len(waves), 512):
        raw = waves[first:first + 512]
        record = representations(raw, geometry=GEOMETRY)
        base = np.column_stack((record['shape_fft'], record['cc']))
        pedestal = np.median(raw[:, :80], axis=1)
        oriented = pedestal[:, None] - raw
        amplitude = oriented.max(axis=1)
        noise = np.maximum(robust_scale(raw[:, :80]), 1.)
        scale = np.maximum(amplitude, 3 * noise)
        normalized = oriented / scale[:, None]
        minimum = raw.min(axis=1)
        peak = raw.argmin(axis=1)
        # Full-record features retain clipping, pile-up and pulses outside the usual trigger window.
        quality = np.column_stack((
            minimum, raw.max(axis=1), pedestal, amplitude, noise, peak,
            (raw == 0).sum(axis=1), (raw <= minimum[:, None] + 8).sum(axis=1),
            (normalized >= .5).sum(axis=1), (normalized >= .1).sum(axis=1),
            (oriented < -3 * noise[:, None]).mean(axis=1),
            oriented[:, :80].std(axis=1),
            oriented[:, 280:].mean(axis=1) / scale,
            oriented[:, 280:].std(axis=1) / scale,
            oriented.sum(axis=1) / scale,
            (np.median(raw[:, 40:80], axis=1) - np.median(raw[:, :40], axis=1)) / noise,
        ))
        smoothed = uniform_filter1d(normalized, size=3, axis=1)
        full = np.column_stack((base, record['noise'], record['scale'], quality, smoothed[:, ::4]))
        if not np.isfinite(full).all():
            raise ValueError('Nonfinite engineered features')
        base_parts.append(base.astype(np.float32))
        full_parts.append(full.astype(np.float32))
    return {'shape': np.concatenate(base_parts), 'full': np.concatenate(full_parts)}


def model_for(name, threads, seed):
    if name.startswith('lightgbm'):
        return LGBMClassifier(
            n_estimators=650, learning_rate=.025, num_leaves=15,
            min_child_samples=15, colsample_bytree=.85, subsample=.9,
            subsample_freq=1, reg_lambda=5., n_jobs=threads, verbosity=-1,
            deterministic=True, force_col_wise=True, random_state=seed,
        )
    return CatBoostClassifier(
        iterations=1100, depth=5, learning_rate=.035, l2_leaf_reg=6.,
        loss_function='MultiClass', thread_count=threads, verbose=False,
        allow_writing_files=False, random_seed=seed,
    )


def predict(model, matrix):
    if isinstance(model, LGBMClassifier):
        return model.booster_.predict(matrix, num_threads=model.n_jobs)
    return model.predict_proba(matrix)


def view(name):
    return 'shape' if name == 'lightgbm_shape' else 'full'


def metrics(labels, probabilities):
    predicted = TARGETS[probabilities.argmax(axis=1)]
    return dict(
        accuracy=float(accuracy_score(labels, predicted)),
        confusion_labels=TARGETS.tolist(),
        confusion_matrix=confusion_matrix(labels, predicted, labels=TARGETS).tolist(),
        per_class=classification_report(labels, predicted, labels=TARGETS, output_dict=True, zero_division=0),
    )


def write_json(file, value):
    temporary = file.with_suffix(file.suffix + '.tmp')
    temporary.write_text(json.dumps(value, indent=2, ensure_ascii=False, allow_nan=False), encoding='utf-8')
    os.replace(temporary, file)


def main(args):
    report_path = args.out.with_suffix('.json')
    if args.out.exists() or report_path.exists():
        raise FileExistsError('Choose a new output name to preserve existing submissions')
    args.out.parent.mkdir(parents=True, exist_ok=True)
    sources = args.course or sorted(COURSEWORK.glob('Неделя *Данные для ДЗ.csv'))
    raw, labels, keys, provenance = load_training(sources)
    test = pd.read_csv(args.data)
    expected_columns = ['id', 'BOARD', 'CHANNEL', 'TIMETAG', 'ENERGY', 'ENERGYSHORT', 'FLAGS']
    expected_columns += [f'V{i}' for i in range(7, 503)]
    if list(test.columns) != expected_columns:
        raise ValueError('Expected CAEN metadata and 496 waveform samples')
    ids = test.id.to_numpy()
    if not np.array_equal(ids, np.arange(1, len(test) + 1)):
        raise ValueError('Source IDs must be sequential from 1 in the original row order')
    test_raw = test.iloc[:, 7:].to_numpy(np.float32)
    if not np.isfinite(test_raw).all():
        raise ValueError('Nonfinite competition waveform')
    test_keys = pulse_keys(test_raw)
    unique_keys, unique_rows, inverse = np.unique(test_keys, return_index=True, return_inverse=True)
    known_keys = set(keys)
    matched = np.array([key in known_keys for key in test_keys])
    report = dict(
        finished=False,
        source=dict(file=args.data.name, sha256=sha256(args.data), rows=len(test), samples=496,
                    unique_waveforms=len(unique_keys), exact_course_matches=int(matched.sum())),
        training_sources=provenance,
        training_unique=len(labels),
        training_class_counts={str(c): int((labels == c).sum()) for c in TARGETS},
        target_mapping={'neutron': 1, 'gamma': 0, 'outlier_or_noise': -1},
        metric='accuracy', folds=args.folds, fold_seed=42, final_seeds=[42, 137, 271],
        validation='Stratified CV after exact-waveform deduplication. No independent acquisition IDs.',
        limitations=[
            'Course label assignment procedure is unknown.',
            'The noise subclass has only one unique labelled example.',
            'Competition labels are unavailable; CV accuracy is an internal estimate.',
        ],
    )
    write_json(report_path, report)
    print('Training:', report['training_class_counts'], 'Competition:', report['source'], flush=True)
    with threadpool_limits(limits=args.threads):
        train_features = features(raw)
    report['feature_counts'] = {name: x.shape[1] for name, x in train_features.items()}
    probabilities = {name: np.zeros((len(labels), len(TARGETS))) for name in MODELS}
    fold_reports = {name: [] for name in MODELS}
    folds = list(StratifiedKFold(n_splits=args.folds, shuffle=True, random_state=42).split(keys, labels))
    for name in MODELS:
        matrix = train_features[view(name)]
        for fold, (train, validation) in enumerate(folds):
            model = model_for(name, args.threads, 42)
            with threadpool_limits(limits=args.threads):
                model.fit(matrix[train], labels[train])
                if not np.array_equal(model.classes_, TARGETS):
                    raise ValueError('Model classes do not match the submission coding')
                probabilities[name][validation] = predict(model, matrix[validation])
            row = metrics(labels[validation], probabilities[name][validation])
            fold_reports[name].append(row['accuracy'])
            print(name, 'fold', fold + 1, 'accuracy', row['accuracy'], flush=True)
        report.setdefault('candidates', {})[name] = metrics(labels, probabilities[name])
        report['candidates'][name]['fold_accuracy'] = fold_reports[name]
        write_json(report_path, report)

    candidates = {}
    for size in range(1, len(MODELS) + 1):
        for names in itertools.combinations(MODELS, size):
            combined = np.mean([probabilities[name] for name in names], axis=0)
            candidates[names] = metrics(labels, combined)
    chosen = max(candidates, key=lambda names: (candidates[names]['accuracy'], -len(names)))
    report['selection'] = {' + '.join(names): row for names, row in candidates.items()}
    report['selected_models'] = list(chosen)
    report['selected_oof'] = candidates[chosen]
    write_json(report_path, report)
    print('Selected:', chosen, 'OOF accuracy:', candidates[chosen]['accuracy'], flush=True)
    with threadpool_limits(limits=args.threads):
        test_features = features(test_raw[unique_rows])
    scores = np.zeros((len(unique_rows), len(TARGETS)))
    for name in chosen:
        for seed in report['final_seeds']:
            model = model_for(name, args.threads, seed)
            with threadpool_limits(limits=args.threads):
                model.fit(train_features[view(name)], labels)
                scores += predict(model, test_features[view(name)])
            print('Final fit:', name, seed, flush=True)
    scores /= len(chosen) * len(report['final_seeds'])
    predicted = TARGETS[scores.argmax(axis=1)][inverse]
    known = dict(zip(keys, labels))
    for i in np.flatnonzero(matched):
        predicted[i] = known[test_keys[i]]
    submission = pd.DataFrame({'id': ids, 'target': predicted})
    # Read the actual written bytes back before exposing the final filename.
    temporary = args.out.with_suffix('.csv.tmp')
    submission.to_csv(temporary, index=False, sep=',', lineterminator=chr(10))
    verified = pd.read_csv(temporary)
    if list(verified.columns) != ['id', 'target'] or not verified.equals(submission):
        raise ValueError('Submission round-trip validation failed')
    if not set(verified.target).issubset(set(TARGETS)) or len(verified) != len(test):
        raise ValueError('Invalid target codes or row count')
    os.replace(temporary, args.out)
    report.update(
        finished=True,
        submission_sha256=sha256(args.out),
        predicted_class_counts={str(c): int((predicted == c).sum()) for c in TARGETS},
        low_confidence_rows=int((scores.max(axis=1)[inverse] < .6).sum()),
        submission=str(args.out.relative_to(ROOT) if args.out.is_relative_to(ROOT) else args.out),
    )
    write_json(report_path, report)
    print('Saved:', args.out, report['predicted_class_counts'], flush=True)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--data', type=Path, default=DATA)
    parser.add_argument('--course', type=Path, nargs='+')
    parser.add_argument('--out', type=Path, default=SUBMISSIONS / 'submission_export_full2.csv')
    parser.add_argument('--folds', type=int, default=5)
    parser.add_argument('--threads', type=int, default=4)
    arguments = parser.parse_args()
    if arguments.threads < 1 or arguments.folds < 2:
        parser.error('Positive threads and at least two folds are required')
    main(arguments)
