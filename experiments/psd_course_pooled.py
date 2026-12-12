"""Measure the effect of adding external training data on the fixed DataR test."""

import argparse
import hashlib
import json
from pathlib import Path

import numpy as np
from threadpoolctl import threadpool_limits

from psd_course_labels import ROOT, operating_intervals, prepare_course, scored
from psd_full_wave_ae import sha256
from psd_pooled_data import DOMAINS as EXTERNAL_DOMAINS
from psd_pooled_search import Search, write_report


def pool_data(course, course_keys, features, external):
    with np.load(external, allow_pickle=False) as cache:
        source_split = cache['split']
        training = (source_split == 0) | (source_split == 1)
        keys = cache['key']
        training_keys = keys[training]
        if len(np.unique(training_keys)) != len(training_keys):
            raise ValueError('Duplicated waveforms in external training sets')
        duplicates = np.isin(keys, course_keys)
        keep = training & ~duplicates
        source_domain = cache['domain'][keep]
        if not np.all(np.isin(source_domain, np.arange(len(EXTERNAL_DOMAINS)))):
            raise ValueError('Unexpected external detector ID')
        light = np.where(np.isfinite(cache['energy']), cache['energy'], cache['charge'])[keep]
        values = np.column_stack((cache['shape_fft'][keep], cache['cc'][keep]))
        data = dict(y=np.r_[course.y, cache['y'][keep]],
                    domain=np.r_[course.domain, source_domain + len(course.domains)],
                    split=np.r_[course.split, source_split[keep]])
    search = Search(data, course.args, domains=course.domains + EXTERNAL_DOMAINS, light=np.r_[course.light, light])
    return search, np.vstack((features, values)), int(np.count_nonzero(training & duplicates))


def run(args):
    if args.out.exists():
        raise FileExistsError(args.out)
    reference = json.loads(args.reference.read_text(encoding='utf-8'))
    sources = [{'file': path.name, 'sha256': sha256(path)} for path in [*args.course, args.datar]]
    if not reference['finished'] or sources != reference['sources']:
        raise ValueError('The course CSVs or DataR source differ from the previous experiment')
    course, _, course_keys, _ = prepare_course(args)
    if float(course.cut[0]) != reference['low_amplitude_cut']:
        raise ValueError('The original weak-impulse cutoff changed')
    course_keys = np.asarray(course_keys, dtype='<U32')
    features = np.column_stack((course.data['shape_fft'], course.data['cc']))
    pooled, pooled_features, duplicates = pool_data(course, course_keys, features, args.external)

    evaluation = np.r_[course.calibration, course.test]
    if not np.array_equal(pooled.calibration, course.calibration) or not np.array_equal(pooled.test, course.test):
        raise ValueError('DataR evaluation or calibration indices changed')
    scores, reports, training = {}, {}, {}
    for name, search, matrix in (('course_only', course, features), ('course_plus_external', pooled, pooled_features)):
        fit = np.r_[search.train, search.validation]
        if np.intersect1d(fit, evaluation).size:
            raise ValueError('Evaluation pulse found in training')
        weights = search.weights(fit, 0., 'poolbin')
        with threadpool_limits(limits=args.threads):
            prediction = search.fit_model('lgb23', matrix, fit, evaluation, weights)
        scores[name] = [prediction]
        reports[name] = [scored(course, prediction)]
        training[name] = {}
        total_weight = weights.sum()
        for d, domain in enumerate(search.domains):
            mask = search.domain[fit] == d
            training[name][domain] = dict(events=int(mask.sum()), neutron_events=int(search.y[fit][mask].sum()),
                                          weight_fraction=float(weights[mask].sum() / total_weight))
        row = reports[name][0]['low']
        print(f'{name}: {len(fit)} training events, weak FPR@95={row["fpr95"]:.5f}, '
              f'{row["fp"]} gammas and {row["tp"]} neutrons at operating threshold', flush=True)
        if name == 'course_only' and reports[name] != reference['test']['features']:
            raise ValueError('The course-only model did not reproduce the reference metrics')

    weak = course.low[course.test]
    event_sets = {'test': course.test, 'weak_test': course.test[weak], 'calibration': course.calibration}
    checksums = {f'{name}_event_sha256': hashlib.sha256(course_keys[rows].tobytes()).hexdigest()
                 for name, rows in event_sets.items()}
    intervals = operating_intervals(course, reports, scores, comparisons=(('course_plus_external', 'course_only'),))
    write_report(args.out, dict(
        finished=True, sources=sources, external_sha256=sha256(args.external),
        external_training_splits=[0, 1], excluded_course_duplicates=duplicates,
        training=training, features=features.shape[1], model='poolbin:lgb23:shape_fft',
        test={name: rows[0] for name, rows in reports.items()}, weak_operating_difference_event_bootstrap=intervals,
        **checksums,
    ))


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--course', type=Path, nargs=2, required=True)
    parser.add_argument('--datar', type=Path, default=ROOT / 'data/measured/DataR_CH1_run136_6.csv')
    parser.add_argument('--external', type=Path, default=ROOT / 'data/external/pooled/raw/features_v1.npz')
    parser.add_argument('--reference', type=Path, default=ROOT / 'experiments/results/course_labels_v1.json')
    parser.add_argument('--out', type=Path, default=ROOT / 'experiments/results/course_pooled_v1.json')
    parser.add_argument('--threads', type=int, default=8)
    args = parser.parse_args()
    if args.threads < 1:
        parser.error('--threads must be positive')
    run(args)
