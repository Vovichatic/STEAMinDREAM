"""Compare feature blocks and neural models on validation, with calibrated thresholds."""

import argparse
import hashlib
import json
from pathlib import Path
from time import perf_counter

import numpy as np
from threadpoolctl import threadpool_limits

from psd_pooled_search import Search, objective, write_report


ABLATIONS = ('cc_only', 'shape', 'fft_only', 'shape_fft', 'shape_fft_ar',
             'shape_fft_noise', 'full')


def add_feature_views(data):
    shape, shape_fft, full, noise = (data[key] for key in ('shape', 'shape_fft', 'full', 'noise'))
    n_shape = shape.shape[1]
    n_fft = shape_fft.shape[1] - n_shape
    fft = shape_fft[:, n_shape:]
    # The packed full view contains shape, five scale variables, FFT,
    # event AR(2/4/8), baseline noise + AR(4), then two extra noise scales.
    ar_start = n_shape + 5 + n_fft
    noise_start = ar_start + 17
    if (full.shape[1] != noise_start + noise.shape[1] or
            not np.array_equal(full[:, :n_shape], shape) or
            not np.array_equal(full[:, n_shape + 5:ar_start], fft) or
            not np.array_equal(full[:, noise_start:-1], noise[:, :-1])):
        raise ValueError('Unexpected pooled feature cache layout')
    data.update(
        cc_only=np.empty((len(shape), 0), dtype=shape.dtype),
        fft_only=fft,
        shape_fft_ar=np.column_stack((shape_fft, full[:, ar_start:noise_start])),
        shape_fft_noise=np.column_stack((shape_fft, noise)),
    )


def main(args):
    if args.out.exists():
        raise FileExistsError(args.out)
    with args.data.open('rb') as source:
        digest = hashlib.file_digest(source, 'sha256').hexdigest()
    with np.load(args.data, allow_pickle=False) as source:
        data = {key: source[key] for key in source.files if key != 'key'}
    add_feature_views(data)
    args.cat_device = 'CPU'
    search = Search(data, args)
    validation = search.validation.copy()
    # The comparison window is chosen on calibration. No final-test scores are used.
    search.validation = search.calibration
    evaluate = np.concatenate((search.calibration, validation))
    n_calibration = len(search.calibration)
    config = dict(data_sha256=digest, seed=args.seed, epochs=args.epochs,
                  iterations=args.iterations, cat_device='CPU', threads=args.threads)
    result = dict(config=config, stage='validation_diagnostic', models={})
    for spec in args.models:
        started = perf_counter()
        with threadpool_limits(limits=args.threads):
            score, details = search.candidate(spec, search.train, evaluate)
        metrics = search.report(validation, score[n_calibration:], score[:n_calibration])
        row = dict(metrics=metrics, details=details, seconds=round(perf_counter() - started, 2),
                   selection_objective=objective(metrics))
        result['models'][spec] = row
        write_report(args.out, result)
        print(spec, 'objective', round(row['selection_objective'], 5),
              'seconds', row['seconds'], flush=True)
    result['finished'] = True
    write_report(args.out, result)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('data', type=Path)
    parser.add_argument('out', type=Path)
    parser.add_argument('--models', nargs='+', default=[f'poolbin:lgb23:{view}' for view in ABLATIONS])
    parser.add_argument('--threads', type=int, default=4)
    parser.add_argument('--iterations', type=int, default=1000)
    parser.add_argument('--epochs', type=int, default=15)
    parser.add_argument('--seed', type=int, default=42)
    main(parser.parse_args())
