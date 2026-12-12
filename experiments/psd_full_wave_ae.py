"""Train full-record autoencoders and compare LightGBM on the existing split."""

import argparse
import hashlib
from itertools import chain
import json
from pathlib import Path
from time import perf_counter

import numpy as np
from scipy.ndimage import uniform_filter1d
from threadpoolctl import threadpool_limits

from psd_features import robust_scale
from psd_pooled_data import DOMAINS, PULSE_GEOMETRY, clyc_data, maedgen_data, ne213a_data
from psd_pooled_search import Search, objective, paired_intervals, write_report


PATCH = 32
SAMPLES = (1001, 496, 3001)
WIDTH = ((max(SAMPLES) + PATCH - 1) // PATCH) * PATCH
DIMENSIONS = (64, 32, 16, 8)
LOSS_WEIGHTS = {'uniform': 1., 'tail': 6.}


def sha256(path):
    with path.open('rb') as stream:
        return hashlib.file_digest(stream, 'sha256').hexdigest()


def align_to_feature_cache(features, waves):
    with np.load(features, allow_pickle=False) as source:
        available = source['split'] >= 0
        keys = source['key'][available]
        split = source['split'][available]
        detector = source['domain'][available]
    if (not np.array_equal(keys, waves['key']) or not np.array_equal(split, waves['split'])
            or not np.array_equal(detector, waves['detector'])):
        raise ValueError('Full waveforms do not match the original benchmark split')


def normalize_full_waveforms(raw, geometry):
    n_pre, start, end, polarity, stride, floor = geometry
    baseline = raw[:, :n_pre]
    waveforms = polarity * (raw - np.median(baseline, axis=1, keepdims=True))
    peak = start + uniform_filter1d(waveforms[:, start:end], size=3, axis=1).argmax(axis=1)
    sites = peak[:, None] + stride * np.arange(-2, 5)
    amplitude = np.take_along_axis(waveforms, sites, axis=1).max(axis=1)
    scale = np.maximum(amplitude, 3 * np.maximum(robust_scale(baseline), floor))
    return waveforms / scale[:, None], peak


def prepare(args):
    with np.load(args.features, allow_pickle=False) as source:
        count = np.count_nonzero(source['split'] >= 0)
    signals = np.zeros((count, WIDTH), dtype=np.float32)
    keys = np.empty(count, dtype='<U32')
    split = np.empty(count, dtype=np.int8)
    detector = np.empty(count, dtype=np.int8)
    peak_index = np.empty(count, dtype=np.int16)
    offset = 0
    batches = chain(ne213a_data(include_weak=False), maedgen_data(), clyc_data())
    for raw, _, part, identifiers, _, domain in batches:
        length = SAMPLES[domain]
        if raw.shape[1] != length:
            raise ValueError(f'Unexpected signal length for {DOMAINS[domain]}')
        sl = slice(offset, offset + len(raw))
        signals[sl, :length], peak = normalize_full_waveforms(raw, PULSE_GEOMETRY[domain])
        keys[sl], split[sl], detector[sl], peak_index[sl] = identifiers, part, domain, peak
        offset += len(raw)
    if offset != count or not np.isfinite(signals).all():
        raise ValueError('Invalid waveform cache')
    payload = dict(signals=signals, key=keys, split=split, detector=detector, peak=peak_index)
    align_to_feature_cache(args.features, payload)
    args.waves.parent.mkdir(parents=True, exist_ok=True)
    with args.waves.open('xb') as output:
        np.savez(output, **payload)
    print(f'Prepared {count} aligned-by-event full records; original lengths {SAMPLES}', flush=True)


def learn_embedding(signals, detector, peak, train, evaluate, dims, weight, args, *,
                    model_factory=None, augment=None, samples=SAMPLES, geometry=PULSE_GEOMETRY):
    """Both AE inputs and reconstruction targets are waveforms; class is never loaded here."""
    import torch
    from torch import nn

    torch.manual_seed(args.seed)
    torch.set_num_threads(args.threads)
    if torch.get_num_interop_threads() != 1:
        torch.set_num_interop_threads(1)
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    width = signals.shape[1]
    n_patches = width // PATCH
    patch_channels = 12

    class FullRecordAE(nn.Module):
        def __init__(self):
            super().__init__()
            # Contiguous patches tile the entire input including pretrigger and late samples.
            self.patch = nn.Linear(PATCH, patch_channels)
            self.encode = nn.Sequential(nn.Linear(n_patches * patch_channels, 384), nn.GELU(),
                                        nn.Linear(384, 192), nn.GELU(), nn.Linear(192, 96),
                                        nn.GELU(), nn.Linear(96, dims))
            self.decode = nn.Sequential(nn.Linear(dims, 96), nn.GELU(), nn.Linear(96, 192),
                                        nn.GELU(), nn.Linear(192, 384), nn.GELU(),
                                        nn.Linear(384, n_patches * patch_channels))
            self.unpatch = nn.Linear(patch_channels, PATCH)

        def forward(self, waveform):
            patches = waveform.reshape(-1, n_patches, PATCH)
            code = self.encode(self.patch(patches).flatten(1))
            decoded = self.decode(code).reshape(-1, n_patches, patch_channels)
            return code, self.unpatch(decoded).flatten(1)

    net = (FullRecordAE() if model_factory is None else model_factory(dims)).to(device)
    fit = torch.optim.AdamW(net.parameters(), lr=.0008, weight_decay=.0003)
    schedule = torch.optim.lr_scheduler.CosineAnnealingLR(fit, T_max=args.epochs, eta_min=.00015)
    x = torch.from_numpy(signals)
    y_length = torch.tensor(np.asarray(samples)[detector], device=device)
    stride = torch.tensor(np.asarray([p[4] for p in geometry])[detector], device=device)
    peak = torch.tensor(peak, device=device)
    t = torch.arange(width, device=device)

    def masks(indices):
        length = y_length[indices, None]
        pos = peak[indices, None]
        step = stride[indices, None]
        good = t < length
        tail = (t >= pos + 8 * step) & (t < pos + 160 * step) & good
        return good, tail

    rng = np.random.default_rng(args.seed)
    history = []
    for epoch in range(1, args.epochs + 1):
        loss_sum = torch.zeros((), device=device)
        for indices in np.array_split(rng.permutation(train), (len(train) + args.batch - 1) // args.batch):
            original = x[indices].to(device)
            model_input = original if augment is None else original + augment(indices).to(device)
            good, tail = masks(indices)
            weights = good + (weight - 1) * tail
            fit.zero_grad(set_to_none=True)
            _, decoded = net(model_input)
            loss = ((decoded - original).square() * weights).sum(1) / weights.sum(1)
            loss.mean().backward()
            fit.step()
            loss_sum += loss.detach().sum()
        schedule.step()
        history.append(float(loss_sum.cpu()) / len(train))
        if epoch == 1 or epoch % 4 == 0 or epoch == args.epochs:
            print(f'{dims}d x{weight:g}: epoch {epoch}/{args.epochs}, train loss {history[-1]:.7f}', flush=True)

    net.eval()
    codes = np.full((len(x), dims), np.nan, dtype=np.float32)
    errors = np.full((len(x), 2), np.nan, dtype=np.float32)
    with torch.no_grad():
        for indices in np.array_split(evaluate, (len(evaluate) + args.batch - 1) // args.batch):
            original = x[indices].to(device)
            good, tail = masks(indices)
            code, decoded = net(original)
            error = (decoded - original).square()
            codes[indices] = code.cpu().numpy()
            errors[indices, 0] = ((error * good).sum(1) / good.sum(1)).cpu().numpy()
            errors[indices, 1] = ((error * tail).sum(1) / tail.sum(1)).cpu().numpy()
    config = dict(latent=dims, tail_weight=weight, epochs=args.epochs, batch=args.batch,
                  seed=args.seed, device=str(device), n_train=len(train))
    return codes, errors, history, config


def load_search(args):
    with np.load(args.features, allow_pickle=False) as source:
        available = source['split'] >= 0
        data = {key: source[key][available] for key in
                ('y', 'domain', 'split', 'charge', 'energy', 'shape_fft', 'cc')}
    args.cat_device = 'CPU'
    args.iterations = 1000
    return Search(data, args)


def comparison(search, name, codes, test=False, predictions=None):
    if name == 'embedding':
        features = codes
    else:
        blocks = [search.data['shape_fft'], search.data['cc']]
        if name == 'features+embedding':
            blocks.append(codes)
        features = np.column_stack(blocks)
    train = np.concatenate((search.train, search.validation)) if test else search.train
    evaluate = search.test if test else search.validation
    batch = np.concatenate((search.calibration, evaluate))
    with threadpool_limits(limits=search.args.threads):
        preds = search.fit_model('lgb23', features, train, batch, search.weights(train, 0., 'poolbin'))
    split_at = len(search.calibration)
    report = search.report(evaluate, preds[split_at:], preds[:split_at])
    if predictions is not None:
        predictions[name] = preds[split_at:]
    return {'metrics': report, 'selection_objective': objective(report)}


def screen(args):
    out = args.out
    if out.exists():
        raise FileExistsError(out)
    waves = np.load(args.waves, allow_pickle=False)
    align_to_feature_cache(args.features, waves)
    part = waves['split']
    detector = waves['detector']
    start = perf_counter()
    embeddings, errors, history, ae_config = learn_embedding(
        waves['signals'], detector, waves['peak'], np.flatnonzero(part == 0),
        np.flatnonzero(part >= 0), args.latent, LOSS_WEIGHTS[args.loss], args,
    )
    wave_keys = waves['key']
    waves.close()
    cache = args.waves.parent / (out.stem + '_codes.npz')
    with cache.open('xb') as stored:
        np.savez(stored, codes=embeddings, key=wave_keys)

    search = load_search(args)
    reconstruction = {}
    for d, name in enumerate(DOMAINS):
        reconstruction[name] = {}
        for label, subset in [('all', search.validation), ('low', search.validation[search.low[search.validation]])]:
            subset = subset[detector[subset] == d]
            reconstruction[name][label] = dict(n=len(subset),
                                               mse=float(errors[subset, 0].mean()),
                                               tail_mse=float(errors[subset, 1].mean()))
    report = dict(stage='validation', features_sha256=sha256(args.features), config=ae_config,
                  loss=args.loss, epochs_train_loss=history, reconstruction=reconstruction,
                  embedding_file=cache.name, total_seconds=round(perf_counter() - start, 2), models={})
    for name in ('embedding', 'features+embedding'):
        report['models'][name] = comparison(search, name, embeddings)
        print(f"{args.latent}d {args.loss} {name}: {report['models'][name]['selection_objective']:.5f}",
              flush=True)
        write_report(out, report)
    report['finished'] = True
    write_report(out, report)


def finalize(args):
    if args.out.exists():
        raise FileExistsError(args.out)
    candidates = [json.loads(p.read_text(encoding='utf-8')) for p in args.reports]
    digest = sha256(args.features)
    if (len(candidates) != 8 or {(r['config']['latent'], r['loss']) for r in candidates} !=
            {(dim, loss) for dim in DIMENSIONS for loss in LOSS_WEIGHTS} or
            any(not r['finished'] or r['features_sha256'] != digest for r in candidates)):
        raise ValueError('Final comparison requires all eight completed validation reports on the same data')
    with np.load(args.features, allow_pickle=False) as source:
        fingerprints = source['key'][source['split'] >= 0]
    search = load_search(args)
    result = dict(stage='final', features_sha256=digest, selection={}, models={})
    predictions = {}
    reference = comparison(search, 'features', None, test=True, predictions=predictions)
    result['models']['features'] = reference
    for branch in ('embedding', 'features+embedding'):
        chosen = min(candidates, key=lambda row: row['models'][branch]['selection_objective'])
        result['selection'][branch] = dict(latent=chosen['config']['latent'], loss=chosen['loss'],
                                         validation_objective=chosen['models'][branch]['selection_objective'])
        with np.load(args.waves.parent / chosen['embedding_file'], allow_pickle=False) as stored:
            if not np.array_equal(stored['key'], fingerprints):
                raise ValueError('Embeddings and held-out event keys do not match')
            result['models'][branch] = comparison(search, branch, stored['codes'], test=True,
                                                   predictions=predictions)
    result['low_fpr95_difference_vs_features_event_bootstrap'] = {
        branch: paired_intervals(search, {'cc': predictions['features'], branch: predictions[branch]}, branch)
        for branch in ('embedding', 'features+embedding')
    }
    result['finished'] = True
    write_report(args.out, result)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('stage', choices=('prepare', 'screen', 'final'))
    parser.add_argument('--features', type=Path, required=True)
    parser.add_argument('--waves', type=Path, required=True)
    parser.add_argument('--out', type=Path)
    parser.add_argument('--latent', type=int, choices=DIMENSIONS, default=64)
    parser.add_argument('--loss', choices=LOSS_WEIGHTS, default='uniform')
    parser.add_argument('--epochs', type=int, default=20)
    parser.add_argument('--batch', type=int, default=512)
    parser.add_argument('--threads', type=int, default=5)
    parser.add_argument('--seed', type=int, default=42)
    parser.add_argument('--reports', type=Path, nargs='+')
    args = parser.parse_args()
    if args.stage != 'prepare' and args.out is None:
        parser.error('--out is required for screen and final')
    if args.stage == 'final' and args.reports is None:
        parser.error('--reports is required for final')
    if min(args.epochs, args.batch, args.threads) < 1:
        parser.error('--epochs, --batch and --threads must be positive')
    {'prepare': prepare, 'screen': screen, 'final': finalize}[args.stage](args)
