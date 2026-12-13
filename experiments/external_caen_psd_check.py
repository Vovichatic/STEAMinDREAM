"""Check previously selected PSD windows on another CAEN-format export.

This dataset has no verified particle labels; GMM FOM is descriptive only.
The selection was made on DataR, before inspecting this export.
"""
from pathlib import Path
import json

import numpy as np
import pandas as pd
from sklearn.mixture import GaussianMixture

root = Path(__file__).resolve().parents[1]
source = root / 'data/measured/export_caen.csv'
out = root / 'experiments/results'
out.mkdir(parents=True, exist_ok=True)
raw = pd.read_csv(source)
wave = raw.iloc[:, 7:].to_numpy(dtype=float)
if wave.shape[1] != 496 or not np.isfinite(wave).all():
    raise ValueError('Unexpected or non-numeric CAEN waveform format')
pulse = np.median(wave[:, :80], axis=1)[:, None] - wave
amp = pulse.max(axis=1)
peak = pulse.argmax(axis=1)
positive = np.maximum(pulse, 0)
valid = (amp > 0) & (amp < 14000)
fixed_threshold = 621.5  # train q25 from real_psd_search.py, fixed before this check
local_threshold = np.quantile(amp[valid], .25)

def get_psd(start, end):
    total = np.array([p[max(0, k-5):min(len(p), k+end)].sum() for p, k in zip(positive, peak)])
    tail = np.array([p[min(len(p), k+start):min(len(p), k+end)].sum() for p, k in zip(positive, peak)])
    return tail / np.maximum(total, 1e-12)

def fit_metrics(values, n_init=20):
    z = values[:, None]
    if len(z) < 20:
        return {'n': len(z), 'fom': None}
    two = GaussianMixture(n_components=2, n_init=n_init, random_state=42, reg_covar=1e-6).fit(z)
    one = GaussianMixture(n_components=1, random_state=42, reg_covar=1e-6).fit(z)
    order = np.argsort(two.means_.ravel())
    means = two.means_.ravel()[order]
    std = np.sqrt(two.covariances_.ravel()[order])
    return {'n': len(z), 'fom': float((means[1] - means[0]) / (2.355 * std.sum())),
            'weights': two.weights_[order].tolist(), 'delta_bic_1_minus_2': float(one.bic(z) - two.bic(z))}

masks = {'all': valid, 'fixed_low': valid & (amp <= fixed_threshold),
         'local_low_quartile': valid & (amp <= local_threshold)}
baseline = get_psd(10, 250)
selected = get_psd(10, 150)
low_baseline, low_selected = baseline[masks['fixed_low']], selected[masks['fixed_low']]
rng = np.random.default_rng(42)
differences = []
for _ in range(200):
    sample = rng.integers(0, len(low_baseline), len(low_baseline))
    differences.append(fit_metrics(low_selected[sample], n_init=5)['fom'] -
                       fit_metrics(low_baseline[sample], n_init=5)['fom'])
result = {'source': source.name, 'rows': len(wave), 'usable': int(valid.sum()),
          'amplitude_quantiles': np.quantile(amp[valid], [0, .25, .5, .75, 1]).tolist(),
          'peak_quantiles': np.quantile(peak[valid], [0, .25, .5, .75, 1]).tolist(),
          'fixed_low_threshold': fixed_threshold, 'local_low_threshold': float(local_threshold),
          'results': {name: {'baseline_10_250': fit_metrics(baseline[mask]),
                             'selected_10_150': fit_metrics(selected[mask])} for name, mask in masks.items()},
          'fixed_low_paired_bootstrap_delta_fom': {'replicates': len(differences),
              'percentile_95_interval': np.quantile(differences, [.025, .975]).tolist()},
          'limitations': 'Run provenance and particle labels are unverified; FOM fits separate two-Gaussian models and is not classification accuracy.'}
(out / 'external_caen_psd_check.json').write_text(json.dumps(result, indent=2), encoding='utf-8')
print(json.dumps(result, indent=2))
