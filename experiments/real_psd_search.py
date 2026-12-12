"""Search simple PSD integration windows on real pulses, with an untouched test split.

Two-Gaussian FOM is descriptive: it does not validate particle identity.
"""
from pathlib import Path
import json
import numpy as np
import pandas as pd
from sklearn.mixture import GaussianMixture
from sklearn.model_selection import train_test_split

root = Path(__file__).resolve().parents[1]
out = root / 'experiments' / 'results'
out.mkdir(parents=True, exist_ok=True)
raw = pd.read_csv(root / 'data/measured/DataR_CH1_run136_6.csv', sep=';', header=None, skiprows=1)
x = raw.iloc[:, 6:].to_numpy(dtype=float)
pulse = np.maximum(np.median(x[:, :80], axis=1)[:, None] - x, 0)
amp = pulse.max(axis=1)
peak = pulse.argmax(axis=1)
valid = np.flatnonzero(amp < 14000)
dev, test = train_test_split(valid, test_size=.25, random_state=42)
train, val = train_test_split(dev, test_size=1/3, random_state=17)
threshold = np.quantile(amp[train], .25)
low_train = train[amp[train] <= threshold]
low_val = val[amp[val] <= threshold]
low_test = test[amp[test] <= threshold]

def get_fom(values):
    z = values.reshape(-1, 1)
    g = GaussianMixture(n_components=2, n_init=10, random_state=42, reg_covar=1e-6).fit(z)
    order = np.argsort(g.means_.ravel())
    means = g.means_.ravel()[order]
    std = np.sqrt(g.covariances_.ravel()[order])
    one = GaussianMixture(n_components=1, random_state=42, reg_covar=1e-6).fit(z)
    return {'fom': float((means[1] - means[0]) / (2.355 * std.sum())),
            'weights': g.weights_[order].tolist(), 'delta_bic_1_minus_2': float(one.bic(z) - g.bic(z)),
            'n': len(z)}

def scores(offset, end):
    qtotal = np.array([p[max(0, k-5):min(len(p), k+end)].sum() for p, k in zip(pulse, peak)])
    qtail = np.array([p[min(len(p), k+offset):min(len(p), k+end)].sum() for p, k in zip(pulse, peak)])
    return qtail / np.maximum(qtotal, 1e-12)

rows = []
for end in (40, 60, 100, 150, 250):
    for offset in (3, 5, 8, 10, 15, 20, 30):
        if offset >= end: continue
        z = scores(offset, end)
        fit = get_fom(z[low_val])
        rows.append({'offset': offset, 'end': end, 'validation_low_fom': fit['fom'],
                     'validation_min_weight': min(fit['weights']), 'validation_delta_bic': fit['delta_bic_1_minus_2']})
table = pd.DataFrame(rows).sort_values('validation_low_fom', ascending=False)
table.to_csv(out / 'real_psd_window_validation.csv', index=False)
best = table.iloc[0]
def evaluate(offset, end):
    z = scores(offset, end)
    return {'offset': int(offset), 'end': int(end), 'train_low': get_fom(z[low_train]),
            'validation_low': get_fom(z[low_val]), 'test_low': get_fom(z[low_test]), 'test_all': get_fom(z[test])}
result = {'threshold_train_q25': float(threshold), 'train_n': len(train), 'validation_n': len(val), 'test_n': len(test),
          'baseline': evaluate(10, 250), 'selected': evaluate(int(best['offset']), int(best['end'])),
          'warning': 'Separate Gaussian mixtures are fitted for each subset; FOM can be misleading if two components do not correspond to physical particle populations. No ground-truth labels.'}
(out / 'real_psd_window_test.json').write_text(json.dumps(result, indent=2), encoding='utf-8')
print(json.dumps(result, indent=2), flush=True)
