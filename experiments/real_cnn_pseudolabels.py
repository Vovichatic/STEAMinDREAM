"""CNN distillation of PSD pseudo-labels on measured waveforms; agreement is not truth."""
from pathlib import Path
import copy
import json
import os
import numpy as np
import pandas as pd
import torch
from torch import nn
from sklearn.metrics import accuracy_score, f1_score
from sklearn.mixture import GaussianMixture
from sklearn.model_selection import train_test_split

root = Path(__file__).resolve().parents[1]
out = root / 'experiments' / 'results'
out.mkdir(parents=True, exist_ok=True)
torch.manual_seed(42)
torch.set_num_threads(os.cpu_count() or 1)
raw = pd.read_csv(root / 'data/measured/DataR_CH1_run136_6.csv', sep=';', header=None, skiprows=1)
x = raw.iloc[:, 6:].to_numpy(dtype=float)
pulse = np.median(x[:, :80], axis=1)[:, None] - x
peak = pulse.argmax(axis=1)
amp = pulse.max(axis=1)
positive = np.maximum(pulse, 0)
qtotal = np.array([p[max(0, k-5):min(len(p), k+250)].sum() for p, k in zip(positive, peak)])
qtail = np.array([p[min(len(p), k+10):min(len(p), k+250)].sum() for p, k in zip(positive, peak)])
psd = qtail / np.maximum(qtotal, 1e-12)
valid = np.flatnonzero(amp < 14000)
dev, test = train_test_split(valid, test_size=.25, random_state=42)
train, val = train_test_split(dev, test_size=1/3, random_state=17)
threshold = np.quantile(amp[train], .25)
teacher = GaussianMixture(n_components=2, n_init=30, random_state=42).fit(psd[train, None])
order = np.argsort(teacher.means_.ravel())
prob = teacher.predict_proba(psd[:, None])[:, order]
labels = prob.argmax(axis=1)
# Align each waveform around its peak and normalize amplitude, retaining baseline noise.
aligned = np.zeros((len(x), 1, 160), dtype=np.float32)
for i, k in enumerate(peak):
    indices = np.arange(k-20, k+140)
    present = (indices >= 0) & (indices < x.shape[1])
    aligned[i, 0, present] = pulse[i, indices[present]] / max(amp[i], 1e-9)
tensor = torch.from_numpy(aligned)
targets = torch.from_numpy(labels.astype(np.int64))
network = nn.Sequential(nn.Conv1d(1, 16, 7, padding=3), nn.ReLU(), nn.MaxPool1d(2),
                        nn.Conv1d(16, 32, 7, padding=3), nn.ReLU(), nn.MaxPool1d(2),
                        nn.Conv1d(32, 32, 5, padding=2), nn.ReLU(), nn.Flatten(),
                        nn.Linear(32 * 40, 32), nn.ReLU(), nn.Linear(32, 2))
optimizer = torch.optim.AdamW(network.parameters(), lr=0.0005, weight_decay=0.001)
loader = torch.utils.data.DataLoader(torch.utils.data.TensorDataset(tensor[train], targets[train]), batch_size=64, shuffle=True)
best_score, best_epoch, best_state, stale = -1, 0, None, 0
history = []
low_val = amp[val] <= threshold
for epoch in range(1, 101):
    network.train()
    for xb, yb in loader:
        optimizer.zero_grad()
        loss = nn.functional.cross_entropy(network(xb), yb)
        loss.backward()
        optimizer.step()
    network.eval()
    with torch.no_grad(): pred = network(tensor[val]).argmax(1).numpy()
    score = f1_score(labels[val][low_val], pred[low_val], average='macro')
    history.append({'epoch': epoch, 'val_low_pseudolabel_macro_f1': score})
    if score > best_score + 1e-4:
        best_score, best_epoch, best_state, stale = score, epoch, copy.deepcopy(network.state_dict()), 0
    else: stale += 1
    if stale >= 15: break
network.load_state_dict(best_state)
network.eval()
with torch.no_grad(): pred = network(tensor[test]).argmax(1).numpy()
low_test = amp[test] <= threshold
result = {'description': 'CNN imitates PSD GMM labels fitted on train; these are not verified physical labels',
          'device': 'cpu', 'best_epoch': best_epoch, 'epochs_run': epoch, 'low_threshold': float(threshold),
          'test_n': len(test), 'test_low_n': int(low_test.sum()),
          'test_agreement': accuracy_score(labels[test], pred),
          'test_low_agreement': accuracy_score(labels[test][low_test], pred[low_test]),
          'test_low_pseudolabel_macro_f1': f1_score(labels[test][low_test], pred[low_test], average='macro')}
pd.DataFrame(history).to_csv(out / 'real_cnn_validation.csv', index=False)
(out / 'real_cnn_pseudolabel_agreement.json').write_text(json.dumps(result, indent=2), encoding='utf-8')
print(json.dumps(result, indent=2), flush=True)
