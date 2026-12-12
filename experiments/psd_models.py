"""Estimators shared by the labelled and label-free waveform benchmarks."""

import numpy as np
from sklearn.decomposition import PCA
from sklearn.discriminant_analysis import LinearDiscriminantAnalysis
from sklearn.ensemble import ExtraTreesClassifier, HistGradientBoostingClassifier, RandomForestClassifier
from sklearn.linear_model import LogisticRegression, RidgeClassifier
from sklearn.mixture import GaussianMixture
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC


def tabular_model(name, seed, threads):
    if name == 'logistic':
        return make_pipeline(StandardScaler(), LogisticRegression(C=0.1, max_iter=1500))
    if name == 'elastic':
        return make_pipeline(StandardScaler(), LogisticRegression(
            C=0.2, l1_ratio=0.5, solver='saga', max_iter=3000, random_state=seed))
    if name == 'ridge':
        return make_pipeline(StandardScaler(), RidgeClassifier(alpha=10))
    if name == 'lda':
        return make_pipeline(StandardScaler(), LinearDiscriminantAnalysis(solver='lsqr', shrinkage='auto'))
    if name == 'svm':
        return make_pipeline(StandardScaler(), SVC(C=3, gamma='scale'))
    if name == 'pca_svm':
        return make_pipeline(StandardScaler(), PCA(n_components=0.95), SVC(C=3, gamma='scale'))
    if name in ('forest', 'extra'):
        estimator = RandomForestClassifier if name == 'forest' else ExtraTreesClassifier
        return estimator(n_estimators=400, min_samples_leaf=5, max_features='sqrt',
                         n_jobs=threads, random_state=seed)
    if name == 'hist':
        return HistGradientBoostingClassifier(max_iter=500, learning_rate=0.03, max_leaf_nodes=15,
                                              l2_regularization=2., early_stopping=False,
                                              random_state=seed)
    if name in ('cat4', 'cat6'):
        from catboost import CatBoostClassifier

        return CatBoostClassifier(iterations=1500, learning_rate=0.025,
                                  depth=int(name[-1]), l2_leaf_reg=5., thread_count=threads,
                                  verbose=False, allow_writing_files=False, random_seed=seed)
    if name == 'xgb':
        from xgboost import XGBClassifier

        return XGBClassifier(n_estimators=800, learning_rate=0.03, max_depth=4,
                             subsample=0.8, colsample_bytree=0.8, reg_lambda=5.,
                             tree_method='hist', n_jobs=threads, random_state=seed)
    raise ValueError(f'Unknown estimator: {name}')


def mixture_score(train, evaluate, seed, orientation=None):
    n_components = min(train.shape[1], len(train) - 1, 6)
    transform = make_pipeline(StandardScaler(), PCA(n_components=n_components, random_state=seed))
    train_latent = transform.fit_transform(train)
    gmm = GaussianMixture(2, covariance_type='diag', reg_covar=1e-4, n_init=5,
                          random_state=seed).fit(train_latent)
    component = 1
    if orientation is not None:
        posterior = gmm.predict_proba(train_latent)[:, 1]
        if posterior[orientation == 1].mean() < posterior[orientation == 0].mean():
            component = 0
    return gmm.predict_proba(transform.transform(evaluate))[:, component]


def torch_score(name, train, labels, evaluate, seed, threads, epochs, device, weights=None):
    import torch
    from torch import nn
    from torch.nn import functional as F

    if train.ndim != 3 or evaluate.ndim != 3:
        raise ValueError('Neural candidates require the wave_multi bundle')
    torch.manual_seed(seed)
    torch.set_num_threads(threads)
    device = torch.device('cuda' if device == 'auto' and torch.cuda.is_available()
                          else 'cpu' if device == 'auto' else device)
    train = torch.as_tensor(train, dtype=torch.float32)
    evaluate = torch.as_tensor(evaluate, dtype=torch.float32)
    weights = torch.ones(len(train)) if weights is None else torch.as_tensor(weights, dtype=torch.float32)
    if name == 'ae':
        train, evaluate = train[:, :1], evaluate[:, :1]
    n_channels = train.shape[1]

    class Encoder(nn.Module):
        def __init__(self):
            super().__init__()
            kernels = (5, 15, 31) if name == 'multi' else (9,)
            self.branches = nn.ModuleList(
                nn.Conv1d(n_channels, 16, k, stride=2, padding=k // 2) for k in kernels
            )
            self.down = nn.Sequential(nn.GELU(), nn.Conv1d(16 * len(kernels), 24, 7, stride=2, padding=3),
                                      nn.GELU())

        def forward(self, batch):
            return self.down(torch.cat([branch(batch) for branch in self.branches], dim=1))

    class GRUHead(nn.Module):
        def __init__(self):
            super().__init__()
            self.gru = nn.GRU(24, 24, batch_first=True)
            self.output = nn.Linear(24, 1)

        def forward(self, features):
            _, hidden = self.gru(features.transpose(1, 2))
            return self.output(hidden[-1])

    encoder = Encoder().to(device)
    if name == 'ae':
        head = nn.Sequential(nn.Conv1d(24, 12, 5, padding=2), nn.GELU(),
                             nn.Conv1d(12, 1, 5, padding=2)).to(device)
        target = train[:, :1].clone()
    else:
        head = (GRUHead() if name == 'gru' else
                nn.Sequential(nn.AdaptiveAvgPool1d(6), nn.Flatten(), nn.Linear(24 * 6, 32),
                              nn.GELU(), nn.Dropout(0.15), nn.Linear(32, 1))).to(device)
        target = torch.as_tensor(labels[:, None], dtype=torch.float32)
    optimizer = torch.optim.AdamW([*encoder.parameters(), *head.parameters()],
                                  lr=0.0005, weight_decay=0.001)
    loader = torch.utils.data.DataLoader(torch.utils.data.TensorDataset(train, target, weights),
                                        batch_size=256 if device.type == 'cuda' else 128, shuffle=True,
                                        generator=torch.Generator().manual_seed(seed))
    for _ in range(epochs):
        for batch, expected, batch_weights in loader:
            batch, expected, batch_weights = batch.to(device), expected.to(device), batch_weights.to(device)
            optimizer.zero_grad()
            if name == 'ae':
                # Mask the same times in every view. The target is the original noisy shape.
                mask = torch.rand_like(batch[:, :1]) < 0.2
                encoded = encoder(batch.masked_fill(mask, 0))
                reconstruction = F.interpolate(head(encoded), size=batch.shape[-1],
                                               mode='linear', align_corners=False)
                error = F.smooth_l1_loss(reconstruction, expected, reduction='none')
                loss = (error * mask).sum() / mask.sum().clamp_min(1)
            else:
                error = F.binary_cross_entropy_with_logits(head(encoder(batch)), expected, reduction='none')
                loss = (error[:, 0] * batch_weights).mean()
            loss.backward()
            optimizer.step()
    encoder.eval()
    head.eval()
    with torch.no_grad():
        if name == 'ae':
            def embeddings(values):
                return torch.cat([
                    F.adaptive_avg_pool1d(encoder(batch.to(device)), 6).flatten(1).cpu()
                    for batch in values.split(256)
                ]).numpy()

            return mixture_score(embeddings(train), embeddings(evaluate), seed, labels)
        return torch.cat([head(encoder(batch.to(device))).sigmoid().cpu()
                          for batch in evaluate.split(256)]).numpy().ravel()
