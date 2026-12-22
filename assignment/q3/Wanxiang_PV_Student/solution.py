"""History-calibrated clearness scaling for next-day PV power prediction.

The method has three steps:
1. A deterministic, normalized seasonal clear-sky shape
   cs(doy) = 1 + 0.03 sin(w) - 0.30 cos(w)  (w = 2*pi*doy/365)
   normalizes both observed and forecast daily irradiation into clearness
   indices k and kn.  Its overall scale cancels in the clearness ratio, so
   only the seasonal shape matters; being fixed it cannot extrapolate badly
   when the training window is shorter than a whole year.
2. Per site, a ridge model predicts tomorrow's clearness residual (k - kn)
   from the forecast clearness kn and multi-scale exponentially weighted
   moving averages of the last seven days' observed clearness.  The EWMA
   features act as a state-persistence proxy for the unknown daily weather
   regime.
3. The baseline power prediction is rescaled by the predicted clearness
   ratio, with a shrinkage factor beta = 0.75, and clipped to [0, capacity].

Only numpy and pandas are required.  All statistics are fitted inside
fit(train); predict() uses only the fitted model, the 7-day history and the
forecast-day NWP columns.
"""
import numpy as np
import pandas as pd

SPANS = (2, 3, 5, 7)
FEATURES = ['kn'] + [f'k_ewm{span}' for span in SPANS]
LAM = 10.0
BETA = 0.75
MIN_CS = 1e-3


def _doy(dates):
    """Day-of-year index starting at 0 (consistent with the 2025 training data)."""
    return dates.dt.dayofyear.to_numpy() - 1


def _envelope(doy):
    """Fixed normalized seasonal clear-sky shape (scale is irrelevant)."""
    w = 2.0 * np.pi * np.asarray(doy, dtype=float) / 365.0
    return np.maximum(1.0 + 0.03 * np.sin(w) - 0.30 * np.cos(w), MIN_CS)


def _ewma_weights(span):
    alpha = 2.0 / (span + 1.0)
    w = np.array([alpha * (1.0 - alpha) ** j for j in range(7)], dtype=float)
    return w / w.sum()


def _daily_table(df):
    """Aggregate 15-minute records to site-days (only columns needed here)."""
    d = df[['site', 'time', 'nwp_ghi', 'lmd_ghi']].copy()
    d['time'] = pd.to_datetime(d['time'])
    d['date'] = d['time'].dt.normalize()
    g = d.groupby(['site', 'date'], sort=True)
    out = g.agg(
        nsum=('nwp_ghi', lambda x: float(np.sum(x)) / 1000.0),
        lsum=('lmd_ghi', lambda x: float(np.sum(x)) / 1000.0),
    ).reset_index()
    out['doy'] = _doy(out['date'])
    return out.sort_values(['site', 'date']).reset_index(drop=True)


def _add_history_features(D, spans=SPANS):
    """Add k, kn, residual and truncated multi-scale EWMAs of past k."""
    D = D.copy()
    D['cs'] = _envelope(D['doy'].to_numpy())
    D['k'] = D['lsum'] / D['cs']
    D['kn'] = D['nsum'] / D['cs']
    D['ek'] = D['k'] - D['kn']

    for span in spans:
        w = _ewma_weights(span)  # w[0] applies to yesterday
        vals = np.full(len(D), np.nan)
        for site, idx in D.groupby('site').groups.items():
            idx = np.asarray(idx)
            k = D.loc[idx, 'k'].to_numpy()
            for t in range(7, len(idx)):
                vals[idx[t]] = float(w @ k[t - 7:t][::-1])
        D[f'k_ewm{span}'] = vals
    return D


def _ridge_fit(X, y, lam=LAM):
    mu = X.mean(axis=0)
    sd = X.std(axis=0) + 1e-12
    Z = (X - mu) / sd
    Z = np.column_stack([np.ones(len(Z)), Z])
    A = Z.T @ Z + lam * np.eye(Z.shape[1])
    A[0, 0] -= lam  # intercept is not penalized
    c = np.linalg.solve(A, Z.T @ y)
    return mu, sd, c


def _ridge_predict(model, X):
    mu, sd, c = model
    return c[0] + ((X - mu) / sd) @ c[1:]


def fit(train):
    train = train.copy()
    train['time'] = pd.to_datetime(train['time'])
    D = _daily_table(train)

    # 1) Clearness indices and history features under the fixed seasonal shape.
    D = _add_history_features(D)
    feats = list(FEATURES)
    ridge = {}
    for site, d in D.groupby('site'):
        d = d.dropna(subset=feats + ['ek'])
        ridge[site] = _ridge_fit(d[feats].to_numpy(), d['ek'].to_numpy(), LAM)

    # 3) Original no-history baseline power coefficient (ridge x @ y / (x @ x + 1)).
    power = {}
    for site, d in train.groupby('site'):
        x = d['nwp_ghi'].to_numpy(dtype=float) / 1000.0
        y = (d['power_mw'] / d['capacity_mw']).to_numpy(dtype=float)
        power[site] = float(x @ y) / (float(x @ x) + 1.0)

    return {'ridge': ridge, 'power': power, 'feats': feats}


def predict(models, history, forecast):
    site = forecast['site'].iloc[0]
    cap = forecast['capacity_mw'].to_numpy(dtype=float)
    feats = models['feats']

    # Historical observed clearness for the last seven days (chronological order).
    h = history[['time', 'lmd_ghi']].copy()
    h['time'] = pd.to_datetime(h['time'])
    h['date'] = h['time'].dt.normalize()
    daily = h.groupby('date', sort=True)['lmd_ghi'].sum().to_numpy(dtype=float) / 1000.0
    hist_dates = h.groupby('date', sort=True).size().index
    if len(daily) == 0:
        k_hist = np.zeros(7, dtype=float)
    else:
        hist_dates = hist_dates[-7:]
        daily = daily[-7:]
        cs_hist = _envelope(_doy(pd.Series(pd.DatetimeIndex(hist_dates))))
        k_hist = daily / cs_hist

    # Forecast-day clearness index kn.
    f_time = pd.to_datetime(forecast['time'])
    day = f_time.iloc[0].normalize()
    doy = np.array([day.dayofyear - 1])
    cs_day = float(_envelope(doy)[0])
    nsum = float(forecast['nwp_ghi'].sum()) / 1000.0
    kn = max(nsum / cs_day, 1e-6)

    # Build the same EWMA features used in training from the available history.
    row = {'kn': kn}
    padded = np.concatenate([np.full(max(0, 7 - len(k_hist)), k_hist[0] if len(k_hist) else 0.0), k_hist])
    past7 = padded[-7:][::-1]  # most recent first
    for span in SPANS:
        w = _ewma_weights(span)
        row[f'k_ewm{span}'] = float(w @ past7)

    X = np.array([[row[f] for f in feats]], dtype=float)
    ek_hat = float(_ridge_predict(models['ridge'][site], X)[0])
    k_hat = kn + ek_hat

    # Baseline prediction rescaled by the predicted clearness ratio.
    p0 = np.clip(models['power'][site] * forecast['nwp_ghi'].to_numpy(dtype=float) / 1000.0, 0.0, 1.0) * cap
    ratio = np.clip(k_hat / kn, 0.2, 3.0)
    factor = np.clip(1.0 + BETA * (ratio - 1.0), 0.2, 2.0)
    pred = np.clip(p0 * factor, 0.0, cap)
    return np.asarray(pred, dtype=float).reshape(96)
