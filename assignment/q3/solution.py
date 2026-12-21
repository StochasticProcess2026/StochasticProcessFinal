"""第三题提交接口。短期辐照度状态校正 + 分站温度响应模型。

只需要本文件、NumPy、pandas 和 LightGBM。没有文件读取、在线更新或跨样本缓存。
"""
import lightgbm as lgb
import numpy as np

STEPS = 96
HISTORY = 7
SEED = 42


def daylight(ghi):
    """按每行正辐照的点数近似白昼长度，构造平滑的日内参照曲线。"""
    positive = ghi > 0
    length = np.maximum(positive.sum(axis=1, keepdims=True), 1)
    first = positive.argmax(axis=1)[:, None]
    phase = (np.arange(STEPS) - first + 0.5) / length
    arc = np.sin(np.pi * phase.clip(0, 1)) ** 1.2
    # 35 为分母下界，抑制日出、日落处的小分母。
    return np.maximum(17 * length * arc, 35.0)


def daily_stats(ghi):
    """日相对强度 K 与归一化二阶差分 R。返回两个 (天数, 1) 数组。"""
    total = ghi.sum(axis=1, keepdims=True)
    area = np.where(ghi > 0, daylight(ghi), 0).sum(axis=1, keepdims=True)
    rough = np.abs(np.diff(ghi, n=2, axis=1)).sum(axis=1, keepdims=True)
    return total / np.maximum(area, 1e-9), rough / np.maximum(total, 1e-9)


def features(ghi, temp, past, memory):
    """输入 n 天预报和 n+6 天实测历史。第 i 行只能取 past[i:i+7]。

    训练时预报从第八天开始，past 截止于倒数第二天。推理时 n=1。
    memory=0 不加历史，1 加昨天，7 额外加入过去七天的均值。
    """
    if memory not in (0, 1, 7) or len(past) != len(ghi) + HISTORY - 1:
        raise ValueError("Unexpected history length or memory setting")
    scale = daylight(ghi)
    k, r = daily_stats(ghi)
    ratio = ghi / scale
    fields = [
        ratio, k, r, np.diff(temp, n=2, axis=1).std(axis=1, keepdims=True),
        ghi.max(axis=1, keepdims=True) / scale.max(axis=1, keepdims=True),
        ratio - k,
    ]
    if memory:
        pk, pr = daily_stats(past)
        fields.extend([pr[HISTORY-1:], pk[HISTORY-1:]])
        if memory == 7:
            for signal in (pk, pr):
                windows = np.lib.stride_tricks.sliding_window_view(signal[:, 0], HISTORY)
                fields.append(windows.mean(axis=1, keepdims=True))
    return np.stack(np.broadcast_arrays(*fields), axis=-1), scale


def response(ghi, temp):
    """功率占容量比例的三个基函数，零辐照对应零功率。"""
    x = ghi / 1000.0
    return np.stack([x, x*x, x*(temp-20.0)/10.0], axis=-1)


def fit_model(train, memory):
    """同一套预处理与参数用于主方法和两组消融。"""
    inputs, targets, weights = [], [], []
    coeffs = {}
    for site, frame in train.groupby("site", sort=True):
        frame = frame.sort_values("time")
        if len(frame) % STEPS or len(frame) <= HISTORY * STEPS:
            raise ValueError("Training requires more than seven complete days per site")
        # 曲线响应按站拟合。这个回归只在 fit 内使用训练期实测值。
        y = (frame.power_mw / frame.capacity_mw).to_numpy()
        design = response(frame.lmd_ghi.to_numpy(), frame.lmd_temp.to_numpy())
        coeffs[site] = np.linalg.lstsq(design, y, rcond=None)[0]

        observed = frame.lmd_ghi.to_numpy().reshape(-1, STEPS)
        ghi = frame.nwp_ghi.to_numpy().reshape(-1, STEPS)[HISTORY:]
        temp = frame.nwp_temp.to_numpy().reshape(-1, STEPS)[HISTORY:]
        x, scale = features(ghi, temp, observed[:-1], memory)
        active = ghi > 0
        inputs.append(x[active])
        targets.append(((observed[HISTORY:] - ghi) / scale)[active])
        weights.append(scale[active] / 500.0)

    # 以参照辐照度加权，使相对残差的 L1 损失与绝对辐照误差成正比。
    dataset = lgb.Dataset(np.concatenate(inputs), label=np.concatenate(targets),
                          weight=np.concatenate(weights))
    params = dict(objective="regression_l1", num_leaves=7, min_data_in_leaf=310,
                  learning_rate=0.07, feature_fraction=0.85, lambda_l2=1.0,
                  verbosity=-1, num_threads=1, seed=SEED, deterministic=True,
                  force_col_wise=True)
    corrector = lgb.train(params, dataset, num_boost_round=100)
    return dict(memory=memory, coeffs=coeffs, corrector=corrector)


def fit(train):
    """评测入口。历史信息的范围在开发期确定，所有样本使用同一配置。"""
    return fit_model(train, memory=1)


def to_power(models, forecast, ghi):
    site = forecast.site.iloc[0]
    design = response(ghi, forecast.nwp_temp.to_numpy())
    fraction = design @ models["coeffs"][site]
    return np.clip(fraction, 0, 1) * forecast.capacity_mw.to_numpy()


def predict(models, history, forecast):
    """一次输出全天功率。内部按时间排序，返回顺序与传入的 forecast 一致。"""
    if len(history) != HISTORY * STEPS or len(forecast) != STEPS:
        raise ValueError("Expected 672 history rows and 96 forecast rows")
    order = np.argsort(forecast.time.to_numpy())
    fc = forecast.iloc[order]
    ghi = fc.nwp_ghi.to_numpy()[None, :]
    temp = fc.nwp_temp.to_numpy()[None, :]
    past = history.sort_values("time").lmd_ghi.to_numpy().reshape(HISTORY, STEPS)
    x, scale = features(ghi, temp, past, models["memory"])
    correction = models["corrector"].predict(x[0], num_threads=1)
    calibrated = np.where(ghi[0] > 0, np.maximum(ghi[0] + scale[0]*correction, 0), 0)
    pred = to_power(models, fc, calibrated)
    return pred[np.argsort(order)]
