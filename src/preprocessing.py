# Modul preprocessing data (pure Python, tanpa library ML)
# PIC: Ardhian Dwi Saputra (2311104040)

import csv
import math
import random


# baca file csv dan pisahkan kolom fitur (X) sama target (y)
def load_csv(filepath, has_target=True, target_col="price_range"):
    feature_names = []
    X = []
    y = [] if has_target else None
    missing_count = 0
    seen_rows = set()
    duplicate_count = 0

    with open(filepath, mode="r", encoding="utf-8", newline="") as file:
        reader = csv.DictReader(file)
        all_columns = reader.fieldnames

        # ambil kolom fitur aja, skip kolom target dan kolom 'id' di test.csv
        feature_names = [
            col for col in all_columns
            if col != target_col and col.lower() != "id"
        ]

        for row in reader:
            row_values = []
            row_has_missing = False

            # cek tiap kolom ada yang kosong/nan atau nggak
            for col in feature_names:
                raw_val = row[col].strip()
                if raw_val == "" or raw_val.lower() == "nan":
                    missing_count += 1
                    row_has_missing = True
                    row_values.append(None)
                else:
                    row_values.append(float(raw_val))

            # cek baris duplikat
            row_tuple = tuple(row_values)
            if row_tuple in seen_rows:
                duplicate_count += 1
            else:
                seen_rows.add(row_tuple)

            # simpan baris yang lengkap
            if not row_has_missing:
                X.append(row_values)
                if has_target:
                    y.append(int(float(row[target_col].strip())))

    # hitung jumlah data per kelas target
    class_distribution = {}
    if has_target and y is not None:
        for label in y:
            class_distribution[label] = class_distribution.get(label, 0) + 1

    stats = {
        "total_rows": len(X),
        "total_features": len(feature_names),
        "missing_values": missing_count,
        "duplicate_rows": duplicate_count,
        "class_distribution": dict(sorted(class_distribution.items())),
    }
    return feature_names, X, y, stats


# cek nilai 0 yang tidak masuk akal di px_height dan sc_w
def detect_zero_anomalies(X, feature_names, anomaly_cols=("px_height", "sc_w")):
    counts = {}
    for col in anomaly_cols:
        if col in feature_names:
            idx = feature_names.index(col)
            counts[col] = sum(1 for row in X if row[idx] == 0.0)
    return counts


# hitung median secara manual
def _compute_median(values):
    sorted_vals = sorted(values)
    n = len(sorted_vals)
    if n == 0:
        return 0.0
    mid = n // 2
    if n % 2 == 1:
        return sorted_vals[mid]
    return (sorted_vals[mid - 1] + sorted_vals[mid]) / 2.0


# cari median dari data train (nilai > 0) buat ganti nilai anomali 0
def fit_zero_imputation(X_train, feature_names, anomaly_cols=("px_height", "sc_w")):
    medians = {}
    for col in anomaly_cols:
        if col in feature_names:
            idx = feature_names.index(col)
            non_zero_vals = [row[idx] for row in X_train if row[idx] > 0.0]
            medians[idx] = _compute_median(non_zero_vals)
    return medians


# ganti nilai 0 dengan median yang udah dihitung dari data train
def transform_zero_imputation(X, medians):
    X_clean = []
    for row in X:
        new_row = list(row)
        for idx, med_val in medians.items():
            if new_row[idx] == 0.0:
                new_row[idx] = med_val
        X_clean.append(new_row)
    return X_clean


# bagi data jadi train dan test secara stratified biar proporsi kelas tetap seimbang
def stratified_train_test_split(X, y, test_ratio=0.2, seed=42):
    rng = random.Random(seed)

    # kelompokkan indeks berdasarkan kelasnya
    indices_by_class = {}
    for idx, label in enumerate(y):
        indices_by_class.setdefault(label, []).append(idx)

    train_indices = []
    test_indices = []

    # acak tiap kelas lalu ambil sesuai rasio test
    for label in sorted(indices_by_class.keys()):
        class_indices = indices_by_class[label]
        rng.shuffle(class_indices)

        n_test = int(round(len(class_indices) * test_ratio))
        test_indices.extend(class_indices[:n_test])
        train_indices.extend(class_indices[n_test:])

    rng.shuffle(train_indices)
    rng.shuffle(test_indices)

    X_train = [X[i] for i in train_indices]
    y_train = [y[i] for i in train_indices]
    X_test = [X[i] for i in test_indices]
    y_test = [y[i] for i in test_indices]

    return X_train, X_test, y_train, y_test


# hitung korelasi Pearson tiap fitur terhadap price_range
def compute_pearson_correlations(X_train, y_train, feature_names):
    n = len(y_train)
    mean_y = sum(y_train) / n
    sum_sq_y = sum((yi - mean_y) ** 2 for yi in y_train)

    correlations = []
    for idx, name in enumerate(feature_names):
        col_vals = [row[idx] for row in X_train]
        mean_x = sum(col_vals) / n

        numerator = sum(
            (xi - mean_x) * (yi - mean_y)
            for xi, yi in zip(col_vals, y_train)
        )
        sum_sq_x = sum((xi - mean_x) ** 2 for xi in col_vals)
        denominator = math.sqrt(sum_sq_x * sum_sq_y)

        r = numerator / denominator if denominator != 0 else 0.0
        correlations.append((name, idx, r))

    # urutkan dari korelasi paling kuat
    correlations.sort(key=lambda item: abs(item[2]), reverse=True)
    return correlations


# ambil kolom fitur tertentu aja sesuai indeks yang dipilih
def select_features_by_indices(X, selected_indices):
    return [[row[i] for i in selected_indices] for row in X]


# hitung nilai min dan max tiap fitur dari data train untuk Min-Max scaling
def fit_minmax_scaler(X_train):
    n_features = len(X_train[0])
    min_vals = []
    max_vals = []

    for j in range(n_features):
        col_vals = [row[j] for row in X_train]
        min_vals.append(min(col_vals))
        max_vals.append(max(col_vals))

    return {"min": min_vals, "max": max_vals}


# ubah skala fitur ke rentang [0, 1] dengan rumus (x - min) / (max - min)
def transform_minmax_scaler(X, scaler_params):
    min_vals = scaler_params["min"]
    max_vals = scaler_params["max"]
    X_scaled = []

    for row in X:
        scaled_row = []
        for j, val in enumerate(row):
            denom = max_vals[j] - min_vals[j]
            if denom == 0:
                scaled_row.append(0.0)
            else:
                scaled_row.append((val - min_vals[j]) / denom)
        X_scaled.append(scaled_row)

    return X_scaled


# hitung mean dan standar deviasi tiap fitur dari data train untuk Z-Score
def fit_zscore_scaler(X_train):
    n_samples = len(X_train)
    n_features = len(X_train[0])
    means = []
    stds = []

    for j in range(n_features):
        col_vals = [row[j] for row in X_train]
        mean_j = sum(col_vals) / n_samples
        variance_j = sum((v - mean_j) ** 2 for v in col_vals) / n_samples
        std_j = math.sqrt(variance_j)
        means.append(mean_j)
        stds.append(std_j)

    return {"mean": means, "std": stds}


# standardisasi fitur dengan rumus (x - mean) / std
def transform_zscore_scaler(X, scaler_params):
    means = scaler_params["mean"]
    stds = scaler_params["std"]
    X_scaled = []

    for row in X:
        scaled_row = []
        for j, val in enumerate(row):
            if stds[j] == 0:
                scaled_row.append(0.0)
            else:
                scaled_row.append((val - means[j]) / stds[j])
        X_scaled.append(scaled_row)

    return X_scaled
