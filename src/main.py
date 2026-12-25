# Program utama klasifikasi rentang harga smartphone (KNN from scratch)
# Kelas SE-07-WRA01 - Ardhian Dwi Saputra & Fajar Budiawan

import os
import time

from preprocessing import (
    load_csv,
    detect_zero_anomalies,
    fit_zero_imputation,
    transform_zero_imputation,
    stratified_train_test_split,
    compute_pearson_correlations,
    select_features_by_indices,
    fit_minmax_scaler,
    transform_minmax_scaler,
    fit_zscore_scaler,
    transform_zscore_scaler,
)

PRICE_LABELS = {
    0: "0 (Low)",
    1: "1 (Medium)",
    2: "2 (High)",
    3: "3 (V.High)",
}


def main():
    start_time = time.time()

    base_dir = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    train_path = os.path.join(base_dir, "data", "train.csv")
    test_path = os.path.join(base_dir, "data", "test.csv")

    # 1. Load dan cek kondisi awal dataset
    print("\n--- 1. Eksplorasi Awal Dataset (train.csv) ---")
    feature_names, X_raw, y_raw, stats = load_csv(train_path, has_target=True)
    anomalies = detect_zero_anomalies(X_raw, feature_names)

    print(f"Jumlah data      : {stats['total_rows']} baris, {stats['total_features']} fitur")
    print(f"Missing values   : {stats['missing_values']}")
    print(f"Baris duplikat   : {stats['duplicate_rows']}")
    print(f"Distribusi kelas : {stats['class_distribution']}")
    print(f"Anomali nilai 0  : px_height={anomalies.get('px_height', 0)}, sc_w={anomalies.get('sc_w', 0)}")

    # 2. Split data 80% train dan 20% test secara stratified
    print("\n--- 2. Preprocessing Data ---")
    X_train_raw, X_test_raw, y_train, y_test = stratified_train_test_split(
        X_raw, y_raw, test_ratio=0.2, seed=42
    )
    print(f"Split data       : Train = {len(X_train_raw)}, Test = {len(X_test_raw)}")

    # Imputasi nilai 0 di px_height dan sc_w pakai median data train
    medians = fit_zero_imputation(X_train_raw, feature_names)
    X_train_clean = transform_zero_imputation(X_train_raw, medians)
    X_test_clean = transform_zero_imputation(X_test_raw, medians)

    for idx, med in medians.items():
        print(f"Median imputasi {feature_names[idx]}: {med:.2f}")

    # Hitung korelasi Pearson dan pilih fitur dengan |r| >= 0.10
    correlations = compute_pearson_correlations(X_train_clean, y_train, feature_names)
    print("\nTop 8 Korelasi Fitur terhadap price_range:")
    corr_threshold = 0.10
    selected_indices = []
    selected_names = []
    selected_weights = []

    for rank, (fname, fidx, r_val) in enumerate(correlations, start=1):
        is_selected = abs(r_val) >= corr_threshold
        if is_selected:
            selected_indices.append(fidx)
            selected_names.append(fname)
            selected_weights.append(abs(r_val))
        if rank <= 8:
            ket = "Dipilih" if is_selected else "-"
            print(f"  {rank}. {fname:<15s} r = {r_val:+.4f}  ({ket})")

    print(f"\nFitur terpilih   : {selected_names}")

    # Scaling data (Min-Max dan Z-Score)
    scaler_all_mm = fit_minmax_scaler(X_train_clean)
    X_train_all_mm = transform_minmax_scaler(X_train_clean, scaler_all_mm)
    X_test_all_mm = transform_minmax_scaler(X_test_clean, scaler_all_mm)

    X_train_sel = select_features_by_indices(X_train_clean, selected_indices)
    X_test_sel = select_features_by_indices(X_test_clean, selected_indices)

    scaler_sel_mm = fit_minmax_scaler(X_train_sel)
    X_train_sel_mm = transform_minmax_scaler(X_train_sel, scaler_sel_mm)
    X_test_sel_mm = transform_minmax_scaler(X_test_sel, scaler_sel_mm)

    scaler_sel_zs = fit_zscore_scaler(X_train_sel)
    X_train_sel_zs = transform_zscore_scaler(X_train_sel, scaler_sel_zs)
    X_test_sel_zs = transform_zscore_scaler(X_test_sel, scaler_sel_zs)

    # Tampilkan contoh 3 baris hasil normalisasi Min-Max
    print("\nContoh 3 data latih setelah seleksi fitur + Min-Max:")
    for i in range(3):
        vals = [round(v, 4) for v in X_train_sel_mm[i]]
        print(f"  Baris {i + 1}: {vals} -> {PRICE_LABELS[y_train[i]]}")

    if os.path.exists(test_path):
        _, X_unlabeled_raw, _, test_stats = load_csv(test_path, has_target=False)
        print(f"\ntest.csv terbaca : {test_stats['total_rows']} baris")

    # 3. Pemodelan KNN & Evaluasi (bagian Fajar: panggil knn.py & evaluation.py di sini)

    print(f"\nSelesai dalam {time.time() - start_time:.2f} detik.")


if __name__ == "__main__":
    main()
