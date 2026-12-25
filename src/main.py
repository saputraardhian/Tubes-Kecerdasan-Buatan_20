# Program utama klasifikasi rentang harga smartphone (KNN from scratch)
# Kelas SE-07-WRA01 - Ardhian Dwi Saputra & Fajar Budiawan

import csv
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
from knn import KNearestNeighbors
from evaluation import (
    accuracy_score,
    classification_metrics,
    stratified_kfold_indices,
    format_confusion_matrix,
)

PRICE_LABELS = {
    0: "0 (Low)",
    1: "1 (Medium)",
    2: "2 (High)",
    3: "3 (V.High)",
}


# cari kombinasi parameter terbaik memakai stratified 5-fold CV pada data latih
def tune_knn_with_cv(X_train_sel, y_train, selected_weights, n_splits=5, seed=42):
    folds = stratified_kfold_indices(y_train, n_splits=n_splits, seed=seed)
    k_values = list(range(1, 22, 2))
    metrics = ["euclidean", "manhattan"]
    voting_modes = [False, True]
    scalers = ["Min-Max", "Z-Score"]
    weight_options = [
        ("None", None),
        ("Korelasi |r|", selected_weights),
    ]

    # siapkan penampung akurasi tiap fold untuk seluruh kombinasi parameter
    fold_scores = {}
    for scaler_name in scalers:
        for fw_name, _ in weight_options:
            for metric in metrics:
                for k in k_values:
                    for weighted in voting_modes:
                        fold_scores[(scaler_name, fw_name, metric, k, weighted)] = []

    # evaluasi tiap fold secara terpisah agar tidak terjadi kebocoran data validasi
    for train_idx, val_idx in folds:
        X_fold_train_raw = [X_train_sel[i] for i in train_idx]
        y_fold_train = [y_train[i] for i in train_idx]
        X_fold_val_raw = [X_train_sel[i] for i in val_idx]
        y_fold_val = [y_train[i] for i in val_idx]

        # fit scaler hanya dari bagian latih fold ini
        mm_params = fit_minmax_scaler(X_fold_train_raw)
        zs_params = fit_zscore_scaler(X_fold_train_raw)
        scaled_datasets = {
            "Min-Max": (
                transform_minmax_scaler(X_fold_train_raw, mm_params),
                transform_minmax_scaler(X_fold_val_raw, mm_params),
            ),
            "Z-Score": (
                transform_zscore_scaler(X_fold_train_raw, zs_params),
                transform_zscore_scaler(X_fold_val_raw, zs_params),
            ),
        }

        n_val = len(y_fold_val)
        for scaler_name in scalers:
            X_f_train, X_f_val = scaled_datasets[scaler_name]
            for fw_name, fw_vals in weight_options:
                for metric in metrics:
                    # cari 21 tetangga terdekat sekali saja per data validasi
                    knn_helper = KNearestNeighbors(
                        k=21,
                        metric=metric,
                        feature_weights=fw_vals,
                    )
                    knn_helper.fit(X_f_train, y_fold_train)

                    correct_counts = {
                        (k, weighted): 0
                        for k in k_values
                        for weighted in voting_modes
                    }

                    # pakai ulang 21 tetangga untuk semua K ganjil dan kedua mode voting
                    for val_sample, y_true_val in zip(X_f_val, y_fold_val):
                        neighbors_21 = knn_helper.get_neighbors(val_sample, k=21)
                        for k in k_values:
                            top_k = neighbors_21[:k]
                            for weighted in voting_modes:
                                pred = knn_helper.vote(top_k, weighted=weighted)
                                if pred == y_true_val:
                                    correct_counts[(k, weighted)] += 1

                    # simpan akurasi fold untuk tiap kombinasi K dan mode voting
                    for k in k_values:
                        for weighted in voting_modes:
                            key = (scaler_name, fw_name, metric, k, weighted)
                            fold_scores[key].append(correct_counts[(k, weighted)] / n_val)

    # hitung rata-rata akurasi CV tiap konfigurasi lalu urutkan dari yang tertinggi
    results = []
    for (scaler_name, fw_name, metric, k, weighted), accs in fold_scores.items():
        results.append({
            "scaler": scaler_name,
            "fw_name": fw_name,
            "feature_weights": selected_weights if fw_name != "None" else None,
            "metric": metric,
            "k": k,
            "weighted": weighted,
            "mean_acc": sum(accs) / len(accs),
        })

    results.sort(key=lambda item: (-item["mean_acc"], item["k"], item["weighted"]))
    return results


# tampilkan tabel 5 konfigurasi parameter terbaik hasil cross-validation
def print_top_cv_results(cv_results, top_n=5):
    print(f"\nTop {top_n} Konfigurasi Terbaik (Stratified 5-Fold CV):")
    header = "Rank | Normalisasi | Metrik    |  K | Voting   | Bobot Fitur  | Akurasi CV"
    print(header)
    print("-----+-------------+-----------+----+----------+--------------+-----------")
    for rank, cfg in enumerate(cv_results[:top_n], start=1):
        voting_str = "Weighted" if cfg["weighted"] else "Standard"
        print(
            f"{rank:>4} | {cfg['scaler']:<11} | {cfg['metric']:<9} | "
            f"{cfg['k']:>2} | {voting_str:<8} | {cfg['fw_name']:<12} | "
            f"{cfg['mean_acc'] * 100:>9.2f}%"
        )


# tampilkan tabel precision, recall, F1-score, support per kelas dan macro average
def print_classification_report(metrics_dict, classes=(0, 1, 2, 3)):
    print("\nLaporan Metrik Klasifikasi (Data Uji):")
    print("Kelas      | Precision | Recall | F1-Score | Support")
    print("-----------+-----------+--------+----------+--------")
    per_class = metrics_dict["per_class"]
    for cls in classes:
        row = per_class[cls]
        print(
            f"{PRICE_LABELS[cls]:<10} | {row['precision']:>9.4f} | "
            f"{row['recall']:>6.4f} | {row['f1_score']:>8.4f} | {row['support']:>7}"
        )
    print("-----------+-----------+--------+----------+--------")
    macro = metrics_dict["macro_avg"]
    print(
        f"{'Macro Avg':<10} | {macro['precision']:>9.4f} | "
        f"{macro['recall']:>6.4f} | {macro['f1_score']:>8.4f} | {macro['support']:>7}"
    )


# ambil kolom id dari test.csv sesuai urutan baris valid pada load_csv
def load_test_ids(filepath):
    test_ids = []
    with open(filepath, mode="r", encoding="utf-8", newline="") as file:
        reader = csv.DictReader(file)
        feature_cols = [col for col in reader.fieldnames if col.lower() != "id"]
        for row in reader:
            has_missing = any(
                row[col].strip() == "" or row[col].lower() == "nan"
                for col in feature_cols
            )
            if not has_missing:
                test_ids.append(row["id"].strip())
    return test_ids


# simpan hasil prediksi test.csv ke file csv dengan kolom id dan price_range
def save_test_predictions(output_path, test_ids, predictions):
    os.makedirs(os.path.dirname(output_path), exist_ok=True)
    with open(output_path, mode="w", encoding="utf-8", newline="") as file:
        writer = csv.writer(file)
        writer.writerow(["id", "price_range"])
        for row_id, pred_label in zip(test_ids, predictions):
            writer.writerow([row_id, pred_label])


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

    # 3. Pemodelan KNN & Evaluasi
    print("\n--- 3. Pemodelan KNN & Evaluasi ---")
    print("Menjalankan Stratified 5-Fold CV pada data latih (1600 baris)...")
    cv_results = tune_knn_with_cv(
        X_train_sel,
        y_train,
        selected_weights,
        n_splits=5,
        seed=42,
    )
    print_top_cv_results(cv_results, top_n=5)

    # uji baseline KNN (K=5, euclidean, standard, semua fitur, Min-Max)
    baseline_model = KNearestNeighbors(
        k=5,
        metric="euclidean",
        weighted=False,
        feature_weights=None,
    )
    baseline_model.fit(X_train_all_mm, y_train)
    y_pred_baseline = baseline_model.predict(X_test_all_mm)
    baseline_acc = accuracy_score(y_test, y_pred_baseline)

    # latih model terbaik pada seluruh data latih lalu uji satu kali pada data uji
    best_cfg = cv_results[0]
    if best_cfg["scaler"] == "Min-Max":
        X_train_best = X_train_sel_mm
        X_test_best = X_test_sel_mm
        best_scaler_params = scaler_sel_mm
        best_scaler_fn = transform_minmax_scaler
    else:
        X_train_best = X_train_sel_zs
        X_test_best = X_test_sel_zs
        best_scaler_params = scaler_sel_zs
        best_scaler_fn = transform_zscore_scaler

    best_model = KNearestNeighbors(
        k=best_cfg["k"],
        metric=best_cfg["metric"],
        weighted=best_cfg["weighted"],
        feature_weights=best_cfg["feature_weights"],
    )
    best_model.fit(X_train_best, y_train)
    y_pred_test = best_model.predict(X_test_best)
    test_metrics = classification_metrics(y_test, y_pred_test, classes=(0, 1, 2, 3))

    voting_label = "Weighted" if best_cfg["weighted"] else "Standard"
    print("\nParameter Model Terbaik:")
    print(f"  K            : {best_cfg['k']}")
    print(f"  Metrik Jarak : {best_cfg['metric']}")
    print(f"  Voting       : {voting_label}")
    print(f"  Normalisasi  : {best_cfg['scaler']}")
    print(f"  Bobot Fitur  : {best_cfg['fw_name']}")
    print(f"  Akurasi CV   : {best_cfg['mean_acc']:.4f} ({best_cfg['mean_acc'] * 100:.2f}%)")

    print("\nPerbandingan Akurasi pada Data Uji (400 baris):")
    print(
        f"  Baseline (K=5, euclidean, standard, semua fitur, Min-Max) : "
        f"{baseline_acc:.4f} ({baseline_acc * 100:.2f}%)"
    )
    print(
        f"  Model Terbaik                                             : "
        f"{test_metrics['accuracy']:.4f} ({test_metrics['accuracy'] * 100:.2f}%)"
    )

    # tampilkan confusion matrix dan tabel precision/recall/F1/support
    class_label_names = [PRICE_LABELS[c] for c in (0, 1, 2, 3)]
    print("\nConfusion Matrix (Data Uji):")
    print(format_confusion_matrix(test_metrics["confusion_matrix"], class_label_names))
    print_classification_report(test_metrics, classes=(0, 1, 2, 3))

    # prediksi test.csv memakai median, fitur, dan scaler dari data latih
    if os.path.exists(test_path):
        print("\n--- 4. Prediksi Data test.csv ---")
        test_ids = load_test_ids(test_path)
        X_unlabeled_clean = transform_zero_imputation(X_unlabeled_raw, medians)
        X_unlabeled_sel = select_features_by_indices(X_unlabeled_clean, selected_indices)
        X_unlabeled_scaled = best_scaler_fn(X_unlabeled_sel, best_scaler_params)

        unlabeled_preds = best_model.predict(X_unlabeled_scaled)
        output_path = os.path.join(base_dir, "output", "prediksi_test.csv")
        save_test_predictions(output_path, test_ids, unlabeled_preds)

        print(f"Hasil prediksi disimpan ke : {output_path}")
        print(f"Total data diprediksi      : {len(unlabeled_preds)} baris")
        print("5 Contoh Hasil Prediksi Pertama:")
        for i in range(min(5, len(unlabeled_preds))):
            print(f"  id = {test_ids[i]:<4} -> price_range = {PRICE_LABELS[unlabeled_preds[i]]}")

    print(f"\nSelesai dalam {time.time() - start_time:.2f} detik.")


if __name__ == "__main__":
    main()
