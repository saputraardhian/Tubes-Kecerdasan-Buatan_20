# Modul evaluasi model klasifikasi multi-kelas (pure Python, tanpa library ML)
# Kelas: SE-07-WRA01
# PIC: Fajar Budiawan (2311104039)

import random


# hitung akurasi = jumlah prediksi benar dibagi total sampel
def accuracy_score(y_true, y_pred):
    if len(y_true) != len(y_pred):
        raise ValueError("Panjang y_true dan y_pred harus sama.")
    if len(y_true) == 0:
        return 0.0

    correct = sum(1 for yt, yp in zip(y_true, y_pred) if yt == yp)
    return correct / len(y_true)


# bangun confusion matrix (baris = label aktual, kolom = label prediksi)
def confusion_matrix(y_true, y_pred, classes=(0, 1, 2, 3)):
    if len(y_true) != len(y_pred):
        raise ValueError("Panjang y_true dan y_pred harus sama.")

    n_classes = len(classes)
    class_to_idx = {cls: idx for idx, cls in enumerate(classes)}
    matrix = [[0 for _ in range(n_classes)] for _ in range(n_classes)]

    # isi sel matriks sesuai pasangan label aktual dan prediksi
    for yt, yp in zip(y_true, y_pred):
        if yt in class_to_idx and yp in class_to_idx:
            row_idx = class_to_idx[yt]
            col_idx = class_to_idx[yp]
            matrix[row_idx][col_idx] += 1

    return matrix


# hitung accuracy, confusion matrix, precision/recall/F1/support per kelas, dan macro average
def classification_metrics(y_true, y_pred, classes=(0, 1, 2, 3)):
    acc = accuracy_score(y_true, y_pred)
    cm = confusion_matrix(y_true, y_pred, classes=classes)
    n_classes = len(classes)

    per_class = {}
    total_precision = 0.0
    total_recall = 0.0
    total_f1 = 0.0
    total_support = 0

    for idx, cls in enumerate(classes):
        tp = cm[idx][idx]
        fp = sum(cm[r][idx] for r in range(n_classes) if r != idx)
        fn = sum(cm[idx][c] for c in range(n_classes) if c != idx)
        support = tp + fn

        # tangani pembagian dengan nol agar tidak error
        precision = tp / (tp + fp) if (tp + fp) > 0 else 0.0
        recall = tp / (tp + fn) if (tp + fn) > 0 else 0.0
        f1_score = (2.0 * precision * recall) / (precision + recall) if (precision + recall) > 0 else 0.0

        per_class[cls] = {
            "precision": precision,
            "recall": recall,
            "f1_score": f1_score,
            "support": support,
        }

        total_precision += precision
        total_recall += recall
        total_f1 += f1_score
        total_support += support

    # hitung rata-rata makro dari seluruh kelas
    if n_classes > 0:
        macro_avg = {
            "precision": total_precision / n_classes,
            "recall": total_recall / n_classes,
            "f1_score": total_f1 / n_classes,
            "support": total_support,
        }
    else:
        macro_avg = {
            "precision": 0.0,
            "recall": 0.0,
            "f1_score": 0.0,
            "support": 0,
        }

    return {
        "accuracy": acc,
        "confusion_matrix": cm,
        "per_class": per_class,
        "macro_avg": macro_avg,
    }


# bagi indeks data ke n_splits fold secara stratified agar proporsi kelas seimbang
def stratified_kfold_indices(y, n_splits=5, seed=42):
    if isinstance(n_splits, bool) or not isinstance(n_splits, int) or n_splits < 2:
        raise ValueError("n_splits harus berupa bilangan bulat >= 2.")
    if n_splits > len(y):
        raise ValueError("n_splits tidak boleh melebihi jumlah data.")

    rng = random.Random(seed)

    # kelompokkan indeks berdasarkan label kelasnya
    indices_by_class = {}
    for idx, label in enumerate(y):
        indices_by_class.setdefault(label, []).append(idx)

    # acak tiap kelas lalu sebar merata ke semua fold secara bergantian
    fold_val_buckets = [[] for _ in range(n_splits)]
    for label in sorted(indices_by_class.keys()):
        class_indices = indices_by_class[label]
        rng.shuffle(class_indices)
        for pos, data_idx in enumerate(class_indices):
            fold_val_buckets[pos % n_splits].append(data_idx)

    # bentuk pasangan (train_indices, val_indices) untuk setiap fold
    folds = []
    for val_fold in range(n_splits):
        val_indices = list(fold_val_buckets[val_fold])
        train_indices = []
        for other_fold in range(n_splits):
            if other_fold != val_fold:
                train_indices.extend(fold_val_buckets[other_fold])

        rng.shuffle(train_indices)
        rng.shuffle(val_indices)
        folds.append((train_indices, val_indices))

    return folds


# format confusion matrix menjadi string tabel yang rapi untuk terminal
def format_confusion_matrix(cm, class_labels):
    if len(cm) != len(class_labels):
        raise ValueError("Ukuran confusion matrix harus sama dengan jumlah label kelas.")
    if not cm:
        return ""

    labels_str = [str(label) for label in class_labels]
    corner_title = "Aktual \\ Prediksi"

    # tentukan lebar tiap kolom berdasarkan label dan nilai terpanjang
    row_label_width = max(len(corner_title), max(len(lbl) for lbl in labels_str))
    col_widths = []
    for col_idx, lbl in enumerate(labels_str):
        max_val_width = max(len(str(row[col_idx])) for row in cm)
        col_widths.append(max(len(lbl), max_val_width))

    # buat header dan garis pembatas
    header_cells = [f"{corner_title:<{row_label_width}}"]
    sep_cells = ["-" * row_label_width]
    for lbl, width in zip(labels_str, col_widths):
        header_cells.append(f"{lbl:>{width}}")
        sep_cells.append("-" * width)

    lines = [
        " | ".join(header_cells),
        "-+-".join(sep_cells),
    ]

    # isi tiap baris matriks
    for lbl, row in zip(labels_str, cm):
        row_cells = [f"{lbl:<{row_label_width}}"]
        for val, width in zip(row, col_widths):
            row_cells.append(f"{val:>{width}}")
        lines.append(" | ".join(row_cells))

    return "\n".join(lines)
