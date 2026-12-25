"""
===============================================================================
MODUL EVALUASI MODEL KLASIFIKASI (FROM SCRATCH - PURE PYTHON)
===============================================================================
Judul Tubes : Klasifikasi Rentang Harga Smartphone Berdasarkan Spesifikasi
              Perangkat Keras Menggunakan Algoritma K-Nearest Neighbors
Kelas       : SE-07-WRA01
PIC Modul   : Fajar Budiawan (2311104039)

Petunjuk Pengerjaan (TODO - Bagian Fajar):
Implementasikan metrik evaluasi klasifikasi multi-kelas (4 kelas: 0, 1, 2, 3)
secara manual tanpa library scikit-learn.
===============================================================================
"""

import random


def accuracy_score(y_true, y_pred):
    """
    TODO (Fajar):
    Hitung akurasi = (jumlah prediksi benar) / (total sampel).
    """
    raise NotImplementedError("TODO (Fajar): Implementasikan accuracy_score()")


def confusion_matrix(y_true, y_pred, classes=(0, 1, 2, 3)):
    """
    TODO (Fajar):
    Bangun Confusion Matrix berukuran 4 x 4 (baris = aktual, kolom = prediksi).
    Return: list[list[int]]
    """
    raise NotImplementedError("TODO (Fajar): Implementasikan confusion_matrix()")


def classification_metrics(y_true, y_pred, classes=(0, 1, 2, 3)):
    """
    TODO (Fajar):
    Hitung Precision, Recall, F1-Score, dan Support untuk tiap kelas (0..3),
    serta Macro Average dan Accuracy total.
    Return: dict berisi keys 'accuracy', 'confusion_matrix', 'per_class', 'macro_avg'.
    """
    raise NotImplementedError("TODO (Fajar): Implementasikan classification_metrics()")


def stratified_kfold_indices(y, n_splits=5, seed=42):
    """
    TODO (Fajar):
    Bagi indeks dataset menjadi `n_splits` fold secara stratified
    (proporsi tiap kelas seimbang di setiap fold).
    Return: list of tuples (train_indices, val_indices).
    """
    raise NotImplementedError("TODO (Fajar): Implementasikan stratified_kfold_indices()")


def format_confusion_matrix(cm, class_labels):
    """
    TODO (Fajar):
    Format matriks 4x4 menjadi string tabel yang rapi untuk ditampilkan di terminal.
    """
    raise NotImplementedError("TODO (Fajar): Implementasikan format_confusion_matrix()")
