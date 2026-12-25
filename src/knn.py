"""
===============================================================================
MODUL ALGORITMA K-NEAREST NEIGHBORS (FROM SCRATCH - PURE PYTHON)
===============================================================================
Judul Tubes : Klasifikasi Rentang Harga Smartphone Berdasarkan Spesifikasi
              Perangkat Keras Menggunakan Algoritma K-Nearest Neighbors
Kelas       : SE-07-WRA01
PIC Modul   : Fajar Budiawan (2311104039)

Petunjuk Pengerjaan (TODO - Bagian Fajar):
Implementasikan fungsi perhitungan jarak dan class KNearestNeighbors di bawah
ini secara manual (TANPA scikit-learn, numpy, atau pandas).
Modul ini akan dipanggil dari `src/main.py` menggunakan data hasil preprocessing
dari `src/preprocessing.py` (dikerjakan oleh Ardhian).
===============================================================================
"""

import math


def euclidean_distance(point_a, point_b, feature_weights=None):
    """
    TODO (Fajar):
    Hitung jarak Euclidean antara dua vektor fitur (list of float):
        d(a, b) = sqrt( sum( w_j * (a_j - b_j)^2 ) )
    Jika feature_weights bernilai None, gunakan bobot 1 untuk setiap fitur.
    """
    raise NotImplementedError("TODO (Fajar): Implementasikan euclidean_distance()")


def manhattan_distance(point_a, point_b, feature_weights=None):
    """
    TODO (Fajar):
    Hitung jarak Manhattan (L1) antara dua vektor fitur (list of float):
        d(a, b) = sum( w_j * |a_j - b_j| )
    Jika feature_weights bernilai None, gunakan bobot 1 untuk setiap fitur.
    """
    raise NotImplementedError("TODO (Fajar): Implementasikan manhattan_distance()")


class KNearestNeighbors:
    """
    TODO (Fajar):
    Implementasi Classifier K-Nearest Neighbors (KNN) dari nol.

    Parameter konstruktor:
        k               (int)  : Jumlah tetangga terdekat (>= 1).
        metric          (str)  : 'euclidean' atau 'manhattan'.
        weighted        (bool) : False = Standard KNN (majority voting),
                                 True  = Weighted KNN (bobot 1 / (d + epsilon)).
        feature_weights (list) : Bobot opsional tiap fitur (mis. |r| korelasi).
    """

    def __init__(self, k=5, metric="euclidean", weighted=False, feature_weights=None):
        self.k = k
        self.metric = metric
        self.weighted = weighted
        self.feature_weights = feature_weights
        self.X_train = []
        self.y_train = []

    def fit(self, X_train, y_train):
        """
        TODO (Fajar):
        Simpan X_train dan y_train ke atribut instance (lazy learning).
        Validasi bahwa len(X_train) == len(y_train).
        """
        raise NotImplementedError("TODO (Fajar): Implementasikan fit()")

    def predict_one(self, sample):
        """
        TODO (Fajar):
        Prediksi label kelas untuk satu data uji:
        1. Hitung jarak `sample` ke seluruh data di `self.X_train`.
        2. Urutkan dari jarak terkecil, ambil `self.k` tetangga terdekat.
        3. Lakukan voting (Standard = bobot 1, Weighted = bobot 1 / (d + 1e-9)).
        4. Kembalikan label kelas dengan total skor tertinggi.
        """
        raise NotImplementedError("TODO (Fajar): Implementasikan predict_one()")

    def predict(self, X_test):
        """
        TODO (Fajar):
        Prediksi label kelas untuk seluruh daftar data uji X_test.
        """
        raise NotImplementedError("TODO (Fajar): Implementasikan predict()")
