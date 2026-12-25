# Modul algoritma K-Nearest Neighbors (pure Python, tanpa library ML)
# Kelas: SE-07-WRA01
# PIC: Fajar Budiawan (2311104039)

import math


# hitung jarak Euclidean: sqrt(sum(w * (a - b)^2)), bobot 1 jika None
def euclidean_distance(point_a, point_b, feature_weights=None):
    if len(point_a) != len(point_b):
        raise ValueError("Panjang kedua vektor fitur harus sama.")
    if feature_weights is not None and len(feature_weights) != len(point_a):
        raise ValueError("Panjang feature_weights harus sama dengan jumlah fitur.")

    total = 0.0
    if feature_weights is None:
        # pakai bobot default 1 untuk setiap fitur
        for a, b in zip(point_a, point_b):
            diff = a - b
            total += diff * diff
    else:
        # kalikan kuadrat selisih dengan bobot masing-masing fitur
        for a, b, w in zip(point_a, point_b, feature_weights):
            diff = a - b
            total += w * (diff * diff)
    return math.sqrt(total)


# hitung jarak Manhattan (L1): sum(w * |a - b|), bobot 1 jika None
def manhattan_distance(point_a, point_b, feature_weights=None):
    if len(point_a) != len(point_b):
        raise ValueError("Panjang kedua vektor fitur harus sama.")
    if feature_weights is not None and len(feature_weights) != len(point_a):
        raise ValueError("Panjang feature_weights harus sama dengan jumlah fitur.")

    total = 0.0
    if feature_weights is None:
        # pakai bobot default 1 untuk setiap fitur
        for a, b in zip(point_a, point_b):
            total += abs(a - b)
    else:
        # kalikan selisih mutlak dengan bobot masing-masing fitur
        for a, b, w in zip(point_a, point_b, feature_weights):
            total += w * abs(a - b)
    return total


# classifier K-Nearest Neighbors (KNN) dari nol
class KNearestNeighbors:
    # simpan konfigurasi awal model KNN
    def __init__(self, k=5, metric="euclidean", weighted=False, feature_weights=None):
        self.k = k
        self.metric = metric
        self.weighted = weighted
        self.feature_weights = feature_weights
        self.X_train = []
        self.y_train = []

    # simpan data latih dan validasi jumlah data serta nilai k
    def fit(self, X_train, y_train):
        if len(X_train) != len(y_train):
            raise ValueError("Panjang X_train dan y_train harus sama.")
        if len(X_train) == 0:
            raise ValueError("Data latih tidak boleh kosong.")
        if isinstance(self.k, bool) or not isinstance(self.k, int) or self.k < 1 or self.k > len(X_train):
            raise ValueError("Nilai k harus antara 1 dan jumlah data latih.")
        if self.metric not in ("euclidean", "manhattan"):
            raise ValueError("Metrik harus 'euclidean' atau 'manhattan'.")
        if self.feature_weights is not None and len(self.feature_weights) != len(X_train[0]):
            raise ValueError("Panjang feature_weights harus sama dengan jumlah fitur.")

        self.X_train = [list(row) for row in X_train]
        self.y_train = list(y_train)
        return self

    # hitung jarak sample ke semua data latih lalu ambil k tetangga terdekat
    def get_neighbors(self, sample, k=None):
        if not self.X_train:
            raise ValueError("Model belum dilatih. Panggil fit() terlebih dahulu.")

        k_neighbors = self.k if k is None else k
        if isinstance(k_neighbors, bool) or not isinstance(k_neighbors, int) or k_neighbors < 1 or k_neighbors > len(self.X_train):
            raise ValueError("Nilai k harus antara 1 dan jumlah data latih.")

        # pilih fungsi jarak sesuai metrik yang dipakai
        dist_fn = euclidean_distance if self.metric == "euclidean" else manhattan_distance

        distances = []
        for train_point, label in zip(self.X_train, self.y_train):
            dist = dist_fn(sample, train_point, self.feature_weights)
            distances.append((dist, label))

        # urutkan dari jarak paling kecil lalu ambil k teratas
        distances.sort(key=lambda item: item[0])
        return distances[:k_neighbors]

    # lakukan voting dari daftar tetangga terdekat (standard atau weighted)
    def vote(self, neighbors, weighted=None):
        if not neighbors:
            raise ValueError("Daftar tetangga tidak boleh kosong.")

        use_weighted = self.weighted if weighted is None else weighted
        scores = {}
        total_distances = {}

        for dist, label in neighbors:
            # standard voting berbobot 1, weighted voting berbobot 1/(d + 1e-9)
            weight = 1.0 / (dist + 1e-9) if use_weighted else 1.0
            scores[label] = scores.get(label, 0.0) + weight
            total_distances[label] = total_distances.get(label, 0.0) + dist

        # pilih skor tertinggi; jika seri, pilih total jarak terkecil lalu label terkecil
        return min(
            scores.keys(),
            key=lambda label: (-scores[label], total_distances[label], label),
        )

    # prediksi kelas untuk satu data uji
    def predict_one(self, sample):
        neighbors = self.get_neighbors(sample, k=self.k)
        return self.vote(neighbors, weighted=self.weighted)

    # prediksi kelas untuk seluruh daftar data uji
    def predict(self, X_test):
        return [self.predict_one(sample) for sample in X_test]
