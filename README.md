
# Penjelasan Kode JST (Perceptron & Backpropagation)

---

## 1. Perceptron (`perceptron.ipynb`)

Perceptron adalah arsitektur JST paling sederhana yang digunakan untuk klasifikasi linear (memisahkan dua kelompok data dengan garis lurus).

### Persiapan & Struktur Kelas

* **Library Utama**: Menggunakan `numpy` untuk perhitungan matriks yang cepat dan `matplotlib` untuk memvisualisasikan garis pembatas (*decision boundary*).
* **`__init__`**: Mengatur dua parameter kunci: `alpha` (*learning rate*) untuk mengatur kecepatan belajar dan `epoch` untuk membatasi berapa kali model melihat seluruh data.

### Logika Prediksi

* **`weighted_sum`**: Langkah pertama di mana model mengalikan input dengan bobot lalu menambahkannya dengan bias. Secara matematis: 
$$y\_in = (X \cdot W) + b$$


.
* **`predict`**: Mengubah hasil jumlahan tadi menjadi keputusan konkret. Menggunakan fungsi aktivasi **bipolar**: jika hasil $\geq 0$ maka dianggap kelas **1**, jika kurang dari 0 dianggap kelas **-1**.

### Proses Pelatihan (`fit`)

Model belajar dengan cara memperbaiki kesalahan secara bertahap:

1. **Inisialisasi**: Semua bobot dan bias dimulai dari angka 0.
2. **Prediksi & Cek Error**: Untuk setiap baris data, model menebak hasilnya dan membandingkannya dengan target asli (`target - y_pred`).
3. **Update Bobot**: Jika tebakan salah, model menggeser nilai bobot dan bias menggunakan rumus: `update = alpha * error`.
4. **Early Stopping**: Jika semua data sudah terklasifikasi dengan benar (total error = 0), pelatihan otomatis berhenti sebelum mencapai batas maksimal epoch.

---

## 2. Backpropagation (`backpropagation.ipynb`)

Backpropagation lebih kompleks karena memiliki "Hidden Layer" (lapisan tersembunyi), memungkinkannya menyelesaikan masalah yang tidak bisa dipisahkan oleh garis lurus (non-linear).

### Arsitektur & Aktivasi

* **Struktur Layer**: Memiliki 2 neuron input, 2 neuron di lapisan tersembunyi (*hidden*), dan 1 neuron output.
* **Inisialisasi Bobot**: Berbeda dengan Perceptron, bobot di sini diisi angka acak kecil untuk memicu proses belajar.
* **Fungsi Aktivasi**: Menggunakan **Sigmoid Bipolar** (`tanh`). Fungsi ini memastikan output selalu berada di rentang -1 hingga 1. Turunannya (`deriv_bi_sigmoid`) sangat penting untuk menghitung koreksi bobot nantinya.

### Mekanisme Kerja (`fit`)

Algoritma ini bekerja dalam dua fase yang berulang:

**A. Forward Propagation (Alur Maju)**

* Data masuk dari input ke hidden layer, dihitung jumlahan berbobotnya, dan diaktifkan.
* Hasil dari hidden layer diteruskan ke output layer untuk menghasilkan prediksi akhir.

**B. Backward Propagation (Alur Mundur)**

* **Hitung Error**: Mencari selisih antara hasil prediksi dengan target.
* **Distribusi Error (Delta)**: Menghitung gradien koreksi di layer output, lalu "melemparkan" tanggung jawab kesalahan tersebut kembali ke hidden layer.
* **Update Aturan**: Semua bobot dan bias disesuaikan sedikit demi sedikit berdasarkan seberapa besar kontribusinya terhadap error.

**Kondisi Berhenti**: Pelatihan akan selesai jika iterasi maksimal tercapai atau jika rata-rata error sudah di bawah ambang batas yang ditentukan (`target_error`).