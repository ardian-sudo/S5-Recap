# Prediksi Suhu Harian Menggunakan LSTM (PyTorch)
# Instalasi: pip install torch pandas numpy matplotlib scikit-learn

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import torch
from torch import nn
from sklearn.preprocessing import MinMaxScaler
from sklearn.metrics import mean_absolute_error, mean_squared_error

# 1. Membuat dataset sederhana (jika CSV belum tersedia)
try:
    data = pd.read_csv("dataset_suhu_harian.csv")
except FileNotFoundError:
    np.random.seed(42)
    hari = np.arange(240)
    suhu = (27 + 0.012*hari
            + 2.2*np.sin(2*np.pi*hari/30)
            + 0.8*np.sin(2*np.pi*hari/7)
            + np.random.normal(0, 0.35, 240))
    data = pd.DataFrame({"hari": hari+1, "suhu_celsius": np.round(suhu, 2)})
    data.to_csv("dataset_suhu_harian.csv", index=False)

nilai = data[["suhu_celsius"]].values.astype("float32")

# 2. Normalisasi dan pembagian data berdasarkan urutan waktu
lookback = 14
batas = int(len(nilai) * 0.8)
scaler = MinMaxScaler()
scaler.fit(nilai[:batas])
nilai_scaled = scaler.transform(nilai)

# 3. Mengubah data menjadi urutan 14 hari untuk memprediksi hari berikutnya
X, y, indeks_target = [], [], []
for i in range(lookback, len(nilai_scaled)):
    X.append(nilai_scaled[i-lookback:i])
    y.append(nilai_scaled[i])
    indeks_target.append(i)

X = np.array(X, dtype=np.float32)
y = np.array(y, dtype=np.float32)
indeks_target = np.array(indeks_target)
mask_train = indeks_target < batas

X_train = torch.tensor(X[mask_train])
y_train = torch.tensor(y[mask_train])
X_test = torch.tensor(X[~mask_train])
y_test = torch.tensor(y[~mask_train])

# 4. Membangun arsitektur LSTM
class ModelLSTM(nn.Module):
    def __init__(self):
        super().__init__()
        self.lstm = nn.LSTM(input_size=1, hidden_size=32,
                            num_layers=1, batch_first=True)
        self.output = nn.Linear(32, 1)

    def forward(self, x):
        hasil, _ = self.lstm(x)
        return self.output(hasil[:, -1, :])

torch.manual_seed(42)
model = ModelLSTM()
fungsi_loss = nn.MSELoss()
optimizer = torch.optim.Adam(model.parameters(), lr=0.01)

# 5. Melatih model
jumlah_epoch = 100
riwayat_loss = []
for epoch in range(jumlah_epoch):
    model.train()
    optimizer.zero_grad()
    hasil_prediksi = model(X_train)
    loss = fungsi_loss(hasil_prediksi, y_train)
    loss.backward()
    optimizer.step()
    riwayat_loss.append(loss.item())

# 6. Prediksi data pengujian
model.eval()
with torch.no_grad():
    prediksi_scaled = model(X_test).numpy()

prediksi = scaler.inverse_transform(prediksi_scaled).flatten()
aktual = scaler.inverse_transform(y_test.numpy()).flatten()

mae = mean_absolute_error(aktual, prediksi)
mse = mean_squared_error(aktual, prediksi)
rmse = np.sqrt(mse)

print("Hasil Evaluasi Model LSTM")
print(f"MAE  : {mae:.4f} °C")
print(f"MSE  : {mse:.4f}")
print(f"RMSE : {rmse:.4f} °C")

# 7. Grafik aktual dibandingkan prediksi
plt.figure(figsize=(10, 5))
plt.plot(indeks_target[~mask_train] + 1, aktual, label="Suhu aktual")
plt.plot(indeks_target[~mask_train] + 1, prediksi, label="Prediksi LSTM")
plt.title("Perbandingan Suhu Aktual dan Prediksi LSTM")
plt.xlabel("Hari")
plt.ylabel("Suhu (°C)")
plt.legend()
plt.grid(True, alpha=0.3)
plt.tight_layout()
plt.savefig("grafik_prediksi_lstm.png", dpi=160)
plt.show()

plt.figure(figsize=(8, 4))
plt.plot(riwayat_loss)
plt.title("Training Loss Model LSTM")
plt.xlabel("Epoch")
plt.ylabel("MSE Loss")
plt.grid(True, alpha=0.3)
plt.tight_layout()
plt.savefig("grafik_training_loss.png", dpi=160)
plt.show()
