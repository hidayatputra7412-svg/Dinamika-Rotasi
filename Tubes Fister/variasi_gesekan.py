
import numpy as np
import matplotlib.pyplot as plt
from scipy.integrate import solve_ivp

# =========================================
# 1. PARAMETER SISTEM
# =========================================

massa_platform = 30.0
jari_platform = 0.75

massa_kursi = 15.0
jari_kursi = 0.35

massa_orang = 70.0
jari_orang = 0.30

# Momen inersia
I_platform = 0.5 * massa_platform * jari_platform**2

I_kursi = 0.5 * massa_kursi * jari_kursi**2
I_orang = 0.5 * massa_orang * jari_orang**2

I_total_kursi = I_kursi + I_orang

# Kondisi awal
omega_p0 = 0.5
omega_k0 = 0.0

# Waktu simulasi
waktu = np.linspace(0, 14, 500)

# Variasi koefisien gesekan
daftar_c = [0.5, 1.0, 2.0]

# Kecepatan akhir teori
omega_teori = (
    I_platform * omega_p0
    + I_total_kursi * omega_k0
) / (I_platform + I_total_kursi)

print("HASIL VARIASI GESEKAN")
print("=" * 65)
print("c       Platform       Kursi       Kecepatan Teori")

# =========================================
# 2. MEMBUAT GRAFIK
# =========================================

fig, ax = plt.subplots(3, 1, figsize=(10, 12))

for i, c in enumerate(daftar_c):

    # Persamaan gerak
    def model(t, y):

        omega_p, omega_k = y

        torsi = c * (omega_p - omega_k)

        alpha_p = -torsi / I_platform
        alpha_k = torsi / I_total_kursi

        return [alpha_p, alpha_k]

    # Kondisi awal
    kondisi_awal = [omega_p0, omega_k0]

    # Menjalankan simulasi
    hasil = solve_ivp(
        model,
        (0, 14),
        kondisi_awal,
        t_eval=waktu,
        rtol=1e-8,
        atol=1e-10
    )

    if not hasil.success:
        raise RuntimeError(hasil.message)

    # Mengambil hasil
    omega_p = hasil.y[0]
    omega_k = hasil.y[1]

    # Menampilkan grafik
    ax[i].plot(
        hasil.t, omega_p,
        label="Platform"
    )

    ax[i].plot(
        hasil.t, omega_k,
        label="Kursi"
    )

    ax[i].axhline(
        omega_teori,
        linestyle="--",
        label="Kecepatan akhir teori"
    )

    ax[i].set_title(
        f"Koefisien Gesekan c = {c} Nm s/rad"
    )

    ax[i].set_xlabel("Waktu (sekon)")
    ax[i].set_ylabel("Kecepatan Sudut (rad/s)")
    ax[i].legend()
    ax[i].grid(True)

    print(
        f"{c:<7.1f} "
        f"{omega_p[-1]:<14.5f} "
        f"{omega_k[-1]:<11.5f} "
        f"{omega_teori:.5f}"
    )

plt.tight_layout()
plt.show()
