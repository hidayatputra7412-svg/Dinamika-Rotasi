
import numpy as np
import matplotlib.pyplot as plt
from scipy.integrate import solve_ivp

# =========================================
# 1. PARAMETER SISTEM
# =========================================

# Platform
massa_platform = 30.0
jari_platform = 0.75

# Kursi
massa_kursi = 15.0
jari_kursi = 0.35

# Orang
massa_orang = 70.0

# Momen inersia platform
I_platform = 0.5 * massa_platform * jari_platform**2

# Momen inersia kursi (tetap)
I_kursi = 0.5 * massa_kursi * jari_kursi**2

# Koefisien gesekan tetap
c = 1.0

# Kondisi awal
omega_p0 = 0.5
omega_k0 = 0.0

# Waktu simulasi
waktu = np.linspace(0, 14, 500)

# Variasi jari-jari efektif orang
daftar_radius = [0.25, 0.30, 0.40]


# =========================================
# 2. MENAMPILKAN PARAMETER DASAR
# =========================================

print("=" * 85)
print("SIMULASI VARIASI MOMEN INERSIA")
print("=" * 85)

print(f"Momen inersia platform: {I_platform:.5f} kg m^2")
print(f"Momen inersia kursi   : {I_kursi:.5f} kg m^2")


# =========================================
# 3. MENYIAPKAN GRAFIK
# =========================================

fig, ax = plt.subplots(3, 1, figsize=(11, 13))

print("\nHASIL SIMULASI PADA DETIK KE-14")
print("-" * 85)
print(
    f"{'Radius':<10}"
    f"{'I Kursi':<15}"
    f"{'Omega Teori':<16}"
    f"{'Platform':<15}"
    f"{'Kursi':<15}"
    f"{'Selisih':<12}"
)


# =========================================
# 4. SIMULASI UNTUK SETIAP SKENARIO
# =========================================

for i, radius_orang in enumerate(daftar_radius):

    # Momen inersia orang
    I_orang = 0.5 * massa_orang * radius_orang**2

    # Momen inersia total kursi dan orang
    I_total_kursi = I_kursi + I_orang

    # Kecepatan sudut akhir menurut teori
    omega_teori = (
        I_platform * omega_p0
        + I_total_kursi * omega_k0
    ) / (I_platform + I_total_kursi)

    # Persamaan gerak rotasi
    def model_rotasi(t, y):

        omega_p, omega_k = y

        # Torsi gesek internal
        torsi = c * (omega_p - omega_k)

        # Percepatan sudut
        alpha_p = -torsi / I_platform
        alpha_k = torsi / I_total_kursi

        return [alpha_p, alpha_k]

    # Kondisi awal
    kondisi_awal = [omega_p0, omega_k0]

    # Menjalankan simulasi numerik
    hasil = solve_ivp(
        model_rotasi,
        (0, 14),
        kondisi_awal,
        t_eval=waktu,
        rtol=1e-8,
        atol=1e-10
    )

    if not hasil.success:
        raise RuntimeError(hasil.message)

    # Mengambil hasil simulasi
    omega_p = hasil.y[0]
    omega_k = hasil.y[1]

    # Menghitung selisih kecepatan akhir
    selisih = abs(omega_p[-1] - omega_k[-1])

    # Menampilkan hasil ke terminal
    print(
        f"{radius_orang:<10.2f}"
        f"{I_total_kursi:<15.5f}"
        f"{omega_teori:<16.5f}"
        f"{omega_p[-1]:<15.5f}"
        f"{omega_k[-1]:<15.5f}"
        f"{selisih:<12.5f}"
    )

    # =====================================
    # 5. MEMBUAT GRAFIK
    # =====================================

    ax[i].plot(
        hasil.t,
        omega_p,
        label="Platform"
    )

    ax[i].plot(
        hasil.t,
        omega_k,
        label="Kursi + Orang"
    )

    ax[i].axhline(
        omega_teori,
        linestyle="--",
        label="Kecepatan akhir teori"
    )

    ax[i].set_title(
        f"Radius Efektif Orang = {radius_orang} m"
    )

    ax[i].set_xlabel("Waktu (sekon)")
    ax[i].set_ylabel("Kecepatan Sudut (rad/s)")

    ax[i].legend()
    ax[i].grid(True)


# =========================================
# 6. MENAMPILKAN HASIL AKHIR
# =========================================

plt.suptitle(
    "Pengaruh Momen Inersia terhadap Kecepatan Sudut",
    fontsize=14
)

plt.tight_layout()
plt.show()
