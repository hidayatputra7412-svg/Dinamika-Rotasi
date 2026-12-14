
# =====================================================
# TUGAS BESAR FISIKA TERAPAN
# KURSI PUTAR DI ATAS PLATFORM BERPUTAR
# SIMULASI DINAMIKA ROTASI MENGGUNAKAN PYTHON
# =====================================================

import numpy as np
import matplotlib.pyplot as plt
from scipy.integrate import solve_ivp


# =====================================================
# 1. PARAMETER INPUT
# =====================================================

# Massa dan ukuran platform
massa_platform = 30.0       # kg
jari_platform = 0.75        # m

# Massa dan ukuran kursi
massa_kursi = 15.0          # kg
jari_kursi = 0.35           # m

# Massa dan ukuran orang
massa_orang = 70.0          # kg
jari_orang = 0.30           # m

# Koefisien gesekan viskos
c = 1.0                     # Nm s/rad

# Kondisi awal kecepatan sudut
omega_platform_awal = 0.5  # rad/s
omega_kursi_awal = 0.0     # rad/s

# Waktu simulasi
waktu_awal = 0.0            # s
waktu_akhir = 14.0          # s
jumlah_data = 1000


# =====================================================
# 2. MENGHITUNG MOMEN INERSIA
# =====================================================

# Platform dianggap sebagai cakram pejal
I_platform = (
    0.5 * massa_platform * jari_platform**2
)

# Kursi dianggap sebagai cakram ekuivalen
I_kursi = (
    0.5 * massa_kursi * jari_kursi**2
)

# Orang dianggap sebagai cakram ekuivalen
I_orang = (
    0.5 * massa_orang * jari_orang**2
)

# Momen inersia total kursi dan orang
I_total_kursi = I_kursi + I_orang


# =====================================================
# 3. MENAMPILKAN PARAMETER
# =====================================================

print("=" * 50)
print("PARAMETER SIMULASI ROTASI")
print("=" * 50)

print(f"Momen inersia platform : {I_platform:.5f} kg m^2")
print(f"Momen inersia kursi    : {I_kursi:.5f} kg m^2")
print(f"Momen inersia orang    : {I_orang:.5f} kg m^2")
print(f"Momen inersia total    : {I_total_kursi:.5f} kg m^2")


# =====================================================
# 4. PERSAMAAN DIFERENSIAL GERAK ROTASI
# =====================================================

def model_rotasi(t, y):

    # Mengambil variabel dari sistem
    theta_p, omega_p, theta_k, omega_k = y

    # Kecepatan sudut relatif
    delta_omega = omega_p - omega_k

    # Torsi gesek
    torsi = c * delta_omega

    # Percepatan sudut masing-masing benda
    alpha_p = -torsi / I_platform
    alpha_k = torsi / I_total_kursi

    # Persamaan diferensial
    dtheta_p = omega_p
    domega_p = alpha_p

    dtheta_k = omega_k
    domega_k = alpha_k

    return [
        dtheta_p,
        domega_p,
        dtheta_k,
        domega_k
    ]


# =====================================================
# 5. KONDISI AWAL
# =====================================================

kondisi_awal = [
    0.0,                    # Sudut awal platform
    omega_platform_awal,    # Kecepatan platform
    0.0,                    # Sudut awal kursi
    omega_kursi_awal        # Kecepatan kursi
]

waktu = np.linspace(
    waktu_awal,
    waktu_akhir,
    jumlah_data
)


# =====================================================
# 6. MENJALANKAN SIMULASI NUMERIK
# =====================================================

hasil = solve_ivp(
    model_rotasi,
    (waktu_awal, waktu_akhir),
    kondisi_awal,
    t_eval=waktu,
    rtol=1e-8,
    atol=1e-10
)

if not hasil.success:
    raise RuntimeError(hasil.message)

# Mengambil hasil simulasi
t = hasil.t

theta_p = hasil.y[0]
omega_p = hasil.y[1]

theta_k = hasil.y[2]
omega_k = hasil.y[3]


# =====================================================
# 7. MENGHITUNG TORSI DAN PERCEPATAN SUDUT
# =====================================================

torsi_gesek = c * (omega_p - omega_k)

alpha_p = -torsi_gesek / I_platform
alpha_k = torsi_gesek / I_total_kursi


# =====================================================
# 8. MENGHITUNG MOMENTUM SUDUT
# =====================================================

L_platform = I_platform * omega_p
L_kursi = I_total_kursi * omega_k

L_total = L_platform + L_kursi


# =====================================================
# 9. MENGHITUNG ENERGI KINETIK ROTASI
# =====================================================

energi_platform = 0.5 * I_platform * omega_p**2

energi_kursi = 0.5 * I_total_kursi * omega_k**2

energi_total = energi_platform + energi_kursi


# =====================================================
# 10. HASIL PERHITUNGAN TEORI
# =====================================================

omega_akhir_teori = (
    I_platform * omega_platform_awal
    + I_total_kursi * omega_kursi_awal
) / (I_platform + I_total_kursi)


# =====================================================
# 11. MENAMPILKAN HASIL SIMULASI
# =====================================================

print("\n" + "=" * 50)
print("HASIL SIMULASI")
print("=" * 50)

print(f"Kecepatan awal platform : {omega_p[0]:.5f} rad/s")
print(f"Kecepatan awal kursi    : {omega_k[0]:.5f} rad/s")

print(f"\nTorsi gesek awal        : {torsi_gesek[0]:.5f} Nm")

print(f"Percepatan platform awal: {alpha_p[0]:.5f} rad/s^2")
print(f"Percepatan kursi awal   : {alpha_k[0]:.5f} rad/s^2")

print("\nHASIL PADA AKHIR SIMULASI")
print(f"Kecepatan platform     : {omega_p[-1]:.5f} rad/s")
print(f"Kecepatan kursi        : {omega_k[-1]:.5f} rad/s")

print("\nHASIL TEORI")
print(f"Kecepatan akhir bersama: {omega_akhir_teori:.5f} rad/s")

print("\nPEMERIKSAAN KEKEKALAN MOMENTUM SUDUT")
print(f"Momentum awal          : {L_total[0]:.5f} kg m^2/s")
print(f"Momentum akhir         : {L_total[-1]:.5f} kg m^2/s")

print("\nENERGI KINETIK ROTASI")
print(f"Energi awal            : {energi_total[0]:.5f} Joule")
print(f"Energi akhir           : {energi_total[-1]:.5f} Joule")


# =====================================================
# 12. MEMBUAT GRAFIK SIMULASI
# =====================================================

fig, ax = plt.subplots(3, 2, figsize=(14, 12))

# Grafik 1: Kecepatan sudut
ax[0, 0].plot(t, omega_p, label="Platform")
ax[0, 0].plot(t, omega_k, label="Kursi")
ax[0, 0].axhline(
    omega_akhir_teori,
    linestyle="--",
    label="Kecepatan akhir teori"
)
ax[0, 0].set_title("Angular Velocity vs Time")
ax[0, 0].set_xlabel("Time (s)")
ax[0, 0].set_ylabel("Angular Velocity (rad/s)")
ax[0, 0].legend()
ax[0, 0].grid(True)

# Grafik 2: Posisi sudut
ax[0, 1].plot(t, np.rad2deg(theta_p), label="Platform")
ax[0, 1].plot(t, np.rad2deg(theta_k), label="Kursi")
ax[0, 1].set_title("Angular Position vs Time")
ax[0, 1].set_xlabel("Time (s)")
ax[0, 1].set_ylabel("Angle (degree)")
ax[0, 1].legend()
ax[0, 1].grid(True)

# Grafik 3: Torsi gesek
ax[1, 0].plot(t, torsi_gesek)
ax[1, 0].set_title("Friction Torque vs Time")
ax[1, 0].set_xlabel("Time (s)")
ax[1, 0].set_ylabel("Torque (Nm)")
ax[1, 0].grid(True)

# Grafik 4: Percepatan sudut
ax[1, 1].plot(t, alpha_p, label="Platform")
ax[1, 1].plot(t, alpha_k, label="Kursi")
ax[1, 1].set_title("Angular Acceleration vs Time")
ax[1, 1].set_xlabel("Time (s)")
ax[1, 1].set_ylabel("Angular Acceleration (rad/s^2)")
ax[1, 1].legend()
ax[1, 1].grid(True)

# Grafik 5: Momentum sudut
ax[2, 0].plot(t, L_platform, label="Platform")
ax[2, 0].plot(t, L_kursi, label="Kursi")
ax[2, 0].plot(t, L_total, "--", label="Total")
ax[2, 0].set_title("Angular Momentum vs Time")
ax[2, 0].set_xlabel("Time (s)")
ax[2, 0].set_ylabel("Momentum (kg m^2/s)")
ax[2, 0].legend()
ax[2, 0].grid(True)

# Grafik 6: Energi kinetik
ax[2, 1].plot(t, energi_platform, label="Platform")
ax[2, 1].plot(t, energi_kursi, label="Kursi")
ax[2, 1].plot(t, energi_total, "--", label="Total")
ax[2, 1].set_title("Rotational Kinetic Energy vs Time")
ax[2, 1].set_xlabel("Time (s)")
ax[2, 1].set_ylabel("Energy (J)")
ax[2, 1].legend()
ax[2, 1].grid(True)

plt.tight_layout()
plt.show()
