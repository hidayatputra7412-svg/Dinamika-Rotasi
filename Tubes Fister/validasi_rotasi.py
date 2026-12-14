
import numpy as np
import matplotlib.pyplot as plt
from scipy.integrate import solve_ivp

# ==========================================
# 1. PARAMETER PENELITIAN
# ==========================================

I_platform = 8.43750
I_kursi = 4.06875

omega_p0 = 0.5
omega_k0 = 0.0

c = 1.0

t_awal = 0
t_akhir = 14

waktu = np.linspace(t_awal, t_akhir, 500)


# ==========================================
# 2. PERHITUNGAN TEORI
# ==========================================

# Momentum sudut awal
L_teori = (
    I_platform * omega_p0
    + I_kursi * omega_k0
)

# Kecepatan sudut akhir bersama
omega_teori = L_teori / (
    I_platform + I_kursi
)

# Energi kinetik awal
E_awal_teori = (
    0.5 * I_platform * omega_p0**2
    + 0.5 * I_kursi * omega_k0**2
)

# Energi kinetik akhir teori
E_akhir_teori = (
    0.5 * (I_platform + I_kursi)
    * omega_teori**2
)


# ==========================================
# 3. MODEL PERSAMAAN ROTASI
# ==========================================

def model_rotasi(t, y):

    omega_p, omega_k = y

    # Torsi gesek internal
    torsi = c * (omega_p - omega_k)

    # Percepatan sudut
    alpha_p = -torsi / I_platform
    alpha_k = torsi / I_kursi

    return [alpha_p, alpha_k]


# ==========================================
# 4. MENJALANKAN SIMULASI
# ==========================================

hasil = solve_ivp(
    model_rotasi,
    (t_awal, t_akhir),
    [omega_p0, omega_k0],
    t_eval=waktu,
    rtol=1e-10,
    atol=1e-12
)

if not hasil.success:
    raise RuntimeError(hasil.message)

omega_p = hasil.y[0]
omega_k = hasil.y[1]


# ==========================================
# 5. MENGHITUNG MOMENTUM SUDUT
# ==========================================

L_simulasi = (
    I_platform * omega_p
    + I_kursi * omega_k
)

# Selisih momentum sudut
error_momentum = np.abs(
    L_simulasi - L_teori
)

error_maksimum = np.max(error_momentum)


# ==========================================
# 6. MENGHITUNG ENERGI KINETIK
# ==========================================

E_simulasi = (
    0.5 * I_platform * omega_p**2
    + 0.5 * I_kursi * omega_k**2
)


# ==========================================
# 7. HASIL VALIDASI
# ==========================================

print("=" * 60)
print("HASIL VALIDASI SIMULASI DINAMIKA ROTASI")
print("=" * 60)

print("\nA. MOMENTUM SUDUT")

print(f"Momentum teori       : {L_teori:.8f}")
print(f"Momentum awal Python : {L_simulasi[0]:.8f}")
print(f"Momentum akhir       : {L_simulasi[-1]:.8f}")
print(f"Error maksimum       : {error_maksimum:.10e}")

print("\nB. KECEPATAN SUDUT")

print(f"Kecepatan akhir teori   : {omega_teori:.8f}")
print(f"Kecepatan platform      : {omega_p[-1]:.8f}")
print(f"Kecepatan kursi         : {omega_k[-1]:.8f}")

print("\nC. ENERGI KINETIK")

print(f"Energi awal teori       : {E_awal_teori:.8f}")
print(f"Energi awal simulasi    : {E_simulasi[0]:.8f}")
print(f"Energi akhir teori      : {E_akhir_teori:.8f}")
print(f"Energi akhir simulasi   : {E_simulasi[-1]:.8f}")

print("\nD. PERUBAHAN ENERGI")

penurunan_energi = (
    E_simulasi[0] - E_simulasi[-1]
)

persentase_penurunan = (
    penurunan_energi / E_simulasi[0]
) * 100

print(f"Penurunan energi        : {penurunan_energi:.8f} Joule")
print(f"Persentase penurunan    : {persentase_penurunan:.4f} %")

print("\nE. STATUS VALIDASI")

if error_maksimum < 1e-8:
    print("Momentum sudut: VALID")
else:
    print("Momentum sudut: PERIKSA KEMBALI")

if np.all(np.diff(E_simulasi) <= 1e-10):
    print("Energi kinetik: MENURUN")
else:
    print("Energi kinetik: PERIKSA KEMBALI")


# ==========================================
# 8. MEMBUAT GRAFIK VALIDASI
# ==========================================

fig, ax = plt.subplots(2, 1, figsize=(10, 9))

# Grafik momentum sudut
ax[0].plot(
    waktu,
    L_simulasi,
    label="Momentum simulasi",
    color="blue"
)

ax[0].axhline(
    L_teori,
    linestyle="--",
    color="red",
    label="Momentum teori"
)

ax[0].set_title(
    "Validasi Kekekalan Momentum Sudut"
)

ax[0].set_xlabel("Waktu (sekon)")
ax[0].set_ylabel("Momentum Sudut (kg m²/s)")
ax[0].legend()
ax[0].grid(True)

# Grafik energi kinetik
ax[1].plot(
    waktu,
    E_simulasi,
    label="Energi kinetik simulasi",
    color="green"
)

ax[1].axhline(
    E_akhir_teori,
    linestyle="--",
    color="red",
    label="Energi akhir teori"
)

ax[1].set_title(
    "Perubahan Energi Kinetik Rotasi"
)

ax[1].set_xlabel("Waktu (sekon)")
ax[1].set_ylabel("Energi (Joule)")
ax[1].legend()
ax[1].grid(True)

plt.tight_layout()
plt.show()
