
import numpy as np
import matplotlib.pyplot as plt
from matplotlib.animation import FuncAnimation
from matplotlib.patches import Circle, Polygon
from matplotlib.lines import Line2D
from scipy.integrate import solve_ivp

# ==================================================
# 1. PARAMETER SISTEM
# ==================================================

# Platform
massa_platform = 30.0
jari_platform = 0.75

# Kursi
massa_kursi = 15.0
jari_kursi = 0.35

# Orang
massa_orang = 70.0
jari_orang = 0.30

# Koefisien gesekan viskos
c = 1.0

# Kecepatan sudut awal
omega_p0 = 0.5
omega_k0 = 0.0

# Durasi simulasi
t_awal = 0
t_akhir = 14
jumlah_data = 500


# ==================================================
# 2. MENGHITUNG MOMEN INERSIA
# ==================================================

I_platform = (
    0.5 * massa_platform * jari_platform**2
)

I_kursi = (
    0.5 * massa_kursi * jari_kursi**2
)

I_orang = (
    0.5 * massa_orang * jari_orang**2
)

I_total_kursi = I_kursi + I_orang


# ==================================================
# 3. PERSAMAAN GERAK ROTASI
# ==================================================

def model_rotasi(t, y):

    theta_p, omega_p, theta_k, omega_k = y

    # Torsi gesek internal
    torsi = c * (omega_p - omega_k)

    # Percepatan sudut
    alpha_p = -torsi / I_platform
    alpha_k = torsi / I_total_kursi

    return [
        omega_p,
        alpha_p,
        omega_k,
        alpha_k
    ]


# ==================================================
# 4. MENJALANKAN SIMULASI NUMERIK
# ==================================================

kondisi_awal = [
    0.0,
    omega_p0,
    0.0,
    omega_k0
]

waktu = np.linspace(
    t_awal,
    t_akhir,
    jumlah_data
)

hasil = solve_ivp(
    model_rotasi,
    (t_awal, t_akhir),
    kondisi_awal,
    t_eval=waktu,
    rtol=1e-8,
    atol=1e-10
)

if not hasil.success:
    raise RuntimeError(hasil.message)

theta_p = hasil.y[0]
omega_p = hasil.y[1]

theta_k = hasil.y[2]
omega_k = hasil.y[3]


# ==================================================
# 5. MEMBUAT AREA ANIMASI
# ==================================================

fig, ax = plt.subplots(figsize=(8, 8))

ax.set_title(
    "Animasi Kursi Putar di Atas Platform Berputar",
    fontsize=13
)

ax.set_xlim(-0.9, 0.9)
ax.set_ylim(-0.9, 0.9)

ax.set_aspect("equal")
ax.set_xlabel("Posisi X (m)")
ax.set_ylabel("Posisi Y (m)")

ax.grid(True)


# ==================================================
# 6. MEMBUAT PLATFORM
# ==================================================

platform = Circle(
    (0, 0),
    jari_platform,
    facecolor="lightgray",
    edgecolor="black",
    alpha=0.65,
    linewidth=2
)

ax.add_patch(platform)


# Garis penanda arah rotasi platform
jumlah_spoke = 8
spokes = []

for j in range(jumlah_spoke):

    line, = ax.plot(
        [],
        [],
        linewidth=2,
        color="tab:blue"
    )

    spokes.append(line)


# Penanda pada tepi platform
platform_marker, = ax.plot(
    [],
    [],
    marker="o",
    markersize=9,
    color="tab:blue"
)


# ==================================================
# 7. MEMBUAT BENTUK KURSI
# ==================================================

# Bentuk dudukan kursi dilihat dari atas
seat_vertices = np.array([
    [-0.14, -0.15],
    [ 0.14, -0.15],
    [ 0.14,  0.13],
    [-0.14,  0.13]
])

seat = Polygon(
    seat_vertices,
    closed=True,
    facecolor="tab:orange",
    edgecolor="black",
    linewidth=2
)

ax.add_patch(seat)


# Bentuk sandaran kursi
back_vertices = np.array([
    [-0.16, 0.13],
    [ 0.16, 0.13],
    [ 0.16, 0.22],
    [-0.16, 0.22]
])

backrest = Polygon(
    back_vertices,
    closed=True,
    facecolor="tab:red",
    edgecolor="black",
    linewidth=2
)

ax.add_patch(backrest)


# Penanda arah kursi
chair_direction, = ax.plot(
    [],
    [],
    linestyle="--",
    color="black",
    linewidth=1.5
)


# ==================================================
# 8. INFORMASI SIMULASI
# ==================================================

info = ax.text(
    0.02,
    0.98,
    "",
    transform=ax.transAxes,
    verticalalignment="top",
    fontsize=10,
    bbox=dict(
        facecolor="white",
        alpha=0.85
    )
)


# Legenda
legend_elements = [
    Line2D(
        [0], [0],
        color="tab:blue",
        linewidth=2,
        label="Penanda platform"
    ),
    Line2D(
        [0], [0],
        color="tab:orange",
        marker="s",
        linestyle="None",
        label="Kursi + orang"
    )
]

ax.legend(handles=legend_elements, loc="lower right")


# ==================================================
# 9. FUNGSI UPDATE ANIMASI
# ==================================================

def update(i):

    # Mengambil posisi sudut pada waktu tertentu
    sudut_platform = theta_p[i]
    sudut_kursi = theta_k[i]

    # ----------------------------------------------
    # Memutar penanda platform
    # ----------------------------------------------

    for j, line in enumerate(spokes):

        sudut = (
            sudut_platform
            + j * 2 * np.pi / jumlah_spoke
        )

        x = [
            0.42 * np.cos(sudut),
            0.69 * np.cos(sudut)
        ]

        y = [
            0.42 * np.sin(sudut),
            0.69 * np.sin(sudut)
        ]

        line.set_data(x, y)

    # Penanda pada tepi platform
    x_marker = 0.70 * np.cos(sudut_platform)
    y_marker = 0.70 * np.sin(sudut_platform)

    platform_marker.set_data(
        [x_marker],
        [y_marker]
    )

    # ----------------------------------------------
    # Memutar bentuk kursi
    # ----------------------------------------------

    R = np.array([
        [
            np.cos(sudut_kursi),
            -np.sin(sudut_kursi)
        ],
        [
            np.sin(sudut_kursi),
            np.cos(sudut_kursi)
        ]
    ])

    seat_rotated = seat_vertices @ R.T
    back_rotated = back_vertices @ R.T

    seat.set_xy(seat_rotated)
    backrest.set_xy(back_rotated)

    # Garis penanda arah kursi
    chair_direction.set_data(
        [0, 0.28 * np.cos(sudut_kursi)],
        [0, 0.28 * np.sin(sudut_kursi)]
    )

    # ----------------------------------------------
    # Memperbarui informasi
    # ----------------------------------------------

    info.set_text(
        f"Waktu: {waktu[i]:.2f} s\n"
        f"Kecepatan platform: {omega_p[i]:.4f} rad/s\n"
        f"Kecepatan kursi: {omega_k[i]:.4f} rad/s"
    )

    return (
        spokes
        + [
            platform_marker,
            seat,
            backrest,
            chair_direction,
            info
        ]
    )


# ==================================================
# 10. MENJALANKAN ANIMASI
# ==================================================

# Mengurangi jumlah frame agar animasi lebih ringan
frame_indices = np.arange(0, jumlah_data, 2)

ani = FuncAnimation(
    fig,
    update,
    frames=frame_indices,
    interval=30,
    repeat=True,
    blit=False
)

plt.tight_layout()
plt.show()
