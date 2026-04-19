import numpy as np
import matplotlib.pyplot as plt
from scipy.interpolate import Rbf

# ============================================================
# Dimensiones del plano (unidades arbitrarias)
# Ancho total: 10   |   Alto total: 9
# Eje X: 0 (izq) → 10 (der)  |  Eje Y: 0 (abajo) → 9 (arriba)
# ============================================================

# --- Definición de habitaciones (para dibujar paredes) ---
# Según la imagen:
#   Columna izquierda (x: 0→4):
#       Pieza:   y 0→3
#       Living:  y 3→6.5
#       Mesa:    y 6.5→9   (parte superior del living)
#   Pasillo (x: 4→5.5):
#       todo el alto (y 0→9)
#   Columna derecha (x: 5.5→10):
#       Loggia:  y 0→3
#       Cocina:  y 3→5.5
#       Baño:    y 5.5→7
#       Oficina: y 7→9

# --- Posición del Router (celular) ---
# Esquina superior izquierda, arriba de la mesa
router_x, router_y = 1.0, 8.5

# --- Posiciones de los puntos de medición (APs) ---
# Según la imagen:
#   AP1 (-22 dBm): en la mesa, flecha apunta arriba → parte superior izq
#   AP2 (-68 dBm): en la oficina, flecha apunta a la derecha → borde derecho
#   AP3 (-63 dBm): en la pieza, flecha apunta abajo → esquina inferior izq
#   AP4 (-69 dBm): en el pasillo, flecha apunta abajo → parte inferior central
puntos_x = np.array([2.0,   8.5,   1.5,  4.75])
puntos_y = np.array([7.5,   8.0,   1.5,  1.5])
senal_dbm = np.array([-22,  -68,   -63,  -69])

etiquetas = [
    'Equipo 1\n-22 dBm',
    'Equipo 2\n-68 dBm',
    'Equipo 3\n-63 dBm',
    'Equipo 4\n-69 dBm'
]

# ============================================================
# Modelo de propagación con atenuación por paredes
# ============================================================

# Segmentos de pared: cada uno es ((x1,y1),(x2,y2))
paredes = [
    # Contorno exterior
    ((0, 0), (0, 9)),
    ((0, 9), (10, 9)),
    ((10, 9), (10, 0)),
    ((10, 0), (0, 0)),
    # Paredes internas verticales
    ((4, 0), (4, 9)),       # Living/Pieza | Pasillo
    ((5.5, 0), (5.5, 9)),   # Pasillo | Loggia/Cocina/Baño/Oficina
    # Paredes internas horizontales - columna izquierda
    ((0, 3), (4, 3)),       # Pieza / Living
    ((0, 6.5), (4, 6.5)),   # Living / Mesa
    # Paredes internas horizontales - columna derecha
    ((5.5, 3), (10, 3)),    # Loggia / Cocina
    ((5.5, 5.5), (10, 5.5)),# Cocina / Baño
    ((5.5, 7), (10, 7)),    # Baño / Oficina
]

def segmentos_se_cruzan(p1, p2, p3, p4):
    """Verifica si el segmento p1-p2 cruza el segmento p3-p4."""
    def ccw(A, B, C):
        return (C[1]-A[1]) * (B[0]-A[0]) > (B[1]-A[1]) * (C[0]-A[0])
    A, B, C, D = p1, p2, p3, p4
    if ccw(A,C,D) != ccw(B,C,D) and ccw(A,B,C) != ccw(A,B,D):
        return True
    return False

def contar_paredes_cruzadas(x1, y1, x2, y2):
    """Cuenta cuántas paredes se cruzan entre dos puntos."""
    count = 0
    for (p3, p4) in paredes:
        if segmentos_se_cruzan((x1, y1), (x2, y2), p3, p4):
            count += 1
    return count

# Crear cuadrícula
resolucion = 200
grid_x, grid_y = np.mgrid[0:10:complex(resolucion), 0:9:complex(resolucion)]

# Calcular señal en cada punto de la cuadrícula basándonos en el router
# Modelo: señal = señal_referencia - 10*n*log10(d/d0) - atenuación_paredes
# Usamos los APs como puntos de calibración y el router como fuente

# Método híbrido: interpolar con RBF pero con atenuación por paredes
# Primero, generar más puntos "virtuales" a partir del modelo de propagación

# Señal de referencia del router (a 1 metro ~ -20 dBm)
senal_ref = -20.0  # dBm a 1 metro
n_propagacion = 2.8  # exponente de pérdida en interiores
atenuacion_pared = 4.0  # dB por pared cruzada

grid_z = np.full_like(grid_x, -100.0)  # Inicializar con señal muy baja

for i in range(resolucion):
    for j in range(resolucion):
        px = grid_x[i, j]
        py = grid_y[i, j]

        # Distancia al router
        dist = np.sqrt((px - router_x)**2 + (py - router_y)**2)
        if dist < 0.3:
            dist = 0.3  # Evitar log(0)

        # Pérdida por distancia (modelo log-distance)
        perdida_distancia = 10 * n_propagacion * np.log10(dist)

        # Pérdida por paredes cruzadas
        n_paredes = contar_paredes_cruzadas(router_x, router_y, px, py)
        perdida_paredes = n_paredes * atenuacion_pared

        # Señal resultante
        grid_z[i, j] = senal_ref - perdida_distancia - perdida_paredes

# ============================================================
# Visualización
# ============================================================
fig, ax = plt.subplots(figsize=(10, 7))

# Mapa de calor
heatmap = ax.imshow(
    grid_z.T,
    extent=(0, 10, 0, 9),
    origin='lower',
    cmap='jet',
    alpha=0.75,
    vmin=-80,
    vmax=-20,
    interpolation='bilinear'
)

# Dibujar paredes
for (p1, p2) in paredes:
    ax.plot([p1[0], p2[0]], [p1[1], p2[1]], 'k-', lw=2.5)

# Dibujar el router
ax.plot(router_x, router_y, 'ko', markersize=14, zorder=10)
ax.plot(router_x, router_y, 'w*', markersize=10, zorder=11)
ax.annotate(
    'AP\n(celular)',
    (router_x, router_y),
    xytext=(15, 10),
    textcoords='offset points',
    ha='left',
    fontsize=9,
    fontweight='bold',
    bbox=dict(boxstyle="round,pad=0.3", fc="lightyellow", ec="black", alpha=0.9),
    zorder=12
)

# Dibujar puntos de medición (APs)
ax.scatter(puntos_x, puntos_y, c='blue', edgecolors='white', s=120, zorder=8, marker='s')

for i, txt in enumerate(etiquetas):
    offset_x = 0
    offset_y = 15
    ha = 'center'
    # Ajustar posición de etiquetas para que no se superpongan
    if i == 0:  # AP1 Mesa
        offset_x = 20
        offset_y = 10
        ha = 'left'
    elif i == 1:  # AP2 Oficina
        offset_x = -15
        offset_y = -25
        ha = 'center'
    elif i == 2:  # AP3 Pieza
        offset_x = 15
        offset_y = -10
        ha = 'left'
    elif i == 3:  # AP4 Pasillo
        offset_x = 0
        offset_y = -25
        ha = 'center'

    ax.annotate(
        txt,
        (puntos_x[i], puntos_y[i]),
        xytext=(offset_x, offset_y),
        textcoords='offset points',
        ha=ha,
        fontsize=8,
        fontweight='bold',
        bbox=dict(boxstyle="round,pad=0.3", fc="white", ec="blue", alpha=0.85),
        zorder=12
    )

# Etiquetas de habitaciones
rooms = {
    'Mesa':    (2.0, 7.75),
    'Living':  (2.0, 4.75),
    'Pieza':   (2.0, 1.5),
    'Pasillo': (4.75, 4.5),
    'Oficina': (7.75, 8.0),
    'Baño':    (7.75, 6.25),
    'Cocina':  (7.75, 4.25),
    'Loggia':  (7.75, 1.5),
}
for nombre, (rx, ry) in rooms.items():
    ax.text(
        rx, ry, nombre,
        ha='center', va='center',
        fontsize=10, fontstyle='italic',
        color='black',
        alpha=0.7,
        zorder=7
    )

# Barra de color y título
cbar = plt.colorbar(heatmap, ax=ax, label='Intensidad de Señal (dBm)', shrink=0.85)
cbar.set_ticks([-80, -70, -60, -50, -40, -30, -20])

plt.title('Simulación de Cobertura Wi-Fi (Mapa de Calor)', fontsize=14, pad=15)
ax.set_xlim(0, 10)
ax.set_ylim(0, 9)
ax.set_aspect('equal')
ax.axis('off')

plt.tight_layout()
plt.savefig('mapa_calor_wifi.png', dpi=150, bbox_inches='tight')
plt.show()