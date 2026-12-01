"""Funciones comunes de lectura, preprocesamiento y extracción de características HOG.

Las usan preparar_dataset.py, entrenar_modelo.py y predecir.py para que el
procesamiento sea idéntico en entrenamiento y en predicción.
"""
from pathlib import Path

import cv2
import numpy as np

CLASES = ["botella_plastico", "lata_aluminio", "envase_vidrio", "papel_carton"]
EXTENSIONES = {".png", ".jpg", ".jpeg", ".bmp"}
TAMANO = (96, 96)  # ancho, alto tras el redimensionamiento

# Descriptor HOG: ventana 96x96, bloques 32x32, desplazamiento 16, celdas 16x16, 9 orientaciones.
# Celdas grandes toleran mejor los cambios de posición y rotación del objeto (900 características).
HOG = cv2.HOGDescriptor(TAMANO, (32, 32), (16, 16), (16, 16), 9)


def leer_imagen(ruta):
    """Lee una imagen con OpenCV. Devuelve None si no es una imagen válida.

    Se usa np.fromfile + cv2.imdecode para soportar rutas con tildes en Windows.
    """
    try:
        datos = np.fromfile(str(ruta), dtype=np.uint8)
    except OSError:
        return None
    if datos.size == 0:
        return None
    return cv2.imdecode(datos, cv2.IMREAD_COLOR)


def preprocesar(imagen):
    """Escala de grises -> redimensionamiento -> suavizado leve."""
    gris = cv2.cvtColor(imagen, cv2.COLOR_BGR2GRAY)
    gris = cv2.resize(gris, TAMANO, interpolation=cv2.INTER_AREA)
    gris = cv2.GaussianBlur(gris, (5, 5), 0)
    return gris


def extraer_hog(imagen):
    """Devuelve el vector de características HOG (900 valores) de una imagen BGR."""
    return HOG.compute(preprocesar(imagen)).flatten()


def listar_imagenes(carpeta):
    carpeta = Path(carpeta)
    return sorted(p for p in carpeta.iterdir() if p.suffix.lower() in EXTENSIONES)


def cargar_particion(raiz, particion):
    """Carga dataset/<particion>/<clase>/*.png y devuelve X, y, rutas."""
    X, y, rutas = [], [], []
    for clase in CLASES:
        carpeta = Path(raiz) / particion / clase
        if not carpeta.is_dir():
            raise FileNotFoundError(f"No existe la carpeta {carpeta}")
        for ruta in listar_imagenes(carpeta):
            imagen = leer_imagen(ruta)
            if imagen is None:
                print(f"  [AVISO] Imagen no válida, se omite: {ruta}")
                continue
            X.append(extraer_hog(imagen))
            y.append(clase)
            rutas.append(ruta)
    return np.array(X), np.array(y), rutas


# ---------------- Hoja en cuadrícula 4x8 (debe coincidir con generador/generador.html) ----------------
# Cada hoja tiene 8 objetos por clase en posiciones aleatorias; las etiquetas están en hoja_<id>.csv
HOJA_W, HOJA_H = 1200, 744
FILAS, COLS, CELDA = 4, 8, 128
GX, GY = (HOJA_W - COLS * CELDA) // 2, (HOJA_H - FILAS * CELDA) // 2   # 88, 116
MARCA, OFF = 72, 24
MARGEN_CELDA = 6   # píxeles que se descartan en el borde de cada celda (líneas de la cuadrícula)

# Esquina exterior de cada marcador ArUco en la hoja ideal: 0 sup-izq, 1 sup-der, 2 inf-der, 3 inf-izq
_DESTINO = {
    0: (OFF, OFF),
    1: (HOJA_W - OFF, OFF),
    2: (HOJA_W - OFF, HOJA_H - OFF),
    3: (OFF, HOJA_H - OFF),
}
_DETECTOR = cv2.aruco.ArucoDetector(
    cv2.aruco.getPredefinedDictionary(cv2.aruco.DICT_4X4_250),
    cv2.aruco.DetectorParameters(),
)


def detectar_marcadores(imagen):
    """Devuelve {id: esquinas 4x2} de los marcadores ArUco encontrados en la imagen."""
    gris = cv2.cvtColor(imagen, cv2.COLOR_BGR2GRAY)
    esquinas, ids, _ = _DETECTOR.detectMarkers(gris)
    return {} if ids is None else {int(i): c.reshape(4, 2) for i, c in zip(ids.flatten(), esquinas)}


def rectificar_hoja(foto, max_lado=2000):
    """Modo automático: usa los 4 marcadores de esquina para corregir la perspectiva.

    Marcadores 0-3: esquinas de la hoja. Marcador 4-249: identificador de la hoja.
    Devuelve (hoja, hoja_id, None) con la hoja rectificada de HOJA_W x HOJA_H,
    o (None, None, mensaje) si falla.
    """
    escala = min(1.0, max_lado / max(foto.shape[:2]))
    pequena = cv2.resize(foto, None, fx=escala, fy=escala, interpolation=cv2.INTER_AREA) if escala < 1 else foto
    encontrados = {i: c / escala for i, c in detectar_marcadores(pequena).items()}
    faltan = [i for i in _DESTINO if i not in encontrados]
    if faltan:
        return None, None, f"no se detectaron los marcadores de esquina {faltan}"
    ids_hoja = [i for i in encontrados if i >= 4]
    if len(ids_hoja) != 1:
        return None, None, f"no se pudo leer el identificador de la hoja (detectados: {ids_hoja})"
    # De cada marcador de esquina se toma su esquina exterior (el índice coincide con su ID)
    origen = np.float32([encontrados[i][i] for i in range(4)])
    destino = np.float32([_DESTINO[i] for i in range(4)])
    matriz = cv2.getPerspectiveTransform(origen, destino)
    return cv2.warpPerspective(foto, matriz, (HOJA_W, HOJA_H)), ids_hoja[0], None


# Esquinas de la cuadrícula en la hoja ideal: sup-izq, sup-der, inf-der, inf-izq
_ESQUINAS_CUADRICULA = np.float32([[GX, GY], [GX + COLS * CELDA, GY],
                                   [GX + COLS * CELDA, GY + FILAS * CELDA], [GX, GY + FILAS * CELDA]])


def ordenar_horario(puntos):
    """Ordena 4 puntos en sentido horario (como se ven en la imagen), empezando por cualquiera."""
    puntos = np.float32(puntos)
    centro = puntos.mean(axis=0)
    angulos = np.arctan2(puntos[:, 1] - centro[1], puntos[:, 0] - centro[0])
    return puntos[np.argsort(angulos)]


def rectificar_por_esquinas(foto, puntos):
    """Modo manual: rectifica la hoja a partir de las 4 esquinas de la cuadrícula marcadas con el mouse.

    Los puntos pueden marcarse en cualquier orden y la foto puede estar girada: se prueban las 4
    orientaciones y se elige aquella en la que el marcador 0 queda arriba a la izquierda.
    Devuelve (hoja, hoja_id); hoja_id es None si no se pudo leer el marcador identificador.
    """
    puntos = ordenar_horario(puntos)
    primera = None
    for giro in range(4):
        origen = np.roll(puntos, -giro, axis=0)
        hoja = cv2.warpPerspective(foto, cv2.getPerspectiveTransform(origen, _ESQUINAS_CUADRICULA),
                                   (HOJA_W, HOJA_H))
        if primera is None:
            primera = hoja
        marcas = detectar_marcadores(hoja)
        if 0 in marcas and np.linalg.norm(marcas[0].mean(axis=0) - (OFF + MARCA / 2, OFF + MARCA / 2)) < MARCA:
            ids_hoja = [i for i in marcas if i >= 4]
            return hoja, (ids_hoja[0] if len(ids_hoja) == 1 else None)
    return primera, None


def recortar_celdas(hoja):
    """Recorta las 32 celdas de una hoja rectificada. Devuelve [(fila, col, imagen), ...]."""
    celdas = []
    for f in range(FILAS):
        for c in range(COLS):
            x, y = GX + c * CELDA, GY + f * CELDA
            celdas.append((f, c, hoja[y + MARGEN_CELDA:y + CELDA - MARGEN_CELDA,
                                     x + MARGEN_CELDA:x + CELDA - MARGEN_CELDA].copy()))
    return celdas


def dibujar_cuadricula(hoja):
    """Copia de la hoja con los rectángulos de recorte dibujados (evidencia)."""
    vista = hoja.copy()
    for f in range(FILAS):
        for c in range(COLS):
            x, y = GX + c * CELDA, GY + f * CELDA
            cv2.rectangle(vista, (x + MARGEN_CELDA, y + MARGEN_CELDA),
                          (x + CELDA - MARGEN_CELDA, y + CELDA - MARGEN_CELDA), (0, 0, 255), 2)
    return vista
