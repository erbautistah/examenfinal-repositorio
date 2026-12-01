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
