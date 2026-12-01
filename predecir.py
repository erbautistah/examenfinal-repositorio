"""Carga el modelo entrenado y clasifica imágenes.

Uso:
    python predecir.py                      # evalúa todo dataset/test (accuracy y matriz de confusión)
    python predecir.py ruta1.png ruta2.jpg  # clasifica imágenes individuales
"""
import csv
import sys
from pathlib import Path

import cv2
import joblib
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix, ConfusionMatrixDisplay

from procesamiento import cargar_particion, extraer_hog, leer_imagen

RUTA_MODELO = Path("modelo/modelo_residuos.joblib")
RESULTADOS = Path("resultados")


def cargar_modelo():
    if not RUTA_MODELO.exists():
        raise SystemExit("No existe el modelo. Ejecute primero: python entrenar_modelo.py")
    return joblib.load(RUTA_MODELO)


def clasificar_individuales(paquete, rutas):
    modelo = paquete["modelo"]
    for ruta in rutas:
        imagen = leer_imagen(ruta)
        if imagen is None:
            print(f"{ruta}: no es una imagen válida")
            continue
        pred = modelo.predict([extraer_hog(imagen)])[0]
        print(f"{ruta}: {pred}")


def guardar_mosaico(rutas, reales, predichas, destino, columnas=6):
    celdas = []
    for ruta, real, pred in zip(rutas, reales, predichas):
        img = cv2.resize(leer_imagen(ruta), (160, 160))
        color = (0, 150, 0) if real == pred else (0, 0, 220)
        img = cv2.copyMakeBorder(img, 0, 34, 0, 0, cv2.BORDER_CONSTANT, value=(255, 255, 255))
        cv2.putText(img, f"R: {real}", (3, 174), cv2.FONT_HERSHEY_SIMPLEX, 0.38, (0, 0, 0), 1)
        cv2.putText(img, f"P: {pred}", (3, 189), cv2.FONT_HERSHEY_SIMPLEX, 0.38, color, 1)
        celdas.append(img)
    while len(celdas) % columnas:
        celdas.append(np.full_like(celdas[0], 255))
    filas = [np.hstack(celdas[i:i + columnas]) for i in range(0, len(celdas), columnas)]
    cv2.imwrite(str(destino), np.vstack(filas))


def evaluar_test(paquete):
    modelo, clases = paquete["modelo"], paquete["clases"]
    X, y, rutas = cargar_particion("dataset", "test")
    pred = modelo.predict(X)
    RESULTADOS.mkdir(exist_ok=True)

    print(f"{'Archivo':<36}{'Real':<20}{'Predicción':<20}Resultado")
    with open(RESULTADOS / "predicciones_test.csv", "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(["archivo", "real", "prediccion", "correcto"])
        for ruta, real, p in zip(rutas, y, pred):
            ok = real == p
            print(f"{ruta.name:<36}{real:<20}{p:<20}{'OK' if ok else 'ERROR'}")
            w.writerow([ruta.name, real, p, ok])

    acc = accuracy_score(y, pred)
    cm = confusion_matrix(y, pred, labels=clases)
    reporte = classification_report(y, pred, labels=clases, zero_division=0)

    cabecera = " " * 20 + "".join(f"{c[:12]:>14}" for c in clases)
    filas = [f"{c:<20}" + "".join(f"{v:>14}" for v in fila) for c, fila in zip(clases, cm)]
    texto = (f"Accuracy en test: {acc:.3f} ({int(acc * len(y))}/{len(y)})\n\n"
             f"Matriz de confusión (filas = real, columnas = predicción):\n"
             + cabecera + "\n" + "\n".join(filas) + "\n\n" + reporte)
    print("\n" + texto)
    (RESULTADOS / "metricas_test.txt").write_text(texto, encoding="utf-8")

    fig, ax = plt.subplots(figsize=(7, 6))
    ConfusionMatrixDisplay(cm, display_labels=clases).plot(ax=ax, cmap="Blues", colorbar=False)
    ax.set_title(f"Matriz de confusión - test (accuracy {acc:.2f})")
    plt.xticks(rotation=30, ha="right")
    plt.tight_layout()
    plt.savefig(RESULTADOS / "matriz_confusion.png", dpi=120)

    guardar_mosaico(rutas, y, pred, RESULTADOS / "mosaico_predicciones.png")
    print("Evidencias guardadas en resultados/: predicciones_test.csv, metricas_test.txt, "
          "matriz_confusion.png, mosaico_predicciones.png")


def main():
    paquete = cargar_modelo()
    if len(sys.argv) > 1:
        clasificar_individuales(paquete, sys.argv[1:])
    else:
        evaluar_test(paquete)


if __name__ == "__main__":
    main()
