"""Entrena un clasificador HOG + SVM con dataset/train y guarda el modelo.

Uso:
    python entrenar_modelo.py
"""
from collections import Counter
from pathlib import Path

import joblib
from sklearn.model_selection import StratifiedGroupKFold, cross_val_score
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC

from procesamiento import CLASES, TAMANO, cargar_particion

RUTA_MODELO = Path("modelo/modelo_residuos.joblib")


def main():
    print("Cargando imágenes de entrenamiento y extrayendo HOG...")
    X, y, rutas = cargar_particion("dataset", "train")
    # Grupo = hoja de origen (la hoja descargada y su foto del celular tienen los mismos objetos)
    grupos = [r.stem.split("__")[1] for r in rutas]
    print(f"  {len(X)} imágenes, {X.shape[1]} características por imagen")
    for clase, n in Counter(y).items():
        print(f"  {clase:<20}{n}")

    # Escalado + SVM lineal (adecuado para vectores HOG de alta dimensión y pocos datos)
    modelo = make_pipeline(StandardScaler(), SVC(kernel="linear", C=1.0))

    # Validación cruzada sobre train solo como referencia (no usa las imágenes de test).
    # Se agrupa por hoja para que una misma hoja no quede a la vez en entrenamiento y validación.
    k = min(5, len(set(grupos)))
    if k >= 2:
        cv = StratifiedGroupKFold(n_splits=k, shuffle=True, random_state=42)
        puntajes = cross_val_score(modelo, X, y, groups=grupos, cv=cv)
        print(f"\nAccuracy en validación cruzada ({k} folds por hoja, train): {puntajes.mean():.3f} +/- {puntajes.std():.3f}")

    modelo.fit(X, y)
    print(f"Accuracy sobre train: {modelo.score(X, y):.3f}")

    RUTA_MODELO.parent.mkdir(exist_ok=True)
    joblib.dump({"modelo": modelo, "clases": CLASES, "tamano": TAMANO}, RUTA_MODELO)
    print(f"\nModelo guardado en {RUTA_MODELO}")


if __name__ == "__main__":
    main()
