"""Valida las celdas recortadas y las organiza en dataset/train y dataset/test.

Uso:
    python preparar_dataset.py
    python preparar_dataset.py --limpiar

Los archivos deben llamarse <clase>__h<id>__<origen>.png (los genera recortar_cuadricula.py).
La separación se hace por HOJA completa: aproximadamente 2 de cada 6 hojas van a prueba
(proporción 4:2). La hoja descargada y las fotos del celular de esa misma hoja contienen los
mismos objetos, por eso siempre quedan juntas en entrenamiento o en prueba.
"""
import argparse
import hashlib
import random
import shutil
from collections import defaultdict
from pathlib import Path

from procesamiento import CLASES, EXTENSIONES, leer_imagen

MIN_POR_CLASE = 6
MIN_LADO = 32


def main():
    parser = argparse.ArgumentParser(description="Organiza el dataset en train/test.")
    parser.add_argument("--origen", default="imagenes_recortadas")
    parser.add_argument("--destino", default="dataset")
    parser.add_argument("--semilla", type=int, default=42)
    parser.add_argument("--limpiar", action="store_true",
                        help="Borra dataset/train y dataset/test antes de copiar.")
    args = parser.parse_args()

    origen, destino = Path(args.origen), Path(args.destino)
    if not origen.is_dir():
        raise SystemExit(f"No existe la carpeta de origen: {origen}")

    for particion in ("train", "test"):
        carpeta = destino / particion
        if carpeta.exists() and any(carpeta.rglob("*.*")):
            if not args.limpiar:
                raise SystemExit(f"{carpeta} ya contiene imágenes. Ejecute con --limpiar para regenerarlo.")
            shutil.rmtree(carpeta)

    # 1) Lectura y validación con OpenCV
    por_hoja = defaultdict(list)          # hoja -> [(clase, ruta)]
    hashes = set()
    invalidas = duplicadas = desconocidas = 0
    for ruta in sorted(origen.iterdir()):
        if ruta.suffix.lower() not in EXTENSIONES:
            continue
        partes = ruta.stem.split("__")
        if len(partes) != 3 or partes[0] not in CLASES:
            desconocidas += 1
            print(f"  [AVISO] Nombre no reconocido: {ruta.name}")
            continue
        clase, hoja = partes[0], partes[1]
        imagen = leer_imagen(ruta)
        if imagen is None or min(imagen.shape[:2]) < MIN_LADO:
            invalidas += 1
            print(f"  [AVISO] Imagen ilegible o demasiado pequeña: {ruta.name}")
            continue
        h = hashlib.md5(imagen.tobytes()).hexdigest()
        if h in hashes:
            duplicadas += 1
            print(f"  [AVISO] Imagen duplicada, se omite: {ruta.name}")
            continue
        hashes.add(h)
        por_hoja[hoja].append((clase, ruta))

    hojas = sorted(por_hoja)
    if len(hojas) < 2:
        raise SystemExit(f"Se necesitan al menos 2 hojas distintas (hay {len(hojas)}): "
                         "una para entrenamiento y otra para prueba.")

    # 2) Separación por hoja: ~2 de cada 6 hojas a prueba
    rng = random.Random(args.semilla)
    mezcladas = hojas[:]
    rng.shuffle(mezcladas)
    n_test = max(1, round(len(hojas) * 2 / 6))
    hojas_test = set(mezcladas[:n_test])

    conteo = {c: {"train": 0, "test": 0} for c in CLASES}
    for hoja, items in por_hoja.items():
        particion = "test" if hoja in hojas_test else "train"
        for clase, ruta in items:
            carpeta = destino / particion / clase
            carpeta.mkdir(parents=True, exist_ok=True)
            shutil.copy2(ruta, carpeta / ruta.name)
            conteo[clase][particion] += 1

    lineas = [f"Hojas de entrenamiento: {', '.join(h for h in hojas if h not in hojas_test)}",
              f"Hojas de prueba:        {', '.join(sorted(hojas_test))}", "",
              f"{'Clase':<20}{'Total':>8}{'Train':>8}{'Test':>8}"]
    tot = [0, 0]
    for clase in CLASES:
        tr, te = conteo[clase]["train"], conteo[clase]["test"]
        if tr + te < MIN_POR_CLASE or te < 2:
            raise SystemExit(f"La clase {clase} tiene {tr} de entrenamiento y {te} de prueba; "
                             f"se requieren al menos {MIN_POR_CLASE} en total y 2 de prueba.")
        lineas.append(f"{clase:<20}{tr + te:>8}{tr:>8}{te:>8}")
        tot = [tot[0] + tr, tot[1] + te]
    lineas.append(f"{'TOTAL':<20}{sum(tot):>8}{tot[0]:>8}{tot[1]:>8}")

    resumen = "\n".join(lineas)
    print("\nDistribución del dataset:\n" + resumen)
    print(f"\nInválidas: {invalidas} | Duplicadas: {duplicadas} | Sin clase: {desconocidas}")
    Path("resultados").mkdir(exist_ok=True)
    Path("resultados/distribucion_dataset.txt").write_text(resumen + "\n", encoding="utf-8")
    print("Resumen guardado en resultados/distribucion_dataset.txt")


if __name__ == "__main__":
    main()
