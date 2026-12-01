"""Valida las imágenes generadas y las organiza en dataset/train y dataset/test.

Uso:
    python preparar_dataset.py
    python preparar_dataset.py --origen imagenes_generadas --limpiar

Los archivos deben llamarse <clase>_<numero>.png (por ejemplo lata_aluminio_007.png).
Por cada clase se reservan 2 de cada 6 imágenes para prueba (proporción 4:2).
"""
import argparse
import hashlib
import random
import shutil
from pathlib import Path

from procesamiento import CLASES, EXTENSIONES, leer_imagen

MIN_POR_CLASE = 6
MIN_LADO = 32


def clase_desde_nombre(nombre):
    """lata_aluminio_007 -> lata_aluminio"""
    base = Path(nombre).stem
    return base.rsplit("_", 1)[0] if "_" in base else None


def main():
    parser = argparse.ArgumentParser(description="Organiza el dataset en train/test.")
    parser.add_argument("--origen", default="imagenes_generadas")
    parser.add_argument("--destino", default="dataset")
    parser.add_argument("--semilla", type=int, default=42)
    parser.add_argument("--limpiar", action="store_true",
                        help="Borra dataset/train y dataset/test antes de copiar.")
    args = parser.parse_args()

    origen, destino = Path(args.origen), Path(args.destino)
    if not origen.is_dir():
        raise SystemExit(f"No existe la carpeta de origen: {origen}")

    # Evitar mezclar con un dataset anterior
    for particion in ("train", "test"):
        carpeta = destino / particion
        if carpeta.exists() and any(carpeta.rglob("*.*")):
            if not args.limpiar:
                raise SystemExit(f"{carpeta} ya contiene imágenes. Ejecute con --limpiar para regenerarlo.")
            shutil.rmtree(carpeta)

    # 1) Lectura y validación con OpenCV
    por_clase = {c: [] for c in CLASES}
    hashes = set()
    invalidas = duplicadas = desconocidas = 0
    for ruta in sorted(origen.iterdir()):
        if ruta.suffix.lower() not in EXTENSIONES:
            continue
        clase = clase_desde_nombre(ruta.name)
        if clase not in por_clase:
            desconocidas += 1
            print(f"  [AVISO] Clase no reconocida en el nombre: {ruta.name}")
            continue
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
        por_clase[clase].append(ruta)

    # 2) Separación train/test por clase (4:2)
    rng = random.Random(args.semilla)
    lineas = [f"{'Clase':<20}{'Total':>8}{'Train':>8}{'Test':>8}"]
    tot = [0, 0, 0]
    for clase, rutas in por_clase.items():
        if len(rutas) < MIN_POR_CLASE:
            raise SystemExit(f"La clase {clase} tiene {len(rutas)} imágenes válidas; se requieren al menos {MIN_POR_CLASE}.")
        rng.shuffle(rutas)
        n_test = max(2, round(len(rutas) * 2 / 6))
        particiones = {"test": rutas[:n_test], "train": rutas[n_test:]}
        for particion, lista in particiones.items():
            carpeta = destino / particion / clase
            carpeta.mkdir(parents=True, exist_ok=True)
            for ruta in lista:
                shutil.copy2(ruta, carpeta / ruta.name)
        n_train = len(particiones["train"])
        lineas.append(f"{clase:<20}{len(rutas):>8}{n_train:>8}{n_test:>8}")
        tot = [tot[0] + len(rutas), tot[1] + n_train, tot[2] + n_test]
    lineas.append(f"{'TOTAL':<20}{tot[0]:>8}{tot[1]:>8}{tot[2]:>8}")

    resumen = "\n".join(lineas)
    print("\nDistribución del dataset:\n" + resumen)
    print(f"\nInválidas: {invalidas} | Duplicadas: {duplicadas} | Sin clase: {desconocidas}")

    Path("resultados").mkdir(exist_ok=True)
    Path("resultados/distribucion_dataset.txt").write_text(resumen + "\n", encoding="utf-8")
    print("Resumen guardado en resultados/distribucion_dataset.txt")


if __name__ == "__main__":
    main()
