"""Recorta con OpenCV las 32 celdas de cada hoja y les asigna su etiqueta.

Uso:
    python recortar_cuadricula.py          # modo manual: clic en las 4 esquinas de la cuadrícula
    python recortar_cuadricula.py --auto   # modo automático: usa solo los marcadores ArUco

Entradas:
    hojas/          hojas descargadas del generador (hoja_<id>.png)
    fotos_celular/  fotos tomadas con el celular a esas hojas mostradas en pantalla
    etiquetas/      etiquetas descargadas del generador (hoja_<id>.csv: fila, columna, clase)

Modo manual, por cada imagen:
  1. Se abre una ventana: haga clic en las 4 esquinas de la cuadrícula (en cualquier orden).
  2. Se muestra la vista previa rectificada con las 32 celdas marcadas.
     ENTER = aceptar | R = repetir | Z = deshacer último punto | S = saltar imagen | ESC = salir
  3. OpenCV recorta las 32 celdas y toma la clase de cada una desde etiquetas/hoja_<id>.csv.
Guarda cada celda en imagenes_recortadas/ como <clase>__h<id>__<origen><n>_f<fila>c<col>.png
y una imagen de control por hoja en resultados/recortes/.
"""
import argparse
import csv
from pathlib import Path

import cv2
import numpy as np

from procesamiento import (CLASES, EXTENSIONES, dibujar_cuadricula, leer_imagen, rectificar_hoja,
                           rectificar_por_esquinas, recortar_celdas)

FUENTES = {"gen": Path("hojas"), "cel": Path("fotos_celular")}
ETIQUETAS = Path("etiquetas")
DESTINO = Path("imagenes_recortadas")
CONTROL = Path("resultados/recortes")

VENTANA = "Recorte: clic en las 4 esquinas de la cuadricula"
VISTA = "Vista previa del recorte"
MAX_ANCHO, MAX_ALTO = 1280, 720      # tamaño máximo de la ventana en pantalla
TECLA_ENTER, TECLA_ESC = (13, 10), 27


class Salir(Exception):
    """El usuario pulsó ESC o cerró la ventana."""


def escribir(img, texto, y, color=(255, 255, 255)):
    cv2.putText(img, texto, (10, y), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 0, 0), 4, cv2.LINE_AA)
    cv2.putText(img, texto, (10, y), cv2.FONT_HERSHEY_SIMPLEX, 0.6, color, 1, cv2.LINE_AA)


def ajustar(img, max_ancho, max_alto):
    escala = min(1.0, max_ancho / img.shape[1], max_alto / img.shape[0])
    if escala < 1:
        img = cv2.resize(img, None, fx=escala, fy=escala, interpolation=cv2.INTER_AREA)
    return img, escala


def cerrar(ventana):
    try:
        cv2.destroyWindow(ventana)
    except cv2.error:
        pass


def recortar_manual(foto, nombre):
    """Muestra la imagen, recibe 4 clics y devuelve (hoja, hoja_id) o None si se salta."""
    vista, escala = ajustar(foto, MAX_ANCHO, MAX_ALTO)
    puntos = []
    resultado = None   # (hoja, hoja_id) cuando hay 4 puntos

    def clic(evento, x, y, flags, param):
        if evento == cv2.EVENT_LBUTTONDOWN and len(puntos) < 4:
            puntos.append((x, y))

    cv2.namedWindow(VENTANA, cv2.WINDOW_AUTOSIZE)
    cv2.setMouseCallback(VENTANA, clic)
    while True:
        lienzo = vista.copy()
        escribir(lienzo, f"{nombre} - puntos: {len(puntos)}/4", 25)
        escribir(lienzo, "Clic en las 4 esquinas | Z deshacer | R repetir | S saltar | ESC salir", 50)
        for i, p in enumerate(puntos):
            cv2.circle(lienzo, p, 6, (0, 0, 255), -1)
            cv2.putText(lienzo, str(i + 1), (p[0] + 8, p[1] - 8), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 255, 255), 2)
        if len(puntos) >= 2:
            cv2.polylines(lienzo, [np.int32(puntos)], len(puntos) == 4, (0, 255, 0), 2)
        cv2.imshow(VENTANA, lienzo)

        if len(puntos) == 4 and resultado is None:
            resultado = rectificar_por_esquinas(foto, np.float32(puntos) / escala)
            hoja, hoja_id = resultado
            previa, _ = ajustar(dibujar_cuadricula(hoja), 1000, 620)
            texto = f"Hoja {hoja_id:03d}" if hoja_id is not None else "Hoja: no identificada (se pedira en la terminal)"
            escribir(previa, texto, 25, (0, 255, 0) if hoja_id is not None else (0, 165, 255))
            escribir(previa, "ENTER aceptar | R repetir | S saltar | ESC salir", 50)
            cv2.imshow(VISTA, previa)

        tecla = cv2.waitKey(20) & 0xFF
        if cv2.getWindowProperty(VENTANA, cv2.WND_PROP_VISIBLE) < 1 or tecla == TECLA_ESC:
            raise Salir
        if tecla in (ord("z"), ord("Z")) and puntos:
            puntos.pop()
            resultado = None
            cerrar(VISTA)
        elif tecla in (ord("r"), ord("R")):
            puntos.clear()
            resultado = None
            cerrar(VISTA)
        elif tecla in (ord("s"), ord("S")):
            cerrar(VISTA)
            return None
        elif tecla in TECLA_ENTER and resultado is not None:
            cerrar(VISTA)
            return resultado


def pedir_id(nombre):
    while True:
        texto = input(f"  No se pudo leer el número de hoja de {nombre}. Escríbalo (ej. 179) o deje vacío para saltar: ").strip()
        if not texto:
            return None
        if texto.isdigit():
            return int(texto)


def leer_etiquetas(hoja_id):
    """Devuelve {(fila, col): clase} (base 0) desde etiquetas/hoja_<id>.csv, o None si no existe."""
    ruta = ETIQUETAS / f"hoja_{hoja_id:03d}.csv"
    if not ruta.exists():
        return None
    with open(ruta, newline="", encoding="utf-8") as f:
        etiquetas = {(int(r["fila"]) - 1, int(r["columna"]) - 1): r["clase"].strip() for r in csv.DictReader(f)}
    desconocidas = set(etiquetas.values()) - set(CLASES)
    if desconocidas or len(etiquetas) != 32:
        raise SystemExit(f"{ruta} no es válido (clases desconocidas: {desconocidas}, celdas: {len(etiquetas)})")
    return etiquetas


def main():
    parser = argparse.ArgumentParser(description="Recorta las celdas de las hojas 4x8.")
    parser.add_argument("--auto", action="store_true", help="Recorte automático con marcadores ArUco, sin ventana.")
    args = parser.parse_args()

    DESTINO.mkdir(exist_ok=True)
    CONTROL.mkdir(parents=True, exist_ok=True)
    # Se reprocesan todas las imágenes en cada ejecución: se eliminan los recortes anteriores
    for anterior in list(DESTINO.glob("*.png")) + list(CONTROL.glob("*.jpg")):
        anterior.unlink()

    procesadas, errores, celdas = 0, 0, 0
    try:
        for fuente, carpeta in FUENTES.items():
            if not carpeta.is_dir():
                print(f"[AVISO] No existe la carpeta {carpeta}/, se omite")
                continue
            imagenes = sorted(p for p in carpeta.iterdir() if p.suffix.lower() in EXTENSIONES)
            print(f"\n{carpeta}/: {len(imagenes)} imágenes")
            for n, ruta in enumerate(imagenes, start=1):
                foto = leer_imagen(ruta)
                if foto is None:
                    print(f"  [ERROR] {ruta.name}: no se pudo leer (use JPG o PNG)")
                    errores += 1
                    continue

                if args.auto:
                    hoja, hoja_id, error = rectificar_hoja(foto)
                    if hoja is None:
                        print(f"  [ERROR] {ruta.name}: {error}")
                        errores += 1
                        continue
                else:
                    resultado = recortar_manual(foto, ruta.name)
                    if resultado is None:
                        print(f"  [SALTADA] {ruta.name}")
                        continue
                    hoja, hoja_id = resultado
                    if hoja_id is None:
                        hoja_id = pedir_id(ruta.name)
                        if hoja_id is None:
                            print(f"  [SALTADA] {ruta.name}")
                            continue

                etiquetas = leer_etiquetas(hoja_id)
                if etiquetas is None:
                    print(f"  [ERROR] {ruta.name}: hoja {hoja_id:03d} sin etiquetas "
                          f"(falta {ETIQUETAS}/hoja_{hoja_id:03d}.csv)")
                    errores += 1
                    continue
                for f, c, celda in recortar_celdas(hoja):
                    nombre = f"{etiquetas[(f, c)]}__h{hoja_id:03d}__{fuente}{n:02d}_f{f + 1}c{c + 1}.png"
                    cv2.imwrite(str(DESTINO / nombre), celda)
                cv2.imwrite(str(CONTROL / f"h{hoja_id:03d}_{fuente}{n:02d}_{ruta.stem}.jpg"), dibujar_cuadricula(hoja))
                procesadas += 1
                celdas += 32
                print(f"  [OK]    {ruta.name} -> hoja {hoja_id:03d}: 32 celdas recortadas")
    except Salir:
        print("\nProceso interrumpido por el usuario (ESC). Los recortes hechos hasta aquí se conservan.")
    finally:
        cv2.destroyAllWindows()

    print(f"\nImágenes procesadas: {procesadas} | Con error: {errores} | Celdas: {celdas} en {DESTINO}/")
    print(f"Imágenes de control en {CONTROL}/")


if __name__ == "__main__":
    main()
