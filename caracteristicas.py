import cv2
import numpy as np

# Extraer características geométricas
def extraer_caracteristicas(mask):

    contornos, _ = cv2.findContours(
        mask,
        cv2.RETR_EXTERNAL,
        cv2.CHAIN_APPROX_SIMPLE
    )

    if len(contornos) == 0:

        return None


    # Contorno principal
    c = max(
        contornos,
        key=cv2.contourArea
    )

    # Área
    area = cv2.contourArea(c)

    # Perímetro
    perimetro = cv2.arcLength(
        c,
        True
    )

    # Bounding Box
    x, y, w, h = cv2.boundingRect(c)

    # Aspect Ratio
    aspect_ratio = float(w) / (h + 0.0001)

    # Circularidad
    circularidad = ( 4 * np.pi * area) / ((perimetro ** 2) + 0.0001)

    # Vector de características
    return [
        area,           # 0
        perimetro,      # 1
        aspect_ratio,   # 2
        circularidad,   # 3            
        w,              # 4
        h               # 5
    ]