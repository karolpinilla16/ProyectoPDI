import cv2
import numpy as np

# Segmentación automática Otsu
def segmentar_otsu(image):

    gray = cv2.cvtColor(
        image,
        cv2.COLOR_RGB2GRAY
    )

    umbral, otsu = cv2.threshold(
    gray,
    0,
    255,
    cv2.THRESH_BINARY_INV +
    cv2.THRESH_OTSU
    )

    return umbral, otsu

# Operaciones morfológicas
def aplicar_morfologia(mask):

    kernel = np.ones(
        (5,5),
        np.uint8
    )

    opening = cv2.morphologyEx(
        mask,
        cv2.MORPH_OPEN,
        kernel
    )

    closing = cv2.morphologyEx(
        opening,
        cv2.MORPH_CLOSE,
        kernel
    )

    return closing

def erosion(mask):

    kernel = np.ones(
        (5,5),
        np.uint8
    )

    return cv2.erode(
        mask,
        kernel,
        iterations=1
    )

def dilatacion(mask):

    kernel = np.ones(
        (5,5),
        np.uint8
    )

    return cv2.dilate(
        mask,
        kernel,
        iterations=1
    )

