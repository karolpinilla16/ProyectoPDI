import cv2
import numpy as np

# Espacios de color
def canales_rgb(image):

    r = image[:, :, 0]
    g = image[:, :, 1]
    b = image[:, :, 2]

    return r, g, b

def convertir_hsv(image):

    return cv2.cvtColor(
        image,
        cv2.COLOR_RGB2HSV
    )

def canales_hsv(image):

    hsv = convertir_hsv(image)

    h, s, v = cv2.split(hsv)

    return h, s, v

def convertir_lab(image):

    return cv2.cvtColor(
        image,
        cv2.COLOR_RGB2LAB
    )


def canales_lab(image):

    lab = convertir_lab(image)

    l, a, b = cv2.split(lab)

    return l, a, b


def canales_ycrcb(image):

    ycrcb = cv2.cvtColor(
        image,
        cv2.COLOR_RGB2YCrCb
    )

    y, cr, cb = cv2.split(ycrcb)

    return y, cr, cb

# Estadísticas
def calcular_estadisticas(canal):

    return {

        "Media":
        float(np.mean(canal)),

        "Desviacion":
        float(np.std(canal)),

        "Minimo":
        int(np.min(canal)),

        "Maximo":
        int(np.max(canal)),

        "Rango":
        int(np.max(canal) - np.min(canal))
    }

def correlacion_canales(c1, c2):

    return float(

        np.corrcoef(

            c1.flatten(),
            c2.flatten()

        )[0, 1]
    )

# Mejoramiento

def ecualizacion_global(image):

    gray = cv2.cvtColor(
        image,
        cv2.COLOR_RGB2GRAY
    )

    return cv2.equalizeHist(
        gray
    )

def aplicar_clahe(image):

    lab = convertir_lab(image)

    l, a, b = cv2.split(lab)

    clahe = cv2.createCLAHE(
        clipLimit=2.0,
        tileGridSize=(8, 8)
    )

    l_clahe = clahe.apply(l)

    resultado = cv2.merge(
        [l_clahe, a, b]
    )

    resultado = cv2.cvtColor(
        resultado,
        cv2.COLOR_LAB2RGB
    )

    return resultado

def brillo_contraste(
    image,
    alpha=1.2,
    beta=20
):

    return cv2.convertScaleAbs(
        image,
        alpha=alpha,
        beta=beta
    )

# Transformaciones LUT
def negativa(image):

    return 255 - image

def log_transform(image):

    image = image.astype(
        np.float32
    )

    resultado = np.log1p(
        image
    )

    resultado = cv2.normalize(

        resultado,
        None,
        0,
        255,
        cv2.NORM_MINMAX

    )

    return resultado.astype(
        np.uint8
    )

def gamma_correction(
    image,
    gamma=1.5
):

    invGamma = 1.0 / gamma

    tabla = np.array([

        ((i / 255.0) ** invGamma) * 255

        for i in np.arange(256)

    ]).astype("uint8")

    return cv2.LUT(
        image,
        tabla
    )

# Filtros Espaciales
def filtro_promedio(image):

    return cv2.blur(
        image,
        (5, 5)
    )

def filtro_gaussiano(image):

    return cv2.GaussianBlur(
        image,
        (5, 5),
        0
    )

def filtro_laplaciano(image):

    if len(image.shape) == 3:

        image = cv2.cvtColor(
            image,
            cv2.COLOR_RGB2GRAY
        )

    lap = cv2.Laplacian(
        image,
        cv2.CV_64F
    )

    return np.uint8(
        np.absolute(lap)
    )

# Fourier
def espectro_fourier(image):

    gray = cv2.cvtColor(
        image,
        cv2.COLOR_RGB2GRAY
    )

    f = np.fft.fft2(gray)

    fshift = np.fft.fftshift(f)

    magnitude = 20 * np.log(
        np.abs(fshift) + 1
    )

    magnitude = cv2.normalize(
        magnitude,
        None,
        0,
        255,
        cv2.NORM_MINMAX
    )

    return magnitude.astype(np.uint8)


def filtro_pasa_bajas(image):

    gray = cv2.cvtColor(
        image,
        cv2.COLOR_RGB2GRAY
    )

    f = np.fft.fft2(gray)

    fshift = np.fft.fftshift(f)

    rows, cols = gray.shape

    crow = rows // 2
    ccol = cols // 2

    mask = np.zeros(
        (rows, cols),
        np.uint8
    )

    mask[
        crow - 30:crow + 30,
        ccol - 30:ccol + 30
    ] = 1

    fshift = fshift * mask

    f_ishift = np.fft.ifftshift(
        fshift
    )

    img_back = np.fft.ifft2(
        f_ishift
    )

    img_back = np.abs(
        img_back
    )

    return img_back


def filtro_pasa_altas(image):

    gray = cv2.cvtColor(
        image,
        cv2.COLOR_RGB2GRAY
    )

    f = np.fft.fft2(gray)

    fshift = np.fft.fftshift(f)

    rows, cols = gray.shape

    crow = rows // 2
    ccol = cols // 2

    mask = np.ones(
        (rows, cols),
        np.uint8
    )

    mask[
        crow - 30:crow + 30,
        ccol - 30:ccol + 30
    ] = 0

    fshift = fshift * mask

    f_ishift = np.fft.ifftshift(
        fshift
    )

    img_back = np.fft.ifft2(
        f_ishift
    )

    img_back = np.abs(
        img_back
    )

    return img_back