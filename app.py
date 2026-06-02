import streamlit as st
import numpy as np
import cv2
import matplotlib.pyplot as plt

from PIL import Image

from procesamiento import (
    convertir_hsv,
    convertir_lab,
    aplicar_clahe,
    ecualizacion_global,
    brillo_contraste,
    gamma_correction,

    canales_rgb,
    canales_hsv,
    canales_lab,
    canales_ycrcb,

    correlacion_canales,
    calcular_estadisticas,

    negativa,
    log_transform,

    filtro_promedio,
    filtro_gaussiano,
    filtro_laplaciano,

    espectro_fourier,
    filtro_pasa_bajas,
    filtro_pasa_altas
)

from segmentacion import (
    segmentar_otsu,
    aplicar_morfologia, 
    erosion,
    dilatacion
)

from caracteristicas import (
    extraer_caracteristicas
)

from clasificacion import (
    entrenar_modelo,
    predecir
)


st.set_page_config(
    page_title="Interfaz Proyecto",
    layout="wide"
)

st.title("Detección de Objetos de Uso Cotidiano en el Entorno Universitario")

st.write(
    "Procesamiento de Imágenes"
)

st.sidebar.title("Pipeline")

etapa = st.sidebar.radio(
    "Selecciona una etapa",
    [
        "Espacios de color",
        "Estadísticas",
        "Mejoramiento",
        "LUT",
        "Filtros espaciales",
        "Fourier",
        "Segmentación",
        "Morfología",
        "Características",
        "Clasificación"
    ]
)

# Cargar imagen
uploaded = st.file_uploader(
    "Sube una imagen",
    type=["jpg", "jpeg", "png"]
)

# Procesamiento
if uploaded:

    image = Image.open(uploaded)
    image = np.array(image)

    st.subheader("Imagen Original")

    col1, col2, col3 = st.columns([1,2,1])

    with col2:  

      st.image(
        image,
        width=300
      )

    # Espacios de Color
    if etapa == "Espacios de color":

        st.subheader(
        "Espacios de Color"
        )

        espacio = st.selectbox(
            "Selecciona un espacio de color",
            ["RGB", "HSV", "LAB", "YCrCb"]
        )

        if espacio == "RGB":

            r, g, b = canales_rgb(image)

            col1, col2, col3 = st.columns(3)

            with col1:
                st.image(r, caption="Canal R")

            with col2:
                st.image(g, caption="Canal G")

            with col3:
                st.image(b, caption="Canal B")

        elif espacio == "HSV":

            h, s, v = canales_hsv(image)

            col1, col2, col3 = st.columns(3)

            with col1:
                st.image(h, caption="Canal H")

            with col2:
                st.image(s, caption="Canal S")

            with col3:
                st.image(v, caption="Canal V")

        elif espacio == "LAB":

            l, a, b = canales_lab(image)

            col1, col2, col3 = st.columns(3)

            with col1:
                st.image(l, caption="Canal L")

            with col2:
                st.image(a, caption="Canal A")

            with col3:
                st.image(b, caption="Canal B")

        else:

            y, cr, cb = canales_ycrcb(image)

            col1, col2, col3 = st.columns(3)

            with col1:
                st.image(y, caption="Canal Y")

            with col2:
                st.image(cr, caption="Canal Cr")

            with col3:
                st.image(cb, caption="Canal Cb")

    # Estadísticas
    elif etapa == "Estadísticas":

        gray = cv2.cvtColor(
            image,
            cv2.COLOR_RGB2GRAY
        )

        stats = calcular_estadisticas(
            gray
        )

        fig, ax = plt.subplots(
            figsize=(4,2)
        )

        ax.hist(
            gray.ravel(),
            bins=256
        )

        st.subheader(
        "Histograma"
        )

        st.pyplot(fig)

        st.subheader(
            "Estadísticas"
        )

        st.write(stats)

        r,g,b = canales_rgb(image)

        corr_rg = correlacion_canales(r,g)
        corr_rb = correlacion_canales(r,b)
        corr_gb = correlacion_canales(g,b)

        st.subheader(
            "Correlación RGB"
        )

        st.write(
            f"R-G: {corr_rg:.3f}"
        )

        st.write(
            f"R-B: {corr_rb:.3f}"
        )

        st.write(
            f"G-B: {corr_gb:.3f}"
        )

    # Mejoramiento
    elif etapa == "Mejoramiento":

        gray = cv2.cvtColor(
            image,
            cv2.COLOR_RGB2GRAY
        )

        ecualizada = ecualizacion_global(
            image
        )

        clahe = cv2.createCLAHE(
            clipLimit=2.0,
            tileGridSize=(8,8)
        )

        clahe_img = clahe.apply(
            gray
        )

        mejorada = cv2.convertScaleAbs(
            clahe_img,
            alpha=1.2,
            beta=20
        )

        st.subheader(
            "Mejoramiento de Imagen"
        )

        col1,col2,col3,col4 = st.columns(4)

        with col1:
            st.image(
                gray,
                caption="Original"
            )

        with col2:
            st.image(
                ecualizada,
                caption="Ecualización"
            )

        with col3:
            st.image(
                clahe_img,
                caption="CLAHE"
            )

        with col4:
            st.image(
                mejorada,
                caption="Brillo+Contraste"
            )

    # LUT
    elif etapa == "LUT":

        gray = cv2.cvtColor(
            image,
            cv2.COLOR_RGB2GRAY
        )

        st.subheader(
          "Transformaciones LUT"
        )

        col1, col2, col3 = st.columns(3)

        with col1:

            st.image(
                negativa(gray),
                caption="Negativa"
            )

        with col2:

            st.image(
                log_transform(gray),
                caption="Logarítmica"
            )

        with col3:

            st.image(
                gamma_correction(gray),
                caption="Gamma"
            )

    # Filtros Espaciales
    elif etapa == "Filtros espaciales":

        st.subheader(
        "Filtros Espaciales"
        )

        gray = cv2.cvtColor(
            image,
            cv2.COLOR_RGB2GRAY
        )

        filtro = st.selectbox(

            "Selecciona filtro",

            [
                "Promedio",
                "Gaussiano",
                "Laplaciano"
            ]
        )
        
        if filtro == "Promedio":

            resultado = filtro_promedio(
                gray
            )

        elif filtro == "Gaussiano":

            resultado = filtro_gaussiano(
                gray
            )

        else:

            resultado = filtro_laplaciano(
                gray
            )

        st.image(
            resultado,
            caption=filtro,
            width=300
        )

    # Fourier
    elif etapa == "Fourier":

        st.subheader(
        "Fourier"
        )

        opcion = st.selectbox(

            "Selecciona visualización",

            [
                "Espectro",
                "Pasa Bajas",
                "Pasa Altas"
            ]
        )

        if opcion == "Espectro":

            resultado = espectro_fourier(
                image
            )

        elif opcion == "Pasa Bajas":

            resultado = filtro_pasa_bajas(
                image
            )

        else:

            resultado = filtro_pasa_altas(
                image
            )

        col1,col2,col3 = st.columns(
            [1,2,1]
        )

        with col2:

            st.image(
                resultado,
                width=300,
                clamp=True
            )

 
    # Segmentación
    elif etapa == "Segmentación":

        st.subheader(
        "Segmentación"
        )

        metodo = st.selectbox(

            "Método de Segmentación",

            [
                "Otsu",
                "Manual"
            ]
        )

        gray = cv2.cvtColor(
            image,
            cv2.COLOR_RGB2GRAY
        )

        if metodo == "Otsu":

            umbral, mask = cv2.threshold(

                gray,
                0,
                255,
                cv2.THRESH_BINARY +
                cv2.THRESH_OTSU
            )

            st.write(
                f"Umbral Otsu: {umbral:.2f}"
            )

        else:

            valor = st.slider(

                "Selecciona umbral",
                0,
                255,
                127
            )

            _, mask = cv2.threshold(

                gray,
                valor,
                255,
                cv2.THRESH_BINARY
            )

        st.image(

            mask,
            caption="Máscara Segmentada",
            width=400
        )

    # Morfología
    elif etapa == "Morfología":

        st.subheader(
        "Morfología"
        )

        umbral, mask = segmentar_otsu(
            image
        )

        ero = erosion(mask)

        dil = dilatacion(mask)

        morf = aplicar_morfologia(
            mask
        )

        col1,col2,col3,col4 = st.columns(4)

        with col1:

            st.image(
                mask,
                caption="Original"
            )

        with col2:

            st.image(
                ero,
                caption="Erosión"
            )

        with col3:

            st.image(
                dil,
                caption="Dilatación"
            )

        with col4:

            st.image(
                morf,
                caption="Apertura+Cierre"
            )

    # Características
    elif etapa == "Características":

        st.subheader(
        "Características"
        )

        umbral, mask = segmentar_otsu(
            image
        )

        morf = aplicar_morfologia(
            mask
        )

        features = extraer_caracteristicas(
            morf
        )

        if features:

            st.table({

                "Característica":[
                    "Área",
                    "Perímetro",
                    "Relación Ancho/Alto",
                    "Circularidad",
                    "Ancho del Objeto",
                    "Alto del Objeto"
                ],

                "Valor":[
                    round(features[0],2),
                    round(features[1],2),
                    round(features[2],2),
                    round(features[3],2),
                    int(features[4]),
                    int(features[5]),
                ]
            })

    # Clasificación
    elif etapa == "Clasificación":


        modelo, scaler, accuracy = entrenar_modelo(
            "dataset"
        )

        umbral, mask = segmentar_otsu(
            image
        )

        morf = aplicar_morfologia(
            mask
        )

        st.image(
         morf,
         caption="Máscara usada para extraer características",
         width=250
        )

        features = extraer_caracteristicas(
            morf
        )

        if features:

            clase = predecir(
                modelo,
                scaler,
                features
            )

            st.success(
                f"Clase detectada: {clase}"
            )

            st.write(
                f"Precisión del Modelo: {accuracy:.2f}"
            )