import os
import cv2
import numpy as np
import pandas as pd

from sklearn.model_selection import train_test_split
from sklearn.neighbors import KNeighborsClassifier
from sklearn.metrics import accuracy_score
from sklearn.preprocessing import StandardScaler

from caracteristicas import extraer_caracteristicas
from segmentacion import (
    segmentar_otsu,
    aplicar_morfologia
)

# Entrenar modelo KNN
def entrenar_modelo(dataset_path):

    X = []
    y = []

    clases = os.listdir(dataset_path)

    for clase in clases:

        carpeta = os.path.join(
            dataset_path,
            clase
        )

        for archivo in os.listdir(carpeta):

            ruta = os.path.join(
                carpeta,
                archivo
            )

            image = cv2.imread(ruta)

            image = cv2.cvtColor(
                image,
                cv2.COLOR_BGR2RGB
            )

            umbral, mask = segmentar_otsu(image)

            mask = aplicar_morfologia(mask)

            features = extraer_caracteristicas(mask)

            if features is not None:

                X.append(features)

                y.append(clase)

    X = np.array(X)

    y = np.array(y)

    scaler = StandardScaler()

    X = scaler.fit_transform(X)

    X_train, X_test, y_train, y_test = train_test_split(
        X,
        y,
        test_size=0.15,
        random_state=42
    )

    modelo = KNeighborsClassifier(
        n_neighbors=5
    )

    modelo.fit(
        X_train,
        y_train
    )

    pred = modelo.predict(X_test)

    accuracy = accuracy_score(
        y_test,
        pred
    )

    return modelo, scaler, accuracy

# Predecir clase
def predecir(
    modelo,
    scaler,
    features
):
    features = scaler.transform(
       [features]
    )

    pred = modelo.predict(
        features
    )

    return pred[0]