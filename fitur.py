import numpy as np
import pandas as pd

NAMA_FITUR = ["fixed acidity", "volatile acidity", "citric acid", "residual sugar",
              "chlorides", "free sulfur dioxide", "total sulfur dioxide", "density",
              "pH", "sulphates", "alcohol"]


def tambah_fitur(X):
    """Feature engineering: dipakai di dalam Pipeline (saat training dan di aplikasi)."""
    X = pd.DataFrame(X, columns=NAMA_FITUR).copy()
    X["rasio_sulfur_bebas"] = X["free sulfur dioxide"] / X["total sulfur dioxide"]
    X["total_asam"] = X["fixed acidity"] + X["volatile acidity"] + X["citric acid"]
    X["alkohol_x_sulfat"] = X["alcohol"] * X["sulphates"]
    return X
