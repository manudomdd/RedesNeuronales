import numpy as np  # Corregido
import matplotlib.pyplot as plt

from tensorflow.keras.datasets import cifar10
from tensorflow.keras.models import Sequential
from tensorflow.keras.layers import Dense, Flatten  # Corregido
from tensorflow.keras.utils import to_categorical   # Corregido

import matplotlib
matplotlib.use('TkAgg')  # Esto le obliga a abrir una ventana real
import matplotlib.pyplot as plt

# 1. Cargar el conjunto de datos
(x_train, y_train), (x_test, y_test) = cifar10.load_data()

# --- ESTO FALTABA EN TU CÓDIGO ---
# Normalizar las imágenes (pasar de 0-255 a 0-1)
x_train = x_train.astype('float32') / 255
x_test = x_test.astype('float32') / 255

# Convertir etiquetas a categorías (One-hot encoding)
y_train_cat = to_categorical(y_train, 10)
y_test_cat = to_categorical(y_test, 10)
# ---------------------------------

# 2. Modelo base
modelo_base = Sequential()
modelo_base.add(Flatten(input_shape=(32, 32, 3)))
modelo_base.add(Dense(64, activation='relu'))
modelo_base.add(Dense(10, activation='softmax'))

modelo_base.compile(optimizer='adam', loss='categorical_crossentropy', metrics=['accuracy'])

print("Entrenando el modelo básico...")
modelo_base.fit(x_train, y_train_cat, epochs=10, batch_size=32, validation_split=0.1)

# 3. Modelo mejorado
modelo_mejorado = Sequential([
    Flatten(input_shape=(32, 32, 3)),
    Dense(512, activation='relu'), 
    Dense(256, activation='relu'), 
    Dense(128, activation='relu'), 
    Dense(10, activation='softmax')
])

modelo_mejorado.compile(optimizer='adam', loss='categorical_crossentropy', metrics=['accuracy'])

print("Entrenando el modelo mejorado...")
modelo_mejorado.fit(x_train, y_train_cat, epochs=20, batch_size=32, validation_split=0.1)

# 4. Evaluación y predicciones
score = modelo_mejorado.evaluate(x_test, y_test_cat, verbose=0)
print(f"\nPrecisión en el conjunto de test: {score[1]*100:.2f}%")

nombres_clases = ['avión', 'coche', 'pájaro', 'gato', 'ciervo', 'perro', 'rana', 'caballo', 'barco', 'camión']
predicciones = modelo_mejorado.predict(x_test)

# Visualización
plt.figure(figsize=(12,12))
for i in range(25):
    plt.subplot(5, 5, i+1)
    plt.xticks([]); plt.yticks([])
    plt.imshow(x_test[i])
    clase_real = nombres_clases[y_test[i][0]]
    clase_predicha = nombres_clases[np.argmax(predicciones[i])]
    color = 'green' if clase_real == clase_predicha else 'red'
    plt.xlabel(f"Real: {clase_real}\nPred: {clase_predicha}", color=color)
plt.tight_layout()
plt.show(block=true)