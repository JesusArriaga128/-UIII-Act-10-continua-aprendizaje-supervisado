import os
import pandas as pd
from sklearn.preprocessing import StandardScaler
from sklearn.semi_supervised import LabelSpreading
## Jesus Arriaga 0019

# 1. Definir rutas dentro de la carpeta datos-0019
carpeta_datos = os.path.join(os.path.dirname(__file__), "datos-0019")
os.makedirs(carpeta_datos, exist_ok=True)

ruta_csv_entrada = os.path.join(carpeta_datos, "fraude_seguro.csv")
ruta_csv_salida = os.path.join(carpeta_datos, "resultados_fraude.csv")

# 2. Crear y guardar los datos originales en CSV (UTF-8)
datos_fraude_seguro = {
    "Poliza_ID": [f"SEG-{i:03d}" for i in range(1, 13)],
    "Reclamos_Anuales": [1, 0, 8, 10, 1, 1, 0, 2, 9, 11, 7, 9],
    "Monto_Reclamado_USD": [300, 150, 12000, 15000, 250, 400, 100, 350, 13500, 14500, 11000, 16000],
    "Etiqueta": [0, 0, 1, 1, -1, -1, -1, -1, -1, -1, -1, -1]  # 0=Válido, 1=Fraude, -1=Sin etiquetar
}

pd.DataFrame(datos_fraude_seguro).to_csv(ruta_csv_entrada, index=False, encoding="utf-8")

# 3. Leer el archivo CSV generado
df = pd.read_csv(ruta_csv_entrada)

# 4. Separar características (X) y etiquetas (y), y escalar
X = df[["Reclamos_Anuales", "Monto_Reclamado_USD"]]
y = df["Etiqueta"]

scaler = StandardScaler()
X_scaled = scaler.fit_transform(X)

# 5. Entrenar modelo semisupervisado
modelo = LabelSpreading(kernel="knn", n_neighbors=3)
modelo.fit(X_scaled, y)

# 6. Agregar predicciones y guardar el CSV final
df["Prediccion"] = modelo.transduction_
df["Resultado"] = df["Prediccion"].map({0: "Válido", 1: "Fraude"})

df.to_csv(ruta_csv_salida, index=False, encoding="utf-8")

print("=== TABLA DE RESULTADOS ===")
print(df.to_string(index=False))
print(f"\nArchivos guardados correctamente en:\n- {ruta_csv_entrada}\n- {ruta_csv_salida}")
print('Jesus Arriaga 0019')