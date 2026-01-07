import pandas as pd
import numpy as np
import pickle
import os

def generar_muestra_valida():
    print("Cargando columnas de referencia...")
    path_cols = os.path.join('modelos', 'columnas_referencia.pkl')
    
    if not os.path.exists(path_cols):
        print(f"Error: No se encontró {path_cols}. Asegúrate de haber entrenado el modelo primero.")
        return

    with open(path_cols, 'rb') as f:
        columnas = pickle.load(f)
    
    print(f"Generando datos para {len(columnas)} genes...")
    
    # Generar valores aleatorios simulando expresión normalizada (entre -2 y 2 aprox)
    # Nota: Estos valores son sintéticos y probablemente den un resultado aleatorio,
    # pero estructuralmente funcionarán con el modelo.
    datos = np.random.normal(0, 1, size=(1, len(columnas)))
    
    df = pd.DataFrame(datos, columns=columnas)
    
    output_path = os.path.join('muestras_prueba', 'muestra_valida.csv')
    df.to_csv(output_path, index=False)
    
    print(f"Archivo generado exitosamente: {output_path}")
    print("Este archivo puede ser subido a la app para probar la predicción.")

if __name__ == "__main__":
    generar_muestra_valida()
