import proyecto_ordenado as backend
import pandas as pd
import numpy as np
import os

def generar_muestras():
    print("Iniciando generación de muestras de prueba...")
    
    # 1. Asegurar datos
    backend.download_data()
    X, y, conditions = backend.load_and_parse_data()
    
    # 2. Preprocesar para tener el formato exacto que espera la App
    X_normalized, scaler, X_iqr = backend.preprocess_data(X)
    
    # X_iqr tiene los datos limpios pero SIN normalizar (la app normaliza internamente con el scaler cargado)
    # Sin embargo, el scaler espera las columnas de X_iqr.
    # Así que guardaremos muestras de X_iqr.
    
    output_dir = "muestras_prueba"
    if not os.path.exists(output_dir):
        os.makedirs(output_dir)
        
    clases = {0: "Normal_Benigno", 1: "Melanoma_Primario", 2: "Melanoma_Metastasico"}
    
    samples_created = 0
    
    for clase_id, nombre_clase in clases.items():
        # Buscar índices de esta clase
        indices = np.where(y == clase_id)[0]
        
        if len(indices) > 0:
            # Tomar la primera muestra de esta clase
            idx = indices[0]
            muestra = X_iqr.iloc[idx]
            
            # Guardar como CSV (formato: genes en columnas, 1 fila)
            # Transponemos para que sea fácil de ver, o lo dejamos como fila única?
            # La app usa pd.read_csv. Si es fila única: header=columns.
            
            filename = f"{output_dir}/muestra_{nombre_clase}.csv"
            
            # Guardar como DataFrame de una fila
            pd.DataFrame([muestra]).to_csv(filename, index=False)
            
            print(f"✔ Generada: {filename}")
            samples_created += 1
            
            # Generar una segunda muestra 'raw' (sin procesar) si fuera necesario, 
            # pero por ahora nuestra app prefiere preprocesada/compatible con columnas.
            
    print(f"\nSe han generado {samples_created} archivos en la carpeta '{output_dir}'.")

if __name__ == "__main__":
    generar_muestras()
