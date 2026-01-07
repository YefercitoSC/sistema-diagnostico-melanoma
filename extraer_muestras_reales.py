import pandas as pd
import numpy as np
import pickle
import os
import proyecto_ordenado as backend

def extraer_muestras_por_tipo():
    print("Cargando dataset original (esto puede tardar unos segundos)...")
    
    # 1. Asegurar datos
    backend.download_data()
    X, y, conditions = backend.load_and_parse_data()
    
    # 2. Cargar columnas esperadas por el modelo
    path_cols = os.path.join('modelos', 'columnas_referencia.pkl')
    if not os.path.exists(path_cols):
        print("Error: No se encontró referencias del modelo.")
        return

    with open(path_cols, 'rb') as f:
        columnas_ref = pickle.load(f)
        
    print(f"\nColumnas requeridas por el modelo: {len(columnas_ref)}")
    
    # 3. Mapeo de clases
    clases = {
        0: "Normal_Benigno",
        1: "Melanoma_Primario",
        2: "Melanoma_Metastasico"
    }
    
    if not os.path.exists('muestras_prueba'):
        os.makedirs('muestras_prueba')

    # 4. Extraer y guardar una muestra de cada tipo
    for codigo, nombre in clases.items():
        print(f"\nBuscando muestra para: {nombre}...")
        
        # Encontrar índices que coincidan con la clase
        indices = np.where(y == codigo)[0]
        
        if len(indices) > 0:
            # Tomamos el primero
            idx = indices[0]
            sample_row = X.iloc[[idx]] # Mantener como DataFrame
            
            # Filtrar SOLO las columnas que el modelo espera (y en el orden correcto)
            # Manejo de columnas faltantes si el dataset crudo difiere (raro, pero posible)
            # Como X viene del mismo raw file, debería tener todas las columnas. 
            # El subset es para quitar las que ANOVA/Varianza eliminaron.
            try:
                sample_ready = sample_row[columnas_ref]
                
                filename = f"muestras_prueba/muestra_real_{nombre}.csv"
                sample_ready.to_csv(filename, index=False)
                print(f"Guardado: {filename}")
                
            except KeyError as e:
                print(f"⚠️ Error: Columnas faltantes en el raw data para {nombre}. {e}")
        else:
            print(f"⚠️ No se encontraron muestras para la clase {nombre} en el dataset.")

if __name__ == "__main__":
    extraer_muestras_por_tipo()
