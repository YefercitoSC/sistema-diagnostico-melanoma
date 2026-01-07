# 🧬 Sistema de Diagnóstico de Melanoma por Expresión Génica

Este proyecto utiliza Machine Learning para clasificar muestras de melanoma (Normal/Benigno, Primario, Metastásico) basándose en niveles de expresión génica.

## 📂 Organización del Proyecto

El proyecto ha sido organizado para mantener un espacio de trabajo limpio:

- **`app.py`**: La aplicación principal (interfaz gráfica con Streamlit).
- **`proyecto_ordenado.py`**: El backend que contiene la lógica de entrenamiento, procesamiento de datos y predicción.
- **`modelos/`**: **(NUEVO)** Carpeta que contiene todos los archivos del modelo entrenado (`.pkl`).
    - `modelo_melanoma_final.pkl`
    - `scaler_melanoma.pkl`
    - `selector_melanoma.pkl`
    - `genes_seleccionados.pkl`
    - `columnas_referencia.pkl`
- **`muestras_prueba/`**: Carpeta para guardar archivos CSV de ejemplo.

## 🚀 Guía de Inicio Rápido

### 1. Instalar Requisitos

Asegúrate de tener Python instalado y ejecuta:

```bash
pip install streamlit pandas scikit-learn seaborn matplotlib requests
```

### 2. Ejecutar la Aplicación

Para iniciar la interfaz interactiva:

```bash
streamlit run app.py
```

O si tienes el archivo `run_app.bat`, simplemente haz doble clic en él.

### 3. Uso de la Aplicación

La aplicación tiene dos modos (seleccionables en la barra lateral):

1.  **Entrenamiento del Modelo**:
    *   Si es la primera vez o quieres actualizar el modelo, ve a esta sección.
    *   Haz clic en "Iniciar Entrenamiento Completo".
    *   El sistema descargará los datos, entrenará el modelo y guardará los archivos en la carpeta `modelos/`.

2.  **Predicción**:
    *   Sube un archivo CSV con datos de expresión génica.
    *   O usa la opción "Muestra de prueba aleatoria" para ver cómo funciona el sistema.

## ⚠️ Solución de Problemas

- **Error "Model files not found"**: Significa que no se encuentran los archivos `.pkl` en la carpeta `modelos/`. Ve a la pestaña "Entrenamiento" y ejecuta el entrenamiento nuevamente.
- **Error de importación**: Asegúrate de que `proyecto_ordenado.py` esté en la misma carpeta que `app.py`.

---
*Desarrollado para investigación biomédica.*
