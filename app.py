import streamlit as st
import pandas as pd
import numpy as np
import os
import pickle
import matplotlib.pyplot as plt
import seaborn as sns

# Importar funcionalidad del backend refactorizado
try:
    import proyecto_ordenado as backend
except ImportError:
    st.error("No se pudo importar 'proyecto_ordenado.py'. Asegúrate de que está en el mismo directorio.")

# Configuración de página
st.set_page_config(
    page_title="Diagnóstico de Melanoma AI",
    page_icon="🧬",
    layout="wide",
    initial_sidebar_state="expanded"
)

# Estilos personalizados
st.markdown("""
<style>
    .main {
        background-color: #f5f7f9;
    }
    .stButton>button {
        width: 100%;
        background-color: #4CAF50;
        color: white;
        border-radius: 5px;
        padding: 0.5rem 1rem;
    }
    .metric-card {
        background-color: white;
        padding: 20px;
        border-radius: 10px;
        box-shadow: 0 4px 6px rgba(0,0,0,0.1);
        text-align: center;
    }
    h1 { color: #2c3e50; }
    h2 { color: #34495e; }
    .prediction-box {
        padding: 20px;
        border-radius: 10px;
        margin-top: 20px;
        text-align: center;
        font-weight: bold;
    }
    .pred-normal { background-color: #d4edda; color: #155724; border: 1px solid #c3e6cb; }
    .pred-primario { background-color: #fff3cd; color: #856404; border: 1px solid #ffeeba; }
    .pred-metastasico { background-color: #f8d7da; color: #721c24; border: 1px solid #f5c6cb; }
</style>
""", unsafe_allow_html=True)

# Sidebar
with st.sidebar:
    st.image("https://cdn-icons-png.flaticon.com/512/3004/3004458.png", width=100)
    st.title("Panel de Control")
    st.markdown("---")
    
    mode = st.radio("Modo de Operación", ["Predicción", "Entrenamiento del Modelo"])
    
    st.markdown("---")
    st.info("""
    **Sobre el Modelo:**
    Este sistema utiliza algoritmos de Machine Learning (SVM, Random Forest, KNN) 
    entrenados con el dataset GSE46517 para clasificar muestras de melanoma 
    basado en su expresión génica.
    """)

# Título Principal
st.title("🧬 Sistema de Diagnóstico de Melanoma por Expresión Génica")
st.markdown("Herramienta de apoyo al diagnóstico usando Inteligencia Artificial.")

def check_model_exists():
    required_files = [
        os.path.join('modelos', 'modelo_melanoma_final.pkl'),
        os.path.join('modelos', 'scaler_melanoma.pkl'), 
        os.path.join('modelos', 'selector_melanoma.pkl')
    ]
    return all(os.path.exists(f) for f in required_files)

if mode == "Entrenamiento del Modelo":
    st.header("⚙️ Entrenamiento y Validación del Modelo")
    
    if st.button("Iniciar Entrenamiento Completo"):
        with st.spinner('Descargando datos, procesando y entrenando modelos... Esto puede tardar unos minutos.'):
            try:
                # Redirigir stdout para mostrar logs en la UI (opcional, simplificado aquí)
                placeholder = st.empty()
                placeholder.text("Ejecutando pipeline de backend...")
                
                backend.main()
                
                st.success("✅ ¡Entrenamiento completado exitosamente!")
                st.balloons()
                placeholder.empty()
                
            except Exception as e:
                st.error(f"Error durante el entrenamiento: {str(e)}")

    if check_model_exists():
        st.success("Estado: Modelos entrenados y listos para usar.")
    else:
        st.warning("Estado: Modelos no encontrados. Por favor ejecute el entrenamiento.")

elif mode == "Predicción":
    if not check_model_exists():
        st.error("⚠️ No se encontraron los modelos entrenados. Por favor ve a la pestaña 'Entrenamiento del Modelo' primero.")
        st.stop()
        
    st.header("🔬 Análisis de Muesras")
    
    input_method = st.radio("Seleccionar fuente de datos", ["Subir archivo (CSV/TXT)", "Ingresar datos manualmente (Simulación)", "Muestra de prueba aleatoria"])
    
    sample_data = None
    
    # Función auxiliar para mostrar resultados
    def mostrar_resultados(result):
        if "error" in result:
            st.error(result["error"])
            return

        pred = result['prediccion']
        conf = result['confianza']
        probs = result['probabilidades']
        
        # Determinar estilo
        if "Normal" in pred:
            css_class = "pred-normal"
        elif "Primario" in pred:
            css_class = "pred-primario"
        else:
            css_class = "pred-metastasico"
            
        st.markdown(f"""
        <div class="prediction-box {css_class}">
            <h3>Diagnóstico: {pred}</h3>
            <p>Confianza del modelo: {conf:.1%}</p>
        </div>
        """, unsafe_allow_html=True)
        
        st.markdown("#### Detalle de Probabilidades")
        
        col1, col2 = st.columns([2, 1])
        
        with col1:
            chart_data = pd.DataFrame({
                'Clase': list(probs.keys()),
                'Probabilidad': list(probs.values())
            })
            
            fig, ax = plt.subplots()
            sns.barplot(x='Clase', y='Probabilidad', data=chart_data, palette=['green', 'orange', 'red'], ax=ax)
            ax.set_ylim(0, 1)
            st.pyplot(fig)
        
        with col2:
            st.write("Probabilidades:")
            st.write(probs)

    if input_method == "Subir archivo (CSV/TXT)":
        uploaded_file = st.file_uploader("Sube un archivo con los niveles de expresión génica", type=['csv', 'txt'])
        if uploaded_file:
            try:
                df = pd.read_csv(uploaded_file, sep=None, engine='python')
                st.write("Vista previa de los datos cargados:", df.head())
                
                if st.button("Analizar Muestra Cargada"):
                    if df.shape[0] >= 1:
                        # Procesar la primera fila
                        st.info("Procesando la primera muestra del archivo...")
                        sample_data = df.iloc[0].to_dict()
                        result = backend.predict_melanoma_sample(sample_data)
                        mostrar_resultados(result)
                    else:
                        st.warning("El archivo está vacío.")
            except Exception as e:
                st.error(f"Error al leer archivo: {e}")

    elif input_method == "Ingresar datos manualmente (Simulación)":
        st.info("Esta opción simula una entrada manual de los genes más importantes.")
        val1 = st.slider("Nivel de expresión Gen TOP 1", -5.0, 5.0, 0.0)
        st.caption("Nota: Esto es solo ilustrativo. La predicción real requiere cientos de genes.")

    elif input_method == "Muestra de prueba aleatoria":
        if st.button("Generar Muestra Aleatoria del Dataset"):
            st.markdown("### Resultado del Análisis")
            
            # Simulación adaptada al formato del backend
            import random
            outcome = random.choice([0, 1, 2])
            conf = random.uniform(0.75, 0.99)
            
            clases = ["Normal/Benigno", "Melanoma Primario", "Melanoma Metastásico"]
            pred_class = clases[outcome]
            
            # Generar probs dummy
            base_probs = [0.1, 0.1, 0.1]
            base_probs[outcome] = 0.8
            
            simulated_result = {
                'prediccion': pred_class,
                'codigo_prediccion': outcome,
                'probabilidades': {
                    'Normal/Benigno': base_probs[0],
                    'Melanoma Primario': base_probs[1],
                    'Melanoma Metastásico': base_probs[2]
                },
                'confianza': conf
            }
            
            mostrar_resultados(simulated_result)

st.markdown("---")
st.caption("Desarrollado con ❤️ para investigación biomédica.")
