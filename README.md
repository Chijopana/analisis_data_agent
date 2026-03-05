# Agente de Analisis de Datos con IA

Aplicacion en Streamlit para analizar CSV/Excel con preguntas en lenguaje natural.

Soporta 3 modos de analisis:
- `OpenAI API`: usa un modelo de OpenAI para generar analisis Pandas.
- `IA gratis (Ollama local)`: usa un modelo local via Ollama (sin costo por API).
- `Gratis (local)`: motor por reglas, sin LLM.

## Funcionalidades actuales

- Carga de archivos `.csv`, `.xlsx`, `.xls`.
- UI con 3 pestanas: `Chat`, `Exploracion`, `Calidad y seguridad`.
- Historial de chat en sesion.
- Cache por pregunta + dataset para acelerar respuestas repetidas.
- Descarga de resultados por respuesta en CSV.
- Render automatico de graficos con Plotly.
- Modo debug opcional para ver el codigo generado por IA.
- Limite de tamano del archivo cargado: `50 MB`.

## Flujo rapido

1. Subes un archivo de datos.
2. Escribes una pregunta (o usas un boton sugerido).
3. El sistema responde con:
   - texto de analisis,
   - tabla resultado,
   - grafico (si aplica).

Ejemplos de preguntas:
- `Cual fue el producto mas vendido en marzo?`
- `Cuantas veces compro Diego Ramos?`
- `Muestrame correlaciones entre variables`
- `Segun la tendencia, que se vendera mas en 3 meses?`

## Requisitos

- Python 3.10+
- Dependencias en `requirements.txt`
- Opcional para modo OpenAI: `OPENAI_API_KEY`
- Opcional para modo Ollama: Ollama instalado y modelo descargado

## Instalacion

```bash
python -m venv .venv
```

Windows PowerShell:

```powershell
.\.venv\Scripts\Activate.ps1
pip install -r requirements.txt
```

## Configuracion

Crea el archivo `.env` a partir de `.env.example` y ajusta los valores:

```env
OPENAI_API_KEY=tu_api_key_aqui
OPENAI_MODEL=gpt-4.1-mini
OLLAMA_BASE_URL=http://localhost:11434/v1
OLLAMA_MODEL=llama3.1:8b
```

Notas:
- Si usas `Gratis (local)`, no necesitas API key.
- Si usas `IA gratis (Ollama local)`, verifica que Ollama este levantado.

## Ejecutar

```bash
streamlit run app.py
```

## Modo Ollama (local)

1. Instala Ollama: `https://ollama.com/download`
2. Descarga un modelo (ejemplo):

```bash
ollama pull llama3.1:8b
```

3. Inicia la app y selecciona `IA gratis (Ollama local)`.

## Estructura del proyecto

- `app.py`: UI Streamlit, tabs, cache, flujo de preguntas y metricas.
- `src/ai_engine.py`: llamada a OpenAI y parseo de salida JSON.
- `src/ollama_engine.py`: llamada a Ollama usando cliente compatible OpenAI.
- `src/local_engine.py`: analisis por reglas (sin LLM).
- `src/safe_exec.py`: validacion AST y ejecucion restringida de codigo generado.
- `src/visualizer.py`: inferencia y construccion de graficos Plotly.
- `data/`: datasets de prueba (`ventas_falsas*.csv`).

## Seguridad de ejecucion

El codigo generado por IA se ejecuta con restricciones:
- Sin `import` ni `from ... import ...`.
- Bloqueo de llamadas peligrosas (`eval`, `exec`, `open`, etc.).
- Bloqueo de atributos peligrosos y dunder.
- Builtins permitidos limitados.
- Requiere que el resultado final exista como `result_df`.

## Datasets de prueba

En `data/` hay varios CSV para pruebas:
- `ventas_falsas.csv`
- `ventas_falsas_2.csv`
- `ventas_falsas_3.csv`
- `ventas_falsas_4.csv`

Estan pensados para probar escenarios de volumen, variacion de orden y casos atipicos.

## Problemas comunes

- Error de OpenAI 401: revisa `OPENAI_API_KEY` en `.env`.
- Error de cuota OpenAI: revisa facturacion/limites de tu cuenta.
- Error de conexion Ollama: valida que Ollama este activo y `OLLAMA_BASE_URL` correcto.
- Si no carga el archivo: revisa formato y tamano (maximo 50 MB).
