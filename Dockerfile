# Imagen endurecida para exponer la app a terceros.
#
# El sandbox de la aplicación es defensa en profundidad, no un sandbox del
# sistema operativo. Esta imagen añade las capas que faltan: usuario sin
# privilegios, sistema de ficheros de solo lectura y sin red para el proceso.

FROM python:3.12-slim AS base

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    PIP_NO_CACHE_DIR=1 \
    PIP_DISABLE_PIP_VERSION_CHECK=1

WORKDIR /app

# Las dependencias en una capa aparte: solo se reinstalan si cambia el fichero.
COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt

COPY src/ ./src/
COPY app.py .
COPY .streamlit/ ./.streamlit/

# Usuario sin privilegios: un escape del sandbox no es root.
RUN useradd --create-home --uid 10001 --shell /usr/sbin/nologin appuser \
    && chown -R appuser:appuser /app
USER appuser

ENV PYTHONPATH=/app/src \
    STREAMLIT_SERVER_PORT=8501 \
    STREAMLIT_SERVER_ADDRESS=0.0.0.0 \
    STREAMLIT_SERVER_HEADLESS=true \
    STREAMLIT_BROWSER_GATHER_USAGE_STATS=false

EXPOSE 8501

HEALTHCHECK --interval=30s --timeout=5s --start-period=20s --retries=3 \
    CMD python -c "import urllib.request,sys; sys.exit(0 if urllib.request.urlopen('http://localhost:8501/healthz', timeout=4).status==200 else 1)"

CMD ["streamlit", "run", "app.py"]

# Ejecución recomendada (el sandbox necesita /tmp escribible, nada más):
#
#   docker build -t analisis-data-agent .
#   docker run --rm -p 8501:8501 \
#     --read-only --tmpfs /tmp:rw,noexec,nosuid,size=256m \
#     --cap-drop ALL --security-opt no-new-privileges \
#     --memory 2g --pids-limit 256 \
#     --env-file .env \
#     analisis-data-agent
#
# Para el motor por reglas o Ollama en la misma red, añade `--network none`
# (o una red interna): el código generado deja de tener salida a internet.
