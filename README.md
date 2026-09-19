# Agente de Análisis de Datos

Sube un CSV o un Excel, pregunta en lenguaje natural y obtén la respuesta, la
tabla, el gráfico y **el código que se ejecutó para llegar hasta ahí**.

![Python](https://img.shields.io/badge/python-3.10%2B-blue)
![Streamlit](https://img.shields.io/badge/streamlit-1.49%2B-ff4b4b)
![Licencia](https://img.shields.io/badge/licencia-MIT-green)

---

## Qué hace

Tres motores intercambiables, según lo que necesites:

| Motor | Coste | Datos fuera del equipo | Preguntas |
|-------|-------|------------------------|-----------|
| **Local (reglas)** | ninguno | **ninguno** | repertorio fijo, determinista |
| **IA local (Ollama)** | ninguno | ninguno | libres |
| **IA en la nube (OpenAI)** | por tokens | esquema + muestra opcional | libres, mejor calidad |

Los motores con IA generan código pandas, que **se valida y se ejecuta en un
subproceso aislado** antes de que veas el resultado. El código siempre es
auditable desde la interfaz.

### Cuatro pestañas

- **Chat** — la conversación, con sugerencias generadas a partir de *tus*
  columnas.
- **Exploración** — cómo se ha interpretado cada columna, filtro de texto y
  descarga.
- **Calidad** — perfil por columna, incidencias detectadas y puntuación.
- **Seguridad y privacidad** — qué se ejecuta, cómo, y **exactamente qué datos
  salen de tu equipo**.

---

## Instalación

```bash
git clone <url-del-repo>
cd analisis_data_agent

python -m venv .venv
```

Windows (PowerShell):

```powershell
.\.venv\Scripts\Activate.ps1
```

Linux / macOS:

```bash
source .venv/bin/activate
```

Y después:

```bash
pip install -r requirements.txt
streamlit run app.py
```

Se abre en <http://localhost:8501>. Para probarla sin configurar nada, elige el
motor **Local (reglas)** y sube cualquiera de los CSV de [`data/`](data/).

### Configuración

Copia `.env.example` a `.env` y rellena solo lo que uses:

```bash
cp .env.example .env
```

| Variable | Por defecto | Para qué sirve |
|----------|-------------|----------------|
| `OPENAI_API_KEY` | — | Necesaria solo para el motor de nube |
| `OPENAI_MODEL` | `gpt-4.1-mini` | Modelo de OpenAI |
| `OPENAI_BASE_URL` | — | Endpoint compatible (Azure, proxy, vLLM…) |
| `OLLAMA_BASE_URL` | `http://localhost:11434/v1` | Dónde escucha Ollama |
| `OLLAMA_MODEL` | `llama3.1:8b` | Modelo local |
| `MAX_UPLOAD_MB` | `50` | Tamaño máximo de archivo |
| `MAX_ROWS` / `MAX_COLUMNS` | `1000000` / `512` | Límites del dataset |
| `SANDBOX_TIMEOUT_S` | `15` | Segundos antes de matar el código generado |
| `SANDBOX_ISOLATED` | `true` | Aislamiento de proceso (desactívalo solo para depurar) |
| `LLM_SAMPLE_ROWS` | `5` | Filas de muestra enviadas al modelo. **`0` = ninguna** |
| `LLM_REDACT_PII` | `true` | Enmascara datos personales antes de enviarlos |
| `LLM_TIMEOUT_S` | `60` | Tiempo máximo de espera del modelo |
| `CACHE_MAX_ENTRIES` | `64` | Tamaño de la caché LRU de respuestas |
| `LOG_LEVEL` | `INFO` | Detalle del log |

> Al cambiar `MAX_UPLOAD_MB` ajusta también `maxUploadSize` en
> [`.streamlit/config.toml`](.streamlit/config.toml): ese límite actúa **antes**
> de que el fichero llegue a memoria.

### Modo IA local con Ollama

```bash
# 1. Instalar Ollama: https://ollama.com/download
ollama pull llama3.1:8b
ollama serve
```

Selecciona **IA local (Ollama)** en la barra lateral. Sin coste por API y sin que
los datos salgan de tu máquina.

---

## Seguridad

El código que escribe un modelo de lenguaje **es código no confiable**. Se trata
como tal, en tres capas.

### 1. Validación estática con lista de permitidos

Antes de ejecutar nada, [`code_policy.py`](src/agent/code_policy.py) recorre el
AST y rechaza todo lo que no esté explícitamente permitido. El conjunto de
atributos válidos se **deriva de la API pública real de pandas y numpy**, y luego
se recorta:

- nada de `import`, `def`, `class`, `lambda`, `while`, `try`, `with`, `del`;
- nada de `eval`, `exec`, `open`, `getattr`, `globals`;
- nada de atributos privados ni `__dunder__`;
- **ningún `read_*`** (`read_pickle` es ejecución remota de código, `read_html`
  es SSRF);
- **ningún `to_*` que escriba** a disco, red o portapapeles;
- `.query()` y `.eval()` bloqueados: se filtra con máscaras booleanas.

La diferencia con una lista negra es el caso por defecto. Una lista negra
permite lo que no ha previsto; esta rechaza lo que no ha previsto.

### 2. Aislamiento de proceso

El código validado corre en un **subproceso con el intérprete aislado** (`-I`),
con:

- **timeout duro** (`SANDBOX_TIMEOUT_S`): un bucle infinito mata al hijo, no al
  servidor;
- **entorno sin secretos**: se eliminan `OPENAI_*`, `AWS_*`, `GITHUB_*`… de modo
  que un escape no alcanza tu API key;
- **directorio de trabajo temporal**, no el repositorio.

### 3. Frontera de datos

El resultado vuelve del subproceso como **JSON, nunca como pickle**. Si el código
generado fabricase un objeto malicioso, deserializarlo en el proceso principal
sería ejecutarlo. JSON no puede ejecutar nada.

### Además

- **Descargas saneadas contra inyección de fórmulas**: una celda que empieza por
  `=`, `+`, `-` o `@` se escapa para que Excel no la ejecute.
- **Límites de ingesta** en el servidor y en la aplicación.
- **Sin trazas de error en el navegador** (`showErrorDetails = "none"`).

### Los límites, dichos claramente

Esto es **defensa en profundidad, no un sandbox del sistema operativo**. El
subproceso sigue siendo un proceso de tu usuario: si la capa 1 fallara, podría
abrir red o ficheros. Para exponer la app a terceros, usa el
[`Dockerfile`](Dockerfile), que añade usuario sin privilegios, sistema de
ficheros de solo lectura y capacidades eliminadas:

```bash
docker build -t analisis-data-agent .
docker run --rm -p 8501:8501 \
  --read-only --tmpfs /tmp:rw,noexec,nosuid,size=256m \
  --cap-drop ALL --security-opt no-new-privileges \
  --memory 2g --pids-limit 256 \
  --env-file .env \
  analisis-data-agent
```

---

## Privacidad

Con el motor **Local (reglas)** no sale nada del equipo. Con los motores de IA se
envía el **esquema** (nombres de columna, tipos, número de filas, rangos
mínimo/máximo) y, opcionalmente, unas pocas **filas de muestra**.

Esas filas pasan antes por [`redaction.py`](src/agent/redaction.py):

- las columnas que parecen sensibles (`email`, `dni`, `iban`, `telefono`,
  `tarjeta`, `token`…) se ocultan por completo;
- los nombres de persona se **seudonimizan** conservando la cardinalidad (el
  modelo ve que hay tres clientes distintos, no quiénes son);
- dentro del texto libre se enmascaran correos, teléfonos, IBAN y DNI.

Puedes desactivar el envío de filas por completo con `LLM_SAMPLE_ROWS=0`. La
pestaña **Seguridad y privacidad** te enseña el JSON exacto que se enviará, antes
de enviarlo.

---

## Desarrollo

```bash
pip install -r requirements-dev.txt

make test        # tests
make cov         # con cobertura
make lint        # ruff (lint + formato)
make security    # solo las pruebas de evasión del sandbox
make run         # arrancar la app
```

Sin `make` (Windows):

```powershell
pytest -q
ruff check . ; ruff format --check .
streamlit run app.py
```

### Estructura

```
app.py                      Interfaz Streamlit (solo presentación y estado)
src/agent/
  config.py                 Ajustes desde el entorno, validados y en un solo sitio
  models.py                 Tipos compartidos y jerarquía de errores
  loader.py                 Carga, detección de formato/separador y tipado
  schema.py                 Inferencia de roles: fecha / métrica / dimensión
  profiling.py              Informe de calidad de datos
  code_policy.py            Validación AST con lista de permitidos
  sandbox.py                Ejecución aislada con timeout
  sandbox_worker.py         Proceso hijo que ejecuta el código validado
  redaction.py              Enmascarado de datos personales
  llm.py                    Cliente único para OpenAI y Ollama
  rules_engine.py           Motor por reglas, sin LLM
  charts.py                 Gráficos Plotly con tema propio
  export.py                 Exportación saneada a CSV y Excel
  engines.py                Orquestación, caché LRU y degradación
  ui/                       Componentes y estilos de Streamlit
tests/                      ~150 tests, incluidos los de evasión del sandbox
docs/AUDITORIA.md           Qué estaba mal en la v1 y por qué
```

La regla de oro: **`app.py` no contiene lógica**. Todo lo que se puede probar sin
levantar Streamlit vive en `src/agent/`.

### Ejecutar las pruebas de seguridad

`tests/test_code_policy.py` contiene los vectores de evasión reales — cada uno se
ejecutaba en la versión anterior:

```bash
pytest tests/test_code_policy.py -v
```

Si añades una capacidad al sandbox, añade primero el vector que la rompería.

---

## Limitaciones conocidas

- El **motor por reglas** entiende un repertorio fijo de preguntas (rankings,
  totales, tendencias, correlaciones, nulos, atípicos, proyecciones). Fuera de
  ahí, te sugiere alternativas y te remite a los motores con IA.
- La **proyección** es una regresión lineal simple: no modela estacionalidad ni
  factores externos. La interfaz lo advierte en cada respuesta.
- El **límite de memoria** del sandbox solo se aplica en Linux/macOS
  (`setrlimit`). En Windows la contención es por timeout.
- **Un solo usuario por sesión.** No hay autenticación: no lo expongas a internet
  sin poner un proxy con autenticación delante.
- Los modelos pequeños en Ollama a veces devuelven JSON malformado; se intenta
  recuperar el objeto y, si no, se cae al motor local con un aviso.

---

## Problemas frecuentes

| Síntoma | Causa y solución |
|---------|------------------|
| `Falta OPENAI_API_KEY` | Copia `.env.example` a `.env` y añade la clave, o usa otro motor. |
| Error 429 del proveedor | Cuota agotada: revisa facturación en platform.openai.com. |
| `No se pudo conectar con el proveedor` (Ollama) | `ollama serve` no está corriendo, o `OLLAMA_BASE_URL` no apunta bien. |
| `El modelo no existe` (Ollama) | `ollama pull llama3.1:8b`. |
| `Código bloqueado por seguridad` | El modelo intentó algo fuera de la política. Activa "Mostrar el código generado" para ver qué. |
| `El análisis tardó más de 15s` | Acota la pregunta o sube `SANDBOX_TIMEOUT_S`. |
| El archivo no sube | Supera `MAX_UPLOAD_MB` **o** `maxUploadSize` de `.streamlit/config.toml`. |

---

## Licencia

MIT — ver [LICENSE](LICENSE).
