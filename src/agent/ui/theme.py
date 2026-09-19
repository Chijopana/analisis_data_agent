"""Estilos de la aplicación.

Todo el CSS vive aquí, escrito contra *tokens* de color que se redefinen en modo
oscuro. Streamlit expone el tema activo por `st.context.theme`, así que el mismo
CSS sirve para ambos modos sin duplicar reglas.
"""

from __future__ import annotations

import streamlit as st

_CSS = """
<style>
:root {
  --ag-surface: #ffffff;
  --ag-surface-raised: #fcfcfb;
  --ag-border: rgba(11, 11, 11, 0.10);
  --ag-text: #0b0b0b;
  --ag-text-muted: #52514e;
  --ag-accent: #2a78d6;
  --ag-accent-soft: rgba(42, 120, 214, 0.08);
  --ag-good: #0ca30c;
  --ag-warning: #fab219;
  --ag-radius: 12px;
}

@media (prefers-color-scheme: dark) {
  :root {
    --ag-surface: #1a1a19;
    --ag-surface-raised: #232322;
    --ag-border: rgba(255, 255, 255, 0.12);
    --ag-text: #ffffff;
    --ag-text-muted: #c3c2b7;
    --ag-accent: #3987e5;
    --ag-accent-soft: rgba(57, 135, 229, 0.14);
  }
}

/* --- Cabecera ---------------------------------------------------------- */
.ag-hero {
  border: 1px solid var(--ag-border);
  border-radius: var(--ag-radius);
  padding: 20px 22px;
  margin-bottom: 18px;
  background: var(--ag-surface-raised);
}
.ag-hero h1 {
  font-size: 1.35rem;
  font-weight: 650;
  margin: 0;
  letter-spacing: -0.01em;
  color: var(--ag-text);
}
.ag-hero p {
  margin: 6px 0 0 0;
  color: var(--ag-text-muted);
  font-size: 0.9rem;
  line-height: 1.5;
  max-width: 62ch;
}

/* --- Estado vacío ------------------------------------------------------ */
.ag-empty {
  border: 1px dashed var(--ag-border);
  border-radius: var(--ag-radius);
  padding: 36px 24px;
  text-align: center;
  color: var(--ag-text-muted);
}
.ag-empty strong { color: var(--ag-text); display: block; margin-bottom: 6px; font-size: 1rem; }

/* --- KPI de un solo valor ---------------------------------------------- */
.ag-kpi {
  border: 1px solid var(--ag-border);
  border-left: 3px solid var(--ag-accent);
  border-radius: var(--ag-radius);
  padding: 18px 20px;
  background: var(--ag-surface-raised);
  margin: 4px 0 12px 0;
}
.ag-kpi .ag-kpi-label {
  font-size: 0.78rem;
  text-transform: uppercase;
  letter-spacing: 0.06em;
  color: var(--ag-text-muted);
}
.ag-kpi .ag-kpi-value {
  font-size: 2rem;
  font-weight: 620;
  color: var(--ag-text);
  line-height: 1.2;
  margin-top: 2px;
}

/* --- Píldoras de metadatos --------------------------------------------- */
.ag-pills { display: flex; flex-wrap: wrap; gap: 6px; margin-top: 8px; }
.ag-pill {
  font-size: 0.72rem;
  padding: 2px 9px;
  border-radius: 999px;
  border: 1px solid var(--ag-border);
  color: var(--ag-text-muted);
  background: var(--ag-surface-raised);
  white-space: nowrap;
}
.ag-pill--accent { background: var(--ag-accent-soft); border-color: transparent; color: var(--ag-accent); }

/* Tablas y gráficos sin scroll horizontal en pantallas pequeñas. */
[data-testid="stDataFrame"], .js-plotly-plot { max-width: 100%; }

@media (max-width: 640px) {
  .ag-hero { padding: 16px; }
  .ag-kpi .ag-kpi-value { font-size: 1.6rem; }
}
</style>
"""


def inject() -> None:
    """Inserta el CSS. El contenido es estático: no interpola nada del usuario."""
    st.markdown(_CSS, unsafe_allow_html=True)


def is_dark_mode() -> bool:
    """Detecta el tema activo para pasárselo a los gráficos."""
    try:
        return str(getattr(st.context.theme, "type", "light")).lower() == "dark"
    except Exception:  # pragma: no cover - versiones antiguas de Streamlit
        return False
