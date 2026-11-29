#!/usr/bin/env python3
"""
analisis_resultados.py
Procesamiento estadístico, validación de calidad, pruebas de hipótesis
y generación de gráficas para el estudio experimental de IA en local
con Ollama (CESI 2026).

Uso:
    python analisis_resultados.py
    python analisis_resultados.py --pca resultados/PC-A_xxx --pcb resultados/PC-B_xxx
    python analisis_resultados.py --sin-xlsx
"""

from __future__ import annotations

import argparse
from importlib.util import find_spec
from pathlib import Path

import matplotlib

matplotlib.use("Agg")  # Evita fallos en entornos sin interfaz gráfica (WSL2/servidores)
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy import stats


# ======================================================================
# CONFIGURACIÓN GENERAL
# ======================================================================
BASE_DIR = Path(__file__).resolve().parent
DIR_PCA_DEFECTO = BASE_DIR / "resultados" / "PC-A_20261121_185617"
DIR_PCB_DEFECTO = BASE_DIR / "resultados" / "PC-B_20261123_175546"
DIR_OUT_DATA_DEFECTO = BASE_DIR / "resultados" / "analisis"
DIR_OUT_FIGS_DEFECTO = BASE_DIR / "informe" / "figuras"

HW_PCA = "Intel i7-1255U"
HW_PCB = "RTX 3060 12 GB"
BW_TEORICO_PCB_GBS = 360.0  # Ancho de banda teórico GDDR6 de la RTX 3060 12 GB
NIVEL_SIGNIFICACION = 0.05

# En PC-B (WSL2 sin psutil) cpu_uso_medio_pct figura como 0.0: se marca como NaN
EQUIPOS_SIN_CPU_FIABLE = {"PC-B"}

PROMPTS = ("P1", "P2", "P3")
NOMBRES_PROMPT = {"P1": "corto", "P2": "medio", "P3": "largo"}
REPETICIONES_ESPERADAS = set(range(1, 11))

CONFIGURACIONES = (
    ("PC-A", "A1"), ("PC-A", "A2"), ("PC-A", "A3"), ("PC-A", "B2"), ("PC-A", "B3"),
    ("PC-B", "A1"), ("PC-B", "A2"), ("PC-B", "A3"), ("PC-B", "B2"), ("PC-B", "B3"),
    ("PC-B", "C1"), ("PC-B", "C2"),
)

CONFIG_INFO = {
    "A1": ("Qwen 2.5 3B", "Q4_K_M"),
    "A2": ("Llama 3.1 8B", "Q4_K_M"),
    "A3": ("Gemma 2 9B", "Q4_K_M"),
    "B2": ("Llama 3.1 8B", "Q5_K_M"),
    "B3": ("Llama 3.1 8B", "Q8_0"),
}
BITS_CUANTIZACION = {"Q4_K_M": "~4 bits", "Q5_K_M": "~5 bits", "Q8_0": "8 bits"}

COLUMNAS_DATOS = {
    "equipo", "config", "resultado", "modelo", "cuantizacion", "modo",
    "prompt", "repeticion", "tokens_s", "ttft_ms", "memoria_modelo_gb",
    "pct_modelo_en_gpu", "vram_pico_mib", "cpu_uso_medio_pct",
    "gpu_uso_medio_pct", "gpu_temp_max_c", "tokens_prompt", "prompt_tokens_s",
}

COLUMNAS_CALENTAMIENTOS = {
    "equipo", "config", "modelo", "modo", "load_duration_s",
    "memoria_modelo_gb", "ram_ollama_pico_mib", "vram_pico_mib",
}

COLUMNAS_RESUMEN = [
    "equipo", "config", "modelo", "cuantizacion", "modo", "n_validas",
    "tokens_s_media", "tokens_s_std", "tokens_s_mediana",
    "tokens_s_ic95_inf", "tokens_s_ic95_sup",
    "ttft_media_ms", "ttft_mediana_ms", "mem_modelo_gb", "pct_gpu",
    "vram_pico_max_mib", "cpu_uso_medio_pct", "gpu_uso_medio_pct",
    "gpu_temp_max_c", "bw_efectivo_gbs",
]

# Paleta corporativa del informe y la presentación
PRIMARY_SLATE = "#1E293B"
ACCENT_TEAL = "#0D9488"
AMBER_HIGHLIGHT = "#D97706"
SOFT_BLUE = "#3B82F6"
MUTED_GRAY = "#64748B"

plt.rcParams.update({
    "font.family": "DejaVu Sans",
    "font.size": 9.5,
    "axes.edgecolor": "#94A3B8",
    "axes.linewidth": 0.8,
    "axes.titleweight": "bold",
    "axes.titlesize": 10.5,
    "axes.labelcolor": PRIMARY_SLATE,
    "axes.spines.top": False,
    "axes.spines.right": False,
    "axes.grid": True,
    "axes.grid.axis": "y",
    "grid.linestyle": "--",
    "grid.alpha": 0.35,
    "xtick.color": PRIMARY_SLATE,
    "ytick.color": PRIMARY_SLATE,
    "figure.dpi": 150,
})


# ======================================================================
# UTILIDADES DE FORMATO Y GRÁFICAS
# ======================================================================
def fmt(valor: float, decimales: int = 2) -> str:
    """Formatea un número con coma decimal para etiquetas en español."""
    if pd.isna(valor):
        return "N/D"
    return f"{valor:.{decimales}f}".replace(".", ",")


def etiqueta_config(cfg: str) -> str:
    modelo, cuant = CONFIG_INFO[cfg]
    return f"{cfg}\n{modelo}\n({cuant})"


def texto_n(res: pd.DataFrame) -> str:
    ns = res["n_validas"].dropna().astype(int).unique()
    if len(ns) == 1:
        return f"N={ns[0]}"
    return f"N={ns.min()}–{ns.max()}"


def ymax_auto(medias: np.ndarray, stds: np.ndarray, margen: float = 1.30) -> float:
    """Calcula el límite superior del eje Y dejando aire para las etiquetas."""
    return float((np.asarray(medias) + np.nan_to_num(stds)).max() * margen)


def guardar_fig(fig: plt.Figure, nombre_base: str, dir_figs: Path) -> None:
    try:
        fig.savefig(dir_figs / f"{nombre_base}.pdf", bbox_inches="tight")
        fig.savefig(dir_figs / f"{nombre_base}.png", dpi=300, bbox_inches="tight")
    finally:
        plt.close(fig)
    print(f"[Gráfica] {nombre_base}.pdf / .png")


def guardar_csv(df: pd.DataFrame, ruta: Path) -> None:
    df.to_csv(ruta, index=False, encoding="utf-8-sig")
    print(f"[CSV]     {ruta.name}")


def barras_con_error(ax, medias, stds, color, ancho: float = 0.55):
    x = np.arange(len(medias))
    return ax.bar(
        x, medias, yerr=stds, capsize=4, width=ancho, color=color,
        edgecolor=PRIMARY_SLATE, linewidth=0.8,
        error_kw={"ecolor": PRIMARY_SLATE, "elinewidth": 1.1},
    )


def anotar_barras(ax, barras, alturas, margen, textos, tam: float = 8.2) -> None:
    for barra, h, texto in zip(barras, alturas, textos):
        ax.text(
            barra.get_x() + barra.get_width() / 2, h + margen, texto,
            ha="center", va="bottom", fontsize=tam, fontweight="bold", color=PRIMARY_SLATE,
        )


# ======================================================================
# CARGA Y VALIDACIÓN DE DATOS
# ======================================================================
def exportar_xlsx_si_falta(carpeta: Path) -> None:
    """Crea datos_brutos.xlsx si no existe y openpyxl está disponible."""
    csv_path = carpeta / "datos_brutos.csv"
    xlsx_path = carpeta / "datos_brutos.xlsx"
    if xlsx_path.exists():
        print(f"[OK]      Ya existe {xlsx_path.name} en {carpeta.name}")
        return
    if not csv_path.is_file():
        print(f"[Aviso]   Falta {csv_path}; no se puede crear Excel.")
        return
    if find_spec("openpyxl") is None:
        print(f"[Aviso]   Instala openpyxl (`pip install openpyxl`) para crear {xlsx_path.name} en {carpeta.name}.")
        return
    pd.read_csv(csv_path, low_memory=False).to_excel(xlsx_path, index=False, sheet_name="Datos Brutos")
    print(f"[Creado]  {xlsx_path}")


def _leer_csv(ruta: Path, cols_req: set[str], obligatorio: bool = True) -> pd.DataFrame:
    if not ruta.is_file():
        if obligatorio:
            raise FileNotFoundError(f"No se encuentra el archivo requerido: {ruta}")
        print(f"[Aviso]   Archivo opcional no encontrado: {ruta}")
        return pd.DataFrame(columns=sorted(cols_req))

    df = pd.read_csv(ruta, low_memory=False)
    faltantes = cols_req.difference(df.columns)
    if faltantes:
        raise ValueError(f"Faltan columnas en {ruta.name}: {', '.join(sorted(faltantes))}")
    return df


def cargar_datos(*carpetas: Path) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    """Carga datos brutos y calentamientos; devuelve (df_total, df_validos, calentamientos)."""
    partes_datos = [_leer_csv(c / "datos_brutos.csv", COLUMNAS_DATOS, obligatorio=True) for c in carpetas]
    partes_cal = [_leer_csv(c / "calentamientos.csv", COLUMNAS_CALENTAMIENTOS, obligatorio=False) for c in carpetas]

    df_total = pd.concat(partes_datos, ignore_index=True)
    cal = pd.concat(partes_cal, ignore_index=True)

    cols_num = (
        "repeticion", "tokens_s", "ttft_ms", "memoria_modelo_gb",
        "pct_modelo_en_gpu", "vram_pico_mib", "cpu_uso_medio_pct",
        "gpu_uso_medio_pct", "gpu_temp_max_c", "tokens_prompt", "prompt_tokens_s",
    )
    for col in cols_num:
        df_total[col] = pd.to_numeric(df_total[col], errors="coerce")

    if not cal.empty:
        for col in ("load_duration_s", "memoria_modelo_gb", "ram_ollama_pico_mib", "vram_pico_mib"):
            cal[col] = pd.to_numeric(cal[col], errors="coerce")

    es_valido = df_total["resultado"].astype("string").str.strip().eq("Válido")
    if (~es_valido).any():
        print(f"[Aviso]   Se descartan {(~es_valido).sum()} ejecuciones no válidas de {len(df_total)}.")

    df_validos = df_total.loc[es_valido].copy()
    if df_validos.empty:
        raise ValueError("No existen mediciones con resultado 'Válido' para analizar.")

    presentes = set(df_validos[["equipo", "config"]].drop_duplicates().itertuples(index=False, name=None))
    faltan_cfgs = set(CONFIGURACIONES) - presentes
    if faltan_cfgs:
        texto = ", ".join(f"{eq}/{cfg}" for eq, cfg in sorted(faltan_cfgs))
        raise ValueError(f"Faltan configuraciones previstas con datos válidos: {texto}")

    return df_total, df_validos, cal


def verificar_calidad_datos(df_total: pd.DataFrame) -> None:
    """Informa por consola de cualquier desequilibrio en repeticiones sin modificar datos."""
    avisos = []
    for eq, cfg in CONFIGURACIONES:
        for p in PROMPTS:
            sub = df_total[(df_total["equipo"] == eq) & (df_total["config"] == cfg) & (df_total["prompt"] == p)]
            reps = sub["repeticion"].dropna().astype(int)
            dups = sorted(reps[reps.duplicated()].unique().tolist())
            faltan = sorted(REPETICIONES_ESPERADAS - set(reps.unique().tolist()))
            if len(sub) != len(REPETICIONES_ESPERADAS) or dups or faltan:
                avisos.append(
                    f"  - {eq} {cfg} {p}: {len(sub)} filas "
                    f"(duplicadas={dups or '-'}, faltantes={faltan or '-'})"
                )
    if not avisos:
        print("[OK]      Integridad de repeticiones: 10 muestras únicas por prompt y configuración.")
    else:
        print("\n[Aviso de calidad] Desequilibrio detectado (no se elimina ninguna fila):")
        for linea in avisos:
            print(linea)
        print()


# ======================================================================
# ESTADÍSTICA DESCRIPTIVA Y PRUEBAS DE HIPÓTESIS
# ======================================================================
def resumen_global(df: pd.DataFrame) -> pd.DataFrame:
    res = (
        df.groupby(["equipo", "config"])
        .agg(
            modelo=("modelo", "first"),
            cuantizacion=("cuantizacion", "first"),
            modo=("modo", "first"),
            n_validas=("tokens_s", "count"),
            tokens_s_media=("tokens_s", "mean"),
            tokens_s_std=("tokens_s", "std"),
            tokens_s_mediana=("tokens_s", "median"),
            ttft_media_ms=("ttft_ms", "mean"),
            ttft_mediana_ms=("ttft_ms", "median"),
            mem_modelo_gb=("memoria_modelo_gb", "mean"),
            pct_gpu=("pct_modelo_en_gpu", "mean"),
            vram_pico_max_mib=("vram_pico_mib", "max"),
            cpu_uso_medio_pct=("cpu_uso_medio_pct", "mean"),
            gpu_uso_medio_pct=("gpu_uso_medio_pct", "mean"),
            gpu_temp_max_c=("gpu_temp_max_c", "max"),
        )
        .reindex(CONFIGURACIONES)
        .reset_index()
    )

    # IC del 95 % de la media (t de Student), seguro ante muestras pequeñas o std = 0
    n = res["n_validas"].to_numpy(dtype=float)
    std = res["tokens_s_std"].to_numpy(dtype=float)
    media = res["tokens_s_media"].to_numpy(dtype=float)
    sem = np.where(n >= 2, std / np.sqrt(n), np.nan)
    t_crit = np.where(n >= 2, stats.t.ppf(1 - NIVEL_SIGNIFICACION / 2, np.maximum(n - 1, 1)), np.nan)
    margen = np.where(std == 0, 0.0, t_crit * sem)

    res["tokens_s_ic95_inf"] = media - margen
    res["tokens_s_ic95_sup"] = media + margen
    res["bw_efectivo_gbs"] = res["tokens_s_media"] * res["mem_modelo_gb"]
    res.loc[res["equipo"].isin(EQUIPOS_SIN_CPU_FIABLE), "cpu_uso_medio_pct"] = np.nan
    return res[COLUMNAS_RESUMEN]


def resumen_calentamientos(cal: pd.DataFrame) -> pd.DataFrame:
    if cal.empty:
        return pd.DataFrame(columns=[
            "equipo", "config", "modelo", "modo", "n_calentamientos",
            "load_duration_s_media", "memoria_modelo_gb_media", "vram_pico_mib_max",
        ])
    return (
        cal.groupby(["equipo", "config"], as_index=False, sort=False)
        .agg(
            modelo=("modelo", "first"),
            modo=("modo", "first"),
            n_calentamientos=("config", "size"),
            load_duration_s_media=("load_duration_s", "mean"),
            memoria_modelo_gb_media=("memoria_modelo_gb", "mean"),
            vram_pico_mib_max=("vram_pico_mib", "max"),
        )
    )


def desglose_por_prompt(df: pd.DataFrame) -> pd.DataFrame:
    return df.groupby(["equipo", "config", "prompt"], as_index=False).agg(
        n=("tokens_s", "count"),
        tokens_entrada_media=("tokens_prompt", "mean"),
        tokens_s_media=("tokens_s", "mean"),
        tokens_s_std=("tokens_s", "std"),
        ttft_media_ms=("ttft_ms", "mean"),
        ttft_mediana_ms=("ttft_ms", "median"),
        prefill_media=("prompt_tokens_s", "mean"),
    )


def ajuste_holm(p_valores: pd.Series) -> pd.Series:
    """Corrección de Holm-Bonferroni para comparaciones múltiples."""
    p = pd.to_numeric(p_valores, errors="coerce")
    ajustados = pd.Series(np.nan, index=p.index, dtype=float)
    validos = p.dropna().sort_values()
    if validos.empty:
        return ajustados
    factores = len(validos) - np.arange(len(validos))
    vals = np.maximum.accumulate(validos.to_numpy() * factores)
    ajustados.loc[validos.index] = np.clip(vals, 0.0, 1.0)
    return ajustados


def lista_comparaciones():
    etq_a = {"A1": "A1 (Qwen 3B)", "A2": "A2 (Llama 8B)", "A3": "A3 (Gemma 9B)"}
    etq_b = {"A2": "A2 (Q4_K_M)", "B2": "B2 (Q5_K_M)", "B3": "B3 (Q8_0)"}
    comps = []
    for exp, etq, pares in (
        ("Exp. A", etq_a, [("A1", "A2"), ("A2", "A3")]),
        ("Exp. B", etq_b, [("A2", "B2"), ("A2", "B3"), ("B2", "B3")]),
    ):
        for eq in ("PC-A", "PC-B"):
            for c1, c2 in pares:
                comps.append((f"{exp} ({eq})", (eq, c1, etq[c1]), (eq, c2, etq[c2])))
    comps += [
        ("Exp. C (HW)", ("PC-A", "A2", "PC-A CPU (A2)"), ("PC-B", "C1", "PC-B CPU (C1)")),
        ("Exp. C (HW)", ("PC-B", "C1", "PC-B CPU (C1)"), ("PC-B", "C2", "PC-B Híbrido (C2)")),
        ("Exp. C (HW)", ("PC-B", "C2", "PC-B Híbrido (C2)"), ("PC-B", "A2", "PC-B GPU (A2)")),
        ("Exp. C (HW)", ("PC-B", "C1", "PC-B CPU (C1)"), ("PC-B", "A2", "PC-B GPU (A2)")),
        ("Exp. C (HW)", ("PC-A", "A2", "PC-A CPU (A2)"), ("PC-B", "A2", "PC-B GPU (A2)")),
    ]
    return comps


def pruebas_hipotesis(df: pd.DataFrame) -> pd.DataFrame:
    """Contrastes por pares (Welch + Mann-Whitney) con ajuste Holm por experimento."""
    tokens = {k: g["tokens_s"].dropna().to_numpy(dtype=float) for k, g in df.groupby(["equipo", "config"])}
    filas = []
    for exp, (eq1, c1, g1), (eq2, c2, g2) in lista_comparaciones():
        s1, s2 = tokens[(eq1, c1)], tokens[(eq2, c2)]
        n1, n2 = len(s1), len(s2)
        m1, m2 = float(s1.mean()), float(s2.mean())
        t_stat, p_t = stats.ttest_ind(s1, s2, equal_var=False)
        u_stat, p_u = stats.mannwhitneyu(s1, s2, alternative="two-sided")
        filas.append({
            "experimento": exp,
            "grupo_1": g1,
            "grupo_2": g2,
            "n_1": n1,
            "n_2": n2,
            "media_1": m1,
            "media_2": m2,
            "diferencia_tok_s": m2 - m1,
            "cambio_pct": (m2 - m1) / m1 * 100.0,
            "factor_x": m2 / m1,
            "t_welch": float(t_stat),
            "p_welch": float(p_t),
            "p_welch_holm": np.nan,
            "u_mann_whitney": float(u_stat),
            "p_mann_whitney": float(p_u),
            "p_mann_whitney_holm": np.nan,
        })

    out = pd.DataFrame(filas)
    for _, idx in out.groupby("experimento").groups.items():
        out.loc[idx, "p_welch_holm"] = ajuste_holm(out.loc[idx, "p_welch"])
        out.loc[idx, "p_mann_whitney_holm"] = ajuste_holm(out.loc[idx, "p_mann_whitney"])

    sig = (out["p_welch_holm"] < NIVEL_SIGNIFICACION) & (out["p_mann_whitney_holm"] < NIVEL_SIGNIFICACION)
    out["significativo_holm_95"] = np.where(sig, "Sí", "No")
    return out


def imprimir_kruskal_wallis(df: pd.DataFrame) -> None:
    """Imprime la prueba global de Kruskal-Wallis por experimento para la memoria."""
    tokens = {k: g["tokens_s"].dropna().to_numpy(dtype=float) for k, g in df.groupby(["equipo", "config"])}
    bloques = [
        ("Exp. A (PC-A): A1, A2, A3", [tokens[("PC-A", c)] for c in ("A1", "A2", "A3")]),
        ("Exp. A (PC-B): A1, A2, A3", [tokens[("PC-B", c)] for c in ("A1", "A2", "A3")]),
        ("Exp. B (PC-A): A2, B2, B3", [tokens[("PC-A", c)] for c in ("A2", "B2", "B3")]),
        ("Exp. B (PC-B): A2, B2, B3", [tokens[("PC-B", c)] for c in ("A2", "B2", "B3")]),
        ("Exp. C (HW): A2_A, C1_B, C2_B, A2_B", [
            tokens[("PC-A", "A2")], tokens[("PC-B", "C1")],
            tokens[("PC-B", "C2")], tokens[("PC-B", "A2")],
        ]),
    ]
    print("\n--- Prueba global de Kruskal-Wallis (tokens/s) ---")
    for nombre, grupos in bloques:
        h_stat, p_val = stats.kruskal(*grupos)
        print(f"  {nombre:<38} H = {h_stat:6.2f} | p = {p_val:.2e}")


# ======================================================================
# GENERACIÓN DE LAS 5 GRÁFICAS DEL INFORME
# ======================================================================
def fig1_experimento_a(res_idx: pd.DataFrame, n_txt: str, dir_figs: Path) -> None:
    cfgs = ["A1", "A2", "A3"]
    paneles = [
        ("PC-A", PRIMARY_SLATE, f"PC-A: CPU ({HW_PCA})"),
        ("PC-B", ACCENT_TEAL, f"PC-B: GPU ({HW_PCB})"),
    ]
    fig, axes = plt.subplots(1, 2, figsize=(10.2, 4.1))
    for ax, (eq, color, titulo) in zip(axes, paneles):
        sub = res_idx.loc[eq].loc[cfgs]
        medias, stds = sub["tokens_s_media"].to_numpy(), sub["tokens_s_std"].to_numpy()
        ymax = ymax_auto(medias, stds)
        barras = barras_con_error(ax, medias, stds, color)
        textos = [fmt(m) for m in medias]
        if eq == "PC-B":
            base_a = res_idx.loc["PC-A"].loc[cfgs, "tokens_s_media"].to_numpy()
            textos = [f"{t}\n({fmt(m / a, 1)}× PC-A)" for t, m, a in zip(textos, medias, base_a)]
        anotar_barras(ax, barras, medias + stds, ymax * 0.025, textos)
        ax.set_xticks(range(len(cfgs)))
        ax.set_xticklabels([etiqueta_config(c) for c in cfgs], fontsize=8.5)
        ax.set_ylabel("Velocidad media (tokens/s)")
        ax.set_title(titulo)
        ax.set_ylim(0, ymax)

    fig.suptitle(
        f"Experimento A: Impacto del tamaño y arquitectura del modelo (Q4_K_M, {n_txt})",
        fontsize=11, fontweight="bold", color=PRIMARY_SLATE, y=1.02,
    )
    fig.tight_layout()
    guardar_fig(fig, "fig1_expA_modelos", dir_figs)


def fig2_experimento_b(res_idx: pd.DataFrame, dir_figs: Path) -> None:
    cfgs = ["A2", "B2", "B3"]
    etiquetas = [f"{CONFIG_INFO[c][1]}\n({BITS_CUANTIZACION[CONFIG_INFO[c][1]]})" for c in cfgs]
    mem_ymax = float(res_idx.loc[(slice(None), cfgs), "mem_modelo_gb"].max() * 1.28)
    paneles = [
        ("PC-A", PRIMARY_SLATE, "PC-A (CPU): Velocidad y Memoria"),
        ("PC-B", ACCENT_TEAL, "PC-B (GPU RTX 3060): Velocidad y Memoria"),
    ]
    fig, axes = plt.subplots(1, 2, figsize=(10.2, 4.2))
    for ax, (eq, color, titulo) in zip(axes, paneles):
        sub = res_idx.loc[eq].loc[cfgs]
        medias, stds = sub["tokens_s_media"].to_numpy(), sub["tokens_s_std"].to_numpy()
        ymax = ymax_auto(medias, stds, margen=1.32)
        barras = barras_con_error(ax, medias, stds, color, ancho=0.5)
        anotar_barras(ax, barras, medias + stds, ymax * 0.025, [fmt(m) for m in medias], tam=8.5)
        ax.set_xticks(range(len(cfgs)))
        ax.set_xticklabels(etiquetas, fontsize=8.8)
        ax.set_ylabel("Velocidad media (tokens/s)", color=color)
        ax.set_title(titulo)
        ax.set_ylim(0, ymax)

        ax2 = ax.twinx()
        ax2.grid(False)
        ax2.spines["right"].set_visible(True)
        mem = sub["mem_modelo_gb"].to_numpy()
        ax2.plot(range(len(cfgs)), mem, color=AMBER_HIGHLIGHT, marker="o", linewidth=2.2, markersize=6)
        ax2.set_ylabel("Memoria del modelo (GB)", color=AMBER_HIGHLIGHT)
        ax2.set_ylim(0, mem_ymax)
        for xi, m in enumerate(mem):
            # Coloca las etiquetas de memoria sin solaparse con las barras
            offset = -mem_ymax * 0.085 if xi == 0 else mem_ymax * 0.038
            va = "top" if xi == 0 else "bottom"
            ax2.text(
                xi, m + offset, f"{fmt(m)} GB",
                ha="center", va=va, fontsize=8, color=AMBER_HIGHLIGHT, fontweight="bold",
                bbox={"facecolor": "white", "edgecolor": "none", "alpha": 0.78, "pad": 1.2},
            )

    fig.suptitle(
        "Experimento B: Compromiso velocidad–memoria según cuantización (Llama 3.1 8B)",
        fontsize=11, fontweight="bold", color=PRIMARY_SLATE, y=1.02,
    )
    fig.tight_layout()
    guardar_fig(fig, "fig2_expB_cuantizacion", dir_figs)


def fig3_experimento_c(df: pd.DataFrame, res_idx: pd.DataFrame, n_txt: str, dir_figs: Path) -> None:
    modos = [
        ("PC-A", "A2", MUTED_GRAY),
        ("PC-B", "C1", PRIMARY_SLATE),
        ("PC-B", "C2", AMBER_HIGHLIGHT),
        ("PC-B", "A2", ACCENT_TEAL),
    ]
    series, labels, colores = [], [], []
    for eq, cfg, col in modos:
        fila = res_idx.loc[(eq, cfg)]
        pct = fila["pct_gpu"]
        decimales = 1 if 0 < pct < 100 else 0
        labels.append(f"{eq}\n{fila['modo']} ({fmt(pct, decimales)}%)")
        series.append(df[(df["equipo"] == eq) & (df["config"] == cfg)]["tokens_s"].to_numpy())
        colores.append(col)

    medias = np.array([s.mean() for s in series])
    stds = np.array([s.std(ddof=1) for s in series])
    ymax = ymax_auto(medias, stds, margen=1.28)

    fig, (ax_bar, ax_box) = plt.subplots(1, 2, figsize=(10.5, 4.3))
    barras = barras_con_error(ax_bar, medias, stds, colores)
    textos = [f"{fmt(m)}\n({fmt(m / medias[0])}×)" for m in medias]
    anotar_barras(ax_bar, barras, medias + stds, ymax * 0.02, textos)
    ax_bar.set_xticks(range(len(modos)))
    ax_bar.set_xticklabels(labels, fontsize=8.3)
    ax_bar.set_ylabel("Velocidad media (tokens/s)")
    ax_bar.set_title("Velocidad y factor de aceleración (Speedup)")
    ax_bar.set_ylim(0, ymax)

    bp = ax_box.boxplot(series, patch_artist=True, widths=0.5, medianprops={"color": "white", "linewidth": 1.6})
    for caja, col in zip(bp["boxes"], colores):
        caja.set_facecolor(col)
        caja.set_edgecolor(PRIMARY_SLATE)
    ax_box.set_xticks(range(1, len(modos) + 1))
    ax_box.set_xticklabels(labels, fontsize=8.3)
    ax_box.set_yscale("log")
    ax_box.set_ylabel("Velocidad (tokens/s, escala logarítmica)")
    ax_box.set_title(f"Distribución y estabilidad ({n_txt} muestras)")
    ax_box.grid(True, axis="y", which="both", alpha=0.3)

    fig.suptitle(
        "Experimento C: Impacto del hardware y modo de ejecución (Llama 3.1 8B Q4_K_M)",
        fontsize=11, fontweight="bold", color=PRIMARY_SLATE, y=1.02,
    )
    fig.tight_layout()
    guardar_fig(fig, "fig3_expC_hardware_boxplot", dir_figs)


def fig4_ttft_prompts(df: pd.DataFrame, dir_figs: Path) -> None:
    curvas = [
        ("PC-A", "A2", "PC-A CPU — Llama 8B Q4", PRIMARY_SLATE, "-", "o"),
        ("PC-A", "B3", "PC-A CPU — Llama 8B Q8", MUTED_GRAY, "--", "s"),
        ("PC-B", "C1", "PC-B CPU — Llama 8B Q4", SOFT_BLUE, "-", "^"),
        ("PC-B", "C2", "PC-B Híbrido — Llama 8B Q4", AMBER_HIGHLIGHT, "-", "D"),
        ("PC-B", "A2", "PC-B GPU — Llama 8B Q4", ACCENT_TEAL, "-", "o"),
        ("PC-B", "B3", "PC-B GPU — Llama 8B Q8", "#0F766E", ":", "v"),
    ]
    ttft = df.groupby(["equipo", "config", "prompt"])["ttft_ms"].median()
    en_curvas = pd.concat([df[(df["equipo"] == eq) & (df["config"] == cfg)] for eq, cfg, *_ in curvas])
    tokens_med = en_curvas.groupby("prompt")["tokens_prompt"].median()

    x = np.arange(len(PROMPTS))
    fig, ax = plt.subplots(figsize=(9.2, 4.5))
    for eq, cfg, lab, col, ls, mk in curvas:
        ax.plot(
            x, ttft.loc[(eq, cfg)].reindex(PROMPTS).to_numpy(),
            label=lab, color=col, linestyle=ls, marker=mk, linewidth=2.0, markersize=6.5,
        )
    ax.set_yscale("log")
    ax.set_xticks(x)
    ax.set_xticklabels([f"{p} ({NOMBRES_PROMPT[p]}, ~{tokens_med[p]:.0f} tok)" for p in PROMPTS], fontsize=9)
    ax.set_ylabel("TTFT mediano (ms, escala logarítmica)")
    ax.set_title("Evolución de la latencia inicial (TTFT) con la longitud del prompt (Llama 3.1 8B)")
    ax.grid(True, which="both")
    ax.legend(frameon=True, fontsize=8.2, ncol=2, loc="upper left")
    fig.tight_layout()
    guardar_fig(fig, "fig4_ttft_prompts", dir_figs)


def fig5_ancho_banda(res_idx: pd.DataFrame, dir_figs: Path) -> None:
    cfgs = ["A1", "A2", "A3", "B2", "B3"]
    bw = res_idx.loc["PC-B"].loc[cfgs, "bw_efectivo_gbs"].to_numpy()
    fig, ax = plt.subplots(figsize=(8.8, 4.1))
    barras = ax.bar(range(len(cfgs)), bw, width=0.52, color=ACCENT_TEAL, edgecolor=PRIMARY_SLATE, linewidth=0.8)
    ax.axhline(
        BW_TEORICO_PCB_GBS, color=AMBER_HIGHLIGHT, linestyle="--", linewidth=1.8,
        label=f"Límite teórico RTX 3060 GDDR6 ({BW_TEORICO_PCB_GBS:.0f} GB/s)",
    )
    textos = [f"{fmt(b, 1)} GB/s\n({fmt(b / BW_TEORICO_PCB_GBS * 100, 1)}%)" for b in bw]
    anotar_barras(ax, barras, bw, 8, textos, tam=8.3)
    ax.set_xticks(range(len(cfgs)))
    ax.set_xticklabels([etiqueta_config(c) for c in cfgs], fontsize=8.6)
    ax.set_ylabel("Ancho de banda efectivo (GB/s)")
    ax.set_title(f"Validación del modelo de ancho de banda en PC-B ({HW_PCB})")
    ax.set_ylim(0, BW_TEORICO_PCB_GBS * 1.15)
    ax.legend(loc="upper left", frameon=True, fontsize=8.5)
    fig.tight_layout()
    guardar_fig(fig, "fig5_ancho_banda_gpu", dir_figs)


def fig6_segunda_serie(dir_figs: Path) -> None:
    """
    FIGURA 6: Evolución de la velocidad de generación
    de Qwen 2.5 3B durante las diez iteraciones.
    """

    iteraciones = np.arange(1, 11)

    # Valores registrados en la Tabla 15 del informe.
    velocidades = np.array([
        12.34, 13.07, 14.30, 12.57, 13.97,
        14.25, 14.44, 13.71, 12.83, 14.20
    ], dtype=float)

    fig, ax = plt.subplots(figsize=(8.8, 2.0))

    ax.plot(
        iteraciones,
        velocidades,
        color=PRIMARY_SLATE,
        linewidth=1.5,
        marker="o",
        markersize=4.5,
        markerfacecolor=ACCENT_TEAL,
        markeredgecolor=PRIMARY_SLATE
    )

    ax.set_xlabel("Iteración")
    ax.set_ylabel("Velocidad de generación (tokens/s)")

    ax.set_xlim(1, 10)
    ax.set_ylim(0, 15)

    ax.set_xticks(iteraciones)
    ax.set_yticks(np.arange(0, 16, 3))

    ax.grid(
        True,
        which="major",
        linestyle="--",
        color="#94A3B8",
        alpha=0.35
    )

    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)

    fig.tight_layout()

    guardar_fig(fig, "fig6_segunda_serie", dir_figs)


def generar_graficas(df: pd.DataFrame, res: pd.DataFrame, dir_figs: Path) -> None:
    res_idx = res.set_index(["equipo", "config"]).sort_index()
    n_txt = texto_n(res)
    fig1_experimento_a(res_idx, n_txt, dir_figs)
    fig2_experimento_b(res_idx, dir_figs)
    fig3_experimento_c(df, res_idx, n_txt, dir_figs)
    fig4_ttft_prompts(df, dir_figs)
    fig5_ancho_banda(res_idx, dir_figs)
    fig6_segunda_serie(dir_figs)


# ======================================================================
# PUNTO DE ENTRADA
# ======================================================================
def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Análisis estadístico y gráficas del estudio Ollama (CESI 2026)")
    p.add_argument("--pca", type=Path, default=DIR_PCA_DEFECTO, help="Carpeta de resultados de PC-A")
    p.add_argument("--pcb", type=Path, default=DIR_PCB_DEFECTO, help="Carpeta de resultados de PC-B")
    p.add_argument("--out-datos", type=Path, default=DIR_OUT_DATA_DEFECTO, help="Carpeta de salida para los CSV")
    p.add_argument("--out-figs", type=Path, default=DIR_OUT_FIGS_DEFECTO, help="Carpeta de salida para las figuras")
    p.add_argument("--sin-xlsx", action="store_true", help="No generar datos_brutos.xlsx faltantes")
    return p.parse_args()


def main() -> None:
    args = parse_args()
    args.out_datos.mkdir(parents=True, exist_ok=True)
    args.out_figs.mkdir(parents=True, exist_ok=True)

    if not args.sin_xlsx:
        for carpeta in (args.pca, args.pcb):
            exportar_xlsx_si_falta(carpeta)

    df_total, df_validos, cal = cargar_datos(args.pca, args.pcb)
    verificar_calidad_datos(df_total)

    res = resumen_global(df_validos)
    guardar_csv(res, args.out_datos / "resumen_global.csv")
    guardar_csv(pruebas_hipotesis(df_validos), args.out_datos / "pruebas_hipotesis.csv")
    guardar_csv(desglose_por_prompt(df_validos), args.out_datos / "desglose_por_prompt.csv")
    guardar_csv(resumen_calentamientos(cal), args.out_datos / "resumen_calentamientos.csv")

    imprimir_kruskal_wallis(df_validos)
    generar_graficas(df_validos, res, args.out_figs)

    print("\n[OK] Análisis completado.")
    print(f"  - Mediciones válidas: {len(df_validos)} de {len(df_total)}")
    print(f"  - Tablas CSV:         {args.out_datos}")
    print(f"  - Gráficas PDF/PNG:   {args.out_figs}")


if __name__ == "__main__":
    main()