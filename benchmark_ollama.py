#!/usr/bin/env python3
"""
benchmark_ollama.py
Benchmark experimental automatizado para evaluar el rendimiento de inferencia local
con Ollama (modelos, cuantizaciones y modos CPU / GPU / Híbrido).
"""

import argparse
import csv
import ctypes
import json
import os
import platform
import random
import subprocess
import threading
import time
import urllib.error
import urllib.request
import uuid
from datetime import datetime

try:
    import psutil
except ImportError:
    psutil = None

try:
    import openpyxl
except ImportError:
    openpyxl = None


OLLAMA_BASE_URL = "http://localhost:11434"

# Configuraciones definidas en la Tabla 5 de la memoria
CONFIGURACIONES_POR_EQUIPO = {
    "PC-A": [
        {"config": "A1", "experimentos": "A", "modelo": "qwen2.5:3b", "cuantizacion": "Q4_K_M", "modo": "CPU", "num_gpu": 0},
        {"config": "A2", "experimentos": "A, B, C", "modelo": "llama3.1:8b-instruct-q4_K_M", "cuantizacion": "Q4_K_M", "modo": "CPU", "num_gpu": 0},
        {"config": "A3", "experimentos": "A", "modelo": "gemma2:9b-instruct-q4_K_M", "cuantizacion": "Q4_K_M", "modo": "CPU", "num_gpu": 0},
        {"config": "B2", "experimentos": "B", "modelo": "llama3.1:8b-instruct-q5_K_M", "cuantizacion": "Q5_K_M", "modo": "CPU", "num_gpu": 0},
        {"config": "B3", "experimentos": "B", "modelo": "llama3.1:8b-instruct-q8_0", "cuantizacion": "Q8_0", "modo": "CPU", "num_gpu": 0},
    ],
    "PC-B": [
        {"config": "A1", "experimentos": "A", "modelo": "qwen2.5:3b", "cuantizacion": "Q4_K_M", "modo": "GPU", "num_gpu": 999},
        {"config": "A2", "experimentos": "A, B, C", "modelo": "llama3.1:8b-instruct-q4_K_M", "cuantizacion": "Q4_K_M", "modo": "GPU", "num_gpu": 999},
        {"config": "A3", "experimentos": "A", "modelo": "gemma2:9b-instruct-q4_K_M", "cuantizacion": "Q4_K_M", "modo": "GPU", "num_gpu": 999},
        {"config": "B2", "experimentos": "B", "modelo": "llama3.1:8b-instruct-q5_K_M", "cuantizacion": "Q5_K_M", "modo": "GPU", "num_gpu": 999},
        {"config": "B3", "experimentos": "B", "modelo": "llama3.1:8b-instruct-q8_0", "cuantizacion": "Q8_0", "modo": "GPU", "num_gpu": 999},
        {"config": "C1", "experimentos": "C", "modelo": "llama3.1:8b-instruct-q4_K_M", "cuantizacion": "Q4_K_M", "modo": "CPU", "num_gpu": 0},
        {"config": "C2", "experimentos": "C", "modelo": "llama3.1:8b-instruct-q4_K_M", "cuantizacion": "Q4_K_M", "modo": "Híbrido", "num_gpu": 16},
    ],
}

PARAMETROS_GENERACION = {
    "temperature": 0,
    "num_ctx": 2048,
    "seed": 42,
    "num_predict": 200,
}

COLUMNAS_CSV = [
    "id_ejecucion", "fecha_hora", "equipo", "config", "experimentos", "modelo",
    "cuantizacion", "modo", "num_gpu", "prompt", "repeticion", "resultado", "detalle",
    "tokens_s", "ttft_ms", "ram_ollama_pico_mib", "vram_pico_mib", "memoria_modelo_gb",
    "memoria_modelo_gpu_gb", "pct_modelo_en_gpu", "cpu_uso_medio_pct",
    "gpu_uso_medio_pct", "gpu_temp_max_c", "tokens_prompt", "tokens_generados",
    "prompt_tokens_s", "load_duration_s", "prompt_eval_duration_s",
    "tiempo_total_cliente_s", "eval_duration_s", "total_duration_s",
    "done_reason", "longitud_respuesta_chars"
]


def generar_logs_sinteticos(num_lineas: int, semilla: int = 2026) -> str:
    """Genera registros sintéticos reproducibles de servidor web con semilla fija."""
    rng = random.Random(semilla)
    ips = [
        "192.168.1.45", "10.0.14.22", "172.16.8.103", "84.120.43.19",
        "213.97.112.8", "66.249.66.1", "185.220.101.4", "95.127.88.210"
    ]
    metodos = ["GET", "POST", "PUT", "DELETE"]
    rutas = [
        "/api/v1/auth/login", "/api/v1/users/profile", "/productos/catalogo?page=2",
        "/static/js/app.bundle.js", "/api/v1/orders/checkout", "/admin/dashboard",
        "/wp-login.php", "/api/v1/metrics/health", "/uploads/2026/11/report.pdf"
    ]
    codigos = [200, 200, 200, 201, 304, 400, 401, 403, 404, 500, 502]
    agentes = [
        "Mozilla/5.0 (Windows NT 10.0; Win64; x64)",
        "curl/8.4.0",
        "python-requests/2.31.0",
        "Googlebot/2.1 (+http://www.google.com/bot.html)"
    ]
    lineas = []
    for i in range(num_lineas):
        ip = rng.choice(ips)
        minuto = 10 + (i // 3)
        segundo = (i * 7 + rng.randint(0, 5)) % 60
        metodo = rng.choice(metodos)
        ruta = rng.choice(rutas)
        status = rng.choice(codigos)
        bytes_env = rng.randint(128, 48500)
        latencia_ms = rng.randint(4, 1850)
        agente = rng.choice(agentes)
        lineas.append(
            f'{ip} - - [21/Nov/2026:18:{minuto:02d}:{segundo:02d} +0100] '
            f'"{metodo} {ruta} HTTP/1.1" {status} {bytes_env} {latencia_ms}ms "{agente}"'
        )
    return "\n".join(lineas)


def construir_bateria_prompts() -> dict:
    """Construye los prompts P1 (~60 tok), P2 (~300 tok) y P3 (~1000-1400 tok)."""
    p1 = (
        "Escribe un texto de aproximadamente 300 palabras explicando las ventajas "
        "y desventajas de utilizar inteligencia artificial en la educación."
    )
    logs_p2 = generar_logs_sinteticos(6, semilla=2026)
    p2 = (
        "Actúa como administrador de sistemas. Analiza las siguientes 6 líneas de registro "
        "de un servidor web, identifica códigos de error HTTP, posibles anomalías de seguridad "
        "o latencia y propón acciones correctivas concretas:\n\n" + logs_p2
    )
    logs_p3 = generar_logs_sinteticos(25, semilla=2026)
    p3 = (
        "Actúa como administrador de sistemas sénior. Analiza detalladamente las siguientes 25 líneas "
        "de registro de un servidor web, clasifica los códigos de estado HTTP, detecta patrones de "
        "posibles ataques o abuso de endpoints, identifica cuellos de botella de latencia y redacta "
        "un informe técnico con recomendaciones de mitigación:\n\n" + logs_p3
    )
    return {"P1": p1, "P2": p2, "P3": p3}


def evitar_suspension_windows(activar: bool):
    """Evita que Windows entre en suspensión durante la ejecución del benchmark."""
    if platform.system() != "Windows":
        return
    ES_CONTINUOUS = 0x80000000
    ES_SYSTEM_REQUIRED = 0x00000001
    try:
        if activar:
            ctypes.windll.kernel32.SetThreadExecutionState(ES_CONTINUOUS | ES_SYSTEM_REQUIRED)
        else:
            ctypes.windll.kernel32.SetThreadExecutionState(ES_CONTINUOUS)
    except Exception:
        pass


def api_request(endpoint: str, payload: dict = None, timeout: int = 900):
    """Realiza una petición JSON síncrona a la API REST de Ollama."""
    url = f"{OLLAMA_BASE_URL}{endpoint}"
    data = json.dumps(payload).encode("utf-8") if payload is not None else None
    headers = {"Content-Type": "application/json"} if payload is not None else {}
    req = urllib.request.Request(url, data=data, headers=headers)
    with urllib.request.urlopen(req, timeout=timeout) as resp:
        body = resp.read().decode("utf-8")
        return json.loads(body) if body else {}


def comprobar_ollama_activo() -> str:
    """Verifica que el servidor local de Ollama responde y devuelve su versión."""
    try:
        info = api_request("/api/version", timeout=10)
        return info.get("version", "desconocida")
    except Exception as exc:
        raise RuntimeError(
            f"No se pudo conectar con Ollama en {OLLAMA_BASE_URL}. "
            f"Asegúrate de que el servicio está iniciado. Error: {exc}"
        )


def asegurar_modelo_descargado(modelo: str):
    """Comprueba si el modelo está en local; si falta, lo descarga mediante /api/pull."""
    tags = api_request("/api/tags", timeout=30)
    instalados = {m.get("name") for m in tags.get("models", [])}
    if modelo in instalados or f"{modelo}:latest" in instalados:
        return
    print(f"  [Descarga] El modelo '{modelo}' no está en local. Descargando (/api/pull)...")
    api_request("/api/pull", {"name": modelo, "stream": False}, timeout=3600)
    print(f"  [Descarga] '{modelo}' descargado correctamente.")


def descargar_todos_modelos_en_memoria():
    """Descarga de memoria cualquier modelo cargado previamente (/api/ps + keep_alive=0)."""
    try:
        ps = api_request("/api/ps", timeout=15)
        for m in ps.get("models", []):
            nombre = m.get("name")
            if nombre:
                try:
                    api_request("/api/generate", {"model": nombre, "keep_alive": 0}, timeout=30)
                except Exception:
                    pass
        time.sleep(1.5)
    except Exception:
        pass


def consultar_estado_modelo_ps(modelo: str) -> dict:
    """Consulta /api/ps para obtener memoria total, memoria en GPU y % alojado en GPU."""
    try:
        ps = api_request("/api/ps", timeout=15)
        for m in ps.get("models", []):
            if m.get("name") == modelo or m.get("model") == modelo:
                size_bytes = m.get("size", 0)
                vram_bytes = m.get("size_vram", 0)
                size_gb = round(size_bytes / (1024 ** 3), 3) if size_bytes else 0.0
                vram_gb = round(vram_bytes / (1024 ** 3), 3) if vram_bytes else 0.0
                pct_gpu = round((vram_bytes / size_bytes) * 100.0, 1) if size_bytes > 0 else 0.0
                return {
                    "memoria_modelo_gb": size_gb,
                    "memoria_modelo_gpu_gb": vram_gb,
                    "pct_modelo_en_gpu": pct_gpu,
                }
    except Exception:
        pass
    return {"memoria_modelo_gb": 0.0, "memoria_modelo_gpu_gb": 0.0, "pct_modelo_en_gpu": 0.0}


def obtener_info_sistema(equipo: str, version_ollama: str) -> dict:
    """Recopila hardware, SO, controlador GPU, versión de Ollama y parámetros."""
    gpu_nombre = "No detectada"
    gpu_driver = "N/A"
    try:
        out = subprocess.check_output(
            ["nvidia-smi", "--query-gpu=name,driver_version", "--format=csv,noheader"],
            stderr=subprocess.DEVNULL, text=True, timeout=5
        ).strip()
        if out:
            partes = [p.strip() for p in out.splitlines()[0].split(",")]
            gpu_nombre = partes[0]
            gpu_driver = partes[1] if len(partes) > 1 else "N/A"
    except Exception:
        if platform.system() == "Windows":
            try:
                cmd = 'powershell -Command "Get-CimInstance Win32_VideoController | Select-Object -First 1 Name,DriverVersion | ConvertTo-Json"'
                out = subprocess.check_output(cmd, shell=True, stderr=subprocess.DEVNULL, text=True, timeout=8).strip()
                if out:
                    data = json.loads(out)
                    gpu_nombre = data.get("Name", gpu_nombre)
                    gpu_driver = data.get("DriverVersion", gpu_driver)
            except Exception:
                pass

    ram_total_gb = round(psutil.virtual_memory().total / (1024 ** 3), 2) if psutil else None
    nucleos_fisicos = psutil.cpu_count(logical=False) if psutil else None
    hilos_logicos = psutil.cpu_count(logical=True) if psutil else os.cpu_count()

    return {
        "equipo": equipo,
        "fecha_inicio": datetime.now().isoformat(),
        "sistema_operativo": f"{platform.system()} {platform.release()} ({platform.version()})",
        "arquitectura": platform.machine(),
        "procesador": platform.processor(),
        "nucleos_fisicos": nucleos_fisicos,
        "hilos_logicos": hilos_logicos,
        "ram_total_gb": ram_total_gb,
        "gpu_nombre": gpu_nombre,
        "gpu_driver": gpu_driver,
        "version_ollama": version_ollama,
        "parametros_generacion": PARAMETROS_GENERACION,
    }


class MonitorHardware(threading.Thread):
    """Hilo de monitorización que muestrea cada 250 ms RAM de Ollama, CPU y GPU NVIDIA."""

    def __init__(self, intervalo_s: float = 0.25):
        super().__init__(daemon=True)
        self.intervalo_s = intervalo_s
        self._stop_event = threading.Event()
        self.ram_ollama_muestras_mib = []
        self.cpu_muestras_pct = []
        self.vram_muestras_mib = []
        self.gpu_uso_muestras_pct = []
        self.gpu_temp_muestras_c = []
        self._tiene_nvidia = self._comprobar_nvidia()

    @staticmethod
    def _comprobar_nvidia() -> bool:
        try:
            subprocess.check_output(["nvidia-smi"], stderr=subprocess.DEVNULL, timeout=2)
            return True
        except Exception:
            return False

    def _medir_ram_ollama_mib(self) -> float:
        if not psutil:
            return 0.0
        total_bytes = 0
        for proc in psutil.process_iter(["name", "memory_info"]):
            try:
                nombre = (proc.info["name"] or "").lower()
                if "ollama" in nombre and proc.info["memory_info"]:
                    total_bytes += proc.info["memory_info"].rss
            except (psutil.NoSuchProcess, psutil.AccessDenied):
                pass
        return total_bytes / (1024 ** 2)

    def _medir_nvidia(self):
        try:
            out = subprocess.check_output(
                [
                    "nvidia-smi",
                    "--query-gpu=memory.used,utilization.gpu,temperature.gpu",
                    "--format=csv,noheader,nounits"
                ],
                stderr=subprocess.DEVNULL, text=True, timeout=2
            ).strip()
            if out:
                vals = [float(x.strip()) for x in out.splitlines()[0].split(",")]
                if len(vals) >= 3:
                    self.vram_muestras_mib.append(vals[0])
                    self.gpu_uso_muestras_pct.append(vals[1])
                    self.gpu_temp_muestras_c.append(vals[2])
        except Exception:
            pass

    def run(self):
        if psutil:
            psutil.cpu_percent(interval=None)
        while not self._stop_event.is_set():
            if psutil:
                self.ram_ollama_muestras_mib.append(self._medir_ram_ollama_mib())
                self.cpu_muestras_pct.append(psutil.cpu_percent(interval=None))
            if self._tiene_nvidia:
                self._medir_nvidia()
            self._stop_event.wait(self.intervalo_s)

    def detener_y_resumir(self) -> dict:
        self._stop_event.set()
        self.join(timeout=2.0)
        return {
            "ram_ollama_pico_mib": round(max(self.ram_ollama_muestras_mib), 2) if self.ram_ollama_muestras_mib else 0.0,
            "cpu_uso_medio_pct": round(sum(self.cpu_muestras_pct) / len(self.cpu_muestras_pct), 2) if self.cpu_muestras_pct else 0.0,
            "vram_pico_mib": round(max(self.vram_muestras_mib), 2) if self.vram_muestras_mib else None,
            "gpu_uso_medio_pct": round(sum(self.gpu_uso_muestras_pct) / len(self.gpu_uso_muestras_pct), 2) if self.gpu_uso_muestras_pct else None,
            "gpu_temp_max_c": round(max(self.gpu_temp_muestras_c), 1) if self.gpu_temp_muestras_c else None,
        }


def ejecutar_inferencia_streaming(modelo: str, prompt_texto: str, num_gpu: int, timeout_s: int = 900) -> dict:
    """
    Envía una petición a /api/generate en streaming, mide TTFT real desde el cliente,
    monitoriza el hardware cada 250 ms y clasifica el resultado.
    """
    prefijo_unico = f"[Solicitud {uuid.uuid4().hex[:8]}] "
    prompt_final = prefijo_unico + prompt_texto

    opciones = dict(PARAMETROS_GENERACION)
    opciones["num_gpu"] = num_gpu

    payload = {
        "model": modelo,
        "prompt": prompt_final,
        "stream": True,
        "options": opciones,
    }

    monitor = MonitorHardware(intervalo_s=0.25)
    monitor.start()

    t_envio = time.perf_counter()
    t_primer_token = None
    fragmentos = []
    ultimo_paquete = {}
    resultado = "Sin resultado"
    detalle = ""

    try:
        req = urllib.request.Request(
            f"{OLLAMA_BASE_URL}/api/generate",
            data=json.dumps(payload).encode("utf-8"),
            headers={"Content-Type": "application/json"}
        )
        with urllib.request.urlopen(req, timeout=timeout_s) as resp:
            for raw_line in resp:
                linea = raw_line.decode("utf-8").strip()
                if not linea:
                    continue
                data = json.loads(linea)
                if "error" in data:
                    resultado = "Sin resultado"
                    detalle = f"Error Ollama: {data['error']}"
                    break
                token_str = data.get("response", "")
                if token_str and t_primer_token is None:
                    t_primer_token = time.perf_counter()
                fragmentos.append(token_str)
                if data.get("done"):
                    ultimo_paquete = data
                    break

        t_fin = time.perf_counter()
        hw = monitor.detener_y_resumir()
        texto_completo = "".join(fragmentos)

        eval_count = ultimo_paquete.get("eval_count", 0)
        prompt_eval_count = ultimo_paquete.get("prompt_eval_count", 0)
        eval_duration_s = ultimo_paquete.get("eval_duration", 0) / 1e9
        prompt_eval_duration_s = ultimo_paquete.get("prompt_eval_duration", 0) / 1e9
        load_duration_s = ultimo_paquete.get("load_duration", 0) / 1e9
        total_duration_s = ultimo_paquete.get("total_duration", 0) / 1e9
        done_reason = ultimo_paquete.get("done_reason", "")

        # Clasificación según Tabla 8
        if detalle.startswith("Error Ollama"):
            pass
        elif not ultimo_paquete or not ultimo_paquete.get("done"):
            resultado = "Inválido"
            detalle = "Respuesta interrumpida antes de done=True"
        elif eval_count <= 0 or not texto_completo.strip():
            resultado = "Inválido"
            detalle = "Respuesta vacía o 0 tokens generados"
        elif prompt_eval_count >= PARAMETROS_GENERACION["num_ctx"]:
            resultado = "Inválido"
            detalle = f"Prompt ({prompt_eval_count} tok) excede num_ctx ({PARAMETROS_GENERACION['num_ctx']})"
        else:
            resultado = "Válido"
            detalle = "OK"

        tokens_s = round(eval_count / eval_duration_s, 4) if eval_duration_s > 0 else 0.0
        prompt_tokens_s = round(prompt_eval_count / prompt_eval_duration_s, 4) if prompt_eval_duration_s > 0 else 0.0
        ttft_ms = round((t_primer_token - t_envio) * 1000.0, 2) if t_primer_token is not None else None
        tiempo_total_cliente_s = round(t_fin - t_envio, 4)

        return {
            "resultado": resultado,
            "detalle": detalle,
            "tokens_s": tokens_s,
            "ttft_ms": ttft_ms,
            "ram_ollama_pico_mib": hw["ram_ollama_pico_mib"],
            "vram_pico_mib": hw["vram_pico_mib"],
            "cpu_uso_medio_pct": hw["cpu_uso_medio_pct"],
            "gpu_uso_medio_pct": hw["gpu_uso_medio_pct"],
            "gpu_temp_max_c": hw["gpu_temp_max_c"],
            "tokens_prompt": prompt_eval_count,
            "tokens_generados": eval_count,
            "prompt_tokens_s": prompt_tokens_s,
            "load_duration_s": round(load_duration_s, 6),
            "prompt_eval_duration_s": round(prompt_eval_duration_s, 6),
            "tiempo_total_cliente_s": tiempo_total_cliente_s,
            "eval_duration_s": round(eval_duration_s, 6),
            "total_duration_s": round(total_duration_s, 6),
            "done_reason": done_reason,
            "longitud_respuesta_chars": len(texto_completo),
        }

    except Exception as exc:
        hw = monitor.detener_y_resumir()
        return {
            "resultado": "Sin resultado",
            "detalle": f"Excepción/Timeout: {exc}",
            "tokens_s": 0.0,
            "ttft_ms": None,
            "ram_ollama_pico_mib": hw["ram_ollama_pico_mib"],
            "vram_pico_mib": hw["vram_pico_mib"],
            "cpu_uso_medio_pct": hw["cpu_uso_medio_pct"],
            "gpu_uso_medio_pct": hw["gpu_uso_medio_pct"],
            "gpu_temp_max_c": hw["gpu_temp_max_c"],
            "tokens_prompt": 0,
            "tokens_generados": 0,
            "prompt_tokens_s": 0.0,
            "load_duration_s": 0.0,
            "prompt_eval_duration_s": 0.0,
            "tiempo_total_cliente_s": round(time.perf_counter() - t_envio, 4),
            "eval_duration_s": 0.0,
            "total_duration_s": 0.0,
            "done_reason": "error",
            "longitud_respuesta_chars": 0,
        }


def exportar_excel(ruta_csv: str, ruta_xlsx: str):
    """Genera una copia en formato .xlsx a partir de datos_brutos.csv si openpyxl está instalado."""
    if not openpyxl:
        print("[Aviso] openpyxl no está instalado; se omite la exportación a .xlsx.")
        return
    wb = openpyxl.Workbook()
    ws = wb.active
    ws.title = "Datos Brutos"
    with open(ruta_csv, mode="r", encoding="utf-8") as f:
        for row in csv.reader(f):
            ws.append(row)
    wb.save(ruta_xlsx)


def mostrar_resumen_consola(filas: list):
    """Imprime un resumen agrupado por configuración al finalizar."""
    print("\n" + "=" * 72)
    print("RESUMEN DEL BENCHMARK POR CONFIGURACIÓN")
    print("=" * 72)
    configs_vistas = []
    for f in filas:
        if f["config"] not in configs_vistas:
            configs_vistas.append(f["config"])

    for cfg in configs_vistas:
        sub = [f for f in filas if f["config"] == cfg]
        validas = [f for f in sub if f["resultado"] == "Válido"]
        n_tot = len(sub)
        n_val = len(validas)
        if n_val > 0:
            media_tok = sum(float(x["tokens_s"]) for x in validas) / n_val
            ttfts = [float(x["ttft_ms"]) for x in validas if x["ttft_ms"] is not None]
            media_ttft = sum(ttfts) / len(ttfts) if ttfts else 0.0
            mem_mod = validas[0]["memoria_modelo_gb"]
            pct_gpu = validas[0]["pct_modelo_en_gpu"]
            print(
                f"Config {cfg:<3} | Válidas: {n_val}/{n_tot} | "
                f"Media: {media_tok:6.2f} tok/s | TTFT medio: {media_ttft:7.1f} ms | "
                f"Mem: {mem_mod} GB (GPU: {pct_gpu}%)"
            )
        else:
            print(f"Config {cfg:<3} | Válidas: 0/{n_tot} | Sin ejecuciones válidas")
    print("=" * 72)


def main():
    parser = argparse.ArgumentParser(description="Benchmark automatizado de rendimiento local con Ollama")
    parser.add_argument("--equipo", required=True, choices=["PC-A", "PC-B"], help="Identificador del equipo")
    parser.add_argument("--prueba", action="store_true", help="Ejecuta solo Qwen 2.5 3B (A1) con 1 repetición por prompt")
    parser.add_argument("--configs", nargs="+", help="Lista de configuraciones específicas a ejecutar (ej. A2 B2)")
    args = parser.parse_args()

    version_ollama = comprobar_ollama_activo()
    print(f"[Inicio] Ollama activo (v{version_ollama}) en {args.equipo}.")

    configs = CONFIGURACIONES_POR_EQUIPO[args.equipo]
    if args.prueba:
        configs = [c for c in configs if c["config"] == "A1"]
        n_repeticiones = 1
    else:
        n_repeticiones = 10
        if args.configs:
            seleccion = set(args.configs)
            configs = [c for c in configs if c["config"] in seleccion]

    if not configs:
        print("[Error] No hay configuraciones seleccionadas para ejecutar.")
        return

    # 1. Descargar modelos faltantes antes de empezar las mediciones
    modelos_unicos = sorted({c["modelo"] for c in configs})
    for m in modelos_unicos:
        asegurar_modelo_descargado(m)

    # 2. Preparar carpeta de resultados y guardar sistema.json
    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    carpeta_salida = os.path.join("resultados", f"{args.equipo}_{timestamp}")
    os.makedirs(carpeta_salida, exist_ok=True)

    ruta_csv = os.path.join(carpeta_salida, "datos_brutos.csv")
    ruta_xlsx = os.path.join(carpeta_salida, "datos_brutos.xlsx")
    ruta_cal = os.path.join(carpeta_salida, "calentamientos.csv")
    ruta_sys = os.path.join(carpeta_salida, "sistema.json")

    info_sistema = obtener_info_sistema(args.equipo, version_ollama)
    info_sistema["modo_prueba_rapida"] = args.prueba
    info_sistema["repeticiones_por_prompt"] = n_repeticiones
    with open(ruta_sys, "w", encoding="utf-8") as f_sys:
        json.dump(info_sistema, f_sys, indent=2, ensure_ascii=False)

    prompts = construir_bateria_prompts()
    rng_orden = random.Random(2026)  # Semilla fija 2026 para el orden aleatorio
    filas_medidas = []
    id_global = 1

    evitar_suspension_windows(True)
    try:
        with open(ruta_csv, "w", newline="", encoding="utf-8") as f_csv,              open(ruta_cal, "w", newline="", encoding="utf-8") as f_cal:

            writer_datos = csv.DictWriter(f_csv, fieldnames=COLUMNAS_CSV)
            writer_cal = csv.DictWriter(f_cal, fieldnames=COLUMNAS_CSV)
            writer_datos.writeheader()
            writer_cal.writeheader()

            for cfg in configs:
                print(f"\n--- Configuración {cfg['config']} | {cfg['modelo']} | Modo: {cfg['modo']} (num_gpu={cfg['num_gpu']}) ---")

                # Paso 1: descargar modelos previos
                descargar_todos_modelos_en_memoria()

                # Paso 2: ejecución de calentamiento con P1 (descartada del análisis)
                print("  [Calentamiento] Ejecutando P1 para cargar el modelo en memoria...")
                res_cal = ejecutar_inferencia_streaming(cfg["modelo"], prompts["P1"], cfg["num_gpu"])

                # Paso 3: verificar porcentaje alojado en GPU tras cargar
                estado_ps = consultar_estado_modelo_ps(cfg["modelo"])
                print(
                    f"  [Estado /api/ps] Memoria modelo: {estado_ps['memoria_modelo_gb']} GB | "
                    f"En GPU: {estado_ps['memoria_modelo_gpu_gb']} GB ({estado_ps['pct_modelo_en_gpu']}%)"
                )

                fila_cal = {
                    "id_ejecucion": f"CAL-{cfg['config']}",
                    "fecha_hora": datetime.now().isoformat(),
                    "equipo": args.equipo,
                    "config": cfg["config"],
                    "experimentos": cfg["experimentos"],
                    "modelo": cfg["modelo"],
                    "cuantizacion": cfg["cuantizacion"],
                    "modo": cfg["modo"],
                    "num_gpu": cfg["num_gpu"],
                    "prompt": "P1",
                    "repeticion": 0,
                    **estado_ps,
                    **res_cal,
                }
                writer_cal.writerow(fila_cal)
                f_cal.flush()

                # Paso 4: lista de tareas (P1, P2, P3 x N repeticiones) en orden aleatorio con semilla 2026
                tareas = []
                for nombre_p in ["P1", "P2", "P3"]:
                    for rep in range(1, n_repeticiones + 1):
                        tareas.append((nombre_p, rep))
                rng_orden.shuffle(tareas)

                for idx, (nombre_p, rep) in enumerate(tareas, start=1):
                    time.sleep(2.0)  # Pausa de 2 s entre ejecuciones
                    res = ejecutar_inferencia_streaming(cfg["modelo"], prompts[nombre_p], cfg["num_gpu"])
                    estado_actual = consultar_estado_modelo_ps(cfg["modelo"])
                    if estado_actual["memoria_modelo_gb"] == 0.0:
                        estado_actual = estado_ps

                    fila = {
                        "id_ejecucion": id_global,
                        "fecha_hora": datetime.now().isoformat(),
                        "equipo": args.equipo,
                        "config": cfg["config"],
                        "experimentos": cfg["experimentos"],
                        "modelo": cfg["modelo"],
                        "cuantizacion": cfg["cuantizacion"],
                        "modo": cfg["modo"],
                        "num_gpu": cfg["num_gpu"],
                        "prompt": nombre_p,
                        "repeticion": rep,
                        **estado_actual,
                        **res,
                    }
                    writer_datos.writerow(fila)
                    f_csv.flush()
                    filas_medidas.append(fila)
                    id_global += 1

                    print(
                        f"  [{idx:02d}/{len(tareas):02d}] {nombre_p} (rep {rep:02d}) -> "
                        f"{res['resultado']} | {res['tokens_s']:.2f} tok/s | TTFT: {res['ttft_ms']} ms"
                    )

        exportar_excel(ruta_csv, ruta_xlsx)
        mostrar_resumen_consola(filas_medidas)
        print(f"\n[Finalizado] Resultados guardados en: {carpeta_salida}")

    finally:
        evitar_suspension_windows(False)


if __name__ == "__main__":
    main()
