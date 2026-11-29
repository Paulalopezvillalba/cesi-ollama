# CESI: benchmark de inferencia local con Ollama

Proyecto experimental para medir cómo afectan el modelo, la cuantización y el hardware al rendimiento de la inferencia local de LLM. El benchmark registra velocidad de generación, TTFT (tiempo hasta el primer token), memoria RAM/VRAM y uso de CPU/GPU. El análisis calcula estadísticas y contrastes, y genera tablas y gráficas.

La inferencia se ejecuta localmente mediante la API de Ollama. La primera descarga de modelos puede requerir conexión a Internet; no se usan claves, contraseñas ni credenciales.

## Autores

- Javier Rey Vigara (`i42revij`)
- Paula López Villalba (`i32lovip`)
- Pedro Molina Borrego (`i42mobop`)
- Esther Salinas Sánchez (`i42sasae`)

## Qué compara

Se evalúan Qwen 2.5 3B Q4, Llama 3.1 8B en Q4/Q5/Q8 y Gemma 2 9B Q4. PC-A ejecuta las configuraciones en CPU; PC-B añade ejecución en GPU y, para Llama 8B Q4, modos CPU e híbrido. La batería contiene tres prompts de longitud creciente y limita la respuesta a 200 tokens.

## Requisitos

- Python 3. El proyecto no fija una versión mínima.
- Ollama instalado y su servicio activo en `http://localhost:11434`.
- Espacio en disco y memoria suficientes para los modelos. El benchmark descarga automáticamente los modelos que falten.
- Una GPU NVIDIA compatible con Ollama para reproducir los modos GPU e híbrido del PC-B. En el PC-A las configuraciones se ejecutan en CPU.

El benchmark básico usa la biblioteca estándar de Python. Estas bibliotecas son opcionales para las funciones indicadas:

| Biblioteca | Uso |
| --- | --- |
| `psutil` | Métricas de RAM y CPU; sin ella algunas métricas no estarán disponibles. |
| `openpyxl` | Exportar los datos a `.xlsx`; los CSV se generan igualmente si no está instalada. |

El script de análisis requiere `numpy`, `pandas`, `scipy` y `matplotlib`. `openpyxl` permite además crear hojas Excel si faltan. Desde la raíz del repositorio, instala las dependencias así:

```powershell
python -m pip install numpy pandas scipy matplotlib
python -m pip install psutil openpyxl
```

## Ejecutar el benchmark

Ejecuta los comandos desde la raíz del repositorio. Antes de empezar, comprueba que Ollama está iniciado. El benchmark consulta su API local y descarga los modelos seleccionados si aún no están instalados.

Prueba rápida de una configuración, con una repetición por prompt:

```powershell
python benchmark_ollama.py --equipo PC-A --prueba
```

Experimento completo para cada equipo:

```powershell
python benchmark_ollama.py --equipo PC-A
python benchmark_ollama.py --equipo PC-B
```

Para repetir solo algunas configuraciones definidas para el equipo:

```powershell
python benchmark_ollama.py --equipo PC-A --configs A2 B2
```

El experimento completo realiza 10 repeticiones de cada uno de los 3 prompts por configuración: 150 ejecuciones medidas en PC-A y 210 en PC-B, además de un calentamiento por configuración. Puede tardar bastante, especialmente en CPU.

## Analizar los resultados

Por defecto, `analisis_resultados.py` lee las carpetas del experimento incluido en este repositorio:

- `resultados/PC-A_20261121_185617`
- `resultados/PC-B_20261123_175546`

Para analizarlas:

```powershell
python analisis_resultados.py
```

Para analizar carpetas de una ejecución nueva, indica las rutas creadas por el benchmark:

```powershell
python analisis_resultados.py `
  --pca "resultados\PC-A_20261121_185617" `
  --pcb "resultados\PC-B_20261123_175546"
```

Sustituye esas rutas por las carpetas correspondientes a tus ejecuciones. También se puede omitir la creación de Excel para los CSV de entrada:

```powershell
python analisis_resultados.py --sin-xlsx
```

Los argumentos `--out-datos` y `--out-figs` permiten cambiar las carpetas de salida.

## Dónde están los datos y resultados

Cada ejecución del benchmark crea una carpeta `resultados/<equipo>_<fecha>/` con:

- `datos_brutos.csv`: una fila por ejecución medida.
- `calentamientos.csv`: ejecuciones de calentamiento, excluidas del análisis.
- `sistema.json`: hardware, parámetros y versión de Ollama registrada.
- `datos_brutos.xlsx`: copia opcional del CSV si `openpyxl` está disponible.

El análisis guarda `resumen_global.csv`, `pruebas_hipotesis.csv`, `desglose_por_prompt.csv` y `resumen_calentamientos.csv` en `resultados/analisis/`. Las seis gráficas se guardan en `informe/figuras/` en formatos PDF y PNG. Las salidas predeterminadas de análisis son las carpetas incluidas arriba; para datos nuevos, pasa sus rutas con `--pca` y `--pcb`.

## Versiones registradas

Las versiones de Ollama se guardaron en `sistema.json`: **0.40.16 en PC-A** y **0.40.17 en PC-B**. Los datos del experimento no registran la versión de Python ni las versiones de las bibliotecas, y el repositorio no las fija en un archivo de requisitos. En el entorno disponible al redactar este README, `python --version` informa **3.15.2**; esto no confirma que esa fuera la versión usada en ambas mediciones. El informe también señala que PC-B se ejecutó en WSL2 sin `psutil`.

Para consultar las versiones instaladas en tu entorno:

```powershell
python --version
python -m pip show numpy pandas scipy matplotlib psutil openpyxl
ollama --version
```