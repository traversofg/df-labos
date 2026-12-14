# df-labos

Herramientas en Python para automatizar mediciones y análisis en los laboratorios de Física (FCEN-UBA).

La idea surgió de algo concreto: en los labos se pasan horas configurando instrumentos a mano, anotando valores y repitiendo la misma medición con un parámetro distinto. Este repo junta el código que fui escribiendo para que la computadora haga esa parte: controlar los instrumentos, adquirir los datos y procesarlos.

## Qué hay

### `PyVISA/`: control remoto de instrumentos

Control por USB de un **osciloscopio Tektronix** y un **generador de funciones Siglent** usando [PyVISA](https://pyvisa.readthedocs.io/) y comandos SCPI.

- **`pyvisa_manager.py`**
  - `Osciloscopio` y `Generador`: clases que encapsulan la conexión, la configuración y la adquisición. El osciloscopio descarga la forma de onda completa en binario y la convierte a tiempo (s) y tensión (V) con los factores de escala del propio instrumento, y también hace mediciones puntuales (pico a pico, RMS, frecuencia). Las dos funcionan como *context managers*, así la conexión se cierra sola.
  - `BarridoFrecuencias` y `BarridoAmplitudes`: barridos automáticos. El generador recorre una lista de valores, en cada punto el osciloscopio mide la entrada y la salida, y el resultado sale como DataFrame (y opcionalmente CSV) con la ganancia de cada punto. Sirve, por ejemplo, para medir la respuesta en frecuencia de un circuito sin tocar una perilla.
- **`inst_utils.py`**: versión funcional más simple (inicialización, configuración del generador, mediciones de pico a pico y RMS, adquisición de forma de onda).
- **`exp_transformadores.py`**: uso en un experimento real (relación de espiras y de tensiones en un transformador).
- `RC variable/`: datos adquiridos en un circuito RC con distintos valores de resistencia.

### `df_labos/`: paquete de análisis

- **`plt_utils.py`**: configuración uniforme de gráficos, subplots, media móvil y superposición de curvas.
- **`extras.py`**: perfil de intensidad a lo largo de una línea en una imagen (OpenCV) y cálculo de R² de un ajuste.
- **`file_mgmt.py`**: carga de archivos de datos en lote.
- **`err_propagation.py`** *(en desarrollo)*: propagación de errores automática; calcula las derivadas parciales de cualquier función con SymPy, así no hay que derivar a mano para cada experimento.

### `OpenCV/`: análisis de imágenes

Procesamiento de fotos del experimento de **anillos de Newton**: ecualización, filtrado gaussiano y perfil de intensidad a lo largo de una línea para ubicar los anillos.

## Ejemplo de uso

```python
from pyvisa_manager import RM, listar_instrumentos, Osciloscopio, BarridoFrecuencias

print(listar_instrumentos())

# Capturar una forma de onda
with Osciloscopio(RM).connect('USB0::0x0699::...::INSTR') as osci:
    osci.identify().setup_default()
    t, V = osci.capture_waveform(channel=1)

# Respuesta en frecuencia de 100 Hz a 10 kHz, en 50 puntos, con 2 V de amplitud
with BarridoFrecuencias(osci_id='USB0::0x0699::...::INSTR',
                        gen_id='USB0::0xF4ED::...::INSTR') as barrido:
    barrido.configure(start=100, end=10_000, amp=2, step=50, range_type='num')
    datos = barrido.run(canal_in=1, canal_out=2, guardar_en='respuesta_rc.csv')
```

## Instalación

```bash
pip install -r requirements.txt
```

Además hace falta un backend VISA: [NI-VISA](https://www.ni.com/visa/) o `pyvisa-py`.

## Tests

Los barridos tienen tests con instrumentos simulados (`tests/conftest.py`): un generador Siglent y un osciloscopio Tektronix falsos que comparten un filtro RC pasabajos, así se verifica tanto la secuencia de comandos SCPI como la ganancia medida. No hace falta hardware ni backend VISA.

```bash
pytest tests
```

## Estado

Proyecto personal en desarrollo. Los comandos SCPI están probados con los instrumentos del laboratorio de la FCEN; otros modelos pueden usar comandos distintos. Los barridos se probaron con instrumentos simulados; falta correrlos de punta a punta en el laboratorio.
