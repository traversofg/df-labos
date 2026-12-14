import time

import numpy as np
import pandas as pd
import pyvisa

RM = pyvisa.ResourceManager()


def listar_instrumentos(rsc_mgr=RM):
    """ Devuelve los recursos VISA conectados (osciloscopios, generadores, etc.) """
    return rsc_mgr.list_resources()


def _generar_valores(start: float, end: float, step: float,
                     range_type: str = 'step') -> np.ndarray:
    """ Valores de un barrido, con paso fijo ('step') o cantidad de puntos ('num') """
    if end <= start:
        raise ValueError(f'Error: end = {end} <= start = {start}')
    if step <= 0:
        raise ValueError(f'Error: step = {step} tiene que ser positivo')

    if range_type == 'step':
        valores = np.arange(start, end + step, step)
        # Si step no divide el rango exacto, arange se pasa de end. La tolerancia
        # conserva end cuando el error de punto flotante lo deja apenas por encima.
        return valores[valores <= end + step * 1e-9]
    if range_type == 'num':
        return np.linspace(start, end, int(step))
    raise KeyError(
        f"range_type tiene que ser 'step' o 'num'. Se recibió: '{range_type}'"
    )


class Osciloscopio:
    """ Osciloscopio Tektronix (serie TDS) controlado por SCPI """

    def __init__(self, rsc_mgr):
        self.rm = rsc_mgr
        self.inst = None
        self.current_channel = None

    def connect(self, rsc_name):
        self.inst = self.rm.open_resource(rsc_name)
        return self

    def disconnect(self):
        if self.inst:
            self.inst.close()

    disconnet = disconnect  # nombre anterior, se mantiene por compatibilidad

    def identify(self):
        """ Identificación del instrumento """
        if self.inst:
            print(
                'Instrument ID: ', self.inst.query('*IDN?')
            )
        return self

    def setup_default(self):
        """ Algunos parametros default de medición """
        self.inst.write('DAT:ENC RPB')
        self.inst.write('DAT:WID 1')
        self.inst.write('HEADER OFF')
        return self

    def set_channel(self, channel: int):
        """ Definir canal activo para medir """
        self.current_channel = channel
        self.inst.write(f'DAT:SOU CH{channel}')
        time.sleep(.5)

    def capture_waveform(self, channel: int = None):
        """ Obtener datos de forma de onda completa, en segundos y volts """
        if channel is None:
            channel = self.current_channel

        self.set_channel(channel)

        xze, xin, yze, ymu, yoff = self.inst.query_ascii_values(
            'WFMPRE:XZE?;XIN?;YZE?;YMU?;YOFF?;',
            separator=';'
        )

        data = self.inst.query_binary_values(
            'CURV?',
            datatype='B',
            container=np.array
        )

        time_data = xze + np.arange(len(data)) * xin
        volt_data = (data - yoff) * ymu + yze

        return time_data, volt_data

    def medir(self, channel: int, tipo: str = 'PK2pk') -> float:
        """ Medición inmediata del osciloscopio (PK2pk, RMS, FREQuency, ...) """
        self.inst.write(f'MEASU:IMM:SOU CH{channel}')
        self.inst.write(f'MEASU:IMM:TYP {tipo}')
        time.sleep(.5)
        return float(self.inst.query('MEASU:IMM:VAL?'))

    def __enter__(self):
        return self

    def __exit__(self, exc_type, exc_val, exc_tb):
        self.disconnect()


class Generador:
    """ Generador de funciones Siglent (serie SDG) controlado por SCPI """

    def __init__(self, rsc_mgr):
        self.rm = rsc_mgr
        self.inst = None

    def connect(self, rsc_name: str):
        self.inst = self.rm.open_resource(rsc_name)
        return self

    def disconnect(self):
        if self.inst:
            self.inst.close()

    def identify(self):
        if self.inst:
            print(
                'Instrument ID: ', self.inst.query('*IDN?')
            )
        return self

    def set_waveform(self,
                     channel: int,
                     waveform: str,
                     freq: float,
                     amp: float = None):

        """ Configurar una onda de salida para el canal elegido """

        cmd = f'C{channel}:BSWV WVTP,{waveform},FRQ,{freq:.2f}'
        if amp is not None:
            cmd += f',AMP,{amp:.2f}'
        self.inst.write(cmd)
        time.sleep(1)
        return self

    def outp_ctrl(self, channel: int, state: bool):
        state_str = 'ON' if state else 'OFF'
        self.inst.write(f'C{channel}:OUTP {state_str}')
        return self

    def __enter__(self):
        return self

    def __exit__(self, exc_type, exc_val, exc_tb):
        self.disconnect()


class _Barrido:
    """
    Base de los barridos: el generador recorre una lista de valores y en cada
    punto el osciloscopio mide la amplitud pico a pico de entrada y de salida.
    """

    columna = None  # nombre del parámetro que se barre

    def __init__(self, osci_id, gen_id, rsc_mgr=RM):
        self.osci = Osciloscopio(rsc_mgr).connect(osci_id).setup_default()
        self.gen = Generador(rsc_mgr).connect(gen_id)
        self.valores = None

    def _aplicar(self, valor):
        raise NotImplementedError

    def run(self, canal_gen: int = 1, canal_in: int = 1, canal_out: int = 2,
            espera: float = 1.0, waveform: str = 'SINE',
            guardar_en: str = None) -> pd.DataFrame:
        """
        Corre el barrido y devuelve un DataFrame con una fila por punto:
        valor barrido, V_in y V_out pico a pico y la ganancia V_out / V_in.

        Args:
            canal_gen: canal del generador que se usa.
            canal_in, canal_out: canales del osciloscopio a la entrada y a la salida.
            espera: segundos que se espera en cada punto para que la señal se estabilice.
            waveform: forma de onda del generador (SINE, SQUARE, ...).
            guardar_en: si se pasa una ruta, también guarda los datos en CSV.
        """
        if self.valores is None:
            raise RuntimeError('Llamá a configure() antes de run()')

        filas = []
        self.gen.outp_ctrl(canal_gen, True)
        try:
            for valor in self.valores:
                self._aplicar(canal_gen, waveform, valor)
                time.sleep(espera)
                v_in = self.osci.medir(canal_in)
                v_out = self.osci.medir(canal_out)
                filas.append({
                    self.columna: valor,
                    'V_in': v_in,
                    'V_out': v_out,
                    'ganancia': v_out / v_in if v_in else np.nan,
                })
        finally:
            self.gen.outp_ctrl(canal_gen, False)

        datos = pd.DataFrame(filas)
        if guardar_en:
            datos.to_csv(guardar_en, index=False)
        return datos

    def close(self):
        self.osci.disconnect()
        self.gen.disconnect()

    def __enter__(self):
        return self

    def __exit__(self, exc_type, exc_val, exc_tb):
        self.close()


class BarridoFrecuencias(_Barrido):
    """ Barrido en frecuencia a amplitud constante (respuesta en frecuencia) """

    columna = 'frecuencia'

    def configure(self, start: float, end: float, amp: float,
                  step: float, range_type: str = 'step'):

        """Configuración del barrido de frecuencias.

        Args:
            start (float): Frecuencia de inicio del barrido en Hz.
            end (float): Frecuencia final del barrido en Hz (debe ser mayor que start).
            amp (float): Amplitud de la onda generada (asumida constante).
            step (float):
                Dependiendo de range_type, representa:\n
                - Espaciado entre frecuencias (si range_type='step')\n
                - Número total de puntos (si range_type='num')
            range_type (str, optional): Tipo de espaciado para el barrido. Opciones:\n
                - 'step': Genera frecuencias con paso fijo (np.arange)\n
                - 'num': Genera N puntos equiespaciados (np.linspace)
                Default: 'step'

        Returns:
            numpy.ndarray: Array con las frecuencias generadas para el barrido.

        Raises:
            ValueError: Si end <= start o si step no es positivo.
            KeyError: Si range_type no es 'step' ni 'num'.

        Examples:
            >> configure(1000, 10000, 1, 100)  # Paso de 100 Hz
            >> configure(1000, 10000, 1, 50, 'num')  # 50 puntos equiespaciados
        """
        self.valores = _generar_valores(start, end, step, range_type)
        self.amplitude = amp
        return self.valores

    def _aplicar(self, canal_gen, waveform, freq):
        self.gen.set_waveform(canal_gen, waveform, freq, self.amplitude)


class BarridoAmplitudes(_Barrido):
    """ Barrido en amplitud a frecuencia constante """

    columna = 'amplitud'

    def configure(self, start: float, end: float, freq: float,
                  step: float, range_type: str = 'step'):
        """ Igual que BarridoFrecuencias.configure, pero barriendo la amplitud (V) """
        self.valores = _generar_valores(start, end, step, range_type)
        self.freq = freq
        return self.valores

    def _aplicar(self, canal_gen, waveform, amp):
        self.gen.set_waveform(canal_gen, waveform, self.freq, amp)
