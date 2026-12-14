"""
Instrumentos simulados para testear los barridos sin hardware ni backend VISA.

`FakeResourceManager` reemplaza a `pyvisa.ResourceManager`: abre un generador
Siglent o un osciloscopio Tektronix falsos según el nombre del recurso. Los dos
comparten un `Circuito` que modela un filtro RC pasabajos, así el osciloscopio
"mide" lo que el generador está emitiendo en ese momento.
"""
import re
import sys
from pathlib import Path

import numpy as np
import pytest
import pyvisa

GEN_ID = 'USB0::0xF4ED::0xEE3A::SIM_GEN::INSTR'
OSCI_ID = 'USB0::0x0699::0x0363::SIM_OSCI::INSTR'


class Circuito:
    """ Filtro RC pasabajos: ganancia = 1 / sqrt(1 + (f / fc)^2) """

    def __init__(self, fc: float = 1_000.0):
        self.fc = fc
        self.freq = None
        self.amp = None
        self.salida_on = False

    def ganancia(self, freq: float) -> float:
        return 1 / np.sqrt(1 + (freq / self.fc) ** 2)


class FakeInstrument:
    """ Base: guarda todos los comandos recibidos para poder inspeccionarlos """

    idn = 'SIM,INSTRUMENT,0,0'

    def __init__(self, circuito: Circuito):
        self.circuito = circuito
        self.writes = []
        self.closed = False

    def write(self, cmd: str):
        self.writes.append(cmd)
        self._procesar(cmd)

    def _procesar(self, cmd: str):
        pass

    def query(self, cmd: str) -> str:
        if cmd == '*IDN?':
            return self.idn
        raise ValueError(f'Comando no simulado: {cmd!r}')

    def close(self):
        self.closed = True


class FakeGenerador(FakeInstrument):
    """ Siglent SDG: entiende C<n>:BSWV ... y C<n>:OUTP ON|OFF """

    idn = 'Siglent Technologies,SDG1025,SIM,1.0'

    def _procesar(self, cmd: str):
        if m := re.fullmatch(r'C\d:BSWV (.+)', cmd):
            partes = m.group(1).split(',')
            params = dict(zip(partes[::2], partes[1::2]))
            if 'FRQ' in params:
                self.circuito.freq = float(params['FRQ'])
            if 'AMP' in params:
                self.circuito.amp = float(params['AMP'])
        elif m := re.fullmatch(r'C\d:OUTP (ON|OFF)', cmd):
            self.circuito.salida_on = m.group(1) == 'ON'
        else:
            raise ValueError(f'Comando no simulado: {cmd!r}')


class FakeOsciloscopio(FakeInstrument):
    """
    Tektronix TDS: el canal 1 ve la entrada del circuito y el canal 2 la salida.
    Si la salida del generador está apagada, mide 0 V.
    """

    idn = 'TEKTRONIX,TDS 1002B,SIM,1.0'

    def __init__(self, circuito: Circuito):
        super().__init__(circuito)
        self.meas_source = None
        self.meas_type = None

    def _procesar(self, cmd: str):
        if m := re.fullmatch(r'MEASU:IMM:SOU CH(\d)', cmd):
            self.meas_source = int(m.group(1))
        elif m := re.fullmatch(r'MEASU:IMM:TYP (\w+)', cmd):
            self.meas_type = m.group(1)
        elif cmd in ('DAT:ENC RPB', 'DAT:WID 1', 'HEADER OFF') or cmd.startswith('DAT:SOU CH'):
            pass
        else:
            raise ValueError(f'Comando no simulado: {cmd!r}')

    def query(self, cmd: str) -> str:
        if cmd == 'MEASU:IMM:VAL?':
            return f'{self._medir():.6E}'
        return super().query(cmd)

    def _medir(self) -> float:
        if self.meas_type != 'PK2pk':
            raise ValueError(f'Medición no simulada: {self.meas_type!r}')
        c = self.circuito
        if not c.salida_on or c.amp is None:
            return 0.0
        if self.meas_source == 1:
            return c.amp
        if self.meas_source == 2:
            return c.amp * c.ganancia(c.freq)
        raise ValueError(f'Canal no simulado: {self.meas_source!r}')


class FakeResourceManager:
    def __init__(self, *args, circuito: Circuito = None, **kwargs):
        self.circuito = circuito or Circuito()
        self.abiertos = {}

    def list_resources(self):
        return (OSCI_ID, GEN_ID)

    def open_resource(self, rsc_name: str):
        if rsc_name == GEN_ID:
            inst = FakeGenerador(self.circuito)
        elif rsc_name == OSCI_ID:
            inst = FakeOsciloscopio(self.circuito)
        else:
            raise pyvisa.errors.VisaIOError(pyvisa.constants.StatusCode.error_resource_not_found)
        self.abiertos[rsc_name] = inst
        return inst


# pyvisa_manager crea un ResourceManager al importarse, lo que falla si no hay
# backend VISA instalado. Se reemplaza antes de importar el módulo.
pyvisa.ResourceManager = FakeResourceManager
sys.path.insert(0, str(Path(__file__).resolve().parent.parent / 'PyVISA'))

import pyvisa_manager  # noqa: E402


@pytest.fixture(autouse=True)
def sin_esperas(monkeypatch):
    """ Los time.sleep del módulo son para el hardware real; acá no hacen falta """
    monkeypatch.setattr(pyvisa_manager.time, 'sleep', lambda s: None)


@pytest.fixture
def rm():
    return FakeResourceManager(circuito=Circuito(fc=1_000.0))
