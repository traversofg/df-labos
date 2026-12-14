import numpy as np
import pandas as pd
import pytest

from conftest import GEN_ID, OSCI_ID
from pyvisa_manager import (BarridoAmplitudes, BarridoFrecuencias,
                            _generar_valores)


# --- _generar_valores -------------------------------------------------------

def test_valores_con_paso_fijo_incluye_el_final():
    np.testing.assert_allclose(_generar_valores(100, 500, 100, 'step'),
                               [100, 200, 300, 400, 500])


def test_valores_con_paso_fijo_no_se_pasan_de_end():
    # 0.3 no divide [0, 1]: antes devolvía también 1.2
    np.testing.assert_allclose(_generar_valores(0, 1, 0.3, 'step'),
                               [0, 0.3, 0.6, 0.9])


def test_valores_con_paso_fijo_incluye_end_con_error_de_punto_flotante():
    valores = _generar_valores(1, 2, 0.1, 'step')
    assert len(valores) == 11
    assert valores[-1] == pytest.approx(2)


def test_barrido_no_manda_valores_por_encima_de_end(rm):
    with BarridoAmplitudes(OSCI_ID, GEN_ID, rsc_mgr=rm) as barrido:
        barrido.configure(start=1, end=2, freq=1_000, step=0.3)
        datos = barrido.run(espera=0)

    assert datos['amplitud'].max() <= 2
    amps = [cmd.rsplit(',', 1)[1] for cmd in rm.abiertos[GEN_ID].writes if 'BSWV' in cmd]
    assert amps == ['1.00', '1.30', '1.60', '1.90']


def test_valores_con_cantidad_de_puntos():
    valores = _generar_valores(100, 10_000, 50, 'num')
    assert len(valores) == 50
    assert valores[0] == 100 and valores[-1] == 10_000


@pytest.mark.parametrize('start, end', [(10, 10), (10, 5)])
def test_valores_rechaza_end_menor_o_igual_a_start(start, end):
    with pytest.raises(ValueError):
        _generar_valores(start, end, 1)


@pytest.mark.parametrize('step', [0, -1])
def test_valores_rechaza_step_no_positivo(step):
    with pytest.raises(ValueError):
        _generar_valores(1, 10, step)


def test_valores_rechaza_range_type_invalido():
    with pytest.raises(KeyError):
        _generar_valores(1, 10, 1, 'log')


# --- BarridoFrecuencias ------------------------------------------------------

def test_barrido_frecuencias_mide_respuesta_de_filtro_rc(rm):
    with BarridoFrecuencias(OSCI_ID, GEN_ID, rsc_mgr=rm) as barrido:
        barrido.configure(start=100, end=10_000, amp=2, step=20, range_type='num')
        datos = barrido.run(canal_in=1, canal_out=2, espera=0)

    assert list(datos.columns) == ['frecuencia', 'V_in', 'V_out', 'ganancia']
    assert len(datos) == 20
    np.testing.assert_allclose(datos['frecuencia'], np.linspace(100, 10_000, 20))
    np.testing.assert_allclose(datos['V_in'], 2.0)

    # El generador redondea la frecuencia a 2 decimales al mandarla
    esperada = 1 / np.sqrt(1 + (datos['frecuencia'].round(2) / rm.circuito.fc) ** 2)
    np.testing.assert_allclose(datos['ganancia'], esperada, rtol=1e-5)
    np.testing.assert_allclose(datos['V_out'], 2.0 * esperada, rtol=1e-5)
    assert datos['ganancia'].is_monotonic_decreasing


def test_barrido_frecuencias_envia_comandos_scpi_correctos(rm):
    with BarridoFrecuencias(OSCI_ID, GEN_ID, rsc_mgr=rm) as barrido:
        barrido.configure(start=100, end=300, amp=1.5, step=100)
        barrido.run(canal_gen=2, espera=0, waveform='SQUARE')

    assert rm.abiertos[GEN_ID].writes == [
        'C2:OUTP ON',
        'C2:BSWV WVTP,SQUARE,FRQ,100.00,AMP,1.50',
        'C2:BSWV WVTP,SQUARE,FRQ,200.00,AMP,1.50',
        'C2:BSWV WVTP,SQUARE,FRQ,300.00,AMP,1.50',
        'C2:OUTP OFF',
    ]

    osci = rm.abiertos[OSCI_ID].writes
    assert osci[:3] == ['DAT:ENC RPB', 'DAT:WID 1', 'HEADER OFF']
    assert osci[3:7] == ['MEASU:IMM:SOU CH1', 'MEASU:IMM:TYP PK2pk',
                         'MEASU:IMM:SOU CH2', 'MEASU:IMM:TYP PK2pk']


def test_barrido_frecuencias_guarda_csv(rm, tmp_path):
    ruta = tmp_path / 'respuesta.csv'
    with BarridoFrecuencias(OSCI_ID, GEN_ID, rsc_mgr=rm) as barrido:
        barrido.configure(start=100, end=1_000, amp=1, step=5, range_type='num')
        datos = barrido.run(espera=0, guardar_en=ruta)

    pd.testing.assert_frame_equal(pd.read_csv(ruta), datos)


# --- BarridoAmplitudes -------------------------------------------------------

def test_barrido_amplitudes_a_frecuencia_constante(rm):
    with BarridoAmplitudes(OSCI_ID, GEN_ID, rsc_mgr=rm) as barrido:
        barrido.configure(start=1, end=5, freq=1_000, step=1)
        datos = barrido.run(espera=0)

    assert list(datos.columns) == ['amplitud', 'V_in', 'V_out', 'ganancia']
    np.testing.assert_allclose(datos['amplitud'], [1, 2, 3, 4, 5])
    np.testing.assert_allclose(datos['V_in'], datos['amplitud'])
    # En f = fc la ganancia de un RC es 1/sqrt(2), independiente de la amplitud
    np.testing.assert_allclose(datos['ganancia'], 1 / np.sqrt(2), rtol=1e-5)

    gen = rm.abiertos[GEN_ID].writes
    assert all('FRQ,1000.00' in cmd for cmd in gen if 'BSWV' in cmd)


# --- Comportamiento común ----------------------------------------------------

def test_run_sin_configure_falla(rm):
    with BarridoFrecuencias(OSCI_ID, GEN_ID, rsc_mgr=rm) as barrido:
        with pytest.raises(RuntimeError, match='configure'):
            barrido.run()


def test_ganancia_es_nan_si_no_hay_entrada(rm):
    with BarridoFrecuencias(OSCI_ID, GEN_ID, rsc_mgr=rm) as barrido:
        barrido.configure(start=100, end=200, amp=1, step=100)
        # Simula que la entrada mide 0 V (por ejemplo, una punta desconectada)
        barrido.osci.medir = lambda canal, tipo='PK2pk': 0.0
        datos = barrido.run(espera=0)

    assert datos['ganancia'].isna().all()


def test_salida_se_apaga_si_falla_una_medicion(rm):
    with BarridoFrecuencias(OSCI_ID, GEN_ID, rsc_mgr=rm) as barrido:
        barrido.configure(start=100, end=300, amp=1, step=100)

        def medir_con_error(canal, tipo='PK2pk'):
            raise TimeoutError('el osciloscopio no respondió')

        barrido.osci.medir = medir_con_error
        with pytest.raises(TimeoutError):
            barrido.run(espera=0)

    assert rm.abiertos[GEN_ID].writes[-1] == 'C1:OUTP OFF'
    assert rm.circuito.salida_on is False


def test_context_manager_cierra_ambos_instrumentos(rm):
    with BarridoFrecuencias(OSCI_ID, GEN_ID, rsc_mgr=rm):
        pass

    assert rm.abiertos[OSCI_ID].closed
    assert rm.abiertos[GEN_ID].closed
