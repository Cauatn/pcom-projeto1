"""Modulação e demodulação AM, FM, ASK e FSK por software.

Todas as funções trabalham com sinais reais amostrados a `fs` Hz (padrão
48 kHz, a taxa de uma placa de som comum), de modo que os mesmos sinais
podem ser tocados pela saída P2 e gravados de volta pela entrada.

Os filtros são ideais (feitos no domínio da frequência com FFT): isso deixa
a largura de banda de ruído exatamente igual à banda escolhida e permite
comparar a simulação com as fórmulas teóricas sem a distorção de um filtro
real.
"""

from __future__ import annotations

import numpy as np
from scipy import signal
from scipy.io import wavfile
from scipy.special import erfc

FS = 48_000  # taxa de amostragem padrão (Hz)


# ---------------------------------------------------------------------------
# Utilidades
# ---------------------------------------------------------------------------

def eixo_tempo(duracao: float, fs: int = FS) -> np.ndarray:
    """Vetor de tempo com `duracao` segundos amostrado a `fs`."""
    return np.arange(int(round(duracao * fs))) / fs


def mensagem_tons(t: np.ndarray, freqs=(300.0, 800.0), amps=(0.6, 0.4)) -> np.ndarray:
    """Mensagem analógica: soma de cossenos. Com amps somando 1, |m(t)| <= 1."""
    return sum(a * np.cos(2 * np.pi * f * t) for f, a in zip(freqs, amps))


def potencia(x: np.ndarray) -> float:
    """Potência média do sinal."""
    return float(np.mean(np.asarray(x) ** 2))


def db(x):
    return 10 * np.log10(x)


def qfunc(x):
    """Função Q (cauda da gaussiana normal padrão)."""
    return 0.5 * erfc(np.asarray(x) / np.sqrt(2))


# ---------------------------------------------------------------------------
# Filtros ideais (FFT)
# ---------------------------------------------------------------------------

def _filtro_ideal(x: np.ndarray, fs: float, f_min: float, f_max: float) -> np.ndarray:
    X = np.fft.rfft(x)
    f = np.fft.rfftfreq(len(x), 1 / fs)
    X[(f < f_min) | (f > f_max)] = 0
    return np.fft.irfft(X, n=len(x))


def passa_baixa(x, fc, fs=FS):
    """Filtro passa-baixa ideal com corte em `fc` Hz."""
    return _filtro_ideal(x, fs, 0.0, fc)


def passa_faixa(x, f1, f2, fs=FS):
    """Filtro passa-faixa ideal entre `f1` e `f2` Hz."""
    return _filtro_ideal(x, fs, f1, f2)


# ---------------------------------------------------------------------------
# Espectro e largura de banda
# ---------------------------------------------------------------------------

def espectro(x, fs=FS, resolucao=10.0):
    """Densidade espectral de potência unilateral (Welch). Retorna (f, PSD)."""
    nperseg = min(len(x), int(fs / resolucao))
    return signal.welch(x, fs=fs, nperseg=nperseg, window="hann")


def largura_banda(x, fs=FS, fracao=0.99, banda_base=False, resolucao=10.0):
    """Largura de banda ocupada (fração `fracao` da potência).

    - Sinal passa-faixa: distância entre as frequências que deixam
      (1-fracao)/2 da potência de cada lado.
    - Sinal em banda base (`banda_base=True`): frequência abaixo da qual está
      `fracao` da potência.
    """
    f, P = espectro(x, fs, resolucao)
    acum = np.cumsum(P)
    acum /= acum[-1]
    if banda_base:
        return float(f[np.searchsorted(acum, fracao)])
    sobra = (1 - fracao) / 2
    f_lo = f[np.searchsorted(acum, sobra)]
    f_hi = f[np.searchsorted(acum, 1 - sobra)]
    return float(f_hi - f_lo)


# ---------------------------------------------------------------------------
# Ruído
# ---------------------------------------------------------------------------

def ruido_awgn(n_amostras, n0, fs=FS, rng=None):
    """Ruído branco gaussiano com densidade bilateral N0/2 (variância N0·fs/2)."""
    rng = np.random.default_rng(rng)
    return rng.normal(0.0, np.sqrt(n0 * fs / 2), n_amostras)


def adicionar_ruido_snr(x, snr_db, rng=None):
    """Soma ruído branco com SNR (em toda a banda 0..fs/2) igual a `snr_db`."""
    rng = np.random.default_rng(rng)
    p_ruido = potencia(x) / 10 ** (snr_db / 10)
    return x + rng.normal(0.0, np.sqrt(p_ruido), len(x))


def n0_para_snr_canal(p_sinal, snr_canal_db, W):
    """N0 que resulta em SNR de canal = P_sinal / (N0·W).

    A "SNR de canal" (Haykin) é a SNR de uma transmissão em banda base com a
    mesma potência e o mesmo ruído medido na banda W da mensagem. É a
    referência justa para comparar AM e FM, que ocupam bandas diferentes.
    """
    return p_sinal / (10 ** (snr_canal_db / 10) * W)


def snr_saida(m, m_hat, corte=0.05):
    """SNR da mensagem recuperada.

    Ajusta o ganho `a` que melhor aproxima m_hat ≈ a·m e mede
    SNR = potência(a·m) / potência(m_hat - a·m). Descarta `corte` das
    bordas para evitar transitórios.
    """
    n = len(m)
    k = int(n * corte)
    m, m_hat = m[k:n - k], m_hat[k:n - k]
    a = np.dot(m_hat, m) / np.dot(m, m)
    erro = m_hat - a * m
    return potencia(a * m) / potencia(erro)


# ---------------------------------------------------------------------------
# AM (DSB com portadora)
# ---------------------------------------------------------------------------

def am_modular(m, t, fc, mu=0.7, Ac=1.0):
    """s(t) = Ac·[1 + mu·m(t)]·cos(2π·fc·t), com |m(t)| <= 1."""
    return Ac * (1 + mu * m) * np.cos(2 * np.pi * fc * t)


def am_demod_envelope(s, fs, fc, W, metodo="hilbert"):
    """Detector de envoltória.

    metodo="hilbert": envoltória |s + j·H{s}| (detector ideal).
    metodo="retificador": retificação de onda completa + passa-baixa,
    equivalente digital do detector a diodo + RC.

    Retorna a envoltória já sem o nível DC (proporcional a mu·m(t)).
    """
    r = passa_faixa(s, fc - W, fc + W, fs)            # filtro de pré-detecção
    if metodo == "hilbert":
        env = np.abs(signal.hilbert(r))
    elif metodo == "retificador":
        env = np.abs(r) * np.pi / 2                    # média de |cos| = 2/π
    else:
        raise ValueError(metodo)
    env = passa_baixa(env, W, fs)
    return env - np.mean(env)


def am_demod_coerente(s, t, fs, fc, W):
    """Detector coerente (síncrono): multiplica pela portadora e filtra."""
    r = passa_faixa(s, fc - W, fc + W, fs)
    y = passa_baixa(2 * r * np.cos(2 * np.pi * fc * t), W, fs)
    return y - np.mean(y)


# ---------------------------------------------------------------------------
# FM
# ---------------------------------------------------------------------------

def fm_modular(m, t, fc, kf, Ac=1.0, fs=FS):
    """s(t) = Ac·cos(2π·fc·t + 2π·kf·∫m(τ)dτ). kf em Hz por unidade de m."""
    # integral trapezoidal: cumsum(m) - m/2 evita um atraso de meia amostra
    fase = 2 * np.pi * kf * (np.cumsum(m) - m / 2) / fs
    return Ac * np.cos(2 * np.pi * fc * t + fase)


def banda_carson(delta_f, W):
    """Regra de Carson: B ≈ 2·(Δf + W)."""
    return 2 * (delta_f + W)


def fm_demod(s, t, fs, fc, kf, W, B=None):
    """Discriminador de frequência digital.

    1. passa-faixa na banda de Carson (pré-detecção);
    2. sinal analítico levado para banda base;
    3. frequência instantânea = derivada da fase (diferença central);
    4. passa-baixa em W e divisão por kf.
    """
    if B is None:
        B = banda_carson(kf, W)
    r = passa_faixa(s, fc - B / 2, fc + B / 2, fs)
    z = signal.hilbert(r) * np.exp(-2j * np.pi * fc * t)
    dfase = np.angle(z[2:] * np.conj(z[:-2])) / 2       # centrada na amostra n
    dfase = np.concatenate(([dfase[0]], dfase, [dfase[-1]]))
    f_inst = dfase * fs / (2 * np.pi)
    y = passa_baixa(f_inst, W, fs) / kf
    return y - np.mean(y)


# ---------------------------------------------------------------------------
# Modulações digitais: ASK (OOK) e FSK binárias
# ---------------------------------------------------------------------------

def bits_aleatorios(n, rng=None):
    return np.random.default_rng(rng).integers(0, 2, n)


def _sps(fs, Rb):
    sps = fs / Rb
    if sps != int(sps):
        raise ValueError("fs/Rb precisa ser inteiro")
    return int(sps)


def ask_modular(bits, fs, Rb, fc, A=1.0):
    """ASK binária liga-desliga (OOK): bit 1 → A·cos(2π·fc·t), bit 0 → 0."""
    sps = _sps(fs, Rb)
    t = np.arange(len(bits) * sps) / fs
    return A * np.repeat(bits, sps) * np.cos(2 * np.pi * fc * t)


def fsk_modular(bits, fs, Rb, f0, f1, A=1.0):
    """FSK binária: bit 0 → f0, bit 1 → f1.

    Com f0 e f1 múltiplos de Rb cada bit tem um número inteiro de ciclos,
    então a fase é contínua nas transições.
    """
    sps = _sps(fs, Rb)
    t = np.arange(len(bits) * sps) / fs
    f = np.where(np.repeat(bits, sps) == 1, f1, f0)
    return A * np.cos(2 * np.pi * f * t)


def _correlacao(r, fs, Rb, f):
    """Correlaciona cada bit com cos e sen na frequência f. Retorna (I, Q)."""
    sps = _sps(fs, Rb)
    nb = len(r) // sps
    r = r[: nb * sps].reshape(nb, sps)
    tb = np.arange(sps) / fs        # f é múltiplo de Rb: fase reinicia a cada bit
    I = r @ np.cos(2 * np.pi * f * tb) * 2 / sps
    Q = r @ np.sin(2 * np.pi * f * tb) * 2 / sps
    return I, Q


def ask_demod(r, fs, Rb, fc, A=1.0, coerente=True):
    """Decide bit 1 quando a saída do correlator passa de A/2."""
    I, Q = _correlacao(r, fs, Rb, fc)
    z = I if coerente else np.hypot(I, Q)
    return (z > A / 2).astype(int)


def fsk_demod(r, fs, Rb, f0, f1, coerente=True):
    """Compara as saídas dos correlatores em f1 e f0."""
    I0, Q0 = _correlacao(r, fs, Rb, f0)
    I1, Q1 = _correlacao(r, fs, Rb, f1)
    if coerente:
        return (I1 > I0).astype(int)
    return (np.hypot(I1, Q1) > np.hypot(I0, Q0)).astype(int)


def ber(bits, bits_hat):
    return float(np.mean(np.asarray(bits) != np.asarray(bits_hat)))


def simular_ber(esquema, ebn0_db, fs, Rb, n_bits=200_000, bloco=50_000,
                coerente=True, fc=12_000, f0=11_000, f1=13_000, rng=None):
    """BER simulada de 'ask' ou 'fsk' para cada valor de Eb/N0 (dB)."""
    rng = np.random.default_rng(rng)
    resultado = []
    for e in np.atleast_1d(ebn0_db):
        erros = total = 0
        while total < n_bits:
            b = bits_aleatorios(min(bloco, n_bits - total), rng)
            if esquema == "ask":
                s = ask_modular(b, fs, Rb, fc)
            else:
                s = fsk_modular(b, fs, Rb, f0, f1)
            eb = potencia(s) / Rb                       # energia média por bit
            n0 = eb / 10 ** (e / 10)
            r = s + ruido_awgn(len(s), n0, fs, rng)
            if esquema == "ask":
                bh = ask_demod(r, fs, Rb, fc, coerente=coerente)
            else:
                bh = fsk_demod(r, fs, Rb, f0, f1, coerente=coerente)
            erros += int(np.sum(b != bh))
            total += len(b)
        resultado.append(erros / total)
    return np.array(resultado)


def ber_teorica(esquema, ebn0_db, coerente=True):
    """BER teórica (Eb = energia média por bit).

    ASK/OOK coerente e FSK ortogonal coerente: Q(√(Eb/N0)).
    FSK não coerente: ½·exp(-Eb/2N0).
    ASK não coerente (aprox. para SNR alta): ½·exp(-Eb/2N0).
    """
    g = 10 ** (np.asarray(ebn0_db) / 10)
    if coerente:
        return qfunc(np.sqrt(g))
    return 0.5 * np.exp(-g / 2)


# ---------------------------------------------------------------------------
# Placa de som: arquivos WAV
# ---------------------------------------------------------------------------

def salvar_wav(caminho, x, fs=FS, volume=0.8):
    """Normaliza e grava como WAV PCM 16 bits (pronto para tocar na saída P2)."""
    x = np.asarray(x, dtype=float)
    x = volume * x / np.max(np.abs(x))
    wavfile.write(caminho, fs, (x * 32767).astype(np.int16))


def ler_wav(caminho):
    """Lê um WAV (por exemplo, gravado da entrada de linha). Retorna (fs, x)."""
    fs, x = wavfile.read(caminho)
    if x.ndim > 1:
        x = x[:, 0]
    if np.issubdtype(x.dtype, np.integer):
        x = x / np.iinfo(x.dtype).max
    return fs, x.astype(float)
