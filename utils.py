"""Funções de apoio dos notebooks: gráficos, canal com ruído, simulações e tabelas.

A modulação e a demodulação ficam em `modem.py`. Aqui fica o resto (matplotlib,
laços de Monte Carlo, formatação), para o notebook mostrar só o essencial.
"""

import os

import matplotlib.pyplot as plt
import numpy as np

import modem

PASTA_FIGURAS = "figuras"


# ---------------------------------------------------------------------------
# Básico
# ---------------------------------------------------------------------------

def configurar_graficos():
    plt.rcParams.update({"figure.figsize": (11, 3.6), "axes.grid": True, "grid.alpha": 0.3,
                         "figure.dpi": 110, "savefig.bbox": "tight"})
    os.makedirs(PASTA_FIGURAS, exist_ok=True)


def salvar(nome):
    plt.savefig(f"{PASTA_FIGURAS}/{nome}.png")


def formatar_snr(razao_snr):
    valor_db = modem.db(razao_snr)
    return f"{valor_db:6.1f} dB" if valor_db < 100 else "  > 100 dB (só erro numérico)"


def bits_texto(bits):
    return "".join(map(str, bits))


def plot_espectro(ax, sinal, rotulo=None, fmax=24_000, taxa_amostragem=modem.FS):
    freqs, psd = modem.espectro(sinal, taxa_amostragem)
    ax.plot(freqs / 1e3, 10 * np.log10(psd + 1e-15), lw=0.9, label=rotulo)
    ax.set_xlim(0, fmax / 1e3); ax.set_xlabel("frequência (kHz)"); ax.set_ylabel("PSD (dB/Hz)")


def _amostras(taxa_amostragem, ms):
    """Quantas amostras cabem em `ms` milissegundos (trecho mostrado nos gráficos no tempo)."""
    return int(ms * 1e-3 * taxa_amostragem)


def canal(sinal, snr_canal_db, banda_mensagem, taxa_amostragem, gerador_aleatorio):
    """Canal AWGN com a SNR de canal pedida: P_transmitida / (N0·W)."""
    densidade_ruido = modem.n0_para_snr_canal(modem.potencia(sinal), snr_canal_db, banda_mensagem)
    return sinal + modem.ruido_awgn(len(sinal), densidade_ruido, taxa_amostragem, gerador_aleatorio)


# ---------------------------------------------------------------------------
# Seções 1 a 3: mensagem, AM e FM
# ---------------------------------------------------------------------------

def plot_mensagem(tempo, mensagem, taxa_amostragem):
    fig, ax = plt.subplots(1, 2)
    n = _amostras(taxa_amostragem, 10)
    ax[0].plot(tempo[:n] * 1e3, mensagem[:n]); ax[0].set_xlabel("tempo (ms)"); ax[0].set_title("m(t) — tempo")
    plot_espectro(ax[1], mensagem, fmax=3_000, taxa_amostragem=taxa_amostragem)
    ax[1].set_title("m(t) — espectro"); ax[1].set_ylim(-120, 0)
    salvar("01_mensagem"); plt.show()


def plot_am(tempo, mensagem, sinal_am, indice_am, taxa_amostragem):
    fig, ax = plt.subplots(1, 2)
    n = _amostras(taxa_amostragem, 10)
    ax[0].plot(tempo[:n] * 1e3, sinal_am[:n], lw=0.6, label="s_AM(t)")
    ax[0].plot(tempo[:n] * 1e3, 1 + indice_am * mensagem[:n], "r--", label="envoltória 1+μm(t)")
    ax[0].set_xlabel("tempo (ms)"); ax[0].set_title(f"AM, μ = {indice_am}"); ax[0].legend(loc="upper right")
    plot_espectro(ax[1], sinal_am, taxa_amostragem=taxa_amostragem)
    ax[1].set_xlim(8, 16); ax[1].set_ylim(-120, 0); ax[1].set_title("AM — espectro (portadora + bandas laterais)")
    salvar("02_am"); plt.show()


def comparar_sobremodulacao(mensagem, tempo, taxa_amostragem, freq_portadora, banda_mensagem, indices):
    """Para cada μ: mede a distorção dos detectores (sem ruído) e desenha a envoltória."""
    fig, ax = plt.subplots(1, len(indices))
    n = _amostras(taxa_amostragem, 10)
    for i, indice in enumerate(indices):
        sinal = modem.am_modular(mensagem, tempo, freq_portadora, indice)
        saida_envoltoria = modem.am_demod_envelope(sinal, taxa_amostragem, freq_portadora, banda_mensagem)
        saida_coerente = modem.am_demod_coerente(sinal, tempo, taxa_amostragem, freq_portadora, banda_mensagem)
        print(f"μ = {indice}:  SNR(envoltória) = {formatar_snr(modem.snr_saida(mensagem, saida_envoltoria))}   "
              f"SNR(coerente) = {formatar_snr(modem.snr_saida(mensagem, saida_coerente))}   (sem ruído: mede só distorção)")
        ax[i].plot(tempo[:n] * 1e3, sinal[:n], lw=0.5, color="0.6")
        ax[i].plot(tempo[:n] * 1e3, 1 + indice * mensagem[:n], "k--", label="1 + μ·m(t) (desejada)")
        ax[i].plot(tempo[:n] * 1e3, np.abs(1 + indice * mensagem[:n]), "r", lw=1.5,
                   label="envoltória detectada |1 + μ·m(t)|")
        ax[i].set_title(f"μ = {indice}"); ax[i].set_xlabel("tempo (ms)"); ax[i].legend(loc="upper right")
    salvar("03_am_sobremodulacao"); plt.show()


def plot_demod_am(tempo, mensagem, indice_am, demodulados, taxa_amostragem):
    n = _amostras(taxa_amostragem, 10)
    plt.plot(tempo[:n] * 1e3, indice_am * mensagem[:n], "k", lw=3, alpha=0.3, label="μ·m(t) original")
    for nome, saida in demodulados.items():
        plt.plot(tempo[:n] * 1e3, saida[:n], "--", label=nome)
    plt.xlabel("tempo (ms)"); plt.title("AM — mensagem recuperada"); plt.legend()
    salvar("04_am_demod"); plt.show()


def plot_fm(tempo, mensagem, sinal_fm, saida_fm, freq_portadora, largura_carson, taxa_amostragem):
    fig, ax = plt.subplots(1, 3, figsize=(14, 3.6))
    n = _amostras(taxa_amostragem, 2)
    ax[0].plot(tempo[:n] * 1e3, sinal_fm[:n], lw=0.7); ax[0].set_title("FM — tempo (amplitude constante)")
    ax[0].set_xlabel("tempo (ms)")
    plot_espectro(ax[1], sinal_fm, taxa_amostragem=taxa_amostragem); ax[1].set_xlim(4, 20); ax[1].set_ylim(-120, -20)
    ax[1].axvspan((freq_portadora - largura_carson / 2) / 1e3, (freq_portadora + largura_carson / 2) / 1e3,
                  color="orange", alpha=0.15, label="banda de Carson")
    ax[1].legend(); ax[1].set_title("FM — espectro")
    n = _amostras(taxa_amostragem, 10)
    ax[2].plot(tempo[:n] * 1e3, mensagem[:n], "k", lw=3, alpha=0.3, label="m(t)")
    ax[2].plot(tempo[:n] * 1e3, saida_fm[:n], "--", label="recuperada")
    ax[2].legend(); ax[2].set_title("FM — demodulação"); ax[2].set_xlabel("tempo (ms)")
    salvar("05_fm"); plt.show()


def plot_banda_fm(mensagem, tempo, freq_portadora, banda_mensagem, sensibilidades):
    """Mede a banda FM (99% da potência) para vários kf e compara com Carson e com o AM."""
    sensibilidades = np.asarray(sensibilidades)
    bandas_medidas = np.array([modem.largura_banda(modem.fm_modular(mensagem, tempo, freq_portadora, kf))
                               for kf in sensibilidades])
    plt.figure(figsize=(6, 3.6))
    plt.plot(sensibilidades / banda_mensagem, bandas_medidas / 1e3, "o-", label="medida (99% da potência)")
    plt.plot(sensibilidades / banda_mensagem, modem.banda_carson(sensibilidades, banda_mensagem) / 1e3, "s--",
             label="Carson 2(Δf+W)")
    plt.axhline(2 * banda_mensagem / 1e3, color="gray", ls=":", label="AM (2W)")
    plt.xlabel("β = Δf / W"); plt.ylabel("largura de banda (kHz)"); plt.legend(); plt.title("Banda FM × β")
    salvar("06_fm_banda_beta"); plt.show()


# ---------------------------------------------------------------------------
# Seção 4: ASK e FSK
# ---------------------------------------------------------------------------

def plot_ask_fsk_tempo(bits, sinal_ask, sinal_fsk, taxa_amostragem):
    tempo_ms = np.arange(len(sinal_ask)) / taxa_amostragem * 1e3
    fig, ax = plt.subplots(3, 1, figsize=(11, 6), sharex=True)
    ax[0].step(np.arange(len(bits) + 1), np.r_[bits, bits[-1]], where="post"); ax[0].set_ylabel("bits")
    ax[0].set_title("bits: " + bits_texto(bits))
    ax[1].plot(tempo_ms, sinal_ask, lw=0.6); ax[1].set_ylabel("ASK")
    ax[2].plot(tempo_ms, sinal_fsk, lw=0.6); ax[2].set_ylabel("FSK"); ax[2].set_xlabel("tempo (ms)")
    salvar("07_ask_fsk_tempo"); plt.show()


def plot_ask_fsk_espectro(sinal_ask, sinal_fsk):
    fig, ax = plt.subplots(1, 2)
    for eixo, sinal, nome in [(ax[0], sinal_ask, "ASK"), (ax[1], sinal_fsk, "FSK")]:
        plot_espectro(eixo, sinal); eixo.set_xlim(4, 20); eixo.set_ylim(-90, -20); eixo.set_title(f"{nome} — espectro")
    salvar("08_ask_fsk_espectro"); plt.show()


# ---------------------------------------------------------------------------
# Seção 5: AM e FM com ruído
# ---------------------------------------------------------------------------

def plot_am_fm_ruido(tempo, mensagem, indice_am, recebido_am, recebido_fm, saida_am, saida_fm,
                     snr_canal_db, taxa_amostragem):
    fig, ax = plt.subplots(2, 2, figsize=(13, 6))
    t_ms = tempo[:_amostras(taxa_amostragem, 10)] * 1e3
    n = len(t_ms)
    ax[0, 0].plot(t_ms, recebido_am[:n], lw=0.5); ax[0, 0].set_title(f"AM recebido (SNR_c = {snr_canal_db} dB)")
    ax[0, 1].plot(t_ms, recebido_fm[:n], lw=0.5); ax[0, 1].set_title(f"FM recebido (SNR_c = {snr_canal_db} dB)")
    ax[1, 0].plot(t_ms, indice_am * mensagem[:n], "k", lw=3, alpha=0.3); ax[1, 0].plot(t_ms, saida_am[:n], lw=0.9)
    ax[1, 0].set_title(f"AM demodulado — SNR_o = {modem.db(modem.snr_saida(mensagem, saida_am)):.1f} dB")
    ax[1, 1].plot(t_ms, mensagem[:n], "k", lw=3, alpha=0.3); ax[1, 1].plot(t_ms, saida_fm[:n], lw=0.9)
    ax[1, 1].set_title(f"FM demodulado — SNR_o = {modem.db(modem.snr_saida(mensagem, saida_fm)):.1f} dB")
    for eixo in ax[1]:
        eixo.set_xlabel("tempo (ms)")
    plt.tight_layout(); salvar("09_am_fm_ruido"); plt.show()

    fig, ax = plt.subplots(1, 2)
    for eixo, sinal, nome in [(ax[0], recebido_am, "AM"), (ax[1], recebido_fm, "FM")]:
        plot_espectro(eixo, sinal, taxa_amostragem=taxa_amostragem)
        eixo.set_xlim(4, 20); eixo.set_ylim(-110, -20); eixo.set_title(f"{nome} + ruído — espectro")
    salvar("10_am_fm_ruido_espectro"); plt.show()


def simular_snr_am_fm(snrs_canal_db, mensagem, tempo, sinal_am, sinal_fm, taxa_amostragem, freq_portadora,
                      sensibilidade_fm, banda_mensagem, gerador_aleatorio, n_realizacoes=5):
    """Monte Carlo: para cada SNR de canal, média de `n_realizacoes` da SNR de saída (em dB)."""
    resultados = {"AM envoltória": [], "AM coerente": [], "FM": []}
    for snr_db in snrs_canal_db:
        amostras_snr = {metodo: [] for metodo in resultados}
        for _ in range(n_realizacoes):
            recebido_am = canal(sinal_am, snr_db, banda_mensagem, taxa_amostragem, gerador_aleatorio)
            recebido_fm = canal(sinal_fm, snr_db, banda_mensagem, taxa_amostragem, gerador_aleatorio)
            amostras_snr["AM envoltória"].append(modem.snr_saida(mensagem, modem.am_demod_envelope(
                recebido_am, taxa_amostragem, freq_portadora, banda_mensagem)))
            amostras_snr["AM coerente"].append(modem.snr_saida(mensagem, modem.am_demod_coerente(
                recebido_am, tempo, taxa_amostragem, freq_portadora, banda_mensagem)))
            amostras_snr["FM"].append(modem.snr_saida(mensagem, modem.fm_demod(
                recebido_fm, tempo, taxa_amostragem, freq_portadora, sensibilidade_fm, banda_mensagem)))
        for metodo in resultados:
            resultados[metodo].append(modem.db(np.mean(amostras_snr[metodo])))
    return {metodo: np.array(valores) for metodo, valores in resultados.items()}


def plot_snr_am_fm(snrs_canal_db, snr_saida_db, ganho_am, ganho_fm, indice_fm):
    plt.figure(figsize=(8, 5))
    plt.plot(snrs_canal_db, snrs_canal_db, "k:", label="banda base (referência)")
    plt.plot(snrs_canal_db, snrs_canal_db + modem.db(ganho_am), "C0-", alpha=0.5, label="AM teoria")
    plt.plot(snrs_canal_db, snrs_canal_db + modem.db(ganho_fm), "C2-", alpha=0.5, label="FM teoria")
    plt.plot(snrs_canal_db, snr_saida_db["AM envoltória"], "C0o", label="AM envoltória (sim.)")
    plt.plot(snrs_canal_db, snr_saida_db["AM coerente"], "C1x", label="AM coerente (sim.)")
    plt.plot(snrs_canal_db, snr_saida_db["FM"], "C2s", label="FM (sim.)")
    plt.xlabel("SNR de canal (dB)"); plt.ylabel("SNR de saída (dB)"); plt.legend()
    plt.title(f"Desempenho em ruído: AM × FM (β = {indice_fm:g})")
    salvar("11_snr_am_fm"); plt.show()


# ---------------------------------------------------------------------------
# Seções 6 e 7: BER e comparação
# ---------------------------------------------------------------------------

def plot_ber(ebn0_db, ber_simulada):
    plt.figure(figsize=(8, 5.5))
    ebn0_continuo_db = np.linspace(ebn0_db[0], ebn0_db[-1] + 1, 200)
    plt.semilogy(ebn0_continuo_db, modem.ber_teorica("ask", ebn0_continuo_db, True), "k-",
                 label="teoria coerente: Q(√(Eb/N0))")
    plt.semilogy(ebn0_continuo_db, modem.ber_teorica("fsk", ebn0_continuo_db, False), "k--",
                 label="teoria não coerente: ½·e^(−Eb/2N0)")
    estilos = {("ask", True): "C0o", ("ask", False): "C0^", ("fsk", True): "C3s", ("fsk", False): "C3v"}
    for (esquema, coerente), ber in ber_simulada.items():
        ber = np.where(ber > 0, ber, np.nan)   # BER zero não aparece em escala log
        plt.semilogy(ebn0_db, ber, estilos[(esquema, coerente)],
                     label=f"{esquema.upper()} {'coerente' if coerente else 'não coerente'} (sim.)")
    plt.ylim(1e-6, 1); plt.xlabel("Eb/N0 (dB)"); plt.ylabel("BER"); plt.legend()
    plt.title("BER × Eb/N0 — ASK e FSK binárias"); plt.grid(True, which="both", alpha=0.3)
    salvar("12_ber"); plt.show()


def tabela_ber(ebn0_db, ber_simulada):
    print("Eb/N0  " + "  ".join(f"{esquema.upper()}-{'C' if coerente else 'NC'}".rjust(9)
                                for esquema, coerente in ber_simulada))
    for i, valor_ebn0 in enumerate(ebn0_db):
        print(f"{valor_ebn0:4d}   " + "  ".join(f"{ber[i]:9.2e}" for ber in ber_simulada.values()))


def tabela_comparacao(linhas):
    """linhas: (sistema, banda em Hz, texto da SNR de saída, texto da BER)."""
    print(f"{'Sistema':18s} {'Banda (Hz)*':>12s} {'SNR_o @ SNR_c=20 dB':>22s} {'BER @ Eb/N0=10 dB':>20s}")
    print("-" * 76)
    for nome, banda, snr_saida_txt, ber_txt in linhas:
        print(f"{nome:18s} {banda:12.0f} {snr_saida_txt:>22s} {ber_txt:>20s}")
    print("\n* analógicos: 99% da potência; digitais: 90% da potência (pulsos retangulares).")


# ---------------------------------------------------------------------------
# Extra: transmissor AM/FM no ESP32 (pcom_voz_esp32.ipynb)
# ---------------------------------------------------------------------------

def diagrama_transmissor():
    """Diagrama da montagem. Setas contínuas: sinais; tracejada: comando."""
    from matplotlib.patches import FancyBboxPatch

    def caixa(x, y, largura, altura, titulo, texto, cor):
        ax.add_patch(FancyBboxPatch((x - largura / 2, y - altura / 2), largura, altura,
                                    boxstyle="round,pad=0.02,rounding_size=0.08", fc=cor, ec="0.2", lw=1.2))
        ax.text(x, y + altura / 2 - 0.22, titulo, ha="center", va="top", fontsize=10, fontweight="bold")
        ax.text(x, y + altura / 2 - 0.55, texto, ha="center", va="top", fontsize=9, linespacing=1.4)

    def seta(inicio, fim, rotulo, tracejada=False, deslocamento=(0, 0.18)):
        ax.annotate("", xy=fim, xytext=inicio,
                    arrowprops=dict(arrowstyle="-|>", lw=1.2, color="0.2", ls="--" if tracejada else "-"))
        meio = ((inicio[0] + fim[0]) / 2 + deslocamento[0], (inicio[1] + fim[1]) / 2 + deslocamento[1])
        ax.text(*meio, rotulo, ha="center", va="center", fontsize=8.5, linespacing=1.3)

    fig, ax = plt.subplots(figsize=(12, 5.4))
    ax.set_xlim(0, 13); ax.set_ylim(0, 6.4); ax.axis("off")
    ax.text(5.6, 6.25, "TRANSMISSOR", ha="center", fontsize=9, color="0.4", fontweight="bold")
    ax.text(10.9, 6.25, "RECEPTOR", ha="center", fontsize=9, color="0.4", fontweight="bold")
    ax.axvline(8.4, ymin=0.03, ymax=0.95, color="0.7", ls=":", lw=1)

    caixa(1.5, 4.4, 2.4, 1.2, "Microfone", "KY-038\n(eletreto + LM393)", "#fde9d0")
    caixa(5.6, 4.4, 3.4, 2.6, "ESP32 (ESP-IDF)",
          "grava a voz (10 kHz)\nlimitador → m(t)\ninterpola para 30 kHz\nmodula AM ou FM (fc = 8 kHz)",
          "#e6e6fa")
    caixa(10.9, 4.4, 3.0, 1.6, "PC", "receber_esp32.py\nsalva transmissao_am/fm.npz", "#e2f5e1")
    caixa(10.9, 1.4, 3.0, 1.9, "Notebook", "canal: + ruído AWGN\ndemodula (modem.py)\nmede a SNR", "#f6e1ea")
    caixa(5.6, 1.4, 3.4, 1.1, "Voz recuperada", "você ouve no notebook", "#e8e8e8")

    seta((2.7, 4.4), (3.9, 4.4), "ADC1\n(GPIO34)", deslocamento=(0, 0.3))
    seta((7.3, 4.75), (9.4, 4.75), "USB serial\n(sinal modulado)", deslocamento=(0, 0.38))
    seta((9.4, 4.05), (7.3, 4.05), "comando 'a' ou 'f'", tracejada=True, deslocamento=(0, -0.25))
    seta((10.9, 3.6), (10.9, 2.35), "arquivo .npz", deslocamento=(0.6, 0))
    seta((9.4, 1.4), (7.3, 1.4), "áudio", deslocamento=(0, 0.2))

    ax.set_title("ESP32 como transmissor AM/FM e PC como receptor "
                 "(setas contínuas: sinais; tracejada: comando)", fontsize=10)
    salvar("voz_01_diagrama"); plt.show()


def carregar_transmissao(arquivo, banda_voz):
    """Lê o .npz salvo pelo receber_esp32.py.

    Retorna um dict com o sinal modulado, a taxa, o eixo de tempo, a portadora, o parâmetro
    (μ ou kf) e a mensagem m(t) que o ESP32 usou, já na taxa do sinal e limitada a `banda_voz`
    (é a referência para medir a SNR na saída do receptor).
    """
    from scipy import signal

    if not os.path.exists(arquivo):
        raise FileNotFoundError(f"{arquivo} não encontrado: rode 'python receber_esp32.py <porta> am' (ou fm) "
                                "com o ESP32 ligado.")
    dados = np.load(arquivo)
    taxa = int(dados["taxa_sinal"])
    fator = taxa // int(dados["taxa_mensagem"])
    mensagem = modem.passa_baixa(signal.resample_poly(dados["mensagem"], fator, 1), banda_voz, taxa)
    sinal = dados["sinal"]
    return {
        "tipo": str(dados["tipo"]), "sinal": sinal, "taxa": taxa, "tempo": np.arange(len(sinal)) / taxa,
        "freq_portadora": float(dados["freq_portadora"]), "parametro": float(dados["parametro"]),
        "mensagem": mensagem - np.mean(mensagem),
    }


def plot_transmissao(tx, banda_voz):
    """Mensagem no tempo, sinal modulado (trecho de 5 ms) e espectro do que o ESP32 transmitiu."""
    taxa, tempo, fc = tx["taxa"], tx["tempo"], tx["freq_portadora"]
    fig, ax = plt.subplots(1, 3, figsize=(14, 3.6))
    ax[0].plot(tempo, tx["mensagem"], lw=0.4); ax[0].set_xlabel("tempo (s)"); ax[0].set_title("m(t) — voz no ESP32")

    inicio = int(np.argmax(np.abs(tx["mensagem"])))          # trecho em volta do pico da voz
    inicio = max(0, min(inicio - _amostras(taxa, 2.5), len(tempo) - _amostras(taxa, 5)))
    trecho = slice(inicio, inicio + _amostras(taxa, 5))
    ax[1].plot(tempo[trecho] * 1e3, tx["sinal"][trecho], lw=0.7)
    if tx["tipo"] == "AM":
        ax[1].plot(tempo[trecho] * 1e3, 1 + tx["parametro"] * tx["mensagem"][trecho], "r--", label="1 + μ·m(t)")
        ax[1].legend(loc="upper right")
    ax[1].set_xlabel("tempo (ms)"); ax[1].set_title(f"{tx['tipo']} transmitido (5 ms)")

    plot_espectro(ax[2], tx["sinal"], fmax=taxa / 2, taxa_amostragem=taxa); ax[2].set_ylim(-140, -20)
    if tx["tipo"] == "AM":
        ax[2].axvspan((fc - banda_voz) / 1e3, (fc + banda_voz) / 1e3, color="orange", alpha=0.15, label="fc ± W")
    else:
        carson = modem.banda_carson(tx["parametro"], banda_voz)
        ax[2].axvspan((fc - carson / 2) / 1e3, (fc + carson / 2) / 1e3, color="orange", alpha=0.15,
                      label="banda de Carson")
    ax[2].legend(loc="upper right"); ax[2].set_title(f"{tx['tipo']} transmitido — espectro")
    salvar(f"voz_{'02' if tx['tipo'] == 'AM' else '03'}_{tx['tipo'].lower()}"); plt.show()
