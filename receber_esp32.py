"""Recebe a transmissão AM ou FM feita pelo ESP32 e salva em transmissao_am.npz / transmissao_fm.npz.

O ESP32 (firmware esp32/transmissor) grava a sua voz e modula em AM ou FM.
Este script só recebe o sinal modulado pela USB; quem demodula é o notebook
pcom_voz_esp32.ipynb.

Uso:
    pip install numpy pyserial
    python receber_esp32.py /dev/ttyUSB0 am     # no WSL, depois de "usbipd attach --wsl --busid <id>"
    python receber_esp32.py COM3 fm             # direto no Windows

Quando aparecer "FALE AGORA", fale perto do microfone (a gravação dura 3 s).
"""

import sys
import time

import numpy as np
import serial


def ler_bloco(esp32, n_amostras):
    dados = esp32.read(2 * n_amostras)
    if len(dados) != 2 * n_amostras:
        sys.exit(f"Recebi {len(dados)} de {2 * n_amostras} bytes (falha na USB). Rode de novo.")
    return np.frombuffer(dados, dtype="<i2").astype(float)


def main():
    if len(sys.argv) != 3 or sys.argv[2] not in ("am", "fm"):
        sys.exit(__doc__)
    porta, modulacao = sys.argv[1], sys.argv[2]

    with serial.Serial(porta, 230_400, timeout=20) as esp32:
        time.sleep(1.5)   # abrir a porta reinicia o ESP32 (DTR/RTS): espera ele voltar
        esp32.reset_input_buffer()
        esp32.write(modulacao[0].encode())
        if esp32.readline().strip() != b"OK":
            sys.exit("O ESP32 não respondeu OK. A porta está certa? O firmware esp32/transmissor foi gravado?")
        print(">>> FALE AGORA (3 s) <<<")

        cabecalho = esp32.readline().decode().split()
        if not cabecalho or cabecalho[0] != "MSG":
            sys.exit(f"Resposta inesperada do ESP32: {cabecalho}")
        n_msg, taxa_mensagem, duracao_us = map(int, cabecalho[1:4])
        print("Gravação terminada. Recebendo a transmissão...")
        mensagem = ler_bloco(esp32, n_msg) / 32767

        cabecalho = esp32.readline().decode().split()
        if not cabecalho or cabecalho[0] != "TX":
            sys.exit(f"Resposta inesperada do ESP32: {cabecalho}")
        tipo = cabecalho[1]
        n_tx, taxa_sinal, freq_portadora = map(int, cabecalho[2:5])
        parametro, escala = float(cabecalho[5]), float(cabecalho[6])
        sinal = ler_bloco(esp32, n_tx) / escala

    taxa_real = n_msg / (duracao_us * 1e-6)
    if abs(taxa_real - taxa_mensagem) > 0.01 * taxa_mensagem:
        print(f"Aviso: o ESP32 amostrou a {taxa_real:.0f} Hz em vez de {taxa_mensagem} Hz.")

    arquivo = f"transmissao_{tipo.lower()}.npz"
    np.savez(arquivo, mensagem=mensagem, taxa_mensagem=taxa_mensagem, sinal=sinal, taxa_sinal=taxa_sinal,
             freq_portadora=freq_portadora, parametro=parametro, tipo=tipo)
    nome_parametro = "μ" if tipo == "AM" else "kf"
    print(f"{tipo} recebido: {n_tx / taxa_sinal:.1f} s a {taxa_sinal} Hz, portadora {freq_portadora} Hz, "
          f"{nome_parametro} = {parametro:g}. Salvo em {arquivo}.")


if __name__ == "__main__":
    main()
