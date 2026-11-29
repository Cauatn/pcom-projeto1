# Projeto 1 — AM/FM e modem digital por software (PCOM)

[![Abrir no Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/Cauatn/pcom-projeto1/blob/main/projeto1.ipynb)

Implementação, em Python, de modulação e demodulação **AM**, **FM**, **ASK** e **FSK**, com análise no tempo e na frequência, canal com ruído AWGN e comparação de **SNR**, **BER** e **largura de banda**.

```
mensagem ──► AM / FM / ASK / FSK ──► canal (+ ruído) ──► demodulador ──► mensagem recuperada
```

## Arquivos

| Arquivo | Conteúdo |
|---|---|
| `projeto1.ipynb` | Notebook com toda a análise, já executado (gráficos e resultados visíveis no GitHub) |
| `modem.py` | Funções de modulação, demodulação, filtros, ruído, SNR, BER e WAV |
| `figuras/` | Todas as figuras geradas pelo notebook |
| `audio/` | Sinais AM, FM, ASK e FSK em WAV de 48 kHz, prontos para tocar na placa de som |

## Como rodar

**Google Colab:** clique no botão "Abrir no Colab" acima e use *Ambiente de execução → Executar tudo*. O notebook baixa o `modem.py` sozinho.

**Local (VS Code ou Jupyter):**

```bash
python -m venv .venv
source .venv/bin/activate        # Windows: .venv\Scripts\activate
pip install -r requirements.txt
jupyter notebook projeto1.ipynb  # ou abra o .ipynb no VS Code
```

## Parâmetros

| | Valor |
|---|---|
| Taxa de amostragem | 48 kHz (placa de som) |
| Mensagem | 0,6·cos(2π·300t) + 0,4·cos(2π·800t), W = 1 kHz |
| AM | f<sub>c</sub> = 12 kHz, μ = 0,7 |
| FM | f<sub>c</sub> = 12 kHz, k<sub>f</sub> = 4 kHz (Δf = 4 kHz, β = 4) |
| ASK (OOK) | f<sub>c</sub> = 12 kHz, R<sub>b</sub> = 1 kbit/s |
| FSK | f<sub>0</sub> = 11 kHz, f<sub>1</sub> = 13 kHz, R<sub>b</sub> = 1 kbit/s |

## Principais resultados

| Sistema | Banda ocupada | SNR de saída (SNR de canal = 20 dB) | BER (Eb/N0 = 10 dB) |
|---|---|---|---|
| AM (μ = 0,7) | 1,6 kHz (99%) | 10,5 dB | — |
| FM (β = 4) | 8,6 kHz (99%); Carson: 10 kHz | 30,8 dB | — |
| ASK coerente / não coerente | 1,1 kHz (90%) | — | 6×10⁻⁴ / 4×10⁻³ |
| FSK coerente / não coerente | 2,4 kHz (90%) | — | 8×10⁻⁴ / 3×10⁻³ |

- **AM** fica cerca de 9,5 dB abaixo da transmissão em banda base, porque a maior parte da potência vai para a portadora.
- **FM** ganha cerca de 20 dB sobre o AM acima do limiar, ocupando cerca de 5× mais banda. Abaixo de ~10 dB de CNR aparece o **efeito de limiar**.
- **ASK/FSK:** a BER simulada coincide com a teórica. A detecção não coerente custa cerca de 1 dB.

![SNR AM × FM](figuras/11_snr_am_fm.png)
![BER](figuras/12_ber.png)

## Experimento com placa de som

1. Ligue a saída de fone na entrada de linha/microfone com um cabo P2/P2 (ou use alto-falante + microfone do celular).
2. Toque `audio/fsk.wav` e grave a entrada a 48 kHz mono (por exemplo, no Audacity), salvando como `audio/gravado_fsk.wav`.
3. No notebook (seção 8), rode `receber_fsk("audio/gravado_fsk.wav")`: a mensagem `PCOM` deve aparecer.

Se a placa de som cortar as frequências altas, reduza `fc`, `f0` e `f1` no notebook e gere os arquivos de novo.
