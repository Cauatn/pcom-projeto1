/*
 * Transmissor AM/FM de voz do Projeto 1 (PCOM) — ESP-IDF.
 *
 * O ESP32 faz o papel do transmissor:
 *   1. grava a voz pelo microfone (10 kHz);
 *   2. prepara a mensagem m(t): tira o DC, ajusta o volume e passa num limitador
 *      suave, como o processador de áudio de uma rádio, para que |m(t)| < 1;
 *   3. sobe a taxa para 30 kHz (interpolação 3x com filtro passa-baixa que deixa passar até ~3,4 kHz);
 *   4. modula em AM ou FM com portadora de 8 kHz e manda o sinal modulado pela USB.
 * O PC faz o papel do receptor: canal com ruído + demodulação (pcom_voz_esp32.ipynb).
 *
 * Ligação (módulo sensor de som KY-038: microfone de eletreto + LM393, em 3,3 V):
 *   AO  -> GPIO34 (ADC1, canal 6)     VCC -> 3V3     GND -> GND
 *
 * ADC no modo contínuo a 20 kHz (o mínimo desse modo no ESP32) e decimação 2:1
 * (média de pares, que também desfaz a troca de pares do ADC do ESP32),
 * o mesmo esquema do firmware do petcare.
 *
 * Protocolo pela USB (230400 bit/s):
 *   PC envia 'a' (AM) ou 'f' (FM)  ->  "OK\n" e grava DURACAO_S segundos
 *   depois -> "MSG <n> <taxa_hz> <duracao_us>\n" + n * int16  (mensagem m(t) em Q15)
 *          -> "TX <AM|FM> <n> <taxa_hz> <fc_hz> <mu ou kf> <escala>\n" + n * int16
 *             (sinal modulado; divida por <escala> para voltar à amplitude original)
 */
#include <math.h>
#include <stdbool.h>
#include <stdio.h>
#include <string.h>

#include "driver/uart.h"
#include "esp_adc/adc_continuous.h"
#include "esp_log.h"
#include "esp_timer.h"
#include "freertos/FreeRTOS.h"
#include "freertos/task.h"

#define UART_PC          UART_NUM_0
#define VELOCIDADE       230400

/* Gravação */
#define CANAL_MIC        ADC_CHANNEL_6             /* GPIO34 */
#define TAXA_ADC_HZ      20000
#define DECIMACAO        2
#define TAXA_VOZ_HZ      (TAXA_ADC_HZ / DECIMACAO) /* 10 kHz */
#define DURACAO_S        3
#define N_VOZ            (TAXA_VOZ_HZ * DURACAO_S) /* 30 000 amostras */
#define QUADRO_BYTES     (256 * SOC_ADC_DIGI_RESULT_BYTES)

/* Transmissão */
#define FATOR            3                         /* 10 kHz -> 30 kHz */
#define TAXA_TX_HZ       (TAXA_VOZ_HZ * FATOR)
#define N_TX             (N_VOZ * FATOR)           /* 90 000 amostras */
#define N_TAPS           145                       /* ímpar: atraso inteiro de 72 amostras */
#define CORTE_FILTRO_HZ  3700.0f                   /* passa até ~3,4 kHz (W da voz) */
#define FREQ_PORTADORA   8000.0f
#define INDICE_AM        0.7f                      /* μ */
#define SENSIBILIDADE_FM 2500.0f                   /* kf (Hz) */
#define FOLGA_LIMITADOR  3.0f                      /* volume: 3x o valor RMS chega perto de 1 */

static int16_t voz[N_VOZ];   /* primeiro o ADC bruto (0 a 4095), depois a mensagem m(t) em Q15 */
static float filtro[N_TAPS];

static void enviar(const void* dados, size_t n) {
    uart_write_bytes(UART_PC, dados, n);
}

/* ─── Gravação ─────────────────────────────────────────────────────────── */

static adc_continuous_handle_t iniciar_adc(void) {
    adc_continuous_handle_t adc = NULL;
    adc_continuous_handle_cfg_t cfg_handle = {
        .max_store_buf_size = QUADRO_BYTES * 8,
        .conv_frame_size = QUADRO_BYTES,
        .flags.flush_pool = 1,                   /* fica rodando sem leitor: descarta o mais antigo */
    };
    ESP_ERROR_CHECK(adc_continuous_new_handle(&cfg_handle, &adc));

    adc_digi_pattern_config_t padrao = {
        .atten = ADC_ATTEN_DB_12,                /* faixa de ~0 a 3,1 V */
        .channel = CANAL_MIC,
        .unit = ADC_UNIT_1,
        .bit_width = SOC_ADC_DIGI_MAX_BITWIDTH,
    };
    adc_continuous_config_t cfg = {
        .sample_freq_hz = TAXA_ADC_HZ,
        .conv_mode = ADC_CONV_SINGLE_UNIT_1,
        .format = ADC_DIGI_OUTPUT_FORMAT_TYPE1,
        .pattern_num = 1,
        .adc_pattern = &padrao,
    };
    ESP_ERROR_CHECK(adc_continuous_config(adc, &cfg));
    /* O ADC fica ligado o tempo todo: parar e religar o modo contínuo travava a 2ª gravação. */
    ESP_ERROR_CHECK(adc_continuous_start(adc));
    return adc;
}

/* Grava N_VOZ amostras em voz[] e devolve quanto tempo levou (us). */
static int64_t gravar(adc_continuous_handle_t adc) {
    static uint8_t bruto[QUADRO_BYTES];
    int n = 0;
    uint32_t soma = 0;
    int no_par = 0;

    /* Joga fora o som de antes do comando: esvazia o buffer e descarta quadros até um
     * read ter que esperar (> 5 ms), sinal de que o próximo quadro é som "ao vivo". */
    adc_continuous_flush_pool(adc);
    for (int i = 0; i < 64; i++) {
        uint32_t lidos = 0;
        int64_t t0 = esp_timer_get_time();
        adc_continuous_read(adc, bruto, QUADRO_BYTES, &lidos, 1000);
        if (esp_timer_get_time() - t0 > 5000) break;
    }
    int64_t inicio = esp_timer_get_time();
    while (n < N_VOZ) {
        uint32_t lidos = 0;
        if (adc_continuous_read(adc, bruto, QUADRO_BYTES, &lidos, 1000) != ESP_OK) continue;
        for (uint32_t i = 0; i + SOC_ADC_DIGI_RESULT_BYTES <= lidos && n < N_VOZ;
             i += SOC_ADC_DIGI_RESULT_BYTES) {
            adc_digi_output_data_t* p = (adc_digi_output_data_t*)&bruto[i];
            if (p->type1.channel != CANAL_MIC) continue;
            soma += p->type1.data;
            if (++no_par == DECIMACAO) {
                voz[n++] = (int16_t)(soma / DECIMACAO);
                soma = 0;
                no_par = 0;
            }
        }
    }
    return esp_timer_get_time() - inicio;
}

/* ─── Transmissor ──────────────────────────────────────────────────────── */

/* Mensagem m(t): tira o DC, ajusta o volume pelo RMS e limita com tanh, então |m| < 1. */
static void preparar_mensagem(void) {
    double soma = 0, soma2 = 0;
    for (int i = 0; i < N_VOZ; i++) soma += voz[i];
    double dc = soma / N_VOZ;
    for (int i = 0; i < N_VOZ; i++) soma2 += (voz[i] - dc) * (voz[i] - dc);
    double rms = sqrt(soma2 / N_VOZ);
    if (rms < 1) rms = 1;
    for (int i = 0; i < N_VOZ; i++) {
        float x = (float)((voz[i] - dc) / (FOLGA_LIMITADOR * rms));
        voz[i] = (int16_t)lrintf(tanhf(x) * 32767.0f);
    }
}

/* Passa-baixa (sinc com janela de Hamming) da interpolação; o ganho FATOR compensa os zeros inseridos. */
static void projetar_filtro(void) {
    const float corte = CORTE_FILTRO_HZ / TAXA_TX_HZ;
    const float centro = (N_TAPS - 1) / 2.0f;
    for (int i = 0; i < N_TAPS; i++) {
        float x = i - centro;
        float sinc = (x == 0) ? 2.0f * corte : sinf(2.0f * (float)M_PI * corte * x) / ((float)M_PI * x);
        float janela = 0.54f - 0.46f * cosf(2.0f * (float)M_PI * i / (N_TAPS - 1));
        filtro[i] = FATOR * sinc * janela;
    }
}

/* Amostra n da mensagem já a 30 kHz (com o atraso do filtro compensado). */
static float mensagem_interpolada(int n) {
    const int atraso = (N_TAPS - 1) / 2;
    int k = n + atraso;
    float acc = 0;
    for (int i = k % FATOR; i < N_TAPS; i += FATOR) {   /* só onde k - i cai numa amostra gravada */
        int j = (k - i) / FATOR;
        if (j >= 0 && j < N_VOZ) acc += filtro[i] * (voz[j] / 32767.0f);
    }
    return acc;
}

static void transmitir(bool fm) {
    const float escala = fm ? 30000.0f : 32000.0f / (1.0f + INDICE_AM);
    char cabecalho[96];
    int tam = snprintf(cabecalho, sizeof(cabecalho), "TX %s %d %d %d %g %g\n", fm ? "FM" : "AM", N_TX,
                       TAXA_TX_HZ, (int)FREQ_PORTADORA, fm ? SENSIBILIDADE_FM : INDICE_AM, escala);
    enviar(cabecalho, tam);

    static int16_t bloco[512];
    float fase = 0;
    float m_anterior = 0;
    for (int n = 0; n < N_TX;) {
        int b = 0;
        for (; b < 512 && n < N_TX; b++, n++) {
            float m = mensagem_interpolada(n);
            float s;
            if (fm) {
                /* cos(2π·fc·t + 2π·kf·∫m): integral pela regra do trapézio (média de duas amostras),
                 * igual ao modem.py; somar só a amostra anterior atrasaria a mensagem meia amostra. */
                fase += 2.0f * (float)M_PI * (FREQ_PORTADORA + SENSIBILIDADE_FM * 0.5f * (m_anterior + m)) / TAXA_TX_HZ;
                m_anterior = m;
                s = cosf(fase);
            } else {
                s = (1.0f + INDICE_AM * m) * cosf(fase);           /* [1 + μ·m(t)]·cos(2π·fc·t) */
                fase += 2.0f * (float)M_PI * FREQ_PORTADORA / TAXA_TX_HZ;
            }
            if (fase > (float)M_PI) fase -= 2.0f * (float)M_PI;
            bloco[b] = (int16_t)lrintf(s * escala);
        }
        enviar(bloco, b * sizeof(int16_t));
    }
}

void app_main(void) {
    /* A UART0 vira o canal de dados: nada de log misturado com as amostras. */
    esp_log_level_set("*", ESP_LOG_NONE);
    ESP_ERROR_CHECK(uart_driver_install(UART_PC, 256, 0, 0, NULL, 0));
    ESP_ERROR_CHECK(uart_set_baudrate(UART_PC, VELOCIDADE));

    projetar_filtro();
    adc_continuous_handle_t adc = iniciar_adc();
    enviar("PRONTO\n", 7);

    while (1) {
        uint8_t comando;
        if (uart_read_bytes(UART_PC, &comando, 1, portMAX_DELAY) != 1) continue;
        if (comando != 'a' && comando != 'f') continue;

        enviar("OK\n", 3);
        uart_wait_tx_done(UART_PC, portMAX_DELAY);
        int64_t duracao_us = gravar(adc);
        preparar_mensagem();

        char cabecalho[64];
        int tam = snprintf(cabecalho, sizeof(cabecalho), "MSG %d %d %lld\n", N_VOZ, TAXA_VOZ_HZ,
                           (long long)duracao_us);
        enviar(cabecalho, tam);
        enviar(voz, sizeof(voz));

        transmitir(comando == 'f');
        uart_wait_tx_done(UART_PC, portMAX_DELAY);
    }
}
