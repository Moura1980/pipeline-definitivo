# Laboratório 10 — O Pipeline Definitivo
## RAG + QLoRA + FlashAttention-2 + KV Cache

> **Declaração obrigatória:** Partes deste laboratório foram geradas/complementadas
> com IA, revisadas e validadas por **[Enzo Dantas]**

---

## Como executar

```bash
# 1. Instalar dependências
pip install torch torchvision torchaudio --index-url https://download.pytorch.org/whl/cu128 --force-reinstall
pip install transformers accelerate bitsandbytes matplotlib

# 2. Rodar o pipeline
python lab10_pipeline_definitivo.py
```

**Requisito de hardware:** GPU NVIDIA com pelo menos 6 GB de VRAM e CUDA 12.x.

**Nota sobre FlashAttention-2:** A biblioteca `flash-attn 2.8.3` foi instalada,
porém a DLL `flash_attn_2_cuda` falha ao carregar no Windows. Em produção
(Linux + Docker), o `attn_implementation="flash_attention_2"` seria ativado
normalmente. O Passo 4 mede o ganho isolado do KV Cache.

**Nota sobre tamanho do contexto:** O TinyLlama tem janela de contexto de 2048
tokens, então o contexto RAG foi ajustado para 1.500 tokens. Com Llama-3
(8k–128k tokens), o cenário de 12.000+ tokens do enunciado rodaria sem ajustes.

---

## Métricas de Benchmark

Modelo utilizado: `TinyLlama/TinyLlama-1.1B-Chat-v1.0`, carregado em 4-bits NF4 via BitsAndBytes.

VRAM ocupada pelo modelo após carregamento quantizado: 735.7 MB

Contexto RAG simulado: 1.500 tokens

Resultados — Sem Cache (baseline):
- Tempo de geração (100 tokens): 38.54 s
- Pico de VRAM durante geração: 1.240 MB
- Throughput: 2.59 tokens/s

Resultados — Com KV Cache (otimizado):
- Tempo de geração (100 tokens): 14.90 s
- Pico de VRAM durante geração: 1.058 MB
- Throughput: 6.71 tokens/s

Comparativo:
- Speedup de geração: 2.59×
- Redução de pico de VRAM: 14.6%

---

## Parte A — Como QLoRA, KV Cache e FlashAttention salvaram o pipeline

A quantização **QLoRA em 4-bits** foi o primeiro passo crítico: ao comprimir os
pesos do modelo de Float16 (2 bytes/parâmetro) para NF4 (0,5 bytes/parâmetro),
a VRAM necessária para hospedar o modelo foi reduzida em ~75% — de ~4,4 GB para
apenas **735,7 MB** —, liberando espaço para acomodar o contexto recuperado pelo
RAG. Sem essa compressão, o modelo base já esgotaria toda a VRAM disponível antes
mesmo de receber o primeiro token de entrada. O **KV Cache** atacou o segundo
gargalo: no decoder autorregressivo, cada token gerado precisa "ver" todos os
tokens anteriores via Self-Attention. Sem cache, isso exige recalcular as matrizes
Key (K) e Value (V) do zero para toda a sequência a cada passo — custo **O(n²)**
em tempo e memória, evidenciado pelos **38,54 s** e **1.240 MB** de pico medidos
no Passo 3. Com o cache ativo, esses tensores são calculados apenas uma vez e
reaproveitados, reduzindo cada passo subsequente a **O(n)** e resultando em
**14,90 s** e **1.058 MB** — um speedup de **2,59×** e 14,6% menos pressão sobre
a VRAM. Por fim, o **FlashAttention-2** complementaria essas otimizações ao nível
do hardware: em vez de materializar a matriz de atenção completa (n × n) na
memória HBM (lenta) da GPU, ele realiza o cálculo em blocos dentro da SRAM
(rápida), diminuindo drasticamente o tráfego de memória e o pico de VRAM durante
o prefill — o ponto exato onde o pipeline original colapsava com erro de
Out-Of-Memory.

---

## Parte B — Por que 2 milhões de tokens quebraria até o FlashAttention

Mesmo com todas as otimizações implementadas, um contexto de 2 milhões de tokens
exporia os limites fundamentais da arquitetura Transformer. O FlashAttention-2
reduz o custo de memória do bloco de atenção de O(n²) para **O(n)**, mas o custo
computacional permanece **O(n²)**: o modelo ainda precisa computar a atenção de
cada token para todos os outros 2 milhões de tokens, resultando em 4 × 10¹²
operações de ponto flutuante por camada — proibitivo mesmo em clusters de A100.
Além disso, o **KV Cache** para 2 M de tokens, num modelo com 32 camadas, 32
cabeças de atenção e dimensão oculta de 4096, consumiria centenas de gigabytes
de VRAM somente para armazenar os tensores K e V, independentemente de qualquer
otimização de kernel. É exatamente por isso que a indústria está migrando para
**State Space Models (SSMs)** como a arquitetura **Mamba**: em vez de calcular
atenção global, o Mamba mantém um estado oculto de tamanho fixo que é atualizado
recursivamente a cada novo token, resultando em complexidade **O(1)** de memória
e **O(n)** de tempo, independente do comprimento da sequência. Com Mamba,
processar 2 M de tokens consome a mesma VRAM que processar 2.000 — uma mudança
necessária para aplicações como análise de prontuários médicos completos ou bases
jurídicas inteiras sem fragmentação artificial do contexto.

---
