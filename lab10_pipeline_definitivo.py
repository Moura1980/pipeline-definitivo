import time
import gc
import json
import random
import warnings

import torch
import matplotlib.pyplot as plt
from transformers import AutoTokenizer, AutoModelForCausalLM, BitsAndBytesConfig

warnings.filterwarnings("ignore")

MODEL_ID      = "TinyLlama/TinyLlama-1.1B-Chat-v1.0"
NEW_TOKENS    = 100
TARGET_TOKENS = 1_500
DEVICE        = "cuda" if torch.cuda.is_available() else "cpu"
RESULTS       = {}


def load_model_4bit(use_flash_attention: bool = False) -> tuple:

    bnb_config = BitsAndBytesConfig(
        load_in_4bit=True,
        bnb_4bit_quant_type="nf4",
        bnb_4bit_compute_dtype=torch.float16,
        bnb_4bit_use_double_quant=True,
    )

    tokenizer = AutoTokenizer.from_pretrained(MODEL_ID, use_fast=True)
    tokenizer.pad_token = tokenizer.eos_token

    model_kwargs = dict(
        quantization_config=bnb_config,
        device_map="auto",
        torch_dtype=torch.float16,
    )

    if use_flash_attention:
        try:
            import flash_attn.flash_attn_interface
            model_kwargs["attn_implementation"] = "flash_attention_2"
            print("  FlashAttention-2 ativo")
        except (ImportError, OSError):
            print("  FlashAttention-2 indisponivel neste ambiente, usando atencao padrao")

    if torch.cuda.is_available():
        torch.cuda.reset_peak_memory_stats()
        torch.cuda.empty_cache()

    model = AutoModelForCausalLM.from_pretrained(MODEL_ID, **model_kwargs)
    model.eval()

    if torch.cuda.is_available():
        vram_mb = torch.cuda.memory_allocated() / 1024 ** 2
        print(f"\n  Modelo carregado com sucesso")
        print(f"  VRAM ocupada pelo modelo (4-bit): {vram_mb:.1f} MB")
        RESULTS["vram_modelo_carregado_mb"] = round(vram_mb, 1)
    else:
        print("  CUDA nao disponivel, rodando em CPU")

    return tokenizer, model


TERMOS_MEDICOS = [
    "hipertensao", "diabetes mellitus", "insuficiencia cardiaca",
    "infarto agudo do miocardio", "acidente vascular encefalico",
    "fibrilacao atrial", "pneumonia", "sepse", "disfuncao renal",
    "hipoglicemia", "anemia hemolitica", "lupus eritematoso sistemico",
    "doenca pulmonar obstrutiva cronica", "sindrome metabolica",
    "tromboembolismo venoso", "endocardite bacteriana", "meningite",
    "pancreatite aguda", "cirrose hepatica", "insuficiencia adrenal",
    "glomerulonefrite", "pericardite", "aterosclerose", "hipotiroidismo",
    "carcinoma hepatocelular", "leucemia mieloide aguda", "linfoma de Hodgkin",
    "glioblastoma multiforme", "melanoma maligno", "adenocarcinoma gastrico",
    "miocardiopatia dilatada", "valvulopatia aortica", "estenose mitral",
    "taquicardia supraventricular", "bloqueio atrioventricular",
    "sindrome de Cushing", "acromegalia", "feocromocitoma",
    "policitemia vera", "mieloma multiplo",
]

FRASES_MODELO = [
    "O paciente apresenta quadro clinico compativel com {t1}, "
    "necessitando monitoramento continuo dos sinais vitais.",
    "A analise laboratorial revelou alteracoes significativas associadas a {t1} "
    "e possivel comorbidade com {t2}.",
    "Segundo o protocolo clinico vigente, o tratamento de {t1} inclui "
    "avaliacao multidisciplinar e ajuste da terapia farmacologica.",
    "Os resultados de imagem indicam progressao de {t1}, "
    "recomendando-se reavaliacao em 30 dias.",
    "A literatura recente descreve correlacao entre {t1} e {t2}, "
    "com implicacoes diretas para o manejo terapeutico.",
    "O capitulo {cap} do manual aborda a fisiopatologia de {t1}, "
    "com enfase nos mecanismos moleculares e vias inflamatorias.",
    "Estudos multicentricos confirmaram que a incidencia de {t1} "
    "aumentou 23% na ultima decada, especialmente em pacientes com {t2}.",
    "O consenso de especialistas recomenda rastreamento periodico de {t1} "
    "em populacoes de risco para {t2}.",
]


def gerar_contexto_rag(tokenizer, alvo_tokens: int = TARGET_TOKENS) -> tuple:
    print(f"\n{'='*60}")
    print(f"[Passo 1] Gerando contexto RAG ficticio (~{alvo_tokens:,} tokens)")
    print(f"{'='*60}")

    paragrafos = []
    for cap in range(1, 6):
        paragrafos.append(f"\n\nCAPITULO {cap}: Protocolos Clinicos e Diretrizes Terapeuticas\n")
        for _ in range(80):
            t1 = random.choice(TERMOS_MEDICOS)
            t2 = random.choice(TERMOS_MEDICOS)
            frase = random.choice(FRASES_MODELO).format(t1=t1, t2=t2, cap=cap)
            paragrafos.append(frase + " ")

    texto = "".join(paragrafos)

    while True:
        ids = tokenizer(texto, return_tensors="pt", truncation=False).input_ids
        if ids.shape[1] >= alvo_tokens:
            break
        texto += texto

    input_ids = ids[:, :alvo_tokens].to(DEVICE)

    print(f"  Contexto criado: {input_ids.shape[1]:,} tokens | dispositivo: {input_ids.device}")
    RESULTS["tokens_contexto"] = input_ids.shape[1]
    return texto[:500] + "...", input_ids


def gerar_sem_cache(model, input_ids: torch.Tensor, new_tokens: int = NEW_TOKENS) -> dict:
    print(f"\n{'='*60}")
    print(f"[Passo 2] Geracao SEM cache | {new_tokens} tokens")
    print(f"{'='*60}")

    model.config.use_cache = False

    if torch.cuda.is_available():
        torch.cuda.reset_peak_memory_stats()

    start = time.perf_counter()

    with torch.no_grad():
        model.generate(
            input_ids,
            max_new_tokens=new_tokens,
            do_sample=False,
            temperature=1.0,
            use_cache=False,
            pad_token_id=model.config.eos_token_id,
        )

    elapsed = time.perf_counter() - start
    vram_mb = torch.cuda.max_memory_allocated() / 1024 ** 2 if torch.cuda.is_available() else 0

    resultado = {
        "modo": "SEM cache",
        "tempo_s": round(elapsed, 2),
        "vram_pico_mb": round(vram_mb, 1),
        "tokens_por_segundo": round(new_tokens / elapsed, 2),
    }

    RESULTS["sem_cache"] = resultado
    print(f"  Tempo total    : {elapsed:.2f} s")
    print(f"  Pico de VRAM   : {vram_mb:.1f} MB")
    print(f"  Tokens/segundo : {resultado['tokens_por_segundo']}")

    return resultado


def gerar_com_otimizacao(model, input_ids: torch.Tensor, new_tokens: int = NEW_TOKENS) -> dict:
    print(f"\n{'='*60}")
    print(f"[Passo 3] Geracao COM KV Cache | {new_tokens} tokens")
    print(f"{'='*60}")

    model.config.use_cache = True

    if torch.cuda.is_available():
        torch.cuda.reset_peak_memory_stats()
        torch.cuda.empty_cache()

    start = time.perf_counter()

    with torch.no_grad():
        model.generate(
            input_ids,
            max_new_tokens=new_tokens,
            do_sample=False,
            temperature=1.0,
            use_cache=True,
            pad_token_id=model.config.eos_token_id,
        )

    elapsed = time.perf_counter() - start
    vram_mb = torch.cuda.max_memory_allocated() / 1024 ** 2 if torch.cuda.is_available() else 0

    resultado = {
        "modo": "COM KV Cache",
        "tempo_s": round(elapsed, 2),
        "vram_pico_mb": round(vram_mb, 1),
        "tokens_por_segundo": round(new_tokens / elapsed, 2),
    }

    RESULTS["com_cache_flash"] = resultado
    print(f"  Tempo total    : {elapsed:.2f} s")
    print(f"  Pico de VRAM   : {vram_mb:.1f} MB")
    print(f"  Tokens/segundo : {resultado['tokens_por_segundo']}")

    return resultado


def gerar_relatorio_benchmark():
    print(f"\n{'='*60}")
    print("[Passo 4] Relatorio de Benchmark")
    print(f"{'='*60}")

    sem         = RESULTS.get("sem_cache", {})
    com         = RESULTS.get("com_cache_flash", {})
    vram_modelo = RESULTS.get("vram_modelo_carregado_mb", "N/A")
    tokens_ctx  = RESULTS.get("tokens_contexto", "N/A")

    print(f"""
+-----------------------------------------------------+
|       METRICAS DE BENCHMARK - LABORATORIO 10        |
+-----------------------------------------------------+
|  Modelo              : {MODEL_ID:<28}|
|  Tokens de contexto  : {str(tokens_ctx):<28}|
|  VRAM modelo (4-bit) : {str(vram_modelo) + ' MB':<28}|
+----------------------+----------------+-------------+
|  Metrica             |  Sem Cache     |  Otimizado  |
+----------------------+----------------+-------------+
|  Tempo (s)           |  {str(sem.get('tempo_s','')):<14}|  {str(com.get('tempo_s','')):<11}|
|  Pico VRAM (MB)      |  {str(sem.get('vram_pico_mb','')):<14}|  {str(com.get('vram_pico_mb','')):<11}|
|  Tokens/segundo      |  {str(sem.get('tokens_por_segundo','')):<14}|  {str(com.get('tokens_por_segundo','')):<11}|
+----------------------+----------------+-------------+
""")

    if sem.get("tempo_s") and com.get("tempo_s"):
        speedup = sem["tempo_s"] / com["tempo_s"]
        print(f"  Speedup de geracao  : {speedup:.2f}x")

    if sem.get("vram_pico_mb") and com.get("vram_pico_mb"):
        reducao = (1 - com["vram_pico_mb"] / sem["vram_pico_mb"]) * 100
        print(f"  Reducao de VRAM     : {reducao:.1f}%")

    _plot_benchmark(sem, com)

    with open("benchmark_results.json", "w", encoding="utf-8") as f:
        json.dump(RESULTS, f, indent=2, ensure_ascii=False)
    print("\n  Metricas salvas em: benchmark_results.json")


def _plot_benchmark(sem: dict, com: dict):
    labels = ["Sem Cache\n(Baseline)", "KV Cache"]
    cores  = ["#e74c3c", "#2ecc71"]

    fig, axes = plt.subplots(1, 2, figsize=(12, 5))
    fig.suptitle("Lab 10 - Benchmark: Otimizacao de Inferencia na GPU", fontsize=14, fontweight="bold")

    tempos = [sem.get("tempo_s", 0), com.get("tempo_s", 0)]
    bars0 = axes[0].bar(labels, tempos, color=cores, width=0.45, edgecolor="black")
    axes[0].set_title("Tempo de Geracao (100 tokens)")
    axes[0].set_ylabel("Segundos")
    axes[0].bar_label(bars0, fmt="%.2f s", padding=4)
    axes[0].set_ylim(0, max(tempos) * 1.3 + 0.1)

    vrms = [sem.get("vram_pico_mb", 0), com.get("vram_pico_mb", 0)]
    bars1 = axes[1].bar(labels, vrms, color=cores, width=0.45, edgecolor="black")
    axes[1].set_title("Pico de VRAM durante geracao")
    axes[1].set_ylabel("Megabytes")
    axes[1].bar_label(bars1, fmt="%.0f MB", padding=4)
    axes[1].set_ylim(0, max(vrms) * 1.3 + 10)

    plt.tight_layout()
    plt.savefig("benchmark_grafico.png", dpi=150, bbox_inches="tight")
    plt.show()
    print("  Grafico salvo em: benchmark_grafico.png")


def main():

    if DEVICE == "cpu":
        print("\n  AVISO: GPU nao detectada. As metricas de VRAM serao zero.\n")

    tokenizer, model = load_model_4bit(use_flash_attention=False)

    _, input_ids = gerar_contexto_rag(tokenizer, alvo_tokens=TARGET_TOKENS)

    gerar_sem_cache(model, input_ids, new_tokens=NEW_TOKENS)

    if torch.cuda.is_available():
        torch.cuda.empty_cache()
        gc.collect()

    gerar_com_otimizacao(model, input_ids, new_tokens=NEW_TOKENS)

    gerar_relatorio_benchmark()



if __name__ == "__main__":
    main()