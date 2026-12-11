# nvmtp

Tool per i modelli **NVIDIA Nemotron Super** (architettura ibrida Mamba/Transformer/MoE
`nemotron_h`, es. Nemotron 3 / 3.5 Super 120B-A12B) distribuiti in **NVFP4** (NVIDIA ModelOpt):

1. **estrae le teste MTP** (Multi-Token Prediction) in un file a parte;
2. **converte il modello in MLX 4-bit** (affine, group size 64, come `mlx_lm.convert`)
   da usare su Apple Silicon con `mlx-lm`.

Serve perché `mlx-lm` **scarta** i pesi `mtp.*` al caricamento (`nemotron_h.sanitize`) e perché
`mlx_lm.convert` non può ri-quantizzare in affine un checkpoint già NVFP4: `nvmtp` dequantizza
i pesi NVFP4/FP8 e li ri-quantizza in MLX tensore per tensore.

## Installazione (Mac Apple Silicon)

```bash
git clone <questo repo> nvmtp && cd nvmtp
./setup.sh
```

`setup.sh` cerca un Python >= 3.10 (quello di sistema di macOS è spesso 3.9: in quel caso
`brew install python@3.12`), crea la venv in `./.venv`, installa tutto e verifica MLX.
Non serve lanciarlo a mano: `./nvmtp.sh` lo esegue da solo al primo avvio.

Wrapper `./nvmtp.sh` (non serve attivare la venv):

```bash
./nvmtp.sh inspect     nvidia/NVIDIA-Nemotron-3-Super-120B-A12B-NVFP4
./nvmtp.sh extract-mtp nvidia/NVIDIA-Nemotron-3-Super-120B-A12B-NVFP4 -o ./super-mtp-4bit
./nvmtp.sh convert     nvidia/NVIDIA-Nemotron-3-Super-120B-A12B-NVFP4 -o ./super-mlx-4bit
./nvmtp.sh test        # test
./nvmtp.sh setup       # ricrea la venv da zero
```

Durante `convert`/`extract-mtp` il wrapper usa `caffeinate` per non far andare il Mac in stop
(`NVMTP_NO_CAFFEINATE=1` per disattivarlo). Variabili utili: `HF_TOKEN`, `HF_HOME` (dove finiscono
i download), `NVMTP_PYTHON` (interprete), `NVMTP_VENV` (percorso della venv).

In alternativa, a mano: `python3 -m venv .venv && source .venv/bin/activate && pip install -e .`

Dipendenze: `numpy`, `mlx`, `mlx-lm`, `huggingface_hub`. **Non serve torch**: i safetensors
(BF16, FP8 E4M3, FP4 E2M1 impacchettato) sono decodificati in numpy.

## Uso

### 1. Ispeziona il checkpoint (consigliato prima di tutto)

```bash
nvmtp inspect nvidia/NVIDIA-Nemotron-3-Super-120B-A12B-NVFP4
```

Mostra formato di quantizzazione, chiavi MTP del config (`num_nextn_predict_layers`, `mtp_*`…)
e l'elenco dei tensori MTP con formato (`nvfp4`/`fp8`/`bf16`) e forma. Con un repo HF scarica
**solo i metadati e gli shard che contengono la MTP**. `--list-all` elenca tutti i tensori.

### 2. Estrai solo le teste MTP

```bash
nvmtp extract-mtp nvidia/NVIDIA-Nemotron-3-Super-120B-A12B-NVFP4 -o ./nemotron-super-mtp-4bit
```

Output:

| file | contenuto |
|---|---|
| `mtp.safetensors` | pesi MTP in formato MLX (`.weight` uint32 + `.scales` + `.biases` per i layer quantizzati) |
| `mtp_config.json` | config MTP, mappa nome nuovo → tensore sorgente e formato d'origine, config completo del modello |
| tokenizer | copiato dal modello sorgente |

Opzioni: `--bits 4|8|16` (16 = bf16, nessuna quantizzazione), `--group-size 32|64|128`,
`--no-stack-experts`, `--mtp-pattern REGEX`.

### 3. Converti tutto il modello in MLX 4-bit (MTP incluse a parte)

```bash
nvmtp convert nvidia/NVIDIA-Nemotron-3-Super-120B-A12B-NVFP4 -o ./nemotron-super-mlx-4bit
mlx_lm.generate --model ./nemotron-super-mlx-4bit --prompt "Ciao!"
```

* `model-*.safetensors` + `config.json`: modello MLX caricabile con `mlx_lm.load` (senza MTP);
* `mtp.safetensors` + `mtp_config.json`: teste MTP (non caricate da `mlx_lm`, che legge solo
  `model*.safetensors`).

Opzioni: `--bits`, `--group-size`, `--mtp-bits 4|8|16`, `--no-mtp`, `--shard-size-gb`.
Al termine il tool istanzia il modello `mlx-lm` (lazy, senza allocare memoria) e verifica che
i nomi e le forme dei parametri prodotti coincidano esattamente con quelli attesi.

## Cosa fa la conversione

* **NVFP4** (`weight` uint8 + `weight_scale` E4M3 per blocchi da 16 + `weight_scale_2` fp32):
  `w = e2m1(q) · weight_scale · weight_scale_2`. La decodifica è verificata nei test bit-per-bit
  contro il modo `nvfp4` nativo di MLX.
* **FP8** (per-tensore, per-canale o a blocchi) e **BF16/F32** gestiti.
* `input_scale`, `k_scale`, `v_scale`, `*_amax` vengono scartati.
* Esperti MoE `…experts.N.{up,down}_proj` impilati in `…switch_mlp.{fc1,fc2}` (come `mlx-lm`),
  `conv1d` di Mamba trasposto, `A_log` ed `e_score_correction_bias` lasciati in float32.
* Vengono quantizzati esattamente i layer che quantizzerebbe `mlx_lm.convert`. Per la MTP:
  tutti i `.weight` ≥2D tranne norme, router (`gate.weight`), `conv1d`.
* **Modelli VL** (es. *3.5 Super VL*): il prefisso del language model (es. `language_model.`)
  è rilevato automaticamente da `backbone.embeddings.weight` e l'encoder visivo viene escluso
  (`--lm-prefix` per forzarlo). Il config testuale è preso da `text_config`/`llm_config`.
* Lavora tensore per tensore con file mappati in memoria: la RAM usata è circa quella del
  tensore più grande (esperti impilati di un layer), non del modello.

## Requisiti di risorse (120B-A12B)

* Disco: il checkpoint NVFP4 (~75 GB) più l'output MLX 4-bit (~65 GB).
* Per **eseguire** il modello 4-bit serve un Mac con almeno ~96–128 GB di memoria unificata.

## Note e limiti

* **Doppia quantizzazione**: NVFP4 → MLX affine 4-bit aggiunge un secondo errore. Se la qualità
  conta, prova `--bits 8` (o `--mtp-bits 8`: NVIDIA addestra le MTP in BF16 e sono piccole).
* **I nomi dei tensori MTP non sono stati verificati sul checkpoint reale**: il default
  `--mtp-pattern` prende tutto ciò che contiene `mtp`/`nextn` come componente del nome. Lancia
  sempre prima `nvmtp inspect` e, se serve, adatta `--mtp-pattern`.
* `mlx-lm` oggi **non implementa** l'inferenza MTP/speculative decoding per `nemotron_h`:
  `mtp.safetensors` serve per un'implementazione custom (o per una futura). I nomi sono quelli
  del checkpoint, con gli esperti impilati in `switch_mlp` come nel backbone.

## Test

```bash
pip install -e '.[test]'
pytest -q
```

I test generano un Nemotron-H minuscolo in vero formato NVFP4 ModelOpt (anche con FP8, shard
multipli, prefisso VL e teste MTP), lo convertono, lo ricaricano con `mlx_lm` e confrontano i
logit con il riferimento dequantizzato (errore relativo ~0,2% a 16 bit, ~2% a 8 bit).
Su Linux si usa `pip install 'mlx[cpu]'`.
