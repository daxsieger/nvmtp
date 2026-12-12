# nvmtp

Tool per i modelli **NVIDIA Nemotron Super** (architettura ibrida Mamba/Transformer/MoE
`nemotron_h`) distribuiti in **NVFP4** (NVIDIA ModelOpt), sia testuali (Nemotron 3 Super) sia
**multimodali** (Nemotron 3.5 Super VL, `nemotron_h_omni`):

1. **converte il modello in MLX 4-bit** (affine, group size 64) per Apple Silicon:
   * modello VL → formato **mlx-vlm** completo (language model + encoder visivo RADIO + proiettore,
     `config.json` multimodale con `vision_config`), riconosciuto come VLM da oMLX/mlx-vlm;
   * modello testuale → formato **mlx-lm**;
2. **estrae le teste MTP** (Multi-Token Prediction) come **drafter `nemotron_h_mtp`** di mlx-vlm,
   in una cartella separata, da usare per lo speculative decoding.

`mlx-lm`/`mlx-vlm` scartano i pesi `mtp.*` dal modello principale, e la ri-quantizzazione da
NVFP4 ad affine 4-bit richiede di dequantizzare: `nvmtp` lo fa tensore per tensore.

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

Dipendenze: `numpy`, `mlx`, `mlx-lm`, `mlx-vlm` (≥ 0.8.4), `huggingface_hub`, `transformers`,
`sentencepiece`, `tiktoken`, `protobuf` (per ricostruire il tokenizer). **Non serve torch**: i safetensors
(BF16, FP8 E4M3, FP4 E2M1 impacchettato) sono decodificati in numpy.

## Uso

### 1. Ispeziona il checkpoint (consigliato prima di tutto)

```bash
./nvmtp.sh inspect nvidia/NVIDIA-Nemotron-3-Super-120B-A12B-NVFP4
```

Mostra formato di quantizzazione, chiavi MTP del config (`num_nextn_predict_layers`, `mtp_*`…)
e l'elenco dei tensori MTP con formato (`nvfp4`/`fp8`/`bf16`) e forma. Con un repo HF scarica
**solo i metadati e gli shard che contengono la MTP**. `--list-all` elenca tutti i tensori.

### 2. Converti tutto il modello in MLX 4-bit

```bash
./nvmtp.sh convert nvidia/NVIDIA-Nemotron-3.5-Super-VL-120B-A12B-NVFP4 -o ./super-vl-mlx-4bit
```

Per un modello VL produce il formato **mlx-vlm** completo (`config.json` con `model_type`
`nemotron_h_omni` e `vision_config`, encoder visivo, proiettore, processor). Per un modello
testuale (o con `--text-only`) il formato **mlx-lm** (`model_type: nemotron_h`).

Le teste MTP (`--mtp-mode`):

| modalità | dove finiscono | per chi |
|---|---|---|
| `embed` (default) | dentro i `model*.safetensors`, come `mtp.layers.*` (VL: `language_model.mtp.layers.*`), esperti già impilati in `switch_mlp` | **oMLX Lightning MTP** |
| `drafter` | cartella separata `<output>-mtp`, `model_type: nemotron_h_mtp` | speculative decoding di **mlx-vlm** |
| `none` | da nessuna parte | — |

Altre opzioni: `--bits 4|8|16`, `--mtp-bits 4|8|16` (default: come `--bits`), `--group-size`,
`--text-only`, `--mtp-output DIR`, `--shard-size-gb`. Se riconverti in una cartella esistente,
`nvmtp` elimina prima i pesi della conversione precedente. Alla fine istanzia il modello
mlx-vlm/mlx-lm (lazy) e la testa MTP e verifica che i nomi prodotti coincidano con quelli attesi.

### oMLX: visione **oppure** Lightning MTP

Nel codice attuale di oMLX la Lightning MTP per Nemotron-H è un patch del motore **mlx-lm**
(testuale), e la "VLM MTP" con drafter esterni accetta solo drafter Gemma 4 / Qwen 3.5.
Quindi, oggi, con oMLX:

* **visione** → converti normalmente: oMLX lo riconosce come VLM; le MTP sono incorporate ma
  oMLX non le usa in modalità VLM;
* **Lightning MTP** → converti con `--text-only`: modello testuale `nemotron_h` con le MTP
  incorporate, niente immagini:

```bash
./nvmtp.sh convert nvidia/NVIDIA-Nemotron-3.5-Super-VL-120B-A12B-NVFP4 --text-only -o ./super-mlx-4bit-mtp
```

Poi in oMLX: impostazioni del modello → attiva **Lightning MTP**. Le teste MTP sono addestrate
da NVIDIA in BF16: se l'accettazione delle bozze è bassa prova `--mtp-bits 8`.

Uso diretto con mlx-vlm:

```bash
mlx_vlm.generate --model ./super-vl-mlx-4bit --image foto.jpg --prompt "Descrivi l'immagine"
```

### Tokenizer

Alla fine di `convert`, `nvmtp` verifica che il tokenizer della cartella si carichi come lo carica
oMLX/mlx-lm (`AutoTokenizer.from_pretrained`, tokenizer "fast" con `tokenizer.json`). Se non è
così lo ricostruisce dal modello sorgente (anche da una sottocartella) e lo salva come
`tokenizer.json`. Per riparare una cartella già convertita, senza riconvertire i pesi:

```bash
./nvmtp.sh fix-tokenizer nvidia/NVIDIA-Nemotron-3.5-Super-VL-120B-A12B-NVFP4 -o ./super-mlx-4bit-mtp
```

Se la copia locale del modello non contiene il tokenizer (succede con alcune cartelle scaricate
da altre app, es. `~/.omlx/Models/<org>/<nome>` con il solo `chat_template.jinja`), `nvmtp`
prova a scaricare **solo i file del tokenizer** dal repo HF `<org>/<nome>`; altrimenti indica la
fonte con `--tokenizer-from <repo HF o cartella>` (anche in `convert`). Un tokenizer con più token
del `vocab_size` del modello viene rifiutato.

`inspect` mostra anche i file del tokenizer presenti nel checkpoint sorgente.

### 3. Estrai solo le teste MTP

```bash
./nvmtp.sh extract-mtp nvidia/NVIDIA-Nemotron-3.5-Super-VL-120B-A12B-NVFP4 -o ./super-vl-mtp
```

Scarica solo gli shard che contengono la MTP e scrive il drafter `nemotron_h_mtp`
(come `mlx_vlm.split_mtp`). Opzioni: `--bits 4|8|16`, `--group-size`, `--mtp-pattern`.

## Cosa fa la conversione

* **NVFP4** (`weight` uint8 + `weight_scale` E4M3 per blocchi da 16 + `weight_scale_2` fp32):
  `w = e2m1(q) · weight_scale · weight_scale_2`. La decodifica è verificata nei test bit-per-bit
  contro il modo `nvfp4` nativo di MLX.
* **FP8** (per-tensore, per-canale o a blocchi) e **BF16/F32** gestiti.
* `input_scale`, `k_scale`, `v_scale`, `*_amax` vengono scartati.
* Esperti MoE `…experts.N.{up,down}_proj` impilati in `…switch_mlp.{fc1,fc2}` (come `mlx-lm`),
  `conv1d` di Mamba trasposto, `A_log` ed `e_score_correction_bias` lasciati in float32.
* Vengono quantizzati esattamente i layer che quantizzerebbero `mlx_vlm.convert` /
  `mlx_lm.convert`: l'encoder visivo resta in bf16, il proiettore `mlp1` e il language model
  vengono quantizzati; nel drafter MTP il router (`mixer.gate`) resta in precisione piena.
* **Modelli VL**: i pesi non testuali passano dagli stessi `sanitize` che usa `mlx-vlm` al
  caricamento (es. `mlp1.N` → `mlp1.layers.N`, scarto di `summary_idxs`); vengono copiati anche
  i file del processor (`preprocessor_config.json`, ecc.). Il prefisso del language model
  (`language_model.`) è rilevato da `backbone.embeddings.weight` (`--lm-prefix` per forzarlo).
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
* Il formato `embed` segue la testa MTP del patch Nemotron-H di oMLX (`mtp.layers.0`: fusione
  `eh_proj`/`enorm`/`hnorm` + attention, `mtp.layers.1`: MoE + `final_layernorm`); il formato
  `drafter` segue `nemotron_h_mtp` di **mlx-vlm ≥ 0.8.4**. Entrambi sono verificati nei test
  con caricamento strict, ma non su oMLX reale: il comportamento può cambiare con le versioni.

## Test

```bash
pip install -e '.[test]'
pytest -q
```

I test generano Nemotron-H minuscoli in vero formato NVFP4 ModelOpt (anche con FP8 e shard
multipli): uno testuale e uno `nemotron_h_omni` con encoder RADIO, proiettore e teste MTP.
Li convertono, li ricaricano con `mlx_lm`/`mlx_vlm` (caricamento strict), caricano il drafter
MTP con `mlx_vlm` e confrontano i logit con il riferimento dequantizzato (errore relativo
~0,2% a 16 bit, ~2% a 8 bit).
Su Linux si usa `pip install 'mlx[cpu]'`.
