# STAR-REST

Code for the paper **STAR-REST**: black-box REST API fuzzing with POMDP + parameterized-action MDP
(SA-PPO). This repository contains the method implementation, GCN pre-training pipeline, LLM value
dictionaries, and the OpenAPI specifications used in the evaluation.

## Repository layout

```
star_rest.py               main program: OAS parsing → dependency graph → GCN embedding →
                           SA-PPO agent (train / eval+fuzzing)
intensification_fuzzer.py  weighted-mutator fuzzer (13 mutator classes)
corrected_async_fuzzer.py  parameter-level async fuzzer
param_config.py            formatted value pools (url/email/phone/ip/datetime/uuid/...)
analyze.py                 training-curve plots from TensorBoard logs
apis.guru/                 GCN encoder pre-training (InfoNCE, apis.guru corpus)
llm_dictionaries/          LLM-generated preset values per subject (merged via --llm_dict)
oas/                       OpenAPI specs of the evaluation subjects
phpcov/                    Xdebug line-coverage pipeline for WordPress (paper: wp-includes/rest-api)
*.whl                      pre-built pyg wheels (cp38 + torch 2.2.2 CPU)
requirements.txt           pinned dependencies (Python 3.8)
```

## Environment

- Python **3.8** (venv recommended); CPU-only is sufficient.
- GloVe vectors are **not** included (164 MB, exceeds VCS limits). Download once and convert:

```bash
wget https://nlp.stanford.edu/data/glove.6B.zip && unzip glove.6B.zip glove.6B.50d.txt
python -c "from gensim.scripts.glove2word2vec import glove2word2vec; \
           glove2word2vec('glove.6B.50d.txt', 'glove.6B.50d.word2vec.txt')"
```

- Install: `pip install -r requirements.txt` then install the bundled pyg wheels with
  `pip install --no-deps *.whl` (order matters: torch first, wheels last; see requirements.txt pins).
- GCN encoder: pre-train with `apis.guru/train_api_encoder_v2.py` (corpus via `apis.guru/download.py`)
  or use the checkpoint from the artifact/anonymous supplement.

## Running

```bash
# online training + fuzzing (1h)
python star_rest.py --oas_file ./oas/ncs-openapi.json --max_time 3600 --llm_dict ./llm_dictionaries/ncs-llm.json

# eval-only fuzzing with a trained checkpoint
python star_rest.py --oas_file ./oas/blog-openapi.json --max_time 28800 \
    --model_path ./sappo_checkpoints/sappo_final.pt

# ablations
python star_rest.py ... --ab_type gnn    # MLP encoder instead of GCN
python star_rest.py ... --ab_type lstm   # remove temporal model
python star_rest.py ... --ab_type sappo  # remove parameter embeddings
```

Subjects: `oas/` covers the RESTGym benchmark APIs (blog, market, ncs, scs, features-service,
genome-nexus, project-tracking-system, person-controller, user-management, restcountries) plus
WordPress and GitLab specs used in the original submission. Subject containers, baseline tools
(DeepREST/RestTestGen/RESTler/ARAT-RL/MoREST/APIRL/AutoRestTest) and the mitm-based auth/coverage
harness follow the RESTGym image conventions (`hub.docker.com/u/restgym`, tag 1.0.0).

## Key implementation notes

- Nested request-body schemas are expanded to dotted leaf parameters (`address.city`, `items[].sku`)
  and re-assembled at request time; `$ref` cycles are guarded, depth limited to 4.
- Fault clustering follows the ARAT-RL stack-trace convention (JSON stackTrace / HTML title /
  java frames / error text), with timestamp & echoed-value normalization, keyed per operation.
- 4xx responses are attributed automatically: bean-validation messages are parsed, remaining
  cases trigger delta-style field ablation; Jackson reference-chain 500s (spec↔server drift)
  are attributed directly. Verdicts bias parameter-head sampling consistently in both the rollout
  and the PPO recomputation paths.
- Path parameters prefer values matched from previous responses; other parameters use a
  reuse-vs-generate gate with a positive prior (learnable).
