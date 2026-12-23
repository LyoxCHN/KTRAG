# KTRAG

KTRAG is a knowledge-tracing-guided educational retrieval-augmented generation
toolkit for controlled experiments on mathematics tutoring hints.

## Quick start

Download XES3G5M independently from https://github.com/ai4ed/XES3G5M under its terms.
Required paths under `data/XES3G5M/`:

```
question_level/train_valid_sequences_quelevel.csv
question_level/test_quelevel.csv
metadata/questions.json
```

Python 3.10+ (3.11/3.12 recommended for ML dependency compatibility).

```bash
python -m pip install -r requirements.txt
```

For actual experiments:

```bash
cp .env.example .env.local
# Edit .env.local
set -a; source .env.local; set +a
bash scripts/real_pipeline.sh prepare
bash scripts/real_pipeline.sh train
bash scripts/real_pipeline.sh scenarios
bash scripts/real_pipeline.sh offline
bash scripts/real_pipeline.sh generate
bash scripts/real_pipeline.sh judge
bash scripts/real_pipeline.sh report
```

`offline` uses no chat LLM API, but a real pinned multilingual dense encoder
must be installed/downloaded.
