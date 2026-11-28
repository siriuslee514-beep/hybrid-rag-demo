# Data

This folder is intentionally empty. Put your own data here (it is git-ignored).

## Expected format

**`corpus.jsonl`**: one passage per line

```json
{"id": "osha-1926-501-b-1", "text": "Each employee on a walking/working surface ..."}
```

**`queries.jsonl`**: one question per line, `gold_ids` lists the passage id(s) that answer it

```json
{"qid": "q001", "question": "At what height must fall protection be provided?", "gold_ids": ["osha-1926-501-b-1"]}
```

If you only have raw documents, use `scripts/build_corpus.py` to split them into passages.
Check the license / terms of use of any source before redistributing it.
