# Evals

Offline checks that run on every pull request, in the `evals` job of [`.github/workflows/ci.yml`](.github/workflows/ci.yml). They make **no API calls and need no keys**. Each one uses real `gemini-embedding-2` vectors saved in the repo, and the gateway's own cache code. If a check fails, the job fails.

```bash
python -m evals.run                    # the table below; exit code 1 if any check fails
python -m evals.run --threshold 0.88   # try another threshold (default: the one in render.yaml)
```

They answer one question: **would a change to the cache, the guard, the threshold or the embedder start serving wrong cached answers, or stop serving right ones?** They do not measure answer quality, cost or latency. Those come from the benchmark replay (`bench/report.py`) on real models.

## Checks

The threshold and embedding model are read from [`render.yaml`](render.yaml), the deployed config, not from a setting of the eval. Each lookup goes through `semantic_view` → `ResponseCache.get_semantic`, the same path the gateway uses: top 3 candidates, the threshold, then the entity/number guard. Only the vector store (in memory instead of Qdrant) and the embedder (a lookup in the saved file instead of a call) are swapped.

| Check | Fails when | Current result (Dec 22, 2026) | Same check, guard off |
|---|---|---|---|
| Saved vectors are from the deployed embedder | `EMBEDDING_MODEL` in render.yaml ≠ the model the vectors came from | gemini-embedding-2 | – |
| Held-out conversions: false-hit rate | any wrong hit | **0% (0 of 34 semantic hits)** | 24 of 53 wrong |
| Hard negatives: served | any hard negative served, in either direction | **0 of 127 lookups** | 26 of 127 served |
| Paraphrase pairs: hit rate | below 60% | **63.0% (46 of 73)** | 46 of 73 |

Results at threshold 0.92, guard on. The "guard off" column is printed as information, not gated. It shows the guard is what keeps the first two checks at zero; the embeddings alone don't. The paraphrase misses are all below the threshold; the guard blocks none of them.

**Why the paraphrase floor is 60%.** The data is fixed, so the result can only change when the code or config changes. One pair is 1.4 points, so 60% allows losing two of the 46 hits. That leaves room for a small, deliberate tightening of the guard. A threshold rise or a guard bug that blocks real paraphrases fails the check. If you change the cache on purpose and the rate moves, update `PARAPHRASE_FLOOR` in [`evals/run.py`](evals/run.py) and this table in the same PR, and say why.

Tests in [`tests/test_evals.py`](tests/test_evals.py) show the checks can fail. With the guard off, the false-hit and hard-negative checks fail. At threshold 0.99 the paraphrase check fails, and the embedder check fails if render.yaml names another embedding model.

## Datasets

All three come from files already in the repo. [`evals/build_data.py`](evals/build_data.py) puts them together and takes each vector from the embeddings that `bench/sweep_threshold.py` saved in `bench/results/embeddings.jsonl` (gitignored, about 50 MB, 3,072 float32 numbers per prompt). It makes no calls; a prompt with no saved vector stops it.

| File | What |
|---|---|
| `evals/data/cases.json` | the prompts of each set, with their meaning-group |
| `evals/data/embeddings.npz` | 303 distinct prompts × 3,072 dims, **float16**, 1.7 MB |

float16 changes any cosine similarity between these prompts by at most 0.00005 (measured by the build script over all pairs). Every result above is the same with the float32 vectors, checked at thresholds 0.88 and 0.92.

**Held-out conversions: 96 prompts, 24 meanings.** `bench/conversion_holdout.jsonl`: unit conversions between km↔miles, kg↔lb, °C↔°F and cm↔inches. 16 meanings convert a specific number and 8 ask for the formula, each in both directions, with about 4 wordings per meaning. None of these meanings is in the benchmark workload. They are walked in order like a live cache: a miss is stored, a hit is checked against the stored prompt's meaning. A hit from another meaning, such as "5 miles in km" answered with the cached answer to "5 km in miles", is a false hit.

**Hard negatives: 56 prompts against 71 counterparts.** Every distinct `hard_negative` prompt in `bench/workload.jsonl` (largest city vs capital, reversed conversions, other numbers), against every wording of the meaning it is meant to be confused with. Each direction is checked: all counterparts stored, each hard negative asked, then the reverse. The two sides always mean different things, so any hit is wrong.

**Paraphrase pairs: 73.** One random pair of different wordings from each of the 73 workload groups that have more than one wording (seed 0): 25 fact, 18 explain, 17 hard-negative groups, 8 code, 5 convert. One wording is stored and the other asked. A hit is right only if it serves the stored wording. One pair per group keeps the big groups from dominating.

To rebuild after changing the workload, the held-out file or the embedder (first run the sweep with the new embedder so the vectors exist):

```bash
python -m bench.sweep_threshold
python -m evals.build_data
python -m evals.run
```

## Known limitations

- **Synthetic workload.** The hard negatives and paraphrases come from templates in `bench/build_workload.py`, not from real users. Real traffic has typos, longer prompts, mixed topics and confusions no template covers. These checks catch regressions on known cases. They do not show that the cache is safe in production.
- **The held-out prompts were written by the same author as the guard.** Claude wrote them in the same session as the unit-direction check, just before writing the check, and only for the four unit pairs the guard knows. "Held out" means not used to pick the threshold. It does not mean independent. A conversion between other units (litres↔gallons) or a phrasing outside the guard's patterns is not tested.
- **The threshold was chosen on the same workload** that the hard negatives and paraphrases come from, so those two checks are not an unbiased estimate either. Only the held-out set was not used to choose 0.92.
- **Small samples.** 34 held-out hits and 127 hard-negative lookups with zero errors still leave a real error rate of up to a few percent quite possible. 73 paraphrase pairs measure the hit rate only to within several points.
- **Frozen vectors.** If Google updates `gemini-embedding-2` behind the same name, live similarities change and these checks won't notice. The embedder check only compares names.
- **Cache only.** Nothing here checks that a served answer is correct, only that it was stored for a prompt with the same meaning.
- **Router labels (coming next).** The router check will use oracle labels where the judge is `gpt-oss-120b`, the same model as the large tier. It may prefer its own answers. To limit this, the judge is blinded and the answer order is random. Prompts with a known answer are labelled by checking the answer, with no judge. The judge's agreement with those labels is reported (`scripts/review_labels.py`).

## Planned

- **Router accuracy**, after the router is trained on oracle labels: accuracy and large-model recall on a held-out split of `data/router_oracle.csv`, with a floor, in the same job. Not before: the template-generated `data/router_seed.csv` scores about 100%, and that number means nothing.
