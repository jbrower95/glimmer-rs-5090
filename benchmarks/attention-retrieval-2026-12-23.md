# Sliding attention regression · December 23, 2026

On an RTX 5090 serving Muse Glimmer 1.5 30B abliterated NVFP4, the
2,112-cell ring passed the two short controls and missed all ten long
prompts. Reserving 6,144 cells per sliding layer and slot retained all
references. Replaying archived responses through the scorer reproduced
2/12 before and 12/12 after. The live recheck below used the same
prompts, fixed seeds, 512-token output limit, low reasoning effort,
temperature 1, top_p 0.95 and top_k 64.

## Attention retrieval

| Input | Median prompt tokens | Exact | Median seconds |
|---|---:|---:|---:|
| 2.4k control | 2,422 | 2/2 | 0.36 |
| 9.4k notes | 9,462 | 6/6 | 0.80 |
| 22k telemetry | 22,302 | 2/2 | 1.63 |
| 63k telemetry | 63,041 | 2/2 | 5.12 |

**12/12 exact** on glimmer-15-30b. Each answer must return three references in order, null for the absent key and a normal stop.

The CUDA comparison also matched the non-wrapping reference on all
seven layouts with the larger ring. The retrieval score is a regression
signal for these inputs. Sampling, batching and prompt caching may affect
the outcomes on another run.
