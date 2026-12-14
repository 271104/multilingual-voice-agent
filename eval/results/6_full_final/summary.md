# Evaluation results

| Metric | small |
|---|---|
| Clips | 36 |
| Language accuracy (constrained + Hinglish) | 63.9% |
| Language accuracy (raw Whisper, monolingual) | 95.8% |
| Command routing accuracy | 97.2% |
| Fact preservation | 81.2% |
| Self-correction accuracy | 60.0% |
| Clips where LLM dropped a fact (caught) | 0 |
| Clips where LLM invented a number (caught) | 1 |
| Clips with a number nobody said in the final text | 1 |
| Clips where the LLM failed (should be 0) | 1 |
| Script consistency | 100.0% |
| STT latency p50 (ms) | 3912.3 |
| STT latency p95 (ms) | 5111.6 |
| End-to-end p50 (ms) | 4670.0 |
| End-to-end p95 (ms) | 6084.6 |

## WER by language

| | small |
|---|---|
| en | 4.5% |
| hi | 33.1% |
| hinglish | 52.2% |
| mr | 52.7% |

## CER by language

| | small |
|---|---|
| en | 2.7% |
| hi | 9.9% |
| hinglish | 26.9% |
| mr | 16.6% |

## Language accuracy by category

| | small |
|---|---|
| command | 50.0% |
| command_lookalike | 75.0% |
| english | 100.0% |
| hindi | 100.0% |
| hinglish | 0.0% |
| marathi | 80.0% |
| self_correction | 60.0% |

## Language confusion (true → predicted: count)

**small:** en→en: 14, hi→hi: 5, hinglish→hi: 12, mr→hi: 1, mr→mr: 4
