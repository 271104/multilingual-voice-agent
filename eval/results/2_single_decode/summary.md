# Evaluation results

| Metric | tiny | small |
|---|---|---|
| Clips | 36 | 36 |
| Language accuracy (constrained + Hinglish) | 69.4% | 63.9% |
| Language accuracy (raw Whisper, monolingual) | 75.0% | 95.8% |
| Command routing accuracy | 94.4% | 97.2% |
| Fact preservation | 56.2% | 62.5% |
| Self-correction accuracy | 0.0% | 20.0% |
| Clips where LLM dropped a fact (caught) | 0 | 0 |
| Clips where the LLM failed (should be 0) | 0 | 0 |
| Script consistency | 71.9% | 71.0% |
| STT latency p50 (ms) | 495.3 | 2587.8 |
| STT latency p95 (ms) | 1493.5 | 2965.9 |
| End-to-end p50 (ms) | 495.4 | 2588.0 |
| End-to-end p95 (ms) | 1493.7 | 2966.1 |

## WER by language

| | tiny | small |
|---|---|---|
| en | 9.8% | 4.5% |
| hi | – | 33.1% |
| hinglish | 71.5% | 50.1% |
| mr | – | 95.0% |

## CER by language

| | tiny | small |
|---|---|---|
| en | 5.2% | 2.7% |
| hi | – | 9.9% |
| hinglish | 32.8% | 19.9% |
| mr | – | 36.8% |

## Language accuracy by category

| | tiny | small |
|---|---|---|
| command | 66.7% | 50.0% |
| command_lookalike | 100.0% | 75.0% |
| english | 100.0% | 100.0% |
| hindi | 0.0% | 100.0% |
| hinglish | 100.0% | 0.0% |
| marathi | 20.0% | 80.0% |
| self_correction | 100.0% | 60.0% |

## Language confusion (true → predicted: count)

**tiny:** en→en: 13, en→hinglish: 1, hi→hinglish: 5, hinglish→en: 1, hinglish→hinglish: 11, mr→en: 1, mr→hinglish: 3, mr→mr: 1
**small:** en→en: 14, hi→hi: 5, hinglish→hi: 12, mr→hi: 1, mr→mr: 4
