# Beyond the Token Tax

A paired evaluation of Qwen2.5-3B-Instruct on English, Urdu script, and Roman Urdu reading comprehension. On 300 aligned Belebele questions, accuracy was 90% in English, 52% in Urdu script, and 38% in Roman Urdu. Padding English prompts to approximately the Urdu token count left English accuracy at 88.67%. The length control suggests that sequence length alone is insufficient to explain the gap.

The [evaluation notebook](evaluation.ipynb) contains the code, original executed tables, and 13 embedded plots. The study used the pretrained checkpoint throughout.

## Evaluation design

The notebook loads the Belebele test split for English (`eng_Latn`), Urdu script (`urd_Arab`), and Roman Urdu (`urd_Latn`). It aligns records by `(link, question_number)`, finds 900 shared questions with no gold-option mismatches, and samples 300 with seed 42. The component-swap and translation analyses use the same seeded 150-question subset.

The model receives a passage, a question, and four numbered options. A fixed system prompt requests one digit, and the model uses greedy decoding with up to eight new tokens for the answer. The notebook also scores the four numeric option tokens from the first decoding step.

- **Length control.** Prepend neutral text to English prompts to approximate each paired Urdu-script prompt's token count.
- **Fragmentation.** Measure content tokens across the passage, question, and choices. Test associations with paired accuracy and fit a logistic regression among English-correct items, adjusting for English content length.
- **Component swaps.** Independently vary the language of the passage, question, and options between English and Urdu script. Use passage-clustered bootstrap intervals for factorial effects.
- **Translation pivot.** Use the same model to translate Urdu-script inputs into structured English before answering. Compare paired accuracy and an approximate token-use measure with direct Urdu answering.
- **Confidence.** Apply a softmax over the first-step generation scores for the four option tokens. Compare the highest option score with correctness using 10-bin expected calibration error (ECE) and high-confidence error rates.

## Results

### Accuracy and prompt length

| Prompt condition | Questions | Accuracy | Mean prompt tokens | 95% Wilson interval |
|---|---:|---:|---:|---:|
| English | 300 | 90.00% | 221.39 | 86.08–92.91% |
| Urdu script | 300 | 52.00% | 522.12 | 46.36–57.59% |
| Roman Urdu | 300 | 38.00% | 381.17 | 32.69–43.61% |
| Padded English | 300 | 88.67% | 521.66 | 84.58–91.78% |

The English–Urdu-script gap was 38.00 percentage points (paired question-level bootstrap 95% CI 31.67–44.33 pp, exact McNemar p = 1.14 × 10⁻²⁴). Both conditions answered 143 questions correctly, English alone answered 127 correctly, Urdu script alone answered 13 correctly, and both missed 17. The mean absolute padding mismatch was 0.46 tokens. Roman Urdu used fewer tokens than Urdu script and had lower accuracy.

### Token fragmentation

Mean content-token counts were 138.88 in English, 437.48 in Urdu script, and 298.85 in Roman Urdu. The reported mean per-item ratios relative to English were 3.148× for Urdu script and 2.151× for Roman Urdu. Fragmentation had a modest association with the English-over-Urdu correctness advantage (Spearman ρ = 0.1823, p = 0.00152). Among the 270 English-correct items, the standardized log-fragmentation coefficient for Urdu failure was 0.4172 after adjustment for English length (p ≈ 0.002). These estimates describe associations within this sample.

### Passage, question, and option language

Each configuration lists the languages of the passage, question, and options in that order. `E` denotes English and `U` denotes Urdu script.

| Configuration | Accuracy | Configuration | Accuracy |
|---|---:|---|---:|
| `EEE` | 90.67% | `UEE` | 62.67% |
| `EEU` | 64.67% | `UEU` | 60.67% |
| `EUE` | 74.67% | `UUE` | 50.67% |
| `EUU` | 53.33% | `UUU` | 55.33% |

| Component switched to Urdu script | Mean accuracy effect | Passage-clustered bootstrap 95% CI |
|---|---:|---:|
| Passage | −13.50 pp | −19.35 to −7.48 pp |
| Question | −11.17 pp | −15.89 to −6.73 pp |
| Options | −11.17 pp | −16.16 to −6.04 pp |

The passage × options interaction was +25.00 pp (95% CI 15.99–33.78 pp), indicating that the effect of switching one component depended on the language of the other.

### English-pivot translation

| Measurement (150 questions) | Direct Urdu | Urdu → English → answer |
|---|---:|---:|
| Accuracy | 55.33% | 58.67% |
| Mean input or pipeline token-use proxy | 515.6 | 995.6 |

The pivot recovered 27 wrong answers and introduced 22 new errors. The net change was +3.33 pp (passage-clustered bootstrap 95% CI −5.92 to +12.50 pp, exact McNemar p = 0.568). The interval includes both a loss and a gain. The translation passed structural checks on 96% of attempts. The evaluation counted failed translations as incorrect answers. Semantic fidelity was unverified.

### Restricted option confidence

| Condition | Accuracy | Mean option confidence | 10-bin ECE |
|---|---:|---:|---:|
| English | 90.00% | 99.14% | 0.092 |
| Urdu script | 52.00% | 93.80% | 0.418 |
| Roman Urdu | 38.00% | 92.41% | 0.544 |
| Padded English | 88.67% | 98.79% | 0.101 |

Incorrect predictions with option confidence of at least 80% accounted for 39.67% of all Urdu-script items and 50.67% of all Roman Urdu items. Of the 127 English-correct, Urdu-script-wrong items, 107 Urdu predictions met that threshold. The forced-choice and generated answers agreed on every evaluated item. The score is normalized within options 1–4, so its calibration results apply to this scoring protocol.

## Read or rerun the notebook

Open [`evaluation.ipynb`](evaluation.ipynb) to review the embedded outputs without model inference. The bucket supplied the executed notebook, README, and dependency list. Per-question CSV files, JSONL checkpoints, and standalone figures are generated during execution.

For local execution with Python 3.11 and [uv](https://docs.astral.sh/uv/), run these commands from the repository root.

```bash
uv venv --python 3.11 --seed
uv pip install -r requirements.txt jupyterlab
.venv/bin/jupyter lab
```

Select the environment's Python kernel and execute the notebook from the top. The first cell uses `%pip` to support hosted notebooks. A Colab CUDA runtime with a T4 GPU was used for the saved run. For local CUDA, use a PyTorch build compatible with the host GPU and driver. The notebook selects float32 when CUDA is unavailable and leaves device placement to Transformers via `device_map="auto"`. Full inference on CPU or Apple Silicon was unverified during repository preparation.

Run from a clean working directory or move aside stale JSONL checkpoints before changing the sample, upstream revisions, or environment. The baseline resume check validates numeric IDs and does not establish that the underlying dataset or model revision matches. Python packages and Hugging Face revisions are unpinned, so exact reproduction of the saved outputs depends on the original environment and upstream state.

## Scope and follow-up

The results cover one model, three Belebele configurations, and one prompting protocol. Shared question IDs and gold labels establish alignment, while translation naturalness, spelling variation, and equivalent difficulty remain open questions. The padding and regression analyses leave the causes of the gap unresolved. Question-level baseline intervals and passage-clustered diagnostic intervals reflect different resampling units.

A follow-up could compare the frozen checkpoint, standard multilingual LoRA, and consistency-aware LoRA on human-reviewed, answer-preserving variants. A passage-level holdout would support comparisons of accuracy, paired flips, and calibration across scripts. This intervention remains proposed work.

## Model and benchmark

- [Qwen2.5-3B-Instruct](https://huggingface.co/Qwen/Qwen2.5-3B-Instruct) is loaded from Hugging Face. Model weights are fetched at runtime.
- Belebele supplies the aligned reading-comprehension items. The notebook loads the benchmark directly from Hugging Face. [Dataset](https://huggingface.co/datasets/facebook/belebele) · [Bandarkar et al., ACL 2024](https://aclanthology.org/2024.acl-long.44/)
