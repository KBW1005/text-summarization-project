# Evaluation Report: Automatic Summarisation for News and Policy Briefs

## 1. Why this project

Editors at the content team spend hours turning long articles into short briefs. This project asks a practical question: can an automatic summariser be trusted enough to give editors a useful first draft? I compared a simple extractive baseline with three pre-trained abstractive models, measured how closely their output matches human summaries, checked the output for invented facts, and measured how long each one takes.

## 2. The data

I used the CNN/DailyMail dataset (version 3.0.0), which pairs news articles with human-written highlights. I started from the test split, cleaned each article, and kept only articles with more than 100 words after cleaning.

Cleaning removed short lines (under six words), lines containing common boilerplate phrases such as "subscribe" or "read more", and repeated paragraphs. Captions are only caught when they use one of those keywords, so some captions probably remain.

From the cleaned articles I took 25 from each of four length groups, giving 100 articles that range from short to long. Twenty went to a validation set, which I used for tuning, and the other 80 became the test set. Some articles are long enough to exceed the model's input limit, which is why the chunking step matters.

The reference summaries are the highlights that come with the dataset. They were written by journalists for another purpose, not for this project, so they are a reasonable but imperfect yardstick.

**A limitation to be clear about:** every article is news. The brief mentions public policy, and I did not include any policy documents. Results on policy material may be different.

## 3. The methods

**Lead-3** takes the first three sentences of an article. It is the simplest possible baseline, and in news writing it is often surprisingly strong.

**TextRank** is an extractive method. It scores each sentence by how similar it is to the others, using TF-IDF and PageRank, and keeps the three highest-scoring sentences in their original order.

**DistilBART, BART-large and Pegasus** are pre-trained abstractive models from Hugging Face. They write new sentences rather than copying them. Because they have an input limit, long articles are split into overlapping chunks. Each chunk is summarised, the summaries are joined, and the joined text is summarised once more.

## 4. Tuning

I tuned the chunking and generation settings on the 20-article validation set. I searched beam size (2 and 4), maximum summary length (60 and 90 tokens), and chunk overlap (0 and 64 tokens), which gives eight combinations. Tuning was run on DistilBART, and the scores are ROUGE-L on the validation set.

| Beam | Max length | Overlap | Validation ROUGE-L |
|---|---|---|---|
| **2** | **90** | **64** | **0.2494** |
| 2 | 90 | 0 | 0.2475 |
| 2 | 60 | 0 | 0.2463 |
| 2 | 60 | 64 | 0.2366 |
| 4 | 90 | 0 | 0.2329 |
| 4 | 90 | 64 | 0.2315 |
| 4 | 60 | 64 | 0.2132 |
| 4 | 60 | 0 | 0.2081 |

Beam size 2 scored higher than beam size 4 in every pair of settings. Longer summaries (90 tokens) helped in most cases, and overlap made little difference. The selected settings were beam 2, maximum length 90, and overlap 64.

The same settings were then applied to all three abstractive models. BART and Pegasus may perform better with their own best settings, and I did not have time to tune them separately.

## 5. Results

All scores are on the 80-article test set. ROUGE values are F-measures between 0 and 1. The ROUGE-L column uses the sentence-level version (`rougeL`).

| Method | ROUGE-1 | ROUGE-2 | ROUGE-L | Automatic flag rate |
|---|---|---|---|---|
| BART-large | 0.4411 | 0.2213 | **0.3236** | 2.5% |
| DistilBART | 0.4417 | 0.2121 | 0.3136 | 13.8% |
| Pegasus | 0.4263 | 0.2048 | 0.3067 | 8.7% |
| Lead-3 (baseline) | 0.3994 | 0.1753 | 0.2582 | 0.0% |
| TextRank | 0.3130 | 0.1169 | 0.2000 | 0.0% |

The automatic flag rate is a rough check. It marks any summary that contains a number or a capitalised name not found in the source article. It catches some invented facts, but it also flags correct paraphrases and misses many subtle errors, so I used it only as a first filter.

BART-large was the strongest model on ROUGE-L. DistilBART scored slightly higher on ROUGE-1 but lower on ROUGE-2 and ROUGE-L. Pegasus came third among the abstractive models. Lead-3 and TextRank scored well below the abstractive models, and TextRank was the weakest method overall. On this news data, simply taking the first sentences beats a generic sentence-ranking method.

These scores are high partly because BART-large-CNN and DistilBART-CNN were fine-tuned on CNN/DailyMail training data, and my test articles come from the same source and style. Scores on policy documents are likely to be lower.

### Human rating

I rated 15 summaries from the BART output, chosen at random from the test set. I scored each one from 1 to 5 for three things:

- **Faithfulness:** whether the summary stays true to the article. Average 4.93.
- **Coverage:** whether it includes the article's main points. Average 2.87.
- **Fluency:** whether it reads naturally. Average 3.33.

I also marked any summary that contained a fact not found in the article. None did, so 0 of 15 were flagged. This is a small sample, so it is evidence of low hallucination, not proof of none.

The picture from these scores is that BART rarely invents things, but it often leaves out important points, and its sentences are sometimes awkward. For an editor, the output is safe to start from but not complete enough to publish without checking.

**Limitations of the rating:** I was the only rater, so the scores reflect one person's judgment. I rated only 15 summaries. A second rater and a larger sample would make these numbers more reliable.

### Speed

Latency was measured on two setups, using 20 test articles after three warm-up runs.

- **Colab CPU:** BART-large had a 95th-percentile time of 27.09 seconds per article, well above the 10-second target.
- **Colab T4 GPU:** the 95th-percentile time was 2.32 seconds, with a mean of 1.38 seconds and a range of 0.49 to 2.37 seconds. This is below the 10-second target.

The GPU figures should be read with one caveat. The memory reading from the same run was 0.0 MB, which is not a reliable value, so I have not reported peak memory. Memory use was therefore not measured reliably in this project and should be treated as an open item.

## 6. Success check

| Target | Result | Status |
|---|---|---|
| Best model beats lead-3 on ROUGE-L by at least 0.01 | BART-large is 0.0654 ahead (0.3236 vs 0.2582) | Pass |
| Hallucinations under 10% of rated samples | 0 of 15 (0%) | Pass, with one rater |
| Summary returned within 10 seconds | GPU: 2.32 s at the 95th percentile. CPU: 27.09 s | Pass on GPU, fail on CPU |

## 7. Caching and memory

Caching was not added to the final version. Repeated requests for the same article are recomputed each time. A simple cache keyed on a hash of the article text would remove that cost, and it is the first improvement I would make.

Memory per article was not measured reliably. This is listed under next steps.

## 8. Running on CPU only

A CPU-only deployment is the realistic option for a team without a GPU budget. Based on the measurements above:

- **BART-large on CPU** gives the best ROUGE-L, but takes about 27 seconds per article at the 95th percentile. It is too slow for interactive use, though it could run as an overnight batch job.
- **DistilBART on CPU** is faster and smaller, with ROUGE-L about 0.01 below BART. Its automatic flag rate is higher, so editors would need to check its output more carefully. I did not measure its CPU timing, so this is an estimate, not a result.
- **Lead-3 and TextRank** need almost no compute and run instantly, but their summaries are lower quality. Lead-3 is the better of the two here.

## 9. Recommendation

For the content team, I would recommend **BART-large on a GPU**, if the team can access one. It gives the highest ROUGE-L, the fewest flagged facts, and meets the 10-second target in the GPU timing run. If the tool must run on a standard CPU, I would use **DistilBART** for interactive use, with a human check of every summary, or **Lead-3** as a fallback when speed matters more than quality.

In either case, the tool should be treated as a drafting aid. The summaries are faithful but often incomplete, so an editor should always read the source, check the key points, and add anything the model left out.

## 10. Known limitations

- **Data:** all articles are CNN/DailyMail news. Policy documents may have different structure and terminology, so results may not transfer.
- **Model bias:** the BART and DistilBART CNN models were trained on the same kind of data they were tested on, which likely inflates their scores.
- **References:** the reference summaries were written for the dataset, not for this project.
- **Tuning:** settings were tuned on 20 articles, using DistilBART only.
- **Human evaluation:** one rater, 15 samples.
- **Hallucination check:** partly automatic, so it can miss subtle errors and flag correct paraphrases.
- **Cleaning:** captions are only removed when they match keywords.
- **Hardware:** latency was measured on a Colab CPU and a Colab T4 GPU. Results will differ on other machines.
- **Memory:** not measured reliably.
- **Deployment:** the Streamlit demo may be too large for free hosting to run BART or Pegasus reliably.

## 11. Next steps

- Measure peak memory per article on the GPU, using `torch.cuda.max_memory_allocated()` after a model run.
- Add a cache and measure its effect on repeat requests.
- Measure DistilBART on CPU to replace the estimate in section 8.
- Add 10 to 20 public policy documents and repeat the evaluation.
- Get a second rater for the human ratings.
- Tune BART and Pegasus separately.
