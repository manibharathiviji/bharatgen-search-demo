# Results of the recorded run

30 December 2026, 5:13 AM IST. Google Colab, free runtime, `Tesla T4`. Notebook `param2_test_40_questions.ipynb`, run once from top to bottom.
Model `bharatgenai/Param2-Embedding-1.4B`, commit `96ba7c9b464f438c46392ec3b8e7c2610d0a18f9`, float32, torch 2.14.1+cu130, transformers 5.24.1.
One run. No second run to get a better number.

## What the notebook printed

```
40 questions = 8 questions x 5 languages (en, hi, ml, ta, te)

=== Passages of 900 characters (overlap 150): 9 passages, indexed in 2.8 s ===
Page found first (expected page in brackets):
  question            en    hi    ml    ta    te
  last_date [4]        4     4     4     4     4
  eligibility [2]      2     2     2     2     2
  documents [5]        5     5     5     5     5
  amount [6]           6     6     6     6     6
  helpdesk [7]         7     7     7     7     7
  how_to_apply [3]     3     3     3     3     3
  selection_list [8]   8     8     8     8     8
  purpose [1]          1     1     1     1     1
RIGHT PAGE FIRST: 40 of 40   by language: {'en': '8/8', 'hi': '8/8', 'ml': '8/8', 'ta': '8/8', 'te': '8/8'}
Time for all 40 questions, 3 runs: [0.684, 0.656, 0.654] s (the first includes warm-up)

Fee question: "Is there an application fee?" (the answer is on page 6)
  #1 page 2  score 0.552   Section 4. Eligibility
  #2 page 3  score 0.551   Section 5. How to apply online
  #3 page 4  score 0.537   Section 6. Important dates
  -> WRONG page first (page 2)

=== Passages of 300 characters (overlap 60): 27 passages, indexed in 1.6 s ===
  (same table, except) documents [5]   5   5   3x   5   3x
RIGHT PAGE FIRST: 38 of 40   by language: {'en': '8/8', 'hi': '8/8', 'ml': '7/8', 'ta': '8/8', 'te': '7/8'}
Time for all 40 questions, 3 runs: [0.667, 0.664, 0.66] s (the first includes warm-up)
Misses: documents / Telugu: page 3 instead of 5; documents / Malayalam: page 3 instead of 5

Fee question: "Is there an application fee?" (the answer is on page 6)
  #1 page 4  score 0.585   Section 6. Important dates
  #2 page 3  score 0.575   Step 2: Log in and fill in your personal, academic and bank details ...
  #3 page 2  score 0.575   Section 4. Eligibility
  -> WRONG page first (page 4)
```

The last-date question in five languages: English page 4 (score 0.718), Tamil page 4 (0.687), Hindi page 4 (0.713), Telugu page 4 (0.710), Malayalam page 4 (0.693).

## The passage sizes (the notebook's last cell, run right after, once each)

| Passage size (overlap) | Passages | Right page first, of 40 | Fee question, first page | Top three pages |
|---|---|---|---|---|
| 900 (150), the recorded run | 9 | 40 | page 2, wrong | 2, 3, 4 |
| 300 (60), the planned fix | 27 | 38 | page 4, wrong | 4, 3, 2 |
| 200 (40) | 40 | 39 | page 4, wrong | 4, 3, 2 |
| 150 (30) | 52 | 35 | page 3, wrong | 3, 4, 4 |
| 120 (20) | 64 | 34 | **page 6, right** | 6, 3, 4 |
| 80 (10), about one line each | 90 | **40** | **page 6, right** (score 0.650) | 6, 4, 5 |

Making passages "smaller" was not enough. The fee line ("There is no application fee.") only won when a passage was about one line long, and at that size all forty questions were right again. The sizes in between fixed nothing or broke other questions (mostly "which documents do I need", sent to the how-to-apply page). The time at the 80 size was not measured three times.

These four sizes were tried after seeing that the planned fix failed. The headline numbers (40 of 40, 0.65 s) are from the first run and were not re-run.

## What this does not show

- One fictional 8-page document and 40 questions. It is a demo, not a benchmark.
- The Hindi, Telugu and Malayalam questions were machine translated and not checked by a native speaker.
- Speed is for searching 9 passages on a T4. A large collection needs a vector database and its own measurements.
