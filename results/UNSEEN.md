# Held-out destinations and phrasings

14 December 2026 · Apple M4 · 16 GB · local CPU inference · generated English speech

## Why this exists

The phonetic destination matcher and its thresholds were developed against the six destinations used by the StressBench corpus (Delhi, Mumbai, Goa, Chennai, Hyderabad, Pune). Those numbers cannot show whether the matcher generalises. This set uses the six other destinations in the booking vocabulary (Ahmedabad, Bengaluru, Jaipur, Kochi, Kolkata, Lucknow) and phrasings the recogniser never heard. Thresholds were frozen before the first run and no threshold has changed since.

Two sets exist:

- `heldout`: four phrasings, 24 utterances, generated first.
- `confirm`: three different phrasings, 18 utterances, generated after one structural repair and therefore the set to quote.

Each utterance is evaluated clean and with pink noise at 10 dB. Field accuracy means one transcript yielded the correct destination, weekday and seat count. Intervals are 95% percentile bootstraps over prompts, not over utterances.

Run: `uv run --no-sync python -m benchmarks.unseen --set heldout` and `--set confirm` · Rows in [unseen.json](unseen.json) and [unseen-confirm.json](unseen-confirm.json).

## Result

| Set | Audio | Fields correct | 95% CI | Lexicon matched | Matched wrong | Unmatched | WER |
|---|---|---:|---|---:|---:|---:|---:|
| heldout | clean | 18/24 | 0.58 to 0.92 | 18 | 0 | 6 | 0.161 |
| heldout | pink 10 dB | 17/24 | 0.50 to 0.88 | 17 | 1 | 6 | 0.237 |
| confirm | clean | 14/18 | 0.61 to 0.94 | 14 | 0 | 4 | 0.147 |
| confirm | pink 10 dB | 10/18 | 0.33 to 0.78 | 10 | 0 | 8 | 0.135 |

Without the lexicon, the alias tables recovered 1 of 24 and 1 of 18 destinations, because none of these city names appear in the alias list as transcribed.

## What the first run exposed, and the repair

The first held-out run scored 14 of 24 clean. The cause was structural, not statistical: the slot finder only recognised a destination introduced by "to", so every "I need twelve tickets for Ahmedabad" utterance had no slot at all, 0 of 6 on that phrasing. The repair makes the slot finder accept `to`, `for`, `at` and `in`, with `to` taking precedence when both appear ("to Delhi for Tuesday").

That repair was driven by a held-out failure, so the first set is no longer a clean holdout. It is reported above anyway, and the `confirm` set was generated afterwards from different phrasings. The repair changed nothing on the original 900-transcript StressBench corpus: 623 correct, 276 unmatched and 1 wrong before and after.

| Set | Fields before repair | Fields after repair |
|---|---:|---:|
| heldout clean | 14/24 | 18/24 |
| heldout pink 10 dB | 14/24 | 17/24 |

## Per phrasing

| Set | Phrasing | Clean fields |
|---|---|---:|
| heldout | "Book N seats to CITY on DAY." | 4/6 |
| heldout | "I need N tickets for CITY on DAY." | 4/6 |
| heldout | "Reserve N seats to CITY for DAY." | 6/6 |
| heldout | "Can you book N seats to CITY on DAY?" | 4/6 |
| confirm | "Get me N seats to CITY on DAY." | 4/6 |
| confirm | "I would like N seats for CITY on DAY." | 5/6 |
| confirm | "We are N people travelling to CITY on DAY." | 5/6 |

## What still fails

- Lucknow is never matched. The recogniser writes it as two words, "luck now", and "now" is removed as a filler before matching, leaving "luck". Six clean utterances across both sets fail this way.
- Jaipur survives only as "jipore". "yipe were", "yper" and "dry pour" do not match.
- Ahmedabad survives as "omitabad" and "amidabad" but not "almadabout" or "almet a boat".
- One wrong match in 48 noisy held-out utterances: "book twenty five seats to ji for on friday" matched Goa. Short function-word fragments collapse onto short phonetic keys, and Goa is the shortest destination key in the vocabulary.
- No human speaker, no accent variation, two Kokoro voices. The absolute rates are not field performance.

## Honest reading

On destinations and phrasings it has never seen, the matcher recovers roughly three quarters of clean utterances, up from essentially zero with alias tables alone, with one wrong match in 48 noisy utterances. The remaining failures are concentrated in multi-word and vowel-heavy renderings (Lucknow, Jaipur, Ahmedabad), which is a lexical-coverage limit rather than a threshold one. Any further filler or window change must be validated on a third set, because this set has already been used for design.