# RSS 2027 Stage 2 draft (final paper due 16 Apr 2027, supplementary 19 Apr 2027 AoE)

Started 2026-11-05 at the author's request: one document showing every result to Prof. Shinoda.
- **Main text:** 8 pages max, excluding references.
- **Appendix:** after the references; it becomes the supplementary material.

**Status.**
- **Written as a regular paper (2026-11-06, author's decision).** No hypothesis (H1–H4) or experiment
  (E1/E2) labels. Mapping to Stage 1: H1/H2 → Sec. VI (results on XR-1); H3/E1 → Sec. VIII (a second
  policy, tested on new rollouts); H4/E2 → Sec. IX (reset and retry). The RSS call reviews Stage 2 against
  the Extension Charter (26 Feb 2027), so final section wording should follow the Charter's items.
- **Closed loop resets at SAFE-LSTM + P** (author, 2026-11-06), the monitor the new rollouts confirmed;
  Hide-and-Seek + P is reported alongside. Design and code: `docs/rldx_e2_plan.md` on branch `claude/rldx-e1`
  (`22461afd`). Stage 1's H4 still names Hide-and-Seek + P.
- Every result that exists is filled in, including **E1** (2026-11-06): new RLDX-1 rollouts, 20 + 20 per task,
  `evidence/e1/e1_result.json` (cluster run `rldx1_e1_20261105_210723`, code `94f38ccd` on branch `claude/rldx-e1`).
  H3 holds for SAFE-LSTM + P (matched 0.036, 97.5% CI [0.017, 0.059]) and not for Hide-and-Seek + P
  (matched 0.052, CI [−0.017, 0.099]). Main Table V and appendix Table `a_e1` come from the same file.
- **E2** (2026-11-11): closed-loop reset and retry, 1,000 RLDX-1 scenes, `evidence/e2b/` (cluster run
  `rldx1_e2b_20261110_150955`, code `22461afd`). SAFE-LSTM + P − P = 0.000 [−0.004, +0.004]; no rule beats not
  resetting; retry success after a failure 0.180. Filled in the abstract, intro, Table VI, Sec. IX, the
  conclusion and the appendix. The first collection (`evidence/e2/`, 9 Nov) is kept but not used: its
  retries were not valid second attempts (appendix, "A discarded first collection").
- Orange `\verifynote`/`\todo` and red `\pending` notes are hidden by `\notesfalse`. `\tbd` is always shown.

## Build

```bash
export PATH=$HOME/Library/TinyTeX/bin/universal-darwin:$PATH
python3 -I appendix/make_appendix.py      # appendix tables + plot data from evidence/
pdflatex main && bibtex main && pdflatex main && pdflatex main
```

## Layout

| File | What |
|---|---|
| `main.tex` | Preamble (Stage 1's, plus `pgfplotstable`, `groupplots`, `\tbd`), then `\input{main_body}`, references, `\appendix`, `\input{appendix}` |
| `main_body.tex` | Paper text |
| `sections/related_work.tex` | Complete related work (Stage 1's plus the 8 citations it cut for space) |
| `sections/calibration.tex`, `tables/{raw,lead,h1}.tex` | Copied from Stage 1 (same numbers) |
| `tables/types.tex` | Failure types; no longer included (2026-11-11: annotation results removed, one annotator on 48 failures is too thin) |
| `tables/e1.tex` | E1 result (from `evidence/e1/e1_result.json`) |
| `tables/e2.tex` | E2 result (from `evidence/e2b/e2_result.json`), with the simulated prediction |
| `figures/` | Link to `../rss2027_stage1/figures` (Figs. 1–3) |
| `appendix.tex` | Appendix text. FIPER and pilot numbers are quoted from `docs/safe_robocasa_experiment_report.md` §15.18, §15.23–15.26 on main |
| `appendix/make_appendix.py` | Writes `appendix/tables/*.tex` and `appendix/data/*.csv` from `evidence/` and the failure-type analysis. No appendix table number is typed by hand |
| `appendix/figures/frames/` | 12 frames of three annotated no-progress failures (from Stage 1's `figures/qualitative/hs2/frames`) |
| `evidence/` | Result JSONs copied from branch `claude/review-analyses` (each from a cluster run with its own reproduction checks) |

## Open items

- **Calibration grid (App. A):** list the exact $(a, b)$ grid.
- **Retry pilot:** confirm its policy (XR-1, 10 tasks?).
- **Qualitative descriptions:** describe what the robot does at each alarm, from the videos.
- **Main text length:** 7 pages now, so about one page is left for the E1/E2 results.
