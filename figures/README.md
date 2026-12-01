# Figures

Generate training curves with `python -m qg.evaluation.plot_curves` (see the root README).
The architecture diagram is in the root README. Add a publication-ready architecture figure
and actual loss plots here after training. No invented curves or results are included.

## Data figures

Generated from the final training split by `python -m qg.data.stats` (after
`python -m qg.data.preprocess`). They are drawn 5.5 in wide with 9 pt text, so include
the PDFs at `\linewidth` in the NeurIPS template to keep their text at body size.
Captions are in `reports/sections/data.tex`.

- `data_word_lengths.pdf`: passage, question and answer lengths in words.
- `data_token_lengths.pdf`: input (both formats) and target lengths in T5 subword tokens,
  with the 512 / 64 truncation limits marked.
