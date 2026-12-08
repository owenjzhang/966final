# LaTeX section spec (second pass)

Turn your section into a LaTeX fragment `section.tex` in your section folder. I `\input` it into the
report. Write for Owen (see BRIEF.md): plain, direct, numbers inline, each analysis introduced by what it
is and why it matters before the result. The fragment is the final text of your section — make it good.

## Skeleton (follow exactly)

```latex
\section{<Title>}\label{sec:<key>}

<2-4 sentence orientation: what this section covers and why it matters to someone modelling the data.>

\begin{keybox}[Key findings]
\begin{itemize}
  \item <4-7 bullets, most important first, each a full sentence with its numbers>
\end{itemize}
\end{keybox}

\subsection{...}
<prose; figures and tables placed right after the paragraph that first discusses them>

\begin{modelbox}
\begin{itemize}
  \item <3-6 bullets: what a modeller should do/know because of this section>
\end{itemize}
\end{modelbox}

\subsubsection{Checks and caveats}
<one compact paragraph or a short list: how the key numbers were verified, what is uncertain, nulls worth knowing>
```

- Length: about 900-1500 words of body prose (gallery section: less prose, more figures). Keep every
  figure that earns its place (typically 4-6); drop weak ones. Do not pad.
- Section keys (for `\label{sec:<key>}` and cross-references `Section~\ref{sec:s06}`): s01 dataset anatomy,
  s13 raw-trace gallery, s03 stimulus statistics, s05 aggregate performance, s04 benchmarks/yardsticks,
  s06 paddle location/update rule, s07 paddle width, s08 sequential effects and couplings,
  s09 individual differences, s10 input device and motor signatures, s11 shared sequences/agreement,
  s02 session timeline, s12 anomalies and outliers. Cross-reference other sections where you defer to them.

## Macros available (from report/preamble.tex — do not add packages or define new commands)

- Figure: `\fig{<secfolder>/figs/<name>.pdf}{fig:<key>-<name>}{<caption>}` — included at natural size
  (figures were made at <= 6.5 in wide). Optional first argument for includegraphics options, e.g.
  `\fig[width=\linewidth]{...}{...}{...}` only if a figure is wider than the text. Path is relative to
  `scratch/claude/`. Refer to figures as `Figure~\ref{fig:<key>-<name>}`. Captions: self-contained, start
  with a bold one-phrase title (`\textbf{...}`), say what is plotted, units, n, error bars; <= ~90 words.
- Table: `\begin{table}[H]\centering\small\caption{...}\label{tab:<key>-<name>}\begin{tabular}{...}\toprule
  ... \midrule ... \bottomrule\end{tabular}\end{table}` (booktabs; `tabularx`/`longtable` available).
- `\sub{13}` prints participant P13 (the `sub` index 0-29). Always name participants this way.
- `$15\deg$` for degrees; `\pe` inside math for PE; `\code{betloc\_raw}` for column/file names (escape `_`).
- `keybox`, `modelbox` as in the skeleton.

## Conventions shared by all sections

- Indices are 0-based exactly as in the data: blocks 0-14, trials 0-99, participants P0-P29, sequences 0-99.
  (If you used 1-based numbering anywhere, convert.)
- Terms: "low-variance regime" (generative SD $10\deg$) / "high-variance regime" ($30\deg$); "small paddle"
  ($60\deg$) / "large paddle" ($120\deg$); "beam" = observation; "prediction error (PE)" = beam minus paddle
  centre; "tracking error" = paddle centre minus generative mean; "update" = change of paddle centre after a
  beam; "learning rate" = update/PE (say which estimator); "keyboard users" / "mouse users"; the 100
  distinct "sequences" vs the 450 "blocks"; "participants", never "subjects".
- Statistics as mean $\pm$ s.e.m. over participants (n = 30) unless stated; say when a number is pooled.

## LaTeX hygiene (the build is pdflatex)

- **ASCII only** in the source: write `$\pm$`, `$\rho$`, `$\le$`, `$\ge$`, `$\approx$`, `$\to$`, `$\times$`,
  `$-$` (math minus), `$d'$`, `--` for en dash, `---` sparingly, `\%`, `\&`, `\#`, `\_`, quotes as ``...''.
  No markdown syntax (no `**`, backticks, `#` headings). Check with: `LC_ALL=C grep -n '[^ -~]' section.tex`.
- Test-compile before finishing. In your section folder create `test_section.tex`:
  ```latex
  \input{../report/preamble}
  \begin{document}
  \input{section}
  \end{document}
  ```
  run `pdflatex -interaction=nonstopmode -halt-on-error test_section.tex` twice, fix all errors,
  undefined references to your own labels (references to other sections' labels will be undefined in the
  test - fine), and overfull hboxes > 5pt (tables too wide, long \code strings). Then render the pages
  (`pdftoppm -r 60 -png test_section.pdf page`) and look at them (Read tool): figures legible and not
  overflowing the margins, tables tidy, no orphaned headings. Fix what looks bad - including regenerating a
  figure if it reads poorly at print size.
- Do not edit anything outside your section folder.

Final message back to me: one or two lines (page count, anything I must know). Nothing else.
