# Deck and figure builder

Builds every figure of the talk in `slides/figures/` (SVG, vector PDF and 300 dpi PNG), the deck
`slides/MemRank_slides.pptx` (19 slides: title, 17 content slides and a closing slide), `slides/numbers.csv`,
`slides/outline.md` and `slides/speaker_script.md`. Every number in a figure, on a slide or in the speaker
notes is read from `results/` at build time through `nums.py`; nothing is typed in by hand.

Needs Python 3 with numpy, pandas, Pillow and python-pptx, plus LibreOffice (`soffice`, for SVG to PDF and
PPTX to PDF) and `pdftoppm` (poppler, for PNG). Fonts: Inter, FreeSerif and DejaVu Sans Mono (text widths are measured from the
font files, see `svgkit.py`). Quoted turns and facts come from
`results/slide_examples.json`, so the build needs no dataset download.

```bash
cd slides/make_deck && mkdir -p out/fig
python3 figs_story.py out/fig                              # background, running example, challenges, problem setup,
                                                           #   method overview, the three steps, case studies
python3 figs_results.py out/fig                            # result tables, curves, heatmaps, t-SNE (from results/)
python3 build_sprint.py out/MemRank_slides.pptx out/fig     # deck + out/MemRank_slides.pptx.json; writes slides/numbers.csv
python3 gen_docs.py out/MemRank_slides.pptx.json ..        # slides/outline.md and slides/speaker_script.md
soffice --headless --convert-to pdf --outdir out out/MemRank_slides.pptx
cp out/fig/* ../figures/ && cp out/MemRank_slides.pptx out/MemRank_slides.pdf ..
for f in overview intro; do for e in svg pdf png; do cp ../figures/$f.$e ../memrank_$f.$e; done; done   # README copies
cd ../.. && python3 scripts/check_numbers.py               # every number shown against its results file
```

Both figure scripts take figure names after the output folder to rebuild only those (`python3 figs_results.py
out/fig readers`). Each figure is written with a `<name>.numbers.csv` next to it; `build_sprint.py` merges those with
the numbers on the slides and in the notes into `slides/numbers.csv`.

## Files

- `nums.py`: the only way a number reaches the deck. `N` reads a value from a results file and records where it
  came from, `K` reads one from `results/slide_numbers.csv` (counts and summaries computed by
  `scripts/slide_numbers.py`), `T` quotes text from `results/slide_examples.json`, `S` records a design constant
  (an axis tick, the k of top-k). `scripts/check_numbers.py` uses the same module to read every source again.
- `svgkit.py`: SVG canvas (text measured with the real fonts, rich text, arrows, icons), the design tokens below,
  and export to PDF and PNG.
- `plotkit.py`: axes, line plots, heatmap cells, colour bars and booktabs-style tables on top of `svgkit`.
- `figcommon.py`: helpers shared by the two figure scripts.
- `figs_story.py`, `figs_results.py`: the figures, one function each (`fig_<name>` and `tab_<name>`).
- `build_sprint.py`: the deck (python-pptx). The speaker notes are the talk script.
- `gen_docs.py`: outline and speaker script from the deck's JSON.
- `icons/`: Fluent Emoji Flat icons by Microsoft, MIT License (`icons/LICENSE-fluentui-emoji.txt`). Used inside
  concept figures only, never in result charts or tables.

## Visual system

Slides (`build_sprint.py`): white 16:9 pages, a bold 27 pt Calibri title over a thin navy (`#13294B`) rule, bullet text with sub-bullets, key phrases in red (`#E00000`), blue (`#1F3FD6`) or underlined, the figure under the bullets with a small italic credit line at the right where it shows dataset text, and a navy footer bar with the page number. The title and closing slides carry the course and University of Illinois names.

All figures are drawn at 1 px = 1 pt of the slide, so the sizes below are the sizes on screen.

| Token | Value | Used for |
|---|---|---|
| Text | Inter 12 / 14 / 17 pt (tabular digits for numbers, so columns line up); FreeSerif italic for math symbols only (words stay in Inter); DejaVu Sans Mono for commands | notes and axis labels / body / panel titles |
| Ink | `#1D232B`, muted `#5E6773`, faint `#9099A4` | main, secondary and tertiary text |
| Neutrals | hairline `#CDD2D9`, panel fill `#F5F6F8` | outlines and rules, neutral panels |
| Strokes | 0.75 / 1.25 / 2.25 pt | card outlines and table rules / panel borders, arrows and baseline lines / emphasis |
| Corners | 10 pt panels, 4 pt cards and chips, 0 pt data marks (bars, heatmap cells, points) | |
| Dashes | one pattern, 4 on 3 pt | optional or not-evaluated parts, reference lines |
| Icons | 28 pt for actors (user, assistant, memory store), 20 pt inline (also a person used as a symbol) | concept figures only |
| Turn, fact, summary | `#3F6FB0`, `#16807C`, `#7A6A58` (each with a light tint) | the three memory units, everywhere |
| MemRank | `#6B4FA0` purple | only MemRank's evaluated configuration and what is new in it |
| Better / worse | `#2E8540` green, `#C23B32` red; light tints `#E4F2E6`, `#FBE7E5` | significant gains and losses; tinted rows (evidence hits, wrong picks) |
| Match | `#A86F00` amber | words a question shares with a memory |
| Sequential scale | six grays from `#F7F8F9` to `#454D58` | heatmaps of one quantity |

The hybrid ranker is purple in the result charts, where it is the configuration being evaluated, and
gray in the method overview, where it is a standard component reused as is; the purple there marks the mixed
memory index and the optional signals. Tables are drawn in paper style: serif text, booktabs rules only (no vertical lines, no shaded rows), best value in bold, second best underlined and † for a
significant difference after Holm's correction (the family is named under each table).

The LaTeX versions of the main tables are written by `scripts/slide_tables.py` to `results/tables/*.tex`.
