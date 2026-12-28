# Pretraining Language and Multimodal Models

Anupam Gupta · Version 2.2.1 · December 2026

Copyright (c) 2026 Anupam Gupta. [MIT + No Capture License (MITNC-1.1)](LICENSE).

I license the book and its accompanying code under [MITNC-1.1](https://github.com/the-shop/mitnc). This includes my LaTeX sources, figures, examples, programs, build scripts and experimental data. The fonts, papers and datasets I refer to retain their own terms.

If you distribute the book, a substantial extract or the programs, include the [licence](LICENSE). Sections 1 and 2 also apply to covered derivatives, including datasets, benchmarks and model weights derived from this work. For example, if you publish a model trained on the chapters in the batch experiment, keep this licence and its Section 2 exclusion with the weights.

Open [pretraining-book.pdf](pretraining-book.pdf) or visit [mapuna.github.io](https://mapuna.github.io/) to read the book. This repository and its companion source archive contain the LaTeX source, bibliography, TikZ drawings, shaped writing samples, data catalogue, small example records and Python programs.

## Building the Book

Run `make` in the directory containing `book.tex` to build `pretraining-book.pdf`. The Makefile runs latexmk with pdfLaTeX. To use pdfLaTeX directly, run the following commands in that directory.

```sh
pdflatex -jobname=pretraining-book -interaction=nonstopmode -halt-on-error book.tex
pdflatex -jobname=pretraining-book -interaction=nonstopmode -halt-on-error book.tex
pdflatex -jobname=pretraining-book -interaction=nonstopmode -halt-on-error book.tex
```

Use TeX Live with the packages listed in the preamble, including newpx, Source Sans Pro, Inconsolata, TikZ, listings, verbatim, xurl and titlesec. Keep `LICENSE`, `chapters`, `refs`, `code` and `glyphs` beside the main file. The listings read the Python sources directly. The pre-rendered Noto samples in `glyphs` allow pdfLaTeX to print scripts that require shaping. The Pango files share the same rendering setup. The preamble suppresses pdfTeX's repeated page-group notice for the samples printed together. The book builds offline without Python, shell escape or BibTeX. Run `make package` to build `pretraining-source.zip`, which omits the finished book PDF.

## Choosing a Seat on the Bus

Run these programs from the book directory with Python 3.10 or later and NumPy installed.

```sh
python3 code/prediction.py
python3 code/attention.py
python3 code/booking.py
```

The first program groups entries by the evidence available at each prediction. It reports the best attainable average loss in bits at each position. The training trace uses natural logarithms. Compare the loss averaged over the entry with the loss on the answer alone. The last column gives the mean probability of the recorded side. The second program exchanges the drawings while leaving the recorded answers in place. The last program varies how often the left seat is free in row A and the right seat is free in row B. Compare its predictions on the combinations that occurred in training with those on the combinations that the training log omitted.

## An Experiment on Withheld Drawings

Use `python3 code/edition.py` with PyTorch to repeat the comparison in Chapter 26. The program generates each answer in sequence and scores both the observed and withheld drawings. The rule that infers the omitted drawing from the training table can match the visual decoder on the withheld questions. Inspect its results within an edition before deciding what the test establishes.

## A Dataset and Its First Batch

The names in Chapter 6 are clickable. The same 48 entries are in [the dataset catalogue](code/datasets.csv), with the form of the release, its URL and a check to make before use. The catalogue includes gated resources and published descriptions of proprietary mixtures. Its links do not confer access or permission. The archive contains no third-party training corpus.

The following programs run on the included records or generate their own input files.

```sh
python3 code/pipeline.py
python3 code/shards.py
python3 code/media_input.py
```

The first reads [eight JSON records](code/examples.jsonl), sets aside a validation family, rejects an overlap and a duplicate, strips whitespace and trains a decoder on 26 targets. The second writes an indexed training shard in a temporary directory, checks a resumed read with two reader threads and runs three updates. The third writes a PNG and a WAV file in a temporary directory, checks their spatial and frequency coordinates and runs a multimodal update.

For a local [FineWeb](https://huggingface.co/datasets/HuggingFaceFW/fineweb) Parquet file with the columns `id`, `url`, `dump` and `text`, install PyArrow and run the following command with the path to your file.

```sh
python3 code/pipeline.py --parquet data/part.parquet
```

The reader inspects at most 32 records and executes one batch. It uses a byte vocabulary. The test of this adapter used a locally generated file with those four columns. For training, record the chosen revision and file digests and supply your family assignments and validation set.

## Reproducing the Experiments

Run `make check` for the CPU checks and `make experiment` for the longer eight-seed training comparison. Pass `PYTHON=/path/to/python` to select an environment. The checks use Python, NumPy, PyTorch, Pillow and regex. The final verification used Python 3.14.10, NumPy 2.5.2, PyTorch 2.14.0, Pillow 12.3.0 and regex 2026.3.32. The optional Parquet adapter used PyArrow 23.0.1. No accelerator or model download is needed for the checks. Run them on a trusted copy since `code/check.py` executes Python listings from the manuscript.

- `attention.py`, `seats.py` and `check.py` cover derivatives, causal visibility, the multimodal decoder and replay of an optimiser step.
- `fit.py` fits a synthetic scaling curve. `budget.py` rewrites `chapters/counts.tex` for the fourteen architectures. Check the numerical examples after changing a design.
- `mixturelab.py`, `cluster.py` and `visualresearch.py` reproduce the selection, communication, failure and transfer calculations.
- `latent.py` compares two orders of multiplication and their derivatives. `horizons.py` runs the paired prediction experiment.
- `clusters.py` and `shift.py` check grapheme-cluster boundaries, script state and chunked decoding.
- `scriptlab.py` checks [the measured strings, identifiers and offsets](code/probes.csv). This default check uses the recorded results. It does not rerun a tokeniser.
- `frontier_checks.py` verifies rank-priority BPE, SentencePiece Unigram EM, guarded log-sum-exp importance weighting, DoReMi group DRO, Newton-Schulz quintic orthogonalisation, RMSNorm inverse-norm Jacobians, associative parallel prefix scans, global-batch MoE load balancing, routed MoE variance contraction, BF16 router-shift flips, flat-router auxiliary-loss mirages, exact quantile balancing, looped survival-gate Gibbs equilibrium, pre-emptive margin-ratio replay selection, speculative decoding rejection invariance, tensor-parallel RNG-seed rank collapse and DAPO token-level RL normalisation.

## Operating Pretraining Runs on NVIDIA and AMD Clusters

Read Chapter 19 with [the trainer](code/pretrain.py) and [the Slurm launcher](code/launch.sh). These commands start with the CPU controls and the placement calculation.

```sh
python3 code/check_pretrain.py
python3 code/pretrain.py --help
python3 code/placement.py
python3 code/placement.py --pools F --tail 21
```

The trainer defaults to a tiny deterministic timing stream. For a corpus run use `--data train.npy --valid valid.npy --revision run17-v1`. Supply separate one-dimensional integer arrays of pretokenised text. Record the tokeniser, document splits and file digests under that revision. Every target is scored and attention can cross an end marker within a row. The training file must contain at least one more token than the total number of targets planned. The validation loss covers complete rows only. The chapter includes a file preparation example.

The GPU launch recipes require a compatible CUDA or ROCm PyTorch environment on every node of a single job. DDP is the default. Use `--shard` for FSDP2 across the group or `--hybrid` for sharding inside each node with replication across nodes. Before a hybrid run confirm that adjacent blocks of local ranks correspond to physical nodes. A joint NVIDIA and AMD job requires an additional transport. The supplied launcher does not implement it.

Use the Slurm example inside an allocation, with a site-assigned `MASTER_PORT`. Select a fresh checkpoint root for each trial. Resume from a step directory containing `complete.json`. The CPU controls test the numerical partition, one-process checkpoint replay and input order. The GPU and multi-node paths require validation on the target installation. The test suite uses Python 3.11 or newer and checks the launcher's syntax with Bash.

The [example observations](code/replicas.csv) are illustrative. Replace the times, limits and hourly prices with your own and pass the file using `--file`. Set `--tail` to the measured extra milliseconds per update for the selected group. The program assumes a fixed number of accumulation calls across ranks and one final DDP synchronisation. It prints the microbatch list in pool order. Match that order to the global rank map.

## Repeating the Tokeniser Measurements

The optional measurement reads three local tokeniser files with tokenizers 0.22.2. The exact snapshot revisions are in `REVS` at the top of `code/scriptlab.py`. Each path under the cache is `models--OWNER--NAME/snapshots/REVISION/tokenizer.json`. With the matching snapshots present, run

```sh
python3 code/scriptlab.py --measure ~/.cache/huggingface/hub
```

This rewrites the CSV. To regenerate the three table fragments and vector writing samples, run `python3 code/scriptlab.py --render` with pango-view and the Noto families specified in the program. The two joined Egyptian arrangements use the individual sign files positioned in LaTeX. The CSV retains the original formatting controls. Inspect the rendered text if you change a font or the Unicode tables.

## The Experiments in Chapters 28 Through 30

Run `make check` for the backward pass, depth experiment, recorded measurements and numerical tests of the quality metrics. To repeat the paired training runs and the attention interventions without saving weights, use `make research`. To save the checkpoints in a new directory and score them, run

```sh
python3 code/trial.py --save runs
python3 code/quality.py runs
python3 code/evidence.py
python3 code/intervention.py
```

The optional checkpoint archive contains the `runs` directory. If you extract it, start at the second command. The evaluator restores the state from just before the last 48 rows, finishes training and checks the final loss. The two CSV files under `code` contain the recorded [training curves](code/trial.csv) and [quality measurements](code/quality.csv). Compare them with the files in `runs`. The evidence program reads the recorded curves. The paired experiment reads the chapters from version 1.0.0 in [the archived corpus](code/corpus-v1.zip). The evidence program verifies the original bytes before comparing the runs. You can revise the manuscript without changing the training examples.

## Reference Checks

The [verification table](refs/verification.csv) records 406 source links for the 397 bibliography entries in version 2.2.1. The key in the first column matches the key used in the LaTeX source. For papers, the check covers the work, attribution, identifier and year. The first submission date of a preprint can precede the publication year. The additional records explain those cases. For software, product specifications and datasets, the table identifies the documentation or the release page. Site headings can differ from the names of the resources.

I checked the source records and the 48 catalogue destinations through December 2026. The checks establish the identity of the references. The results reported in a paper remain the authors' measurements. The source archive contains the programs for the experiments I describe as local runs.

## Scope of the Edition

The research cutoff is December 2026. The manuscript draws on selected public papers, preprints, datasets and technical reports, including open pretraining playbooks and post-mortems. The large run designs and cluster budgets are worked calculations. The small CPU experiments have executable examples.
