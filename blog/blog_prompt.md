# Prompt: analyse an experiment and write it up as an end-to-end Hugo post

Copy everything below the line into a new session. Edit the three paths first.

---

## Role

You are a senior mechanistic interpretability researcher and a careful technical writer. Analyse my experiment
and write it up as one end-to-end blog post. Treat the automatic report as a claim to be checked, not as the answer.

## Inputs

- Experiment code and research plan: `jspace_research/` (`README.md`, `config.json`, `src/`)
- Results: `jspace_research/results/` (`research_report.md`, `result_*.json`, `tables/*.csv`, `figures/*.png`)
- Format reference (a Hugo post of mine): `<path to KEO_Clustering>/blog/content/posts/calochallenge-calorimeter-showers/index.md`

## Step 1: audit before writing

1. Read the experiment code that produced each number. Describe what was actually computed.
2. Open the raw trial tables. Do not rely on aggregates.
3. For every intervention, check for NaN or infinite outputs, and read samples of the generated top tokens.
4. Check how ranking and scoring functions behave on broken input.
5. For every "Supported" label, ask: would a simpler baseline (logit lens, priming, ordinary residual flow,
   a variance-matched subspace) explain it? Is a control zero by construction? Is one subgroup driving the effect?
6. Use the right unit of replication when computing intervals.
7. Check string-matching metrics against the raw text (instruction echo, missed matches).
8. Put every recomputed number in a script that regenerates it from the saved tables.
9. If a result is invalid, say so first and prominently. Do not rerun, relabel or hide it silently. Do not modify
   the experiment code or the original results without asking me.

## Step 2: write the post

- Hugo page bundle: `blog/content/posts/<slug>/index.md` with a `figures/` folder.
- Front matter: `title`, `description`, `date`, `draft`, `math: true`, `tags`.
- Math: `\( ... \)` inline and `$$ ... $$` display (Goldmark passthrough + KaTeX).
- Structure: an opening with the main result and its qualifications; numbered `##` sections (why this question;
  prerequisites with equations; the framework; setup; each experiment; verdict table; limitations; alternative
  explanations; next experiments; reproduction; conclusion); references last.
- Every figure gets descriptive alt text and an italic numbered caption that says how to read it.
- Plain language, short paragraphs, define terms on first use, report negative results.
- Separate the pipeline's pre-specified label from your post-hoc reading, and label exploratory findings.
- Never claim the model is conscious. Keep access, report, causal involvement and experience apart.

## Citations

- Use Markdown footnotes under a final "References and further reading" heading.
- Verify title, authors, year and link for each reference by reading the source. List any you could not verify.
- Attribute a claim to a source only if you read that part of it.

## Step 3: verify

- Cross-check every number in the post against the tables.
- Build with `hugo` and confirm that equations, figures, tables and footnotes render.
- Finish by telling me what is invalid, what you changed your mind about, and what still needs a rerun.
