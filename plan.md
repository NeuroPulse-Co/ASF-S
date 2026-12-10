# NeuroPulse — Research Record Standard + Showcase Site

## Context

The NeuroPulse-Co org (FYP: structure-function-aware pruning for continual learning) has three repos:

- **ASF-S** (public). Five lines of work spread over unmerged branches: `cifar_100` (port of the authors' code and an audit), `cifar_10_Conv2Net` (from-scratch reproduction, steps 0–8 checked against "gates"), `mnist_LeNet`, `Bert`, and `afc_prune` (afcprune S0–S5, the foundation for the TIL framework). The results are real and well logged: three LOG.md files in the same format, plus `gate.json`, `results.csv` and PNG figures. But they are scattered and hard to follow, and the top-level README is stale.
- **ASF-S_Hard_Freezing**. Contains only a README. It will be made public.
- **NeuroPulse-Co.github.io**. A hand-written HTML site (Home / Proposal (Canva) / Timeline Gantt / Team) with a dark teal theme. The header is copied into every page, and there are some dead links.

**Goal:** make the GitHub presence a continuously updated, blog-style showcase of the research for three audiences: evaluators, the public and researchers. It should use a friendly first-person researcher voice ("we"), full sentences, defined terms and diagrams, and report negative results openly.

**Precondition (from you):** before anything is published, every repo needs **one unified way to write logs and results**. The site only renders what that standard produces, so anyone (or any new repo) starting mid-project only has to follow the standard.

## Status (2026-12-01)
- S1, R0 and S2 closed on 2026-12-01: S1 negative, R0 NO-GO, S2 NO-GO (see Research plan → Results). The AFC framing is waiting on the user's choice.

## Status (2026-11-25)
- ✅ P1 built locally: `.github` + `research-template` (awaiting push by user).
- ✅ P2 done locally: ASF-S restructured on branch `restructure` (4 studies, records, showcase); AFC-Prune split out with history (S0 closed, S1 running; gradient tiers interrupted by server outage). Standard change: `split: none` allowed for non-data numbers.
- ✅ P3 built locally: Astro site (astro@5.18.2) in worktree `site-astro` on branch `astro` of NeuroPulse-Co.github.io; 21 pages, schema-validated, 0 broken links; deploy via Actions. record.py promote now rewrites repo-file links to GitHub URLs.
- The user rebuilt the site with impeccable (uncommitted as of 2026-11-26). The homepage is still cluttered and reads as AI-made.
- ⏭ Next: **P3b site revision** (§6: a story-first homepage with no table and no charts, visual-first study pages with Excalidraw method diagrams and evidence charts, the diagram protocol for humans and AI, lab notes with one clear job, team guide `standards/WEBSITE.md`), then P4 (edit draft posts; intro post), P5 (dispatch token secret).

### P1 detail (kept for reference)

I build the files locally as two sibling folders next to ASF-S, each with `git init` and nothing committed:
- `/home/dewmina-wijekoon/UoM/FYP_NeuroPulse/NeuroPulse-Co/.github/`
- `/home/dewmina-wijekoon/UoM/FYP_NeuroPulse/NeuroPulse-Co/research-template/`

You create the GitHub repos and push. The `.github` repo must be **public**, because profile READMEs and reusable workflows require it. Commands:
```
gh repo create NeuroPulse-Co/.github --public --source .github --push
gh repo create NeuroPulse-Co/research-template --public --source research-template --push && gh repo edit NeuroPulse-Co/research-template --template
```

### Constraints this design respects
- **The GPU server has no commit rights.** It can `git pull` and run `git rev-parse`, and it writes outputs outside the repo (`~/asfs_outputs`). The laptop rsyncs the results back and you commit. So run records are **written on the server into the outputs root**, and then **harvested** into the repo on the laptop.
- **PyYAML is not in the system Python.** `record.py` carries a PEP 723 header (`dependencies = ["pyyaml"]`) so that `uv run tools/record.py …` works with no setup. It also runs under any Python that has PyYAML, such as the existing venvs. Without PyYAML it exits with a one-line fix.
- **Old LOG entries stay valid.** The new LOG header line is required only for entries dated on or after the adoption date, 2026-11-25.

### `.github` repo contents
```
profile/README.md            org landing page: one-paragraph story, research pipeline diagram (W0–W5), status table, links (site, repos)
standards/
  PLAN.md                    this plan (moved from ASF-S/plan.md)
  RECORDS.md                 the standard: hierarchy, IDs, folder layout, field reference, status vocabulary, run lifecycle, promotion, integrity rules
  STYLE.md                   writing contract (voice, abbreviations, figure captions, result structure, negative results, citing)
  workstreams.yaml           W0–W5: id, title, one-line question, repo(s), owner   (single source; site + record.py read it)
  people.yaml                name, github, role (student/supervisor), workstreams — owner/author names are validated against it
templates/
  study.yaml  run.yaml  LOG-entry.md  FINDINGS.md  post.md  study-page.md  repo-README.md
tools/
  record.py                  canonical copy (vendored into repos)
  tests/test_record.py       pytest, temp dirs only
.github/
  workflows/validate-records.yml   reusable (workflow_call): setup-python, pip install pyyaml, python tools/record.py check
  workflows/notify-site.yml        reusable: secrets.SITE_DISPATCH_TOKEN → POST /repos/NeuroPulse-Co/NeuroPulse-Co.github.io/dispatches {event_type: showcase-updated}
  workflows/ci.yml                 this repo's own CI: pytest tools/tests + record.py check on templates
  ISSUE_TEMPLATE/study-proposal.yml  form: question, hypothesis, success criterion (pre-registered), workstream, owner
  ISSUE_TEMPLATE/config.yml
  pull_request_template.md         checklist: LOG entry added, run.yaml present, check passes, style rules for showcase text
```

### Schemas (enforced by `record.py check`; the site's zod schemas in P3 mirror them)
- **Common.**
  - Slugs match `^[a-z0-9][a-z0-9-]*$`.
  - Workstream ids and person names must exist in `workstreams.yaml` and `people.yaml`. The vendored copy of these files sits in `tools/standards/` and is refreshed by `self-update`.
- **study.yaml.**
  - Required: `id`, `title`, `workstream`, `status` ∈ {planned, running, closed-positive, closed-negative, closed-inconclusive, abandoned}, `owner[]`, `started`, `question`, `hypothesis`, `success_criterion`, `criterion` ∈ {pre_registered, post_hoc}, `code[]`.
  - When status is `closed-*`, also required: `closed`, `verdict`, `key_results[]`.
  - Each item in `key_results` needs `label`, `value`, `unit`, `split` ∈ {val, test} and `n_seeds`. Optional: `std`, `ci95`, `compare{label,value}`.
- **run.yaml.**
  - Required: `id` (`YYYYMMDD-HHMM-<host>-<tag>`), `study`, `author`, `host`, `started`, `finished`, `exit_code`, `commit`, `dirty`, `command`, `seed` (may be null), `backfilled`, `outputs_dir`.
  - Optional: `gpu`, `python`, `torch`, `config`, `notes`, `remote_outputs`.
  - When `backfilled: true`, `source` is required (for example "LOG.md 2026-11-24 entry; gate.json").
- **LOG.md.**
  - Entries are `# YYYY-MM-DD — headline`, newest first.
  - New entries carry the line `Study: · Author: · Host: · Commit: · Runs:` and the sections `## Run`, `## Findings`, `## Next`.
- **showcase/.**
  - `manifest.yaml` is generated, never hand-edited.
  - `posts/*.md` frontmatter: `title`, `date`, `authors[]`, `workstream`, `summary`; optional `study`, `cover`, `draft`.
  - `studies/<id>.md` frontmatter is a subset of study.yaml plus `repo` and `summary`.
  - Every relative image link in the markdown must resolve to a file.

### `tools/record.py` commands (one file, about 500 lines)
| Command | Where | What |
|---|---|---|
| `new <slug> --workstream W2 --owner "…"` | laptop | scaffold `studies/<slug>/` from templates (study.yaml with status planned, LOG.md, runs/) |
| `run <study> --tag T [--seed N] [--outputs-dir P] -- <cmd…>` | server/any | create `$NP_OUTPUTS/<repo>/<study>/<run-id>/`; write run.yaml (git commit and dirty flag via `git`, host, GPU via nvidia-smi, python/torch versions), export `NP_RUN_DIR` to the command, tee `console.log`, then fill in `finished` and `exit_code`. `--outputs-dir` records where legacy scripts write (for example `$ASFS_OUTPUTS/run01/...`) |
| `harvest [study] --remote user@host --root ~/np_outputs/<repo>` | laptop | rsync run.yaml plus small files (yaml/csv/json/png/svg/md, ≤2 MB each; console.log tail only) into `studies/<study>/runs/<run-id>/`, also pulling from each run's `outputs_dir` |
| `log <study>` | laptop | prepend a pre-filled LOG entry (date, author from `git config`, commit, latest runs) |
| `check [--strict]` | laptop + CI | validate everything above; exit code 1 with readable errors (`file:field: message`) |
| `promote <study>` | laptop | copy figures to `showcase/figures/<id>/`, write `showcase/studies/<id>.md` from study.yaml + FINDINGS.md, write a post stub `showcase/posts/<date>-<id>.md` (draft: true), regenerate `manifest.yaml` |
| `self-update` | laptop | fetch the latest record.py + standards files from the `.github` repo's raw URL; show a diff before replacing |

`NP_OUTPUTS` defaults to `./outputs` (gitignored). On the server it is set to `~/np_outputs`. The existing `ASFS_OUTPUTS` is left unchanged and is referenced through `--outputs-dir`.

### `research-template` repo
`README.md` (from the repo-README template: workstream, study table, how to run, how to record) · `studies/.gitkeep` · `showcase/manifest.yaml` (empty, generated) · `tools/record.py` + `tools/standards/{workstreams,people}.yaml` · `.github/workflows/records.yml` (on push/PR: calls validate-records; on push to main touching `showcase/**`: calls notify-site) · `.gitignore` (outputs/, data/, checkpoints/, *.pt, *.npz, console.log).

### Content decisions to confirm while writing
- **people.yaml mapping.** I can't safely guess which GitHub handles belong to which students (NipunSachintha, ravindusw, Semini-Sawbhagya, dewminawijekoon; the unknown contributors Charuka09 and llckbhk). I'll fill in the names from the website's team page and mark the handles `TODO-confirm` for you to correct.
- **Workstream owners** are left as `TBD` until the team assigns them.

### P1 verification
- `uv run --with pytest pytest .github/tools/tests`. The tests cover: check passes on valid templates; check fails with a precise message for a missing field, a bad status, an unknown owner, a closed study without key_results, and backfilled without source; `run` writes a complete run.yaml for `-- python -c "print(1)"` and records a non-zero exit code; `promote` produces a manifest and pages that pass check.
- Smoke test: copy research-template to a temp folder, then `new demo` → `run demo -- echo hi` → `harvest` (local path) → `log demo` → `promote demo` → `check` passes.
- Workflow YAML is linted with `actionlint` if available (otherwise a YAML parse check). The real CI run happens after you push.

## Reviewer critique (supervisor / PhD reviewer view), checked against the repos on 2026-11-25

### A. Research problems (more important than the website)
1. **Our evidence contradicts the proposal's claims.** The proposal (main.tex §Novelty) promises a "replay-free, fine-tuning-free" framework and argues that magnitude scores (PackNet) are flawed. Our own results show two things:
   - Without retraining, recovery is −10.50 points against the paper's −3.78.
   - With full fine-tuning, every selector lands at about −4.8, so the choice of selector stops mattering.
   - Corrected PGI also loses to L1 magnitude, Taylor and BN-γ.
   A reviewer would ask why the framework is built on a criterion that loses to the one it criticises.
2. **The method is not well defined.** The proposal's PGI (gradient SVD per weight) is not the paper's PGI (AFC-based, per filter), and neither one preserves functional connectivity as written. The central "structure-function aware" claim has no working definition yet.
3. **The schedule and scope do not match.** Phase 3 (Oct 19 – Jan 19) promises PGI with hard freezing on Split-MNIST and Split-CIFAR-10, plus ResNet-18. No continual-learning code exists today, and there are about 16 weeks until the final deliverables. Reproducing the pruning paper (CIFAR-100, CIFAR-10, BERT, afcprune S0–S5) has taken over the project, even though the contribution is a continual-learning framework.
4. **The evaluation design is weak.**
   - Hard-frozen masks in task-incremental learning give zero backward transfer by construction, so the headline forgetting metric says nothing.
   - Approach 1 is PackNet with a different score. Given point A1, it will probably lose to PackNet.
   - Only small models are tested (Conv2Net, Conv6Net).
   - Three seeds with a standard deviation of about 1 point is too few to separate the selectors without confidence intervals or paired tests.
5. **Paper and code permissions.** *Resolved:* the paper is now published, so we can cite it and discuss it openly. *Still open:* `min_scripts/` is the authors' code, given to us privately, and it sits in a public repo. We need the author's explicit OK to redistribute it. Without that OK, it moves out of the public repo (and out of its history, using `git filter-repo`). Etiquette: send the reproduction findings to the authors before the posts about them go live.
6. **Individual contributions are uneven.** Git authors: dewminawijekoon 40 commits, ravindusw 5, Charuka 3, llckbhk 2, and two listed team members with 0. FYP evaluators assess individual contribution, and a public showcase makes this visible. Non-code work (literature review, proposal) is not recorded anywhere.
7. **Integrity of the records.** Back-filled run records and success criteria written after the fact must be labelled as such (`backfilled: true`, `criterion: post_hoc`). Otherwise they look like real provenance or real pre-registration. Results must also say whether they are validation or test numbers. afcprune is careful about this; cifar10 step 8 reports test accuracy.

### B. Problems with the plan itself
1. **Too much infrastructure for the time left.** Six or more repos, reusable workflows, dispatch tokens, record.py, a template repo, an Astro rebuild, a restructure and a subtree split come to roughly 2–3 person-weeks, landing in the critical continual-learning phase.
2. **Splitting afcprune into its own repo creates a cross-repo dependency**, because the continual-learning code needs its scorers. It also risks breaking the S1 run that is still going.
3. **The site will show empty workstreams in public.** W3 and W4 would sit empty for months.
4. **Posts should do double duty.** They should be written as drafts of thesis chapters, so the showcase work is not extra work.

## Research plan (addresses A1–A4, A6)

**Deliverable for the supervisors:** a 2-page direction memo containing the findings so far, the go/no-go result, the reframed contributions, and the revised timeline. It is published on the site as the first post of W2.

### R0. Go/no-go and method fix (Nov 26 – Dec 6)
- **One written definition of PGI** (`docs/method/pgi.md`). It reconciles the paper's AFC-based per-filter PGI with the proposal's gradient-SVD per-weight PGI and picks one for continual learning. Structured, per-filter masks are recommended. The definition comes with a unit test.
- **Make "structure-function aware" testable.** Use the existing fidelity module in `afcprune` to measure how well each selector preserves the functional-connectivity matrix. If PGI does not preserve it better than L1 or Taylor, that claim is dropped.
- **Finish S1 and run S2** ("does AFC add information beyond logit matching?"). Freeze afcprune after S2. Stages S3–S5 amount to a separate pruning paper and are out of scope.
- **Go/no-go criterion, written down before running:** on single-task pruning, either corrected PGI comes within the 95% CI of the best simple selector at matched kept-parameters, or it preserves functional connectivity measurably better. If neither holds, PGI becomes one scorer among several, and the contribution shifts to C2 and C3 below.

### If R0 is NO-GO: can AFC stay the main direction? (discussed 2026-11-29)
Yes, if AFC changes role: from **ranking weights** (PGI) to **describing what must be kept**. R0 judges PGI, the bridge from AFC to filter scores (Eq. 12). The audit already showed that bridge is broken, and the corrected version loses to simple scores. AFC itself reproduced (cifar10 step 3, PG1, PCA 92.7%). The "structure-function aware" claim has never been tested; `afcprune/fidelity.py` exists but has not been run on pruned networks.

AFC-centred directions that do not depend on PGI:
1. **AFC preservation as the W4 consolidation objective.** Penalise drift of old tasks' AFC while learning new ones. Baselines: logit matching (LwF), CKA distillation, EWC. Open problem: replay-free AFC needs old-head responses on new-task inputs.
2. **AFC drift as a forgetting measure.** Does it predict accuracy loss better or earlier than CKA or logit KL? It is cheap: `fidelity.compare`, `logit_kl` and `linear_cka` already exist.
3. **AFC for capacity and sharing (C2).** The contrast's explained variance sets τ per task, and AFC similarity between tasks decides which frozen units a new task may reuse.

**Two gates.**
- R0 decides PGI's role.
- **S2** ("does AFC carry information beyond logit matching?") decides AFC's role, and is the real direction decision. Pre-register S2 now. It runs on the existing checkpoints in days, in parallel with the gradient run.
- If S2 is negative too, AFC becomes an analysis lens. The method then rests on C2 plus pluggable scores, and C3 becomes a thesis chapter.

**Decision (user, 2026-11-29): choose the AFC framing after S2's results.**

### Results (2026-12-01): both gates NO-GO
- **S1 closed negative** (post hoc). At 75.8% removed, with the final layer refitted, PGI scores −10.65 and ranks 8th of 12, against Taylor −8.35 and random −11.39. With the whole network fine-tuned (T4), every method lands between −3.5 and −5.4: L1 −3.54 (close to the paper's −3.78), PGI −4.37, random −4.26. Retraining hides the choice of filters.
- **R0 NO-GO** (pre-registered). On accuracy, T1fc fails (mean d −1.97, worst −3.20 against batch-norm scale) and T4 passes (mean d −0.83 against L1); both tiers had to pass. On structure, PGI's contrast similarity is lower than Taylor's on all three networks (mean d −0.084; a pass needed +0.05), and no higher than random filters'.
- **S2 NO-GO** (pre-registered). Adding AFC contrast similarity to budget, logit KL and CKA raises held-out R² from 0.858 to 0.860 (+0.002; a pass needed +0.05). The coefficient sign is stable. Logit KL alone correlates with post-fine-tuning accuracy at r = −0.94.
- **Consequence agreed in advance.** PGI becomes one pluggable score (C1 dropped). AFC becomes an analysis lens, the method rests on C2 (adaptive per-task capacity) plus pluggable scores, and C3 becomes a thesis chapter.
- **Is there hope for functional connectivity? (discussed 2026-12-01, with a literature check)**
  - *What is closed:* AFC as a pruning signal (PGI), and output-layer AFC as a fidelity signal beyond logits. Output-layer AFC is a summary of the output activations, so it cannot carry more than the logits do; S2 confirms that. This matches the pruning literature: with enough retraining, the choice of what to keep matters little.
  - *What is untested:* hidden-layer FC, and FC between tasks.
    - Surveys find that internal (representational) similarity and output similarity often disagree, so hidden-layer structure can hold information that outputs don't. But that information need not matter for accuracy, and hidden-layer FC would also have to beat CKA, which S2 already included.
    - The most plausible niche is FC as a description of how tasks overlap, used to decide which frozen units a new task may reuse. Recent work uses activation pathways (Learning without Isolation, 2025) and connectivity estimates (Andle et al.) for this. FC would have to beat plain activation overlap there.
  - *Honest odds:* low as the core of the method, and moderate as an analysis lens. CKA-measured drift tracks forgetting strongly (r ≈ 0.88 in a 2026 study), so FC-style drift analysis can be a solid thesis chapter.
  - *Recommendation:* build the method on C2 (adaptive capacity) plus pluggable scores. Keep FC as the analysis lens, with at most one cheap pre-registered test inside the continual learning harness: does FC overlap between tasks predict interference or transfer better than activation overlap and CKA? The negative ASF-S results are themselves a contribution (C3, reproducibility track).
- **"What if something other than PGI finds the AFC-preserving filters?"** (exploratory, 2026-12-01, from the S2 data; to be logged in the S2 LOG as exploratory)
  - Another score can preserve AFC better: Taylor importance keeps contrast similarity at 0.895, against PGI's 0.811.
  - But preserving AFC barely tells you which pruned network is most accurate. Within each network and budget, the rank correlation across the 12 selectors is 0.19 at T1r and 0.13 at T4. For logit KL it is 0.92 at T1r and 0.22 at T4.
  - Picking the selector that best preserves AFC leaves you 2.45 points behind the best one at T1r. Picking the lowest logit KL leaves you 0.18 points behind.
  - So a better AFC-finder would be aiming at a weak proxy. The target that works is agreement with the dense network's outputs, which existing output-reconstruction and distillation-aware pruning methods already pursue.
  - A definitive check, if wanted: an "AFC-oracle" selector (greedily keep the filters that maximise contrast_sim on validation data) against a "KL-oracle" selector, pre-registered. That is about half a day on the GPU.
- **Why PGI fails (discussed 2026-12-01, from the paper, our audit and the neuroscience literature).** Steps 1 and 2 of the translation are faithful: FC becomes AFC, and Margulies' principal gradient becomes PG1, which reproduced. It breaks at five points:
  1. The gradient describes how cortex is organised; it does not measure how much the brain depends on a region. Lesion studies tie importance to connector hubs instead (Warren et al. 2014, PNAS).
  2. "Function" lives on the 10 output units and "structure" on the conv filters. These are different node sets, so Eq. 12 has no defined link between them.
  3. The signal is tiny: a 10-dimensional PG1 and about 4 PCA directions, built from one image per class in the authors' code.
  4. The contrast between correct and incorrect predictions describes errors, not dependence.
  5. AFC preservation is never checked. We checked it in R0: PGI keeps AFC no better than random filters do.

  The paper's −3.78 is most consistent with whole-network fine-tuning (the authors' code), where any selector gets close (L1 −3.54, random −4.26).
- **Proposal: a brain-faithful FC criterion, "FC-hub" (S3, draft, awaiting user approval).**
  - *Design.* For each prunable layer, build unit×unit FC from pooled activations on validation images (Pearson correlation), so structure and function share nodes. Find modules with community detection, reusing the diffusion-map embedding. Score each unit by its participation coefficient (connector hub) and its within-module degree. Keep connector hubs, give every module a quota of kept units, and inside each module drop the units most redundant with the ones already kept.
  - *Novelty.* Correlation and redundancy pruning exist: channel-similarity clustering (arXiv 1908.02620), structural redundancy graphs (arXiv 2104.03438) and CHIP. Participation coefficient and connector-hub scoring of CNN channels did not turn up in our search. In continual learning, neuron-level "functional core" isolation exists (PaRSP, ACL 2026; NCFT, 2024), but not co-activation modules with hub protection.
  - *Honest odds.* It is likely to beat PGI. Matching Taylor in single-task pruning is uncertain, and after full fine-tuning any gain is at most about 1–2 points (S1). The value, if any, is in continual learning: modules and hubs per task decide which units are shared and which are task-specific, and the number of modules can set the per-task capacity (C2).
  - *Stage 1 (about 3–4 days, AFC-Prune).* Add the `fc_hub` score to the scorer registry and run it in S1's harness on the three clean networks. Run the closed-form tiers at every budget, plus T4 at 75.8%. Pre-register the criterion before running. Proposed: mean d against the best simple score ≥ −1.0 and every d ≥ −2.0 at T1r, 75.8%; and intra-layer module structure preserved better than Taylor (adjusted Rand index of modules before and after pruning, +0.05 on every network).
  - *Stage 2 (only if Stage 1 passes).* Use it as the scorer and allocator inside the continual learning harness (W3), against PackNet with magnitude and Taylor scores.
- **Proposal review against the results (2026-12-08)** (`Proposal/NeuroPulse_FYP_Proposal/main.tex`)
  - **Two different "PGI"s.** The proposal's PGI (§3.2) is a per-weight score from the singular value decomposition of per-sample loss gradients: P_i = Σ_j σ_j·|V_ij| over the top k components. That is a loss-sensitivity score (Fisher- or GPM-like) and contains no functional connectivity. R0 and S2 tested the *paper's* PGI (output-layer AFC → PG1 → Eq. 12). **The proposal's PGI has never been implemented.** The `gradsvd` slot in `afcprune/scores/__init__.py` is empty. Because it is gradient-based, it is closer to Taylor importance, which won S1, so it may do well; but it is not "structure-function aware".
  - **Gaps in the proposal's own method.**
    - Eq. dynamic-τ picks a rank k_l, but the proposal never says how k_l becomes a parameter budget or mask.
    - The τ-based capacity rule (C2) is defined on the gradient spectrum and does not depend on AFC, so it survives.
  - **Claims our evidence contradicts.**
    - Replay-free is fine, but "zero retraining" and "fine-tuning-free" are not supported: at 75.8%, retraining only the output layer costs 8–11 points.
    - "Magnitude severs functional pathways; AFC does better": simple scores beat the paper's PGI, and PGI keeps AFC no better than random.
    - §2.3.3 repeats the paper's head-only recovery claim, which we could not reproduce.
    - The BWT ≈ 0 goal for Approach 1 holds by construction, so it is not evidence.
    - The FWT hypothesis ("AFS preserves features better") is untested.
  - **Errata.**
    - "AFS" typo, and "(under review)" when the paper is now on arXiv (2609.24401).
    - The comparison table says hard freezing *inhibits forward transfer*. It inhibits *backward* transfer; frozen weights still help forward.
    - Phase 3 says "same 1-task sequence", which should be 10-task.
    - The baselines are inconsistent: WSN and Ada-QPackNet appear in the objectives, while §3.6 lists PackNet, Piggyback and EWC.
    - The timeline mentions "ConvResNet-18".
    - The keywords are still a placeholder.
  - **What survives:**
    - TIL parameter isolation (Approach 1 with a pluggable score)
    - adaptive capacity τ (C2)
    - metaplastic soft consolidation (Approach 2, works with any importance score)
    - the evaluation design and most ablations; the "effect of post-pruning retraining" ablation is already answered by S1
  - **What is new and not in the proposal:** the reproduction study (C3).
  - **Proposed actions (awaiting approval):**
    1. Implement and test the proposal's PGI as the `gradsvd` scorer in the S1 harness, as a pre-registered study ("gradient-subspace importance"): it is what the proposal promised and it was never tested.
    2. Write a proposal amendment / direction memo for both supervisors: the reframed contributions, renamed scores (gradient-subspace importance vs AFC-PGI), measured retraining instead of zero retraining, and the errata.
    3. Define the τ → mask rule before building the CL harness.
- **Building better PGI-like (functional) importance, and how to check it (2026-12-08, from the literature)**
  - *How neuroscience validates "importance":* with lesions. A network measure is trusted only if damage to high-scoring nodes causes larger deficits. Warren 2014 (PNAS) did this for connector hubs. A 2021 PNAS lesion study found that **structural** hubs predicted cognitive deficits better than FC hubs defined by participation coefficient, so FC-based importance is not automatically the right measure, even in the brain. In ANNs, Morcos 2018 found class selectivity largely uncorrelated with ablation importance, the same "descriptive ≠ important" trap PGI fell into.
  - *Candidate brain-derived measures,* each computed per filter, within a layer, so that structure and function share nodes:
    1. participation coefficient and within-module degree (Guimerà–Amaral; Power 2013)
    2. structural hub strength on the weight graph, in and out
    3. average controllability (Gu 2015) on the layer-to-layer weight graph
    4. virtual-lesion efficiency drop on the FC graph
    5. uniqueness: 1 − R² of a filter's activation predicted from the other filters, i.e. redundancy
    6. the proposal's gradient-SVD PGI ("gradient-subspace importance", never implemented)
  - *Where FC could genuinely add information:* Taylor and single-unit scores are additive, so they cannot see **redundancy**. Two correlated filters can each look important, while removing both hurts far more than removing one. FC captures exactly this. So FC's real test is *set-level* (removing many units at once), not single-unit ranking.
  - **Proposed study S3, "Lesion benchmark" (pre-registered, cheap: forward passes only, no training):**
    - *Ground truth.* On the 3 clean Conv2Net networks, using validation data:
      - (a) single-filter knockouts: ablate each of the 128 filters and record Δloss and Δaccuracy, with the head unchanged and with T1r;
      - (b) cumulative and set ablations: remove 50–90% of filters by each score's ranking, which is S1's T0/T1r rows, already available for existing scores;
      - (c) pair knockouts within and across FC modules, to measure redundancy and synergy directly.
    - *Scores compared:* candidates 1–6, the paper's PGI, Taylor, L1, BN scale and random.
    - *Pre-registered criteria (draft):*
      - a candidate passes stage A if its Spearman correlation with single-knockout Δloss is within 0.05 of Taylor's on every network, **or** it adds ≥ 0.05 held-out R² over Taylor in predicting knockout Δloss (S2-style leave-one-network-out);
      - FC earns a set-level role if, at matched budgets, FC-aware selection beats Taylor's T1r accuracy by ≥ 1 point on average and on every network.
    - *Reuse:* the empty `knockout`, `sfc` and `gradsvd` scorer slots in `afcprune/scores/__init__.py`, the S1 harness and `fidelity.py`.
    - *Only measures that pass go into the S1 pruning tiers, and then into the TIL harness.*
- **Our own artificial functional connectivity: "effective AFC" (eAFC) (2026-12-08, draft, awaiting user approval)**
  - *Why the paper's AFC can't be rescued by tuning it.* It is undirected Pearson/cosine correlation between the 10 output units, pooled over one image per class. It has no direction and no causal content. It doesn't share nodes with the weights we prune, and it is not tied to any task.
  - *What the field already has (each piece exists separately):*
    - functional vs effective connectivity (Friston); activity-flow mapping, where connectivity × activity predicts held-out activity, used as the validation of FC (Cole 2016)
    - cross-layer attribution edges in CNNs (Automatic Discovery of Visual Circuits, arXiv 2404.14349); Jacobian attribution graphs in LLMs (Ameisen 2025)
    - O-information redundancy/synergy over ANN neurons, with a pruning hint (Clauw 2022, arXiv 2211.00416); PID synergy grows with multi-task learning (Proca 2024, PLOS CB)
    - functional networks plus key-neuron masking in LLMs (Liu, ICML 2025, arXiv 2502.20408)
  - *Our definition.* A graph over all hidden filters, with three edge types and one condition:
    1. **Effective edges between layers, computed exactly rather than approximated.** A conv pre-activation is a sum of per-input-channel terms: z_j = Σ_i (W_ji ⋆ a_i) + b_j. So C_ij(x) = Σ_positions BN_j-scale · (W_ji ⋆ a_i)(x), gated by where j is active (ReLU), is the exact contribution of filter i to filter j. For conv2 → logits it is the same with the fc weights. Average over inputs gives EC_ij, which is signed and directed.
    2. **Functional edges within a layer:** partial correlation of pooled filter activations, using a Ledoit-Wolf precision matrix. It removes common drive, as in fMRI partial-correlation FC.
    3. **Redundancy:** Gaussian O-information over modules found by community detection on (2). Redundant groups are the ones you can thin; synergistic groups must be kept or dropped together.
    4. **Task-conditioned:** compute each edge type per class or per task, minus a mixed-input baseline. This mirrors task-evoked FC versus rest in fMRI, and it is what continual learning needs.
  - *Honest note.* At node level, the flow from a filter to the loss is a gradient × activation, i.e. Taylor importance. So eAFC reproduces the S1 winner as its node term by construction. What it *adds* is between-node structure (redundancy, modules, task overlap), which single-unit scores cannot see.
  - *Uses:*
    - **set selection:** keep the highest-flow filters, penalised by redundancy with filters already kept (greedy), with a quota per module
    - **in TIL:** task-conditioned overlap of eAFC decides which frozen units a new task may reuse, and predicts interference
  - **How we check it is real.** Proposed study S3, "eAFC validation", pre-registered. It uses only forward passes on the three clean Conv2Net networks (32 + 64 filters) and validation data.
    - **A. Activity flow (neuroscience's own check of FC).** Predict each held-out conv2 filter's activation from conv1 activations through each connectivity, then score the correlation with the true activation. Compare eAFC-EC, Pearson FC, partial-correlation FC and raw weights.
    - **B. Pair lesions (the FC-specific claim).** For filter pairs within and across modules, the interaction is I_ij = Δ(i,j) − Δi − Δj, where Δ is the validation-loss increase. Does the redundancy edge predict I_ij better than Pearson correlation and the cosine similarity of the weights?
    - **C. Set selection.** Run redundancy-aware eAFC selection at T1r, 75.8% removed, compared with Taylor.
    - **D (later, W3).** In Split-CIFAR-10, does task eAFC overlap predict interference better than CKA or activation overlap?
    - *Draft criteria:*
      - A: eAFC-EC beats Pearson FC on mean held-out r on every network.
      - B: Spearman(redundancy, −I_ij) ≥ 0.3 on every network and higher than both baselines.
      - C: ≥ +1.0 point over Taylor on average and > 0 on every network.
      - A and B establish eAFC as a valid *description*. Only C or D earns it a role in the *method*; otherwise it stays the analysis lens (consistent with the R0/S2 consequence).
    - *Build:*
      - `afcprune/eafc.py` (contribution edges, partial correlation, O-information, task conditioning)
      - the `sfc` and `knockout` scorer slots
      - `fidelity.collect(layers=...)` for activations
      - the S1 harness for C
      - Excalidraw diagram and connectome figures for the study page
      - unit tests: the contribution edges must sum exactly to the pre-activation; partial correlation is checked on a synthetic chain
    - *Cost:* about 4–5 days of code. GPU minutes for A and B (pair lesions: about 2k pairs × forward passes); hours for C.
  - *Self-review (2026-12-08) and the revisions it leads to:*
    - **Check A as drafted is circular.** Exact contribution edges rebuild conv2's input by construction, so predicting conv2 from conv1 through them always wins. *Revision:* run A on the **within-layer** functional edges instead, as Cole does: predict each held-out filter from the other filters in the same layer, on held-out images, and compare partial correlation with Pearson correlation. The between-layer edges get only an exactness unit test.
    - **Gaussian O-information** on ReLU activations depends only on the covariance, so it may add nothing beyond partial correlation. *Revision:* leave it out of v1 and add it only if B shows that pairwise redundancy is not enough.
    - **Too small to generalise.** Conv2Net has 96 filters and 3 networks. *Revision:* also run A and B on Conv6Net (3 seeds), which needs training first. Until then, report Conv2Net results as preliminary.
    - **The node term is Taylor.** A pass on C could be read as "Taylor plus a redundancy penalty", which is close to existing similarity-based pruning (CHIP, arXiv 1908.02620). The novelty claim therefore rests on the neuroscience-grade validation (A and B), the task conditioning, and D, not on C.
    - **Even a pass on C is worth little on a single task.** S1 showed that full fine-tuning squeezes differences between methods to about 1–2 points. The real payoff is D, in continual learning.
    - **Schedule.** Dec 7–27 is reserved for the continual-learning harness. *Revision:* run A and B first as a 2–3 day gate. Move C into the S1 harness only if A and B pass, and fold D into W3, so the harness is not delayed.
  - *Generalising to transformers and LLMs, for both pruning and TIL (discussed 2026-12-08):*
    - **What carries over.** eAFC needs only a model whose parts write *additively* into a shared state. Transformers do exactly that: every attention head and MLP writes into the residual stream. So exact contribution edges exist there too (direct logit attribution, path patching), with attention patterns held fixed, as in attribution graphs.
    - **Nodes.** Use attention heads (e.g. 12×12 = 144 in BERT-base, about 1k in a 7B model), which is tractable. Single neurons are polysemantic, so use sparse-autoencoder or transcoder features instead.
    - **Within-layer edges** at this size need graphical lasso or shrinkage partial correlation.
    - **Pruning.** It would have to beat head pruning (Michel 2019) and Wanda/SparseGPT.
    - **TIL.** Measure per-task eAFC over heads and features. Its overlap between tasks predicts interference, and decides which heads to freeze or share, or where to place per-task adapters (compare: O-LoRA, InfLoRA, and LLM work on task-specific neurons).
    - **Order.** Validate on CNNs first (checks A and B). Then run one BERT demo using the existing `bert-pg-transfer` study (head-level eAFC on a short sequence of GLUE tasks). Larger LLMs are future work, outside the FYP timeline.
  - *Novelty (from a short search, to re-check before writing it up):* we found no prior work that combines exact cross-layer contribution edges, within-layer partial-correlation and O-information redundancy, task conditioning, and validation by activity flow plus pair lesions in CNN pruning or continual learning.
- **DECISION (user, 2026-12-08): we bet on eAFC, in a new repo.**
  - **Repo `NeuroPulse-Co/eAFC`.**
    - Created locally as a sibling folder (`NeuroPulse-Co/eAFC`), copied from `research-template` and then `git init`; I make no commits.
    - The user runs: `gh repo create NeuroPulse-Co/eAFC --public --source eAFC --push`.
    - Setup steps from TEMPLATE_SETUP.md: fill in the README, set `repo:` in the manifest, delete TEMPLATE_SETUP.md.
  - **New workstream W6 "Effective AFC".** Question: "Can a brain-grade, validated measure of functional connectivity inside a network guide what to keep, share and freeze across tasks?"
    - Added to `.github/standards/workstreams.yaml`; the vendored copies in every repo are refreshed.
    - `eAFC` is added to the site's `registry.yaml` (content-only change).
    - W2 is left untouched: it is closed history.
  - **Package `eafc`.**
    - `pyproject.toml` depends on `afcprune` pinned to a git commit; for local development use `pip install -e ../AFC-Prune`.
    - Reused from afcprune: `models`, `data`, `protocol` (the test-access guard), `train`, `surgery.prune`, `recovery`, and `fidelity.collect`.
    - Modules:
      - `edges.py`: exact contribution edges and Ledoit-Wolf partial correlation (scikit-learn)
      - `modules.py`: community detection (networkx Louvain)
      - `lesion.py`: single and pair knockouts using channel-mask hooks
      - `nulls.py`: an untrained network and a shuffled-label network
      - `select.py`: greedy flow-minus-redundancy selection with a per-module quota
      - `task.py`: per-class and per-task conditioning
    - Tests:
      - contribution edges plus bias equal the pre-activation exactly
      - partial correlation recovers a synthetic chain
      - lesion masks zero exactly the chosen channels
      - the selector respects the budget and the quotas
  - **Study `e1-validation`** (pre-registered; the user approves the criteria before anything runs). Networks: the 3 clean Conv2Net checkpoints from S1 (`--dense`, as in `s1_baselines.py`) plus null networks.
    - **Primary criteria, all on every network:**
      - (A) For within-layer activity flow on held-out images, partial correlation beats Pearson on mean r, and the trained network beats the untrained one by ≥ 0.1.
      - (B) Spearman(redundancy, −I_ij) ≥ 0.3, and higher than both Pearson |r| and weight cosine, and higher than the shuffled-label null.
      - Reliability: split-half correlation of the edges ≥ 0.8.
    - **Secondary criterion (C):** at T1r with 75.8% removed, beat Taylor by ≥ +1.0 on average and by > 0 on every network.
    - **Go/no-go:**
      - If A, B and reliability pass, go to `e2-capacity-pilot`: Split-CIFAR-10, 5 tasks, Conv6Net, capacity–accuracy curves comparing eAFC, Taylor, magnitude and random, plus a test of sharing old units by eAFC overlap. It is built as the first piece of the W3 harness.
      - If they fail, the bet is lost honestly: eAFC stays an analysis tool, and W3 uses Taylor plus τ.
    - `e3-bert-demo` is added later.
  - **Steps:**
    1. Sync this plan to `ASF-S/plan.md` and `.github/standards/PLAN.md`.
    2. Scaffold the repo and add W6 and the registry entry.
    3. `record.py new e1-validation --workstream W6`; draft study.yaml for approval.
    4. Implement the package and the tests, on the laptop CPU.
    5. On the server: clone the public repo, `record.py run`, harvest, write LOG entries.
  - **Timeline.** e1 runs Dec 9–13. e2 runs Dec 14–27, inside the W3 window.
- **RESULT e1-validation (2026-12-08): NO-GO** (run 20261208-2212-server-e1, 9 min).
  - A (activity flow) and R (reliability ≥ 0.97) pass. But an untrained network scores even higher on both, so they reflect the inputs, not learning.
  - B fails. The chosen edge (partial correlation) agrees with the conv1 pair-lesion interactions at 0.06 and 0.14 on the confirmation seeds (pass mark 0.3), below plain Pearson (0.18 and 0.16).
  - Conv1 is highly redundant: with compensation, a single removal costs a median 0.003 nats.
  - Consequence agreed in advance: eAFC becomes an analysis tool. W3 uses Taylor importance with adaptive capacity τ, and e2 does not start. Owner confirmation pending.
- **RESULT e1b-deeper-network (2026-12-10): NO-GO** (run 20261209-1549-server-e1b, about 22.5 h). The lesion test was repeated on Conv6Net's conv3–conv5. The chosen edge (partial correlation) agrees with the pair-lesion interactions at 0.03–0.12 on the confirmation seeds (pass mark 0.3); 0 of 6 cells pass. Reliability passes (0.90–0.97). Once the next layer is refit, a single removal costs a median 0.001 nats, so the deeper layers are as redundant as conv1. Connectivity is closed as a selection signal and stays an analysis tool.
- **W3 continual-learning harness: research and discussion draft (2026-12-09, not approved)**
  - *Field context (surveys):*
    - Research has moved from task-incremental (TIL) toward class-incremental learning and pretrained models (Zhou et al., IJCAI 2024; Wang et al., TPAMI 2024).
    - TIL parameter isolation is the established home of PackNet, Piggyback, SupSup and WSN. With hard isolation it has zero forgetting by construction, so accuracy differences between methods are small.
    - Evaluation critiques to respect:
      - tune hyperparameters on validation only; tuning on the test protocol inflates results (Cha & Cho, "Hyperparameters in CL: a reality check")
      - report resource use (LibContinual, 2025)
      - state task assumptions explicitly ("Implicit Assumptions About Tasks in CL", NeurIPS 2026)
    - Consequence: our claim must be about **capacity, long sequences, forward transfer and retraining cost**, not headline accuracy.
  - *What the proposal specifies (main.tex §3):*
    - Approach 1 = per-WEIGHT top-p% masks by PGI, with hard freezing (∇ ← 0) and W ⊙ M at inference.
    - Workflow: train on free weights, score, mask, freeze, short head fine-tune, re-initialise the freed weights, next task.
    - Benchmarks: Split-MNIST, Split-CIFAR-10 (5×2), Split-CIFAR-100 (10×10); Conv2Net then Conv6Net.
    - Baselines: fine-tuning, joint training, EWC, PackNet, Piggyback (plus WSN in the objectives).
    - Metrics: ACC, BWT, FWT, C_t, O_retrain.
    - Ablations: score, ratio, one-shot vs iterative, retraining, task order, adaptive vs constant sparsity.
  - *Draft design (recommendations; open points marked ?):*
    - **Granularity:** weight-level masks, as in the proposal, PackNet and WSN. Filter-level masks are a later ablation for edge compute.
    - **Scores, as a pluggable factorial:** magnitude (PackNet), Taylor (|w·∂L/∂w|, accumulated over validation batches), gradient-SVD PGI (the proposal's §3.2, never tested; fulfils Approach 1 literally) and random.
    - **Capacity rule (C2), ? to choose:**
      - (a) importance mass: keep the smallest set of free weights holding τ of the task's total score mass. Score-agnostic, and it is the "cumulative energy" idea.
      - (b) accuracy tolerance: the smallest kept fraction whose validation accuracy, after a short retrain, is within δ of the dense task model (binary search).
      - The proposal's spectral k_l is not a mask rule by itself.
    - **Retraining after masking:** measured as O_retrain, with three levels: none, head only, a short retrain of the kept weights (PackNet style).
    - **Protection:** hard freeze in W3. The harness supports per-weight learning-rate scaling from day one, so W4's metaplastic consolidation is a drop-in.
    - **Model:** Conv6Net with multi-head outputs (one head per task), trained from scratch per sequence. Conv2Net is used for fast pilots.
    - **Benchmarks:**
      - Split-MNIST for a sanity check; Split-CIFAR-10 (5×2)
      - Split-CIFAR-100 (10×10) as the main benchmark
      - ? 20-task Split-CIFAR-100 to stress capacity, where fixed ratios saturate
      - A validation split per task (clean protocol), and the test set read once.
    - **Baselines:**
      - fine-tuning (lower bound); separate network per task (upper bound for TIL)
      - PackNet (re-implemented in the harness, magnitude score)
      - WSN (port of the official code); EWC
      - ? SupSup or GPM if time allows
    - **Metrics:** ACC, BWT (checked to be exactly 0 for hard freezing), FWT, C_t, tasks until saturation, O_retrain (epochs and FLOPs). 5 seeds, mean ± 95% CI, paired comparisons against PackNet.
    - **Connectivity (analysis only):** measure eAFC task overlap and test whether it predicts interference and forward transfer. Exploratory; uses the eafc package.
  - *Repo:* ASF-S_Hard_Freezing (W3).
    - First study `h1-harness`: harness plus PackNet reproduction. Pre-registered sanity criteria:
      - BWT = 0 exactly
      - PackNet beats fine-tuning by a wide margin
      - PackNet is within a few points of separate networks
      - ? match a published PackNet number in the same setting
    - Then `h2-scores-capacity`: the score × capacity-rule factorial.
- **Pivot discussion (2026-12-09).** The user feels the project is pivoting and asks for a cutting-edge element on this path.
  - *What changes and what stays:*
    - The **problem** stays: forget-free, efficient continual learning with capacity sized per task and brain-inspired consolidation.
    - The **mechanism** changes: AFC and PGI are no longer the selector, pending e1b.
    - That is a re-anchoring rather than a new project, and the supervisors must hear it from us (the memo).
  - *Cutting-edge candidates that fit the proposal's own Approach 2:*
    - **A. Plasticity-aware isolation over long sequences.**
      - Deep networks lose plasticity in long task streams: dead units, very large weights, less diverse units (Dohare et al., Nature 2024). The fix, continual backprop, re-initialises low-utility units.
      - Parameter isolation makes this worse: each task freezes more weights, and the free ones age.
      - The proposal already re-initialises freed weights (Phase 2, step 6). The upgrade: utility-based re-initialisation, adaptive capacity, and 20–50-task sequences, where saturation and plasticity loss both appear.
      - The brain link is synaptic turnover and neurogenesis.
    - **B. Uncertainty-based metaplasticity (MESU, Bonnet et al., Nature Communications 2025).**
      - Each weight's posterior uncertainty scales its update: confident weights are consolidated, uncertain ones stay plastic.
      - This replaces hard masks with soft, learned importance, gives non-zero backward transfer, and needs no task boundaries.
      - It is a direct, current upgrade of the proposal's f_meta (Approach 2).
    - **C. Selective sharing for forward transfer.** Rigid isolation limits forward transfer (DRS 2026; soft-masking SPG). Decide which frozen weights a new task may reuse by task similarity. Connectivity or CKA could enter here as the similarity measure.
  - *Recommendation:*
    - W3 = hard isolation with Taylor and adaptive capacity. This is a solid baseline built quickly, on PackNet's protocol.
    - W4 = A + B: uncertainty-driven metaplastic consolidation with utility-based re-initialisation, tested on long sequences against PackNet, WSN, EWC and MESU-style consolidation.
    - C is optional, as an analysis.
- **User decisions (2026-12-09):**
  - No supervisor memo or discussion yet: "we do, we get results, then we talk with evidence".
  - The user raised class-incremental learning (CIL).
- **CIL discussion (2026-12-09):**
  - *Why CIL:* that is where the field is (surveys above). In CIL there is no task identity at test time, so parameter isolation must *infer* which subnetwork to use.
  - *Options:*
    1. **Bridge from TIL to CIL by task inference (recommended).**
       - Keep the isolation and consolidation framework, and infer the task at test time from each subnetwork's confidence: lowest entropy, as in SupSup and in Exemplar-Free Continual Transformer with Convolutions (arXiv 2308.11357), or from posterior uncertainty.
       - MESU-style uncertainty (B) already detects out-of-distribution inputs. The same signal could both decide what to protect and say which task an input belongs to.
       - Report TIL accuracy (as the proposal does) and CIL accuracy.
       - Baselines: SupSup-style task inference, HAT, LIFES (2025), and exemplar-free CIL methods (FeTrIL, EFC) if time allows.
       - Caveat: replay-free CIL from scratch gives low absolute accuracy for every method, so comparisons must be relative.
    2. **CIL with pretrained models** (ViT with prompts or adapters: L2P, CODA-Prompt, RanPAC, 2025 adapter methods).
       - This is the frontier, but it is a full pivot: no pruning, weak link to the proposal, and only an RTX 2080 to run it on.
       - Not recommended for this timeline.
    3. **Exemplar-free CIL from scratch with prototypes** (FeTrIL, EFC). A specialist area where isolation is not central; not recommended.
- **Object-centric learning (OCL), raised 2026-12-09:** a supervisor is interested in OCL.
  - *Current work (searched):*
    - Continual object-centric learning: slots stay separated across tasks, which limits forgetting, but the decoder is a bottleneck ("Factor-Wise Homogeneity", ICML 2026).
    - CompSLOT (ICLR 2026 oral): slots from a pretrained ViT as a plug-in concept module that boosts continual learners.
    - Compositional few-shot continual learning with preserved slots (NeurIPS 2026).
    - SAMP (CoLLAs 2024).
    - Critique: "Lost in the Slots" (NeurIPS 2026) finds that slots bind worse than dense features from foundation models.
  - *How it could connect to our path:* make object or concept slots the **unit of isolation and consolidation**.
    - Tasks reuse slots for concepts they share, which gives forward transfer.
    - Novel concepts claim new capacity, so capacity grows with novelty (C2).
    - Slot-level uncertainty could infer the task (CIL).
    - The brain link is the binding problem and object files.
  - *Feasibility:* slot models need multi-object images and usually a pretrained encoder (DINO ViT-S). CIFAR is single-object and low resolution, so it does not suit them. Synthetic datasets (CLEVR, Multi-dSprites, CLEVRTex) or DINO features work on an RTX 2080.
  - *Risk:* it is a third subfield, with about 13 weeks to final runs (Feb 10 – Mar 15). Scope creep could leave nothing finished.
  - *Options:*
    - (i) OCL as future work only.
    - (ii) One exploratory study late in the timeline: slot-level isolation and metaplasticity on a frozen DINO encoder, on a continual multi-object benchmark.
    - (iii) A full pivot to continual object-centric learning.
  - *Recommendation:* (i) or (ii). Do not let it displace W3 and W4.
- **2026-12-09:** a new research direction is being explored privately. It will be published here once it has results.

- **Pending (user):** choose the AFC framing for W3 and W4: analysis lens only, a preservation objective, or drift as a forgetting measure. S2 weakens the preservation-objective option, because logit matching carries the same information. Then update homepage chapter 3 and write the supervisor memo.

### Next steps (2026-11-29)
1. **Approve the R0 criterion.** The user approves or edits the success criterion in `AFC-Prune/studies/r0-go-no-go/study.yaml` (status planned, pre-registered). No one has read the gradient results; the backup `studies/s1-baselines/results/server-backup-20261129/` is unread.
2. **Resume the S1 gradient tiers on the server, about 22 h.** In tmux `afcp_s1`:
   - AFC-Prune is already cloned at `~/NeuroPulseCo/AFC-Prune`; tests pass (75).
   - Set `PY` and `AFCP_DATA` to `~/NeuroPulseCo/ASF-S/cifar10/{.venv,data}`.
   - Command: `python3 tools/record.py run s1-baselines --tag gradient-resume --outputs-dir ~/afcp_outputs/s1 -- experiments/run_s1.sh gradient`.
   - Leave the ASF-S checkout on the server as it is until the run ends.
3. **Pre-register S2 as a new AFC-Prune study before running it.** Claude drafts it; the user approves. Candidate designs, both using the existing clean checkpoints and S1's pruned networks:
   - (a) **Recovery objective.** At a matched budget, fine-tune with an AFC-preservation loss and, separately, with logit distillation. Which recovers more validation accuracy? Use paired per-network differences with a fixed margin, as in R0.
   - (b) **Predictive value.** Across S1's pruned networks, does output-layer AFC similarity (`fidelity.compare`) predict accuracy after fine-tuning beyond what logit KL (`fidelity.logit_kl`) and CKA already predict?

   S2 is light on the GPU, so it can share the server with step 2.
4. **When the gradient run ends:**
   - `record.py harvest`
   - an S1 LOG entry
   - gradient-tier evidence charts
   - score R0 against its criterion; its structure route needs the fidelity numbers from S2's runs.
5. **When S2 ends:** choose the AFC framing (preservation objective, forgetting measure, or capacity and sharing), then update this plan's research section and the homepage chapter 3.

### Reframed contributions (each one survives whichever way R0 goes)
- **C1. Function-aware selection for parameter isolation.** Kept only if R0 passes.
- **C2. Adaptive per-task capacity** using the cumulative-variance threshold τ. This works with any scorer, and it targets the real weakness of PackNet's fixed ratio. It is measured by capacity used per task at equal accuracy.
- **C3. A careful reproduction study of ASF-S.** This is mostly done already (CIFAR-100 audit, CIFAR-10 steps 0–8, S1). It becomes a thesis chapter and a candidate submission to a reproducibility track.
- **"Zero retraining" becomes "measured retraining overhead".** Retraining epochs and FLOPs per task are reported, never assumed to be zero.

### R1. Continual-learning evaluation protocol (factorial, so every cell is informative)
- **Design:** scorer {PGI, L1, Taylor, random} × allocation {fixed p%, adaptive τ} × protection {hard freeze (W3), metaplastic soft (W4)}.
- **Benchmarks:** Split-MNIST as a sanity check, Split-CIFAR-10 (5 tasks of 2 classes), Split-CIFAR-100 (10 tasks of 10 classes). Models: Conv6Net, and ResNet-18 only if time allows.
- **Baselines:** fine-tuning (lower bound), separate networks (upper bound), PackNet, WSN and EWC. Reuse existing implementations where possible: check Avalanche or Mammoth before writing our own.
- **Metrics:** average accuracy, capacity used per task, retraining overhead and forward transfer. Backward transfer is reported but flagged as 0 by construction for hard freezing, so it is meaningful only for W4.
- **Statistics:** 5 seeds, mean ± 95% CI, paired tests against PackNet. Tuning uses validation data only, and the test set is looked at once, reusing afcprune's `protocol` test-access guard.

### Revised timeline (today is 2026-11-25)
| Window | Research | Infra (in parallel, different owner) |
|---|---|---|
| Nov 26 – Dec 6 | R0: PGI definition, functional-connectivity fidelity test, S1/S2, go/no-go; supervisor memo | P1: standard, templates, `.github` repo |
| Dec 7 – Dec 27 | Continual-learning harness, PackNet reproduced, hard freezing with pluggable scorer (W3) on Split-MNIST and Split-CIFAR-10 | P2: restructure + split repos (after S1 finishes) |
| Dec 28 – Jan 24 | Factorial on Split-CIFAR-10, adaptive τ, metaplastic soft consolidation (W4) | P3–P5: site, backfill posts, automation |
| Jan 25 – Feb 9 | Split-CIFAR-100, Conv6Net (ResNet-18 if time) | posts per milestone |
| Feb 10 – Mar 15 | Final runs (single test look), thesis, poster | thesis chapters drafted from posts |

The Timeline page data is updated to match this table.

### Ownership (fixes A6)
Each workstream gets a named owner and each study gets an `owner:` field. Suggested split across the 4 members: records/site + C3 · W3 hard freezing · W4 metaplastic · baselines/evaluation harness. The team assigns the names. Non-code work (literature review, proposal, memo) is recorded as studies or posts with authors, so it shows on the site.

## Decisions already made

- **Data flow:** a showcase contract. Each repo has a curated `showcase/` folder **on main only**, and the site's CI pulls it.
- **Site:** Astro + Markdown, kept simple. No CMS, no database, no heavy chart framework.
- **Openness:** failed reproductions and losing baselines are reported as findings.
- **Posts:** one per closed milestone. Any member can write one, and the author is named.
- **Sources:** the seed paper is published. Cite it and explain it in our own words with our own diagrams (the paper link goes in the glossary and citations). The authors' private code (`min_scripts/`) stays public only with the author's OK.
- **Infrastructure scope:** the full plan, run in parallel with the research by a separate owner.
- **Private repos:** made public before they are shown.

---

## 1. Whole-project architecture

### 1a. Research pipeline (what the project *is*)

```
W0 Foundations ──► W1 Reproduce ASF-S ──► W2 AFC pruning protocol ──► W3 TIL: Hard Freezing ──┐
(lit review,        (cifar100 port+audit,    (afcprune S0–S5:            (ASF-S_Hard_Freezing)    ├─► W5 Benchmark & Thesis
 proposal)           cifar10 from scratch,    selectors, recovery tiers,  W4 TIL: Metaplastic      │   (Split-MNIST/CIFAR-10/100 vs
                     mnist sanity, BERT)      FC fidelity)                Soft Consolidation ──────┘    PackNet, WSN, EWC; report, poster)
```

The hierarchy is **Workstream → Study → Run → Log entry**.

| Level | What it is | Example | Lives in |
|---|---|---|---|
| **Workstream** (W0–W5) | A major research thread. Stable for the whole project. | W2 AFC pruning protocol | site repo `src/content/workstreams/*.yaml` |
| **Study** | One question with a hypothesis and a verdict. Maps to an existing "stage" or "step series". | `asfs/afcprune-s1` | `<repo>/studies/<study>/study.yaml` |
| **Run** | One execution: a command, a commit, a seed and an output folder. | `20261124-server-clean_s42` | `<repo>/studies/<study>/runs/<run>/run.yaml` |
| **Log entry** | A dated lab-notebook entry (what we ran, found, and do next). | `2026-11-24 — S1 closed-form done` | `<repo>/studies/<study>/LOG.md` |

Study status vocabulary (fixed): `planned · running · closed-positive · closed-negative · closed-inconclusive · abandoned`.

### 1b. Information pipeline (how work reaches the site)

```
 work branch (messy)                       main (curated)                     site repo                 GitHub Pages
 ─────────────────                         ──────────────                     ─────────                 ────────────
 studies/<s>/LOG.md       ──study closes──► showcase/                          sync-showcase.mjs        neuropulse-co.github.io
 studies/<s>/runs/*/run.yaml  (promote)       manifest.yaml (studies+status) ─► reads registry.yaml ──► Astro build
 results CSV/JSON/PNG                         studies/<s>.md  (result page)     sparse-clones each      (schema-validated;
 study.yaml                                   posts/*.md      (blog post)       repo's showcase/        bad manifest = failed build)
                                              figures/*.png|svg
                    research repo push to main touching showcase/ ──repository_dispatch──► rebuild (also nightly + manual)
```

## 2. Unified record standard (do this first)

This lives in a new org repo **`NeuroPulse-Co/.github`**. GitHub uses that repo for the org profile and default community files. It contains:

```
.github/
  profile/README.md                 org landing page on github.com/NeuroPulse-Co (story, workstream status, site link)
  standards/RECORDS.md              the standard: hierarchy, IDs, status vocab, folder layout, promotion rule
  standards/STYLE.md                writing guide (below)
  templates/study.yaml              ┐
  templates/run.yaml                │ copy-paste templates
  templates/LOG-entry.md            │
  templates/post.md                 │
  templates/study-page.md           ┘
  tools/record.py                   one-file helper, vendored into each repo (see below)
  .github/workflows/
    validate-records.yml            reusable workflow: checks study.yaml / run.yaml / showcase manifest against schema
    notify-site.yml                 reusable workflow: repository_dispatch to the site on showcase/ changes
  ISSUE_TEMPLATE/study-proposal.md  open a Study as an issue: question, hypothesis, success criterion
  pull_request_template.md
```

Also create a **template repo `NeuroPulse-Co/research-template`**: the empty skeleton below, with `tools/record.py` and the two workflow callers already wired. Every new repo is created from it, which is how work that "starts from the middle" stays conformant.

### Per-repo layout

```
<repo>/
  README.md            what the repo is, which workstream, study table (links), how to run
  studies/
    <study-slug>/
      study.yaml       question, hypothesis, success criterion, status, owner, dates, workstream, paper targets
      LOG.md           dated entries, newest first (existing format kept)
      runs/<run-id>/   run.yaml + small outputs (csv/json/png); big artifacts stay on server (~/asfs_outputs)
      FINDINGS.md      written when the study closes: verdict + evidence + what it means
      <code…>          code may stay where it is; study.yaml points to it via `code:` paths
  showcase/            (main only) curated, public-facing copy — see §3
  tools/record.py
```

Each study folder is self-contained: its code, record files and small results all live in `studies/<slug>/`. Existing work is physically moved into this layout (see P2), not just pointed at.

### Templates (key fields)

`study.yaml`
```yaml
id: afcprune-s1                 # unique within repo; global id = <repo>/<id>
title: Does AFC-preserving selection beat simple filter scores?
workstream: W2
status: closed-negative
owner: [Dewmina Wijekoon]
started: 2026-11-10
closed: 2026-11-24
question: >                     # full sentences, no bare abbreviations
hypothesis: >
success_criterion: >            # decided BEFORE running
code: [afcprune/afcprune, afcprune/experiments/run_s1.sh]
paper_targets: {conv2net_t5_dacc: -3.78}
verdict: >                      # filled at close
key_results:                    # 1–5 headline numbers the site shows as a scorecard
  - {label: "PGI (corrected), 75.8% params removed", value: -8.4, unit: "Δ acc pts", compare: {label: paper, value: -3.78}}
```

`run.yaml` (written by `tools/record.py`, not by hand)
```yaml
id: 20261124-server-clean_s42
study: afcprune-s1
date: 2026-11-24T13:20:00+05:30
author: Dewmina Wijekoon
host: server   gpu: RTX…   commit: 20147c2   dirty: false
command: bash experiments/run_s1.sh clean_s42
seed: 42
config: {…}                     # dumped config dict
outputs: [results.csv, gate.json, alloc.json]
remote_outputs: ~/afcp_outputs/s1/clean_s42   # large files not in git
```

`LOG.md` entry. This is the existing format plus a short header line, so old entries remain valid:
```markdown
# 2026-11-24 — S1 closed-form tiers finished; PGI loses to Taylor/BN-γ/L1
Study: afcprune-s1 · Author: Dewmina · Host: server · Commit: 20147c2 · Runs: clean_s42..s44
## Run      (command / runs / tests table)
## Findings
## Next     (checklist)
```

`tools/record.py` (one file, standard library + PyYAML only):
- `record.py start <study> --tag … -- <cmd>`: creates `runs/<id>/` and writes `run.yaml` (git commit, dirty flag, host, GPU, seed, command, time), runs the command and copies the declared small outputs.
- `record.py log <study>`: appends a pre-filled LOG entry stub.
- `record.py check`: validates all study.yaml and run.yaml files. The same check runs in CI.
- `record.py promote <study>`: copies study.yaml, FINDINGS, the selected figures and a stub post into `showcase/` for the PR to main.

This generalises what already exists (`scripts/archive_run.sh` → RUN_INFO.md, and `gate.json`).

### STYLE.md (writing contract for everything that reaches the site)
- First-person plural researcher voice, friendly, complete sentences. No note-style fragments.
- Spell out every abbreviation on its first use on each page and link it to the Glossary (ASF-S, AFC, PGI, PG1, TIL, BWT, FWT, ECE…).
- Every figure gets a caption that says *what to look at* and *what it means*.
- Every result states: the question, what we expected, what happened, and why we think it happened, plus what we do next.
- Negative results are stated plainly, with the evidence.
- The seed paper is cited, never quoted at length. Method diagrams are our own.

## 3. Showcase contract (`showcase/` on main)

```
showcase/
  manifest.yaml        repo: ASF-S; workstreams: [W1, W2]; studies: [list of study ids + status + summary]
  studies/<id>.md      result page: frontmatter = study.yaml subset; body = FINDINGS in blog voice + figures + tables
  posts/<date>-<slug>.md   milestone blog post (frontmatter: title, date, authors, study, workstream, summary, cover)
  figures/<id>/*.png|svg
  data/<id>/*.csv      optional small tables rendered as HTML tables
```

The site validates all frontmatter with Astro content-collection schemas (zod). Any file that violates the contract fails the build, so the template is enforced mechanically.

## 4. Site architecture (rebuild NeuroPulse-Co.github.io in Astro, simple)

Port the existing theme from `assets/css/base.css` (colour tokens, Inter + Space Grotesk, `.card`, `.badge`, `.callout`) into one layout. Reuse `assets/js/timeline.js` and `timeline-data.js` as the Timeline page, now reading from a data file.

```
site/
  registry.yaml                     list of research repos to pull (add a repo = add a line)
  scripts/sync-showcase.mjs         sparse-clone each repo's showcase/ → src/content/{studies,posts}/<repo>/…, figures → public/
  src/content.config.ts             zod schemas: workstreams, studies, posts, glossary, team
  src/content/workstreams/W0..W5.yaml   (site-owned: title, plain-language summary, diagram)
  src/content/glossary.yaml
  src/content/team.yaml
  src/layouts/Base.astro            shared header/footer (fixes the copy-paste duplication)
  src/pages/
    index.astro          story hero + "where we are now" status board (workstreams × studies, coloured by status) + latest posts
    research/index.astro           the research pipeline diagram (§1a) with clickable workstreams
    research/[workstream].astro    workstream page: plain-language explainer + its studies
    studies/[...id].astro          study result page with scorecard (ours vs paper), figures, link to code/runs
    blog/index.astro, blog/[...slug].astro   milestone posts, filter by workstream/author
    timeline.astro                 Gantt (existing code), phases + study dates
    glossary.astro, team.astro, proposal.astro (Canva embed + our summary)
  .github/workflows/deploy.yml      on: push, repository_dispatch, nightly cron, manual → sync → astro build → Pages
```

- Diagrams: hand-drawn SVG (Excalidraw or draw.io export) stored in `figures/`, plus Mermaid rendered on the client for simple flowcharts. No server-side rendering toolchain.
- Charts: committed PNGs from the research code are the default. A CSV table component is the only "live" data rendering. Interactive charts can wait.
- Pages switches from `legacy` (branch) to a GitHub Actions build.

## 5. Execution order

**Step 0 (done 2026-11-25).** Copied this plan to `ASF-S/plan.md` so that other agents and team members can refer to it. It moves to `.github/standards/PLAN.md` in P1, and it is re-copied after each plan update.

**P1: Standard (prerequisite).** Create the `.github` repo with RECORDS.md, STYLE.md, templates, `tools/record.py` and the two reusable workflows. Create `research-template`. Write the org profile README.

**P2: Restructure existing work.** Repos are aligned one-to-one with workstreams, and all unmerged branches are folded into main so that nothing lives only on a side branch.

Target repo map:

| Repo | Workstream | Contents after restructure |
|---|---|---|
| `ASF-S` (kept, renamed in README to "ASF-S Reproduction") | W1 | studies below; `reference/min_scripts` (authors' code, the spec) |
| `AFC-Prune` (**new**, extracted from `ASF-S/afcprune/` with `git subtree split` so history is kept; its README already says it "will move to its own repo") | W2 | studies `s0-skeleton`, `s1-baselines`, later `s2`…`s5`; the `afcprune` package |
| `ASF-S_Hard_Freezing` (made public, created from the template) | W3 | empty study skeleton |
| `Metaplastic-Soft` (later, from the template) | W4 | — |
| `.github`, `research-template`, `NeuroPulse-Co.github.io` | infra | — |

ASF-S study mapping (source branch → new folder):

| New folder | Source | Status |
|---|---|---|
| `studies/cifar100-port-audit/` | `cifar_100`: cifar100/, scripts/, docs/cifar100-status.md, docs/asf-s-paper-vs-implementation.md, runs/*/RUN_INFO.md, plus main's docs/engineering-log.md | closed-negative (bugs, PG1 collapse) |
| `studies/mnist-lenet-sanity/` | `origin/mnist_LeNet`: mnist/ | to confirm |
| `studies/bert-pg-transfer/` | main: Bert/ | to confirm |
| `studies/cifar10-repro/` | `afc_prune`: cifar10/ (steps 0–7 pass, step 8 −10.50 vs −3.78) | closed-negative |
| `archive/kaggle/` | notebooks/kaggle_conv2net.ipynb | abandoned |
| `reference/min_scripts/` | authors' code | public only with the author's written OK; otherwise removed from the repo and its history |

Record-integrity rules for the retrofit: back-filled `run.yaml` files carry `backfilled: true`. Studies whose success criterion was written after the results carry `criterion: post_hoc`. Every reported number is tagged `split: val|test`.

Restructure steps, done on a `restructure` branch for you to review and merge:
1. Merge `cifar_100`, `origin/mnist_LeNet` and `afc_prune` into the branch, resolving conflicts in shared files (README, .gitignore, requirements).
2. `git mv` each line of work into its `studies/<slug>/` folder, keeping history. Fix the path assumptions that break: `run.sh`/`setup.sh`, `config.py` output roots (`ASFS_OUTPUTS` stays the server root), `scripts/run_pipeline.sh`, and test imports. Re-run each study's tests (`cifar10/tests`, `afcprune/tests` with golden.npz) to confirm nothing broke.
3. Extract `afcprune/` into the new `AFC-Prune` repo with `git subtree split`, then remove it from ASF-S with a pointer in the README.
4. In each study: write study.yaml, convert existing run outputs into `runs/<id>/run.yaml` (backfilled from LOG entries, RUN_INFO.md and gate.json), prepend the standard header to existing LOG entries (no rewriting of content), and write FINDINGS.md for closed studies.
5. Replace the stale top-level README with the repo overview and study table. Delete the merged branches after you confirm.
6. Promote each study to `showcase/`.

Server note: output folders on the server (`~/asfs_outputs`, `~/afcp_outputs`) are not moved. Only the code paths change, so the server checkout needs a fresh rsync of the new layout before the next run.

**P3: Site.** Scaffold Astro, port the theme, add schemas, the sync script and the deploy workflow. Write the site-owned content: W0–W5 explainers, glossary, team, our own ASF-S method diagram, and the proposal summary. Fix the known site issues (dead `#/approach-*` links, "six phases" vs 5, "AFS" typo, stale README).

**P4: Backfill posts.** Write one post per closed study, plus an intro post ("What we are building and why"). Since posts are per milestone and written by any member, I can draft these from the LOG and FINDINGS for the owner to edit.

**P5: Automation.** Add `notify-site.yml` and `validate-records.yml` to each research repo, and add the repository_dispatch token secret (you set this up).

## 6. P3b: Site revision (added 2026-11-25, after the first review of the built site)

### Problems found
1. **The homepage is cluttered.** Six blocks compete for attention:
   - the hero and byline
   - the tally
   - the "Why the plan changed" note
   - a six-row status legend plus a legend note
   - a 6-workstream board, where 4 rows are plans rather than studies
   - the annotated "How to read a study" record with three principles, and an empty lab-notes section.

   The impeccable critique scored it 22/40. Aesthetic and minimalist design scored 2.
2. **There is almost no visual evidence.** Only 4 figures reach the site (2 for cifar10-repro, 2 for BERT), and there are no data tables. The study pages show 1–3 key numbers. Meanwhile the repos hold the real evidence:
   - `cifar10-repro/.../step8_finetune/results.csv`: 100 rows, every method × fine-tuning mode × seed
   - the step 1–7 CSVs and PNGs
   - `AFC-Prune/s1-baselines/results/clean_s4*/results.csv`: selector × budget × recovery tier
   - the CIFAR-100 run03 baselines.

   A reader cannot see the spread across seeds, the comparison across methods, or where the paper's number sits.
3. **Lab notes have no clear job.** They are 6 drafts that are all TODO, and none is published. They duplicate the study page's question, verdict and summary. The homepage shows an empty section for them.

### Decision: what each page type is for
| Page | Job | Changes when | Written by |
|---|---|---|---|
| **Study page** (`/studies/...`) | The **record**: question, criterion, verdict, the evidence (charts, tables, figures, runs) and the reasoning. A reference you cite. | Every promote, while the study runs | `record.py promote` from study.yaml + FINDINGS.md + evidence |
| **Lab note** (`/blog/...`) | The **story**: why we asked, what surprised us, what it changes for the project. 800–1500 words, one or two figures reused from the study, then a link to the study page for the numbers. It doubles as a thesis-chapter draft. | Once, at a milestone | A named team member |

The rule: **numbers live on study pages, narrative lives in lab notes.** A lab note never introduces a number the study page does not have. Lab notes are not required for every study. They are written when there is a story worth telling, such as a milestone, a negative result or a change of plan. The nav label stays "Lab notes". Each study page links to its notes, and each note links to its study.

### Homepage: story first (decided with the user on 2026-11-26)
The impeccable pass did not fix the clutter, and the page still reads as AI-made. That means a stock landing-page layout, over-explained helper text, and generic sections such as a three-principles closer and a long legend. Negative space is fine and stays. The problem is the number of blocks and the machine-made feel, not the whitespace.

**The new homepage is a short story in three chapters, written by us in the first person, with no study table and no charts.**
1. **Opening:** the one-line research question, one sentence of who we are (the team, the department, the supervisor), and nothing else.
2. **Chapter 1, "What we set out to do":** continual learning, forgetting, and the idea of protecting what a network needs to function. It ends with the ASF-S paper as our starting point.
3. **Chapter 2, "What we found when we checked ASF-S":** this chapter tells what happened in prose, quotes one or two numbers inline with links to the study pages, and states the negative results plainly.
4. **Chapter 3, "What we are doing next":** the go/no-go on PGI, then continual learning (W3, W4) and the final benchmark. It links to `/research/` and `/timeline/`.
5. **Footer links** go to Studies, Lab notes (shown only once at least one is published) and the record standard.

Each chapter is a few short paragraphs. A chapter ends with one text link onward, not a button row.

**Removed from the homepage:**
- the study table (it lives on `/studies/`)
- the six-status legend and the post hoc / seeds note
- "How to read a study" (the annotated record and the three principles)
- the "Why the plan changed" aside (its content becomes part of chapter 3)
- the planned-workstream rows
- the verdict tally block
- the empty lab-notes section

The legend and the record explainer move to `/research/#records`, and `/studies/` links there.

**De-slop rules for the homepage:**
- No sentence that explains the interface ("Each workstream is one thread…").
- No generic headings ("Latest", "How it works").
- No more than one call to action.
- No decorative badges inside prose.
- Every sentence must say something only this project could say.

The finished page is checked with impeccable `detect` and `critique`, and then read aloud once: anything that sounds like a template line is cut.

The other pages stay as they are for now (the user's choice). The only exception is the study pages, below.

### Visual-first study pages (decided with the user on 2026-11-26)
A study page leads with pictures. Text explains them, rather than the other way round. The order is:
1. Title, status and a one-sentence verdict.
2. **Method diagram:** what we did, step by step, as an Excalidraw drawing.
3. **Evidence charts and graphs** (the `evidence:` block below). They complement the study's question directly: each chart answers part of it. Each chart has a caption saying what to look at and what it means.
4. Key results table.
5. Supporting tables and figures.
6. Reasoning (FINDINGS).
7. Runs table, collapsed.
8. Lab notes.

### Diagram protocol (Excalidraw), added to the record standard as `standards/DIAGRAMS.md`
- **Files (as built, 2026-11-26).** Each diagram is one file, `studies/<id>/diagrams/<name>.excalidraw.svg`: an SVG with the Excalidraw scene embedded and the font inlined, so it is both the picture and the editable source. There is no separate source file to fall out of date. `record.py check` fails if the file is not `.excalidraw.svg` or has lost its embedded scene. `promote` copies it to `showcase/figures/<id>/`.
- **Export (as built).** `tools/export-diagrams.mjs` runs Excalidraw 0.18's own `exportToSvg` in headless Chrome, using playwright-core installed on first run into `~/.cache/np-diagrams`. It has three modes: JSON → diagram, `--png` (a preview for checking by eye) and `--extract` (diagram → JSON).
  The `excalidraw-to-svg` package was tried and is broken with current `@excalidraw/utils`. `self-update` also fetches the export script.
- **How a human makes one.** Open the `.excalidraw` file at excalidraw.com or in the VS Code Excalidraw extension, edit it, save, then run the export.
- **How an AI agent makes one.** The agent writes the `.excalidraw` JSON directly, following these rules:
  - **Draw a real mechanism.** Every diagram answers one question, written as its caption, for example "How does ASF-S choose which filters to keep?". It shows the actual steps, data and decisions of the study, taken from the code or the LOG, never a generic box-and-arrow picture.
  - **Keep it small.** At most 12 shapes. It reads left to right or top to bottom, with one entry point.
  - **Use the house style.**
    - Shapes: `roughness: 1`, `fontFamily: 1` (Virgil/Excalifont), `strokeWidth: 2`.
    - Colours: one stroke colour (`#1e1e1e`), one accent (the site's teal) for the element the caption is about, and pale fills only. No more than three colours in total.
    - Labels are full words. An abbreviation is used only if it is in the glossary, and it is spelled out in the caption.
    - Arrows are bound to shapes, using `startBinding`/`endBinding`, so the diagram stays editable.
    - Text sits inside its shape (`containerId`), so it moves with the shape.
    - Element ids are stable and readable (`step-train`, `arrow-train-afc`), so later edits produce small diffs.
  - **Check its own work.** Export, then read the exported SVG back as an image. Check for overlaps, cut-off text, and arrows that point to nothing. Fix and repeat until clean.
  - **Hand it over for review.** Commit nothing. The study owner opens the diagram in Excalidraw, adjusts it, and approves it, because diagrams claim how our method works.
- **First diagrams:**
  - **cifar10-repro:** the ASF-S pipeline, steps 0–8 (train → activations → AFC → PG1 → contrast PCA → PGI → prune → fine-tune), with the point where our result diverges from the paper marked.
  - **cifar100-port-audit:** the authors' code path and where each bug sits.
  - **s1-baselines:** selectors × budgets × recovery tiers.
  - **mnist-lenet-sanity** and **bert-pg-transfer:** one diagram each, showing the setup.

### Evidence on study pages (needs a small change to the record standard)
- **study.yaml gets an optional `evidence:` list.** Each item has these fields:
  - `type`: `chart`, `table`, `figure` or `diagram`
  - `source`: a CSV or image path inside the study
  - for charts and tables: `filter` (rows to keep), `columns` (with display labels and units) and `group`/`x`/`y`
  - for charts: `kind`, either `dots` (per-seed dots with mean ± sd, the default) or `bars`
  - `reference`: an optional `{label, value}`, for example the paper's number
  - `caption`, which is required and follows STYLE.md: what to look at, and what it means.
- **`record.py promote`** does two new things:
  - It copies each source CSV, filtered to the declared columns and capped at 200 rows, to `showcase/data/<id>/`.
  - It always writes `showcase/data/<id>/runs.csv`: run id, date, host, seed, commit, exit code and backfilled flag, taken from the run.yaml files.

  `record.py check` validates the `evidence` block.
- **Site.** Two components draw at build time, with no chart library:
  - `EvidenceChart.astro`: an inline SVG dot or bar chart, with labelled axes, units and the reference line. It uses one accent colour plus neutral greys, works in both light and dark themes, and has a `<table>` fallback for screen readers.
  - `DataTable.astro`: a sortable-free plain table with tabular numbers and the `split` and `n` shown.

  The study page section order is the visual-first order above.

  The zod schema gains `evidence`.
- **First evidence to add:**
  - **cifar10-repro:**
    - a step 8 chart of Δ accuracy by method × fine-tuning mode, with the paper as reference
    - a steps 0–7 gate table (each step, our number, the paper's number, pass or fail)
    - the existing AFC and Pareto figures.
  - **s1-baselines:**
    - a chart of Δ accuracy by selector at the matched budget, over 3 seeds (validation data)
    - a table of the recovery tiers T0–T3.
  - **cifar100-port-audit:** the run01–03 baselines table.
  - **mnist-lenet-sanity** and **bert-pg-transfer:** a results table each. BERT keeps its figures.

### Team guide
- `standards/WEBSITE.md` in the `.github` repo. It covers:
  - what goes where
  - how to add evidence, publish a lab note, preview locally and deploy
  - what not to edit (generated files).
- The site README links to it.

### P3b steps
1. ✅ Write `standards/WEBSITE.md`.
2. ✅ **Record standard** (done 2026-11-26: record.py 1.1.0 with 27 tests, RECORDS.md Evidence, DIAGRAMS.md, export-diagrams.mjs verified, WEBSITE.md updated, tools synced to all 4 repos, all checks pass).
   - Add `evidence:` (including `type: diagram`) to RECORDS.md and the templates.
   - Update `record.py`: check, promote, runs.csv, and the diagram freshness check, with tests.
   - Write `standards/DIAGRAMS.md` and `tools/export-diagrams.mjs`, and verify the font export.
   - Sync `record.py` and the export script to every repo.
   - Add an evidence and diagram section to WEBSITE.md.
3. ✅ **Site**, content side done 2026-11-26 (evidence/runs schema, EvidenceChart, DataTable, EvidenceFigure, visual-first study page, `/research/#records`; first evidence on cifar10-repro). Division of labour, set by the user on 2026-11-26: Claude adds content, data and plain semantic markup only; the user does all visual design with impeccable).
   - Add `EvidenceChart` and `DataTable`, and extend the schema.
   - Reorder the study pages to the visual-first order, and add the runs table.
   - Move the legend and the record explainer to `/research/#records`.
4. ✅ (draft text, 2026-11-26; the user edits the text and does the design with impeccable) **Homepage.** Rewrite it as the three-chapter story and delete the removed blocks and their CSS. Draft the chapter text from the study records and FINDINGS, using numbers only from study.yaml. The user edits the text.
5. ✅ (2026-11-26; diagrams await owner review; MNIST charts wait for its outputs to be harvested from the server) **Content.**
   - Add `evidence:` blocks to the five studies, and check every number against its CSV.
   - Draw the first diagrams following the AI protocol. The study owners review them.
   - Re-promote everything.
6. **Check.**
   - Run impeccable `critique` on the homepage (target ≥ 30/40) and `detect` (0 findings).
   - Check at 375 px and 1440 px, in both themes.
   - Run the link check.
   - Read the homepage aloud once and cut template-sounding lines.

## Verification

- `python tools/record.py check` passes on ASF-S. A deliberately broken study.yaml fails it locally and in CI.
- `npm run sync && npm run build` in the site succeeds. A showcase post with a missing `authors` field fails the build with a clear schema error.
- `npm run preview`: check every page at desktop and 375px width, the status board matches the study statuses, figures load, and glossary links resolve.
- Run a link checker (e.g. `lychee`) on the built `dist/`.
- End to end: push a trivial edit to `ASF-S/showcase/` on main → dispatch fires → the deploy action runs → the change is live on neuropulse-co.github.io.

## Notes
- You make all commits and pushes. I prepare files and PR-ready changes only.
- Large artifacts stay on the server (`~/asfs_outputs`, `~/afcp_outputs`). `run.yaml` records where they are.
- Still open, to decide in P2: the status of the mnist and BERT studies (I will read their results and propose one).
- The afcprune S1 gradient tiers are still running. The restructure should land between runs so the server code is not changed mid-run.
- Restructure verification: before and after the move, `pytest` passes in cifar10 and AFC-Prune, and `git log --follow` on a moved file still shows its history.
