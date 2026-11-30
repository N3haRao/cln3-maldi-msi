# Methods: study design, processing and statistics

This document describes what the pipeline does, step by step, and why each statistical
choice was made. It contains no results. For how to run it, see
[`REPLICATION.md`](REPLICATION.md). Every parameter named here lives in `config.yaml`, and the
value used in a given run is saved in `<output_root>/metadata/provenance/`.

Contents

1. [Study design](#1-study-design)
2. [Data](#2-data)
3. [Processing workflow](#3-processing-workflow)
4. [Statistical analysis](#4-statistical-analysis)
5. [Quality checks for the design's weak points](#5-quality-checks-for-the-designs-weak-points)
6. [What the analysis cannot do](#6-what-the-analysis-cannot-do)
7. [Correspondence with the CAJAL tutorial](#7-correspondence-with-the-cajal-tutorial)
8. [Software](#8-software)

---

## 1. Study design

| | |
|---|---|
| Animals | 12 mice: 6 CLN3 knockout ("Mutant"), 6 controls |
| Tissue | one coronal brain section per animal, 10 µm, around Bregma −1.6 to −2.2 mm |
| Slides | 6 glass slides (E, F, G, I, J, K), each with one control and one knockout section |
| Position | female slides (E, F, G): control on the "Top" section; male slides (I, J, K): knockout on Top. "Top" is the left section in the exported images. The core mounted the male sections in animal-number order, which reversed them relative to the original sample sheet; the sheet now records the actual layout |
| Sex | slides E, F, G female; slides I, J, K male (both animals on a slide share sex) |
| Acquisition runs | E, F, G in runs 1, 2, 3 (one slide each); I, J, K together in run 4 |
| Ion modes | lipids negative (m/z 300 to 2,000), lipids positive (m/z 300 to 2,000), metabolites negative (m/z 50 to 750) |
| Matrix, pixel size | 1,5-diaminonaphthalene (DAN), 50 µm |

The sample sheet (`metadata/sample_sheet.csv`) lists every animal with its genotype, sex,
slide, position and run, and the imzML file for each mode. Phase 00 refuses to run if a slide
does not have exactly one control and one knockout, or if a position is missing.

**Unit of replication.** The animal. Each animal contributes one section, so there are 6
independent observations per genotype, arranged as **6 pairs** (one pair per slide). Pixels
are measurements within an animal, not replicates.

**Consequences of the layout.** Three features of the design shape the analysis:

* Two animals on one slide share the matrix coating, the instrument run and the day. This
  makes the slide a natural block, and comparing the two animals within a slide removes
  everything they share.
* Within each slide, genotype is confounded with position (Section 5.1). The direction differs
  by sex: control on Top for the females, knockout on Top for the males.
* Sex is completely confounded with acquisition run, and with slide orientation (Section 5.2).

## 2. Data

The input is the SCiLS Lab export in imzML format: one `.imzML` (XML metadata) and one `.ibd`
(binary spectra) per slide and mode, 36 files in total. The files are never modified;
the configuration loader refuses any write path inside the data folder.

Phase 01 reads every header without loading spectra and records the spectrum type, storage
mode, polarity, instrument parameters, pixel grid and m/z range. Whether spectra are profile
or centroid is also tested **from the data** (30 spectra per file), because headers can be
wrong. For this dataset the files are *processed* (each spectrum has its own m/z array) and
*centroided*. The header names a Bruker flex-series TOF instrument.

Spectra are read lazily, one batch at a time (`runtime.spectra_chunk`), so no slide is ever
held in memory in full.

## 3. Processing workflow

Each phase is a script (`scripts/NN_name.py`) that reads the outputs of earlier phases and
writes tables, figures and a short summary. Phases 03 to 09 run separately for each mode.

### 3.1 Inventory and quality control (phases 01 to 03)

* **Tissue detection.** A tissue mask is computed from the non-matrix total ion current (TIC
  minus the DAN matrix ions), smoothed, thresholded and cleaned (`qc.tissue`). The threshold
  method "auto" uses Otsu's method, but switches to the lower class boundary of a three-class
  Otsu split when that fills holes inside the sections (this happens when the imaged area
  barely extends past the tissue, so that Otsu separates white from grey matter instead of
  tissue from glass). Three pixels (150 µm) at every tissue edge are excluded from statistics
  (`erode_edge_px`), because edge pixels mix tissue and glass and showed bright-rim artefacts.
* **Section split.** The two largest tissue pieces are assigned to the two animals. The
  direction of the split (sections above each other or side by side) is detected from the
  data (`split_axis: auto`); for this dataset the sections are side by side. The left
  section is the sample sheet's "Top" (`top_is_low_index: true`); which animal is at Top comes
  from the sample sheet. If the image detection names the wrong section Top, a slide can be
  reversed individually with `flip_slides`; if the sheet has the wrong animal at a position,
  the sheet is corrected instead. A split line can be forced with `manual_split`.
* **Mass accuracy.** Abundant, well-known ions (for example PI 38:4, PE 40:6 and the main
  sulfatides in lipid negative mode, PC 34:1 adducts in positive mode, taurine and glutamate in
  the metabolite mode), defined by formula in `reference/calibrants.yaml`, are located on each
  slide's mean spectrum, and their ppm error is measured. The per-slide median error is used to recalibrate that slide in
  phase 04, and the spread of errors sets the annotation tolerance in phase 05.
* **Position gradient.** See Section 5.1.

### 3.2 Peak list and data matrix (phase 04)

1. A mean spectrum is computed for each of the 12 sections. Because the data are centroided
   and processed, the centroids are binned on a ppm grid (`qc.bin_ppm` = 2 ppm) before
   averaging.
2. Peaks are picked on each section's mean spectrum (signal-to-noise ≥ `peaks.snr` = 5, noise
   from a rolling median). The peak centre is refined by fitting a parabola to the log
   intensities of the top three points.
3. Each slide's peak positions are shifted by its own calibration offset, then peaks from
   all sections are grouped when they lie within the alignment tolerance.
4. A consensus peak is kept if it was picked in at least half of the sections
   (`min_section_fraction` = 0.5) and is present in at least 1% of tissue pixels
   (`min_pixel_fraction`). There is no cap on the number of peaks (`max_peaks: null`): every peak that passes these filters is kept, so weak but real lipids are not lost. (Until November 24, 2026 the 4,000 strongest were kept, and all three modes reached that cap.)
5. Every kept peak is integrated in every tissue pixel (sum of intensities inside the peak
   window), giving a pixels × peaks matrix per mode. DAN matrix peaks are moved out of the
   matrix into separate columns, so they do not enter normalization or statistics. So are
   *matrix-like* peaks: those whose signal on the bare glass is at least half their signal on the
   tissue (median over slides; `peaks.matrix_filter`), which catches DAN clusters and adducts
   that the list of known matrix ions misses.

### 3.3 Annotation (phase 05)

Lipids are annotated at **sum-composition level** (for example "HexCer 42:2;O2", meaning a
hexosylceramide with 42 carbons and 2 double bonds in total, and two oxygens on the sphingoid
base). A library of candidate compositions is generated from class rules in
`reference/lipid_classes.yaml` (an anchor formula plus CH2 and H2 increments), so every
candidate has an exact elemental formula. Compositions whose formula is absent from LIPID MAPS
are removed. For the metabolite mode, HMDB (or the curated list in
`reference/metabolites_curated.csv`) is added.

The rules cover 37 classes plus a few fixed species: the main glycero- and sphingolipid classes,
lyso forms, gangliosides (GM1, GM2, GM3, GD1, GD2, GD3, GT1), cardiolipins, PIP and PIP2,
acylcarnitines, Hex3Cer, lyso-sulfatide, psychosine, sphingosine and S1P. Classes added after
the first results carry a small ranking penalty, so on an exact-mass tie the established class
wins (the other stays listed as a candidate). PE-ceramide and ceramide-1-phosphate are left out
of the rules on purpose: they have exactly the formulas of sphingomyelin and ether-LPC species
(for example PE-Cer 38:1 [M−H]⁻ = SM 36:1 [M−CH3]⁻), which are far more abundant in brain.

**Second pass.** Peaks that the rules (and, in the metabolite mode, the curated list and HMDB)
leave unnamed are matched against every LIPID MAPS structure and every SwissLipids species
(`annotation.second_pass`), with the same adduct rules and a sanity range for chain lengths.
These names are marked in `annotation_source`, are never tagged as hypothesis classes, and
should be treated as leads.

**Brain evidence (Lipid Brain Atlas).** Every name is also scored against the mouse-brain
lipid tables published with the Lipid Brain Atlas ("The lipidomic architecture of the mouse
brain", Nature 2026, doi:10.1038/s41586-026-11050-0, CC BY 4.0; stored in
`reference/lamanno2026/`, built by `scripts/tools/build_lamanno_reference.py`). The score
follows the paper: seen by LC-MS/MS in mouse brain 8 points (their tandem MS table or their
quantitative whole-brain HILIC-MS/MS), by LC-MS 2 (their HILIC and reverse-phase lists), in
each published brain dataset 1 (Fitzner et al. LC-MS; Vandenbosch et al. MALDI-MSI), in their
own MALDI peaks (positive mode, within 5 ppm, their score > 4) 1, database only 0. Their
METASPACE term is left out, because that FDR describes their data. `confidence_tier` is
high (score > 4), medium (2 to 4), low (1), database only (0, but the class is covered by
their tables), or not covered (no table covers the class: gangliosides, LSM, metabolites; no
verdict either way). Applied to the paper's own MALDI peaks, this scoring makes the same call
(score > 4 or not) as theirs for 721 of 824 single-name peaks; the rest differ where their
METASPACE term or per-adduct counting tipped the balance. The evidence shows that a lipid
exists in mouse brain, not that our peak is that lipid.

**Ambiguous peaks.** When several compositions fit a peak, all in classes that the paper's
quantitative whole-brain LC-MS/MS measures, the one holding more than 80% of the candidates'
summed abundance (nmol%, mean of 8 mice) is reported, as in the paper (`resolved_by =
molar_fraction`); a candidate of a measured class that was not detected counts as 0. Only
candidates in the same ionization regime are compared: if a default adduct ([M−H]⁻) competes
with a class-specific one ([M−CH3]⁻ of a choline lipid), only the default ones count, since
abundance says nothing about how poorly PC ionizes in negative mode. Otherwise the ranking's
choice stays and the peak keeps all its candidates.

A peak matches a candidate if the ppm error of some (candidate, adduct) is within the
tolerance from phase 03. Adducts follow ion chemistry:

* negative mode: [M−H]⁻ by default; gangliosides also [M−2H]²⁻; choline lipids (PC, SM, LPC,
  LSM) only as [M+Cl]⁻ or [M−CH3]⁻, because they have no acidic proton. This rule matters:
  "SM 35:1 [M−H]⁻" has exactly the formula of SM 36:1 [M−CH3]⁻, so allowing [M−H]⁻ for SM
  would invent odd-chain sphingomyelins;
* positive mode: [M+H]⁺, [M+Na]⁺, [M+K]⁺; sulfatides are excluded (they are anions).

Every peak also gets flags: **ambiguous** (more than one composition fits), **isotope** (the
peak is the ¹³C M+1 of a lower-mass peak; isotope peaks are never tested), and **type II
overlap** (the M+2 isotope of a species with one more double bond could fall inside the
peak). Peaks of the classes the study is about get a **hypothesis tag** (`hypotheses` in the
config): accumulated (Cer, HexCer, Hex2Cer, gangliosides, LSM), depleted (SM, sulfatide), and
secondary (BMP/PG, glycerophosphodiesters, sterols).

### 3.4 Normalization (phase 06)

Each pixel is divided by a size factor: TIC (sum of all kept non-matrix peaks), RMS, or median.
The methods are compared by how much slide-to-slide variation remains: for every peak, the 12
section means are log-transformed, and the partial R² of slide (after genotype) is computed.
**TIC is used for all statistics, and this was fixed before any genotype result was
examined** (`normalization.for_stats`), so that the method cannot be chosen to favour a result.
Batch-corrected embeddings (for example Harmony) are used only for plots, never for tests.

### 3.5 Registration to the Allen atlas (phase 07)

Each section is aligned to the Allen Mouse Brain Common Coordinate Framework (25 µm, via
brainglobe) with SimpleITK:

1. **Guide image.** A lipid image that outlines white matter. Sulfatides do this most sharply,
   but they are lower in the knockout, so knockout sections had weaker contrast and fitted
   worse (G_435 had the poorest internal fit of the 12 sections, and its atlas white matter
   came out at half the share of every other section). Since November 23, 2026 the guide is
   chosen to be genotype-neutral (`guide_ion: neutral`), without using genotype labels: among
   the brightest quarter of the annotated peaks, those whose pixel image correlates with the
   sulfatide image (r >= 0.5, within sections) and whose mean differs by no more than 0.2 log2
   (about 15%) between the two sections of every slide; the one with the smallest such
   difference is used. Candidates and their scores are in
   `results/07_register/<mode>/guide_candidates.csv`. If none qualifies, the sulfatide is used.
   A lipid name, an m/z or an optical scan can be given instead. On this data set the screen
   found no non-sulfatide lipid with r >= 0.6 in negative mode; the best stable white-matter
   lipid is PC 36:1 [M+K]+ in positive mode (r = 0.56, Top/Bottom within 13% on every slide,
   against up to 39% for the sulfatide), so registration is done on positive mode with that ion,
   named in the configuration.
2. **Search.** Coronal atlas planes are tried across the expected anteroposterior range in
   0.1 mm steps, each from four starting rotations (0°, 90°, 180°, 270°).
3. **Fit.** Similarity, then affine transform, with Mattes mutual information as the metric.
   The best plane and rotation (by normalized cross-correlation) is then refined with a
   B-spline (1 mm control-point grid). The B-spline result is kept only if it does not reduce
   the overlap.
4. **Quality.** The Dice coefficient between the tissue mask and the warped atlas outline
   (0 = no overlap, 1 = perfect). Sections below `min_dice` = 0.8 do not get atlas regions. Phase 09 also reports any section whose
   share of an atlas region is outside 0.6 to 1.67 times the median section (a sign of a poor fit),
   and sections listed in `differential.exclude_sections_from_regions` are left out of the
   atlas-region tests.

Warped atlas labels give each pixel an Allen structure. The regions used are white matter
("fiber tracts"), corpus callosum, isocortex, hippocampal formation and thalamus, each with all
descendant structures. The three modes were exported on the same pixel grid, so the
registration is done once (lipid positive mode, `registration.reuse_from`) and the same
regions are applied to the other modes after checking that the pixels match.

### 3.6 Spatial exploration (phase 08)

This phase describes spatial structure. It does not test genotype.

* **Moran's I** per peak and section, on a 6-nearest-neighbour graph of pixel positions,
  with a permutation p-value (199 permutations). A peak counts as spatially structured if
  I ≥ 0.4 in at least half of the sections (0.4 is the Lipid Brain Atlas threshold; it was
  0.3 before).
* **Lipid programs.** Non-negative matrix factorization (NMF) of the structured peaks,
  trained on control pixels only, with the number of programs chosen at the elbow of the
  reconstruction-error curve. Before NMF, each peak is divided by its per-slide median so
  that the programs follow anatomy rather than slide-to-slide intensity differences
  (exploration only).
* **Lipid territories.** Leiden clustering of the program activities of a control
  subsample, then transferred to every pixel (remaining controls and all knockouts) by a
  k-nearest-neighbour vote. Training on controls only means the knockout cannot shape the
  territories. Territories are used as additional regions in phase 09.

## 4. Statistical analysis

### 4.1 Per-animal summaries

For every region (whole section, each atlas region, each territory) and every peak:

1. take the TIC-normalized intensity of the animal's pixels in that region, excluding edge
   pixels;
2. average them, giving **one value per animal** (at least `min_pixels_per_unit` = 20 pixels
   are required, otherwise the value is missing);
3. take log2 (a pseudocount of half the smallest positive mean is added only for peaks where
   some animal's mean is exactly 0).

Averaging first is what makes the animal the unit. Testing pixels directly would treat
thousands of measurements from one brain as independent and give meaninglessly small p-values
(pseudoreplication).

### 4.2 The primary test: paired t-test

For each slide *s*, the difference d<sub>s</sub> = log2(Mutant<sub>s</sub>) − log2(Control<sub>s</sub>).
With 6 slides there are 6 differences. The primary test is a one-sample t-test of the mean
difference against 0 (equivalently, a paired t-test), with 5 degrees of freedom.

* **log2 fold change** = mean of the d<sub>s</sub>. 0 means no change, +1 doubling, −1 halving;
  −0.5 is about 29% lower.
* **95% confidence interval** = mean ± t<sub>0.975, n−1</sub> × SD / √n.
* A test is run only if at least `min_pairs` = 5 slides have both animals measured.

**Why paired.** The slide is a block: the two animals on a slide share the coating, the run
and the day, and in this dataset the slide explains most of the variance between sections
(phase 06 reports the partial R²). Subtracting within the slide removes that shared component,
so the test compares genotypes against the within-slide noise only. An unpaired test (6 vs 6)
would include the slide variance in its error term and lose power. The paired t-test is
mathematically identical to the linear model `log2 ~ genotype + slide` with slide as a fixed
block. When the slide effect happens to be small, an unpaired test can give a slightly lower
p-value, but the paired test is the one that matches how the samples were processed.

**Why a t-test on log values.** Intensities are positive and multiplicative (a lipid that is
"20% higher" is higher by a ratio), so log differences are roughly symmetric and the t-test's
assumptions are reasonable. The t-test uses the size of the changes, not only their sign,
which matters with 6 pairs.

**Why not a mixed model.** The model `log2 ~ genotype + (1 | slide)` is the textbook
alternative. With only two animals per slide, its slide-variance estimate collapsed and it
reported implausibly small p-values (far below the paired t-test on the same numbers). It is
off by default (`run_mixedlm: false`).

### 4.3 Single peaks: the moderated t-test

For single peaks, significance is decided by the **empirical-Bayes moderated paired t-test**
(`single_peak_test: moderated`), the method behind limma. With 6 pairs, each peak's variance
rests on only 5 degrees of freedom, so some peaks get very small variances by chance (false
positives) and others very large ones. The moderated test estimates a common prior variance
from all peaks in the region and shrinks each peak's variance towards it, adding d0 prior
degrees of freedom (reported as `df_prior`). The test statistic is the paired t with the
shrunken variance, on n − 1 + d0 degrees of freedom. On simulated null data it keeps the
nominal false-positive rate, and it detects consistent effects more often than the plain paired
t-test. The plain paired t (`p_ttest`, `q_all_ttest`) is always reported next to it.

### 4.3b Robustness checks reported next to every test

* **Exact Wilcoxon signed-rank test** on the 6 differences. It ranks the differences, so it
  does not assume normality and shows whether one extreme pair drives a t-test result. With
  6 pairs, the smallest possible two-sided p-value is 2/64 = 0.031, so it cannot survive the
  multiple-testing correction on its own; it is a check, not a test for calling hits.
* **Sign test (binomial)**: how many of the pairs go up, compared with 50:50. It ignores the
  size of the changes and has the same floor of 0.031.
* **Gradient-corrected test**: the same paired test after subtracting each slide's technical log2
  ratio predicted from the off-tissue position gradient (`log2fc_gradient_corrected`,
  `p_gradient_corrected`; Section 5.1).
* **Normalization check** (class tests): the same tests with median instead of TIC
  normalization (`*_median_norm` columns), from the size factors phase 06 stores.
* **Number of pairs in the direction of the mean** (`n_pairs_up`) and every pair's own
  difference (`pair_<slide>` columns in the class tests).

### 4.4 Multiple testing

p-values are corrected with the Benjamini-Hochberg false discovery rate procedure. The
corrected value is the q-value, and q < 0.05 (`fdr_alpha`) is called significant. Families,
all set before looking at results:

* **single peaks, targeted**: within each region, only the peaks with a hypothesis tag;
* **single peaks, untargeted**: within each region, the peaks that pass the Lipid Brain
  Atlas feature QC (`untargeted_peaks: lamanno`, `src/cln3msi/featureqc.py`): monoisotopic,
  annotated in some database, spatially structured (Moran's I above), more signal on tissue
  than on bare glass (off/on-tissue ratio < 1), and one adduct per lipid. For the last rule,
  ions with the same name whose pixel intensities correlate (r ≥ 0.5) are one lipid; the
  ion with the fewest zero pixels (then the most signal) is kept. Ions that do not correlate
  are all kept and flagged, since one is probably a different compound. None of these rules
  looks at genotype. Peaks that fail are still tested and reported, without a `q_all`, and
  the matrix itself is not changed (normalization is unaffected). Per-peak flags are in
  `feature_qc.csv`. Before this, the family was "annotated or structured";
* **class-level and ratio tests**: one family per mode (Section 4.5);
* **primary endpoints**: a short list of class-level outcomes named in advance
  (`class_tests.primary`), corrected only among themselves (`q_primary`). This is the family with
  real power at n = 6; everything else is exploratory.

Every result also carries `large_effect` = |log2FC| ≥ 0.2 (about 15%), the effect-size
threshold the Lipid Brain Atlas used. It is a flag next to the q-value, not a filter.

### 4.5 Class-level and ratio tests

Single lipids are numerous and noisy. The class tests add up the species of one class per
animal and region (for example all sulfatides, all gangliosides, the three
glycerophosphodiesters), and also test ratios within the same animal and region (for example
sulfatide / (PE+PI+PS), GPI / LPI, HexCer / Cer). The paired t-test, the robustness checks and a
single BH family per mode are applied as above.

Ratios have a specific advantage here: two lipids measured in the same pixels share the
pixel's matrix coating, ionization conditions and normalization factor, so those cancel in the
ratio. The list of classes and ratios is in `config.yaml` (`class_tests`) and was fixed before
the genotype results were examined. Species with ambiguous class assignments, isotope peaks and
species detected in fewer than `min_sections` = 10 sections are excluded; the members of every
class are listed in `class_members.csv`.

Two additions report on the same tests without changing them. `n_species_high_evidence`
counts the members with Lipid Brain Atlas evidence above 4. The feature-QC sensitivity
(`log2fc_featureqc`, `p_featureqc`, `n_species_featureqc`) repeats every class and ratio
test using only species that pass the feature QC of Section 4.4; in positive mode this also
stops one lipid being counted once per adduct. The class definitions and primary endpoints
themselves stay as fixed in advance.

**Precursor-to-product ratios** (`reaction_tests.csv`, exploratory, own BH family per mode).
For sphingolipid steps that keep the ceramide backbone, the product / precursor ratio of the
same backbone is tested per animal, for example HexCer 42:2;O2 / Cer 42:2;O2 (Ugt8, the
galactosylceramide synthase of myelin), SHexCer / HexCer (Gal3st1, sulfatide synthesis),
Hex2Cer / HexCer and SM / Cer. Two lipids ionize differently, but in a comparison of log
ratios between genotypes that constant cancels, so each ratio indexes one enzyme step. Steps
and regions (whole section, white matter) are set in `class_tests.reactions`; only backbones
with both species among the usable species are tested. Lyso / diacyl glycerophospholipid
steps are left out on purpose: one sum composition maps to many lyso species, and in MALDI
the in-source loss of a chain from PC produces LPC-like ions.

### 4.6 Sex

Both animals on a slide are the same sex, so **sex cancels in the within-slide difference**:
the paired analysis is already adjusted for it, and sex cannot be added as a separate
covariate. What can be asked is whether the genotype effect differs between the sexes (the sex
× genotype interaction). This is tested as a Welch t-test of the 3 female pair differences
against the 3 male ones (`p_sex_difference_exploratory`, with `log2fc_Female` and
`log2fc_Male`), and summarized as I² (`I2_sex`, 0 = the sexes agree, near 1 = they clearly differ). Because all females were run in runs 1 to 3 and all males in run 4, this is
equally a run × genotype comparison. It is also a slide-orientation × genotype comparison:
the knockout is the Bottom section on the female slides and the Top section on the male
slides, so a technical top-to-bottom trend would add to the apparent sex difference. It is
reported as exploratory only.

### 4.7 Lipizones (phase 09b, exploratory)

Following the Lipid Brain Atlas, pixels were grouped by their lipid profile without genotype
labels. Features were the peaks passing the feature QC (section 4.4). Each peak was divided by
its per-slide median (both sections of a slide pooled, so the within-slide genotype difference
is kept), log-transformed (log1p) and z-scored; principal component analysis (30 components)
and k-means clustering (40 clusters) were fitted on 5,000 pixels from each Control section,
and Ward linkage of the 40 cluster centres gave nested coarser levels (12 and 4). Every pixel,
including all knockout pixels, was then assigned to its nearest cluster. Training on Controls
only keeps the knockout from defining its own clusters (reference mapping, as for the 08
territories). Each lipizone was described by its marker lipids (mean z-score) and its overlap
with the registered atlas regions.

Genotype was compared per animal: (1) each animal's share of its section in each lipizone,
log2-transformed, paired t-test over slides, one BH family per level; (2) the mean of each
feature inside each lipizone at levels 4 and 12, moderated paired t, BH within each lipizone
and over the level; (3) class totals and ratios inside lipizones (section 4.5 definitions),
one BH family per level. Because a lipizone's own marker lipids decide which pixels belong to
it, tests (2) and (3) partly condition on the outcome; they are reported as exploratory, and
the atlas-region tests, whose regions come from anatomy alone, remain the main analysis.

### 4.8 Design checks: sexes separately, sex as a covariate, unpaired, PCA (phase 09c)

Requested as sensitivity analyses of the main paired test (4.3), from the same per-animal log2
means, per atlas region, for single peaks and for the class totals and ratios:

* **Each sex alone:** moderated paired t over the 3 female pairs (slides E, F, G) and over the 3
  male pairs (I, J, K).
* **Sex as a covariate (paired):** the 6 within-slide differences regressed on sex (coded ±½):
  the intercept is the genotype effect averaged over the sexes, the slope the female-minus-male
  difference (sex × genotype interaction). Sex itself cancels within a slide.
* **Unpaired:** Welch t-test of the 6 knockout against the 6 control animals, ignoring the slide,
  and a linear model log2 ~ genotype + sex over the 12 animals.

BH within each analysis and region over the same peaks as 09 (untargeted family plus
hypothesis-tagged peaks); class features one family per mode. **PCA** of the animals' profiles
(feature-QC peaks, log2, z-scored) per region: all animals, after subtracting each slide's mean
(what the paired test compares), and each sex alone; for every component the share of its
variance explained by genotype, sex and slide (one-way R²).

With 3 pairs per sex, power is very low, and the sex comparison is confounded with run and
slide orientation (Sections 5.1 and 5.2). The unpaired tests keep the slide-to-slide noise
that pairing removes. None of these replaces the paired test as the main result.

### 4.9 Females alone, the male labels, and the lipid set (phase 09d)

Decided on November 23, 2026: the female pairs are analysed on their own, the male labels are
checked against the molecular signature, and only paired comparisons are reported.

* **Lipid set.** The quality-controlled ions of the two lipid modes (4.4) that carry a shorthand
  lipid name, one ion per lipid (the brighter one where a lipid passes in both modes or with two
  adducts): 161 unique lipids in this data set.
* **Females.** For each region, the three within-slide log2 differences (slides E, F, G) are
  tested with the moderated paired t over the lipid set, BH within the region. Class totals and
  ratios use the paired t, BH within each mode.
* **Males.** The same tests for slides I, J and K under each candidate labelling: the sample
  sheet as corrected from the records (I, J and K swapped) and the flipJ labelling (only J
  swapped). Because per-animal means do not depend on labels, the second labelling is obtained
  by exchanging the genotypes of I and K, with no rerun of the earlier phases.
* **PCA labelling of the males (November 25, 2026).** The male-label PCA and the hallmark
  metabolites showed slide I holding two Controls and slide K two knockouts (cKO-421 and cKO-420
  the reverse of the sample sheet, pending genotyping). Under this labelling (`pca`) the knockouts
  are 418, 420 and 423 and the Controls 421, 422 and 424. Slide J stays a within-slide pair; I and
  K are paired across slides by position (I_421 with K_418, both Top; I_422 with K_420, both
  Bottom), all four imaged in the same run. Cross-slide pairs do not remove slide-to-slide
  differences, so these two pairs are noisier than a within-slide pair.
* **Do the males follow the females?** For the lipids significant in females in each region,
  the male fold change is plotted against the female one under each labelling, with the Spearman
  correlation, the share moving in the same direction (binomial test against 50%) and the slope.
  The right labels should give a clear positive trend even where single male lipids are not
  significant. The PCA labels were chosen from the female signature, so some agreement is
  expected by construction; the CLN3 hallmark metabolites GPI and GPG, which are not in the
  lipid set, are tabulated per male section as an independent check.
* **Four-quadrant comparison.** Female against male log2 fold change per lipid and region,
  classed as significant in both sexes in the same direction, in both but opposite, in one sex
  only, or in neither (q < 0.05 in each sex's own test; also shown at nominal p < 0.05).
* **Region areas (females).** Each region's share of the section's pixels is compared between
  the knockout and Control sections on each slide (white matter, cortex, hippocampus, thalamus,
  and the rest of the section as "other"; these atlas regions do not overlap). Because the
  whole-section mean is the area-weighted mean of the region means, the whole-section test is
  repeated with each knockout section's region means weighted by the Control section's region
  shares (log2 sum(s_Ctl m_KO) minus log2 sum(s_Ctl m_Ctl)). The part due to the area difference
  alone (log2 sum(s_KO m_Ctl) minus log2 sum(s_Ctl m_Ctl)) is reported as well. If the hits
  survive the adjustment, a difference in cutting level or tissue loss does not explain the
  whole-section result.
* **Male labels from the molecular signature.** PCA of the female Controls with the six male
  sections (lipid set, log2, z-scored), per region, labelled by slide and animal (for example
  K_418); and a signature score per male slide: the Spearman correlation between its
  Top-minus-Bottom profile and the mean female knockout-minus-Control profile. The score is a
  within-slide difference, so it is not affected by the male run being imaged separately.
* **Annotation tables.** For the lipid set: counts per brain evidence tier (scored as in the
  Lipid Brain Atlas: LC-MS/MS 8 points, LC-MS 2, each published brain data set 1; high > 4,
  medium 2 to 4, low 1, database only 0, not covered when no atlas table covers the class), per
  annotation source (class-rule composition with its formula found in LIPID MAPS; second-pass
  LIPID MAPS or SwissLipids match; curated list) and per kind of atlas evidence.

## 5. Quality checks for the design's weak points

### 5.1 Genotype and position: the gradient check

Within a slide the two genotypes occupy the two positions: control on the left (Top) on the
female slides, knockout on the left on the male slides. A technical trend across the slide
(uneven matrix coating, instrument drift during the raster) therefore looks like a genotype
effect on each slide. Because the direction is opposite in the two sexes, a trend common to all
slides partly cancels in the pooled paired estimate (3 slides each way), but it cannot be
separated from a sex difference in the genotype effect. Two measures limit the risk:

1. **Gradient check (phase 03).** Off-tissue pixels contain matrix but no tissue, so any trend
   in their signal along the split axis is purely technical. A robust (Theil-Sen) slope of the
   log off-tissue matrix signal against position is fitted per slide, and converted into the
   log2 ratio that this trend alone would produce between the two section centres, signed by
   where the knockout sits on that slide. In phase 09, a result with the same sign and less
   than `flag_ratio` = 2 times the mean predicted ratio over slides (the mean, like the log2
   fold change itself) is flagged `could_be_position`. This is a warning, not a correction. As a sensitivity check,
   every test is also repeated after subtracting each slide's predicted ratio (Section 4.3b).
2. **Ratios** (Section 4.5) cancel a trend that scales all signals in a pixel.

### 5.2 Sex and run

Sex, run and slide orientation vary together (Section 4.6). No model can separate them; sex
results are descriptive and labelled exploratory.

### 5.3 Slide consistency check (possible label swaps)

For each slide, the log2(Mutant/Control) of every tested peak forms a "difference profile".
If labels are correct, the slides share the genotype effect, so their profiles correlate
positively (or are at least not negatively correlated). Phase 09 computes the Spearman
correlation of the profiles between every pair of slides, in whole section, white matter and
cortex (`pair_check`). A slide is flagged if its median correlation with the other slides is
below −0.3 in at least half of these regions. A purely positional artefact would push every
slide in the same direction, so a sign reversal confined to one slide is what a swap of its two
sections would look like.

The pipeline **never relabels a slide** on the basis of this check: choosing labels from the
results would be circular. It reports the flag and, as exploratory extra columns, the class
tests with the flagged slide left out and flipped. Only independent records (sectioning or
mounting notes, the slide's loading orientation, the region names in the SCiLS project) can
justify correcting the sample sheet.

In this dataset the check flagged slide J in all three modes under the original sample sheet.
The sectioning records then showed that the core had mounted every male slide in
animal-number order, putting the knockout on Top; the sample sheet was corrected for slides
I, J and K. Under the original sheet slides I and K showed almost no genotype signature, so
their correction changes little, while J's restores agreement with the female slides.

## 6. What the analysis cannot do

* **Identify isomers.** Annotation is by accurate mass (MS1) only. BMP and PG, galactosyl- and
  glucosylceramide, odd-chain and ether lipids, and some adducts of one class and protonated
  ions of another cannot be distinguished. On-tissue MS/MS or LC-MS/MS of adjacent sections
  would be needed.
* **Quantify absolutely.** MALDI intensities are relative and depend on local ion suppression.
* **Separate genotype from position within a slide, or sex from run and orientation**
  (Sections 5.1 and 5.2).
* **Detect small effects with 6 pairs.** Effects need to be consistent in nearly every pair to
  survive correction.

## 7. Correspondence with the CAJAL tutorial

| CAJAL tutorial notebook | Phase | Difference |
|---|---|---|
| 01 Mass spectra and data | 01 to 04 | header and data checks, per-slide QC, recalibration, one peak list across 12 sections |
| 02 Annotation | 05 | class-rule library filtered by LIPID MAPS, ion-chemistry adduct rules, isotope and overlap flags |
| 03 Normalization (uMAIA) | 06 | TIC/RMS/median compared; uMAIA optional in a separate environment |
| 04 Anatomy (Allen) | 07 | automatic plane search and B-spline registration, Dice QC |
| 05 Embedding, 06 Clustering and transfer | 08 | Moran's I, seeded NMF on controls, Leiden territories transferred by kNN |
| 07 Clustering and differential | 09 | per-animal paired tests instead of pixel-level comparisons; class tests; slide consistency check |
| 08 Multimodal (XGBoost, SHAP, GO) | not used | not appropriate with 6 pairs |

## 8. Software

Python 3.11 with the versions pinned in `requirements.txt` (numpy, scipy, pandas, anndata,
pyimzML, lxml, scikit-image, scikit-learn, statsmodels, SimpleITK, brainglobe-atlasapi, igraph,
leidenalg, matplotlib). Reference data: LIPID MAPS Structure Database, HMDB and SwissLipids (downloaded and
cached by phase 00), the Allen Mouse Brain CCF at 25 µm (`allen_mouse_25um` via brainglobe).
Random steps (permutations, subsampling, NMF initialization) use `runtime.seed` = 0, so a rerun
of the same code and config gives the same numbers.
