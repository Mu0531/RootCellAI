## Title Page

# Root cap assignments and endodermal cell retention vary across single-cell studies of Arabidopsis roots

Short title: Tissue bias in root cell annotation

Mu Liang

Independent Researcher, Beijing, China

Corresponding author: Mu Liang, Independent Researcher, Beijing, China. Email: mu@stillmargin.com

The author responsible for distribution of materials integral to the findings presented in this article in accordance with the policy described in the Author guidelines is: Mu Liang (mu@stillmargin.com).

ORCID: 0009-0009-6996-8611

Keywords: Arabidopsis thaliana, root cap, endodermis, single-cell annotation, label transfer, selective prediction

## Abstract

In one of four single-cell studies of Arabidopsis thaliana roots, boosted trees assigned 82% of cells labeled as columella to the lateral root cap. In another study, the predominant disagreement reversed, with 77% of cells labeled as lateral root cap assigned to columella. When the ResidualMLP neural network filtered cells by confidence, endodermal cells were overrepresented among retained cells in two studies and underrepresented in the other two. Even when the reference lacked a root cap tissue, many of its cells passed the confidence cutoff under the neighboring label. In five additional studies, we compared boosted trees with ResidualMLP under a protocol fixed before testing. At 90% acceptance of cells from represented tissues, trees scored by their largest raw output rejected 76.2% of cells from missing tissues, compared with 59.8% for the network. The absolute gap between endodermal and overall acceptance widened beyond the prespecified limit, leaving the primary hypothesis unconfirmed. LightGBM scored by calibrated maximum softmax probability was a prespecified secondary comparator. When we applied the four numerical criteria post hoc, this combination and three others met them all. Among these four, ResidualMLP with Mahalanobis distance rejected the most cells from missing tissues. Before comparing roots across studies, researchers should check which tissues the reference includes, report retention by tissue and verify ambiguous root cap assignments with independent evidence.

## Introduction

Comparing columella cells across root atlases assumes that the label identifies comparable populations. Yet laboratories differ in which root segments they sample, how they prepare protoplasts, how deeply they sequence each cell and where they draw tissue boundaries (Denyer et al., 2019; Shahan et al., 2022; He et al., 2024; Eekhout et al., 2026). The same expression profile may therefore receive different labels across atlases.

Even when two atlases use the same labels, a confidence cutoff can change the composition of the sample. Most annotation benchmarks measure how often a classifier recovers a reference label (Abdelaal et al., 2019). For comparisons of tissue abundance or gene expression, it also matters which cells the classifier leaves unassigned. A probability that tracks accuracy in one study may transfer poorly to another (Guo et al., 2017; Yu et al., 2022). Moreover, a rule that retains the intended fraction of cells overall can disproportionately exclude one tissue (Jones et al., 2021; Rabanser and Papernot, 2025).

In four Arabidopsis root studies, we traced disagreements between columella and lateral root cap labels and measured endodermal retention. To test how classifiers handle an incomplete reference, we withheld one tissue from training and evaluated predictions in a separate study, a key safeguard in benchmarking plant models (Fernandez Burda et al., 2026). In five additional studies, we tested whether boosted trees could reject more cells from missing tissues than a neural network while limiting errors, preserving endodermal representation and transferring cutoffs between studies.

## Materials and methods

### Study selection and tissue labels

Of the 30 scPlantDB entries screened (He et al., 2024), 14 covered Arabidopsis thaliana roots. Four studies formed the diagnostic cohort (Ryu et al., 2019; Denyer et al., 2019; Zhang et al., 2019; Wendrich et al., 2020). We excluded SRP330542, which comprised receptor mutants and rescue lines (Graeff et al., 2021). Removing mutant libraries from the diagnostic cohort left nine untreated wild-type or developmental reporter libraries. After deduplication and removal of conflicting records, eligible cells had at least 200 detected genes and a positive unique molecular identifier (UMI) count across 32,241 Arabidopsis Genome Initiative (AGI) loci (Supplemental Figure S1 and Supplemental Table S1).

Of 60,324 cells that passed these filters, 52,384 carried one of six labels shared across studies (columella, cortex, endodermis, epidermis, lateral root cap [LRC] and stele). We assessed the remaining 7,940 cells separately because they did not constitute a single unseen tissue. Of these cells, 96.8% carried cell-cycle, meristematic, unassigned or broad root cap labels, and the rest belonged to the stem cell niche. Among endodermal cells, only one study had at least 50 cells expressing two or more of six suberin-associated loci (Serra and Geldner, 2022), so we report subgroup counts alone (Supplemental Figure S2).

Five additional studies (Jean-Baptiste et al., 2019; Shulse et al., 2019; Shahan et al., 2022; Gala et al., 2021; Nolan et al., 2023) contributed 208,755 cells after exclusion of perturbed samples and reused libraries, bringing the six-class total to 261,139. We refer to studies by the lead author’s surname. The nine studies shared 30,766 loci. None of the 1,475 loci absent from the Shulse dataset entered a feature set used to predict Shulse cells. Because Jean-Baptiste lacked both root cap labels, we report Macro-F1 for all six classes and for classes present in the test study (Supplemental Methods).

### Classification within and across studies

In the four diagnostic studies, we compared five random folds stratified by study and tissue with leave-one-study-out evaluation (LODO). Both closed-set designs retained all target tissues in training. In LODO, each study supplied the query cells in turn and the remaining studies supplied the reference.

Each training partition determined its own features and scaling parameters. The Seurat variance procedure (Stuart et al., 2019) selected 2,000 highly variable genes (HVGs) from raw counts, accounting for study where possible. After normalizing each cell to 10,000 counts and taking the natural logarithm of one plus each value, we standardized genes using the training means and standard deviations and clipped values to [−10, +10].

The nine-study evaluation compared multinomial logistic regression (LogReg), gradient-boosted trees implemented in LightGBM (Ke et al., 2017) and a residual multilayer perceptron (ResidualMLP, abbreviated MLP). Figures abbreviate LightGBM as LGBM. The diagnostic analysis also included a centroid classifier, which selects the tissue with the highest Pearson correlation between its mean profile and the query, and an ensemble that averages probabilities across three network initializations. A two-layer network served as an architecture control.

Macro-F1 averages the harmonic mean of precision and recall across tissues, assigning zero to classes with neither reference cells nor predictions. Studies received equal weight unless specified. To assess the contribution of the root cap boundary, we merged columella and LRC in each confusion matrix and recalculated F1 without refitting.

In a post hoc analysis of root cap layers and maturation, we grouped cells by study, reference label and LightGBM assignment and tabulated detection of five loci from the Shahan atlas (Shahan et al., 2022). This check used archived closed-set predictions and raw counts, leaving labels and cutoffs unchanged.

### Calibration and tissue-specific acceptance

Dividing the raw class scores (logits) by a positive temperature T adjusts the probabilities produced by the softmax function (Guo et al., 2017). A cell received a label if its maximum softmax probability (MSP) reached a cutoff τ (Hendrycks and Gimpel, 2017). Within each diagnostic training set, predictions from three random inner folds or three held-out training studies determined T and the cutoff targeting 90% acceptance. A third rule used the held-out studies to set the cutoff with T fixed at one.

Coverage is the fraction of cells accepted, and selective risk is the fraction of accepted cells from known tissues whose predictions disagree with the reference. In the closed set, subtracting overall coverage from endodermal coverage gives a signed gap. Positive values indicate preferential retention of endodermal cells. Endodermal recall further requires an accepted cell to receive the correct label. Supplemental Methods describe the calibration metrics.

### Testing rejection when a tissue is absent from the reference

Removing one tissue at a time from all training studies yielded 24 study–tissue pairs (rotations) in the diagnostic cohort. In each query, cells from the omitted tissue were unknown and the remaining cells were known. Rejection measures the fraction of unknown cells left unassigned. The area under the receiver operating characteristic curve (AUROC) measures how often an unknown cell outranks a known cell for rejection, giving half credit for ties.

To compare rankings at matched coverage, we used query labels to identify the boundary accepting 90% of known cells, counting ties proportionally. At that point, the absolute endodermal gap measures how far endodermal acceptance departs from 90% in rotations where endodermis is known. To assess transfer, we applied cutoffs fixed in the inner training folds and calculated the mean absolute deviation (MAD) of observed known-cell coverage from 90%. We report differences in percentage points (pp).

To rank cells for rejection, we used one minus calibrated MSP or the negative of the largest raw logit, a score known as max-logit (Hendrycks et al., 2022). Other scores included energy (Liu et al., 2020), entropy, Mahalanobis distance (Lee et al., 2018) and scores derived from conformal prediction sets (Khatri and Bonn, 2022; Lopez-De-Castro et al., 2025; Corbetta et al., 2026). Two rules combined nearest-neighbor distance (Sun et al., 2022) with MSP, dividing a 10% rejection budget equally (5+5) or allocating 8% to distance and 2% to MSP (8+2, Supplemental Methods).

### Sequencing depth, alternative labels and gene panels

In held-out known cells, bi-marginal swaps preserved both gene and cell totals, whereas shuffling within genes or cells preserved only the corresponding totals. A separate comparison used 5,349 leaf cells from GSE167135 (Lopez-Anido et al., 2021), including 1,938 mesophyll and 3,411 guard cells. One deeper library used the ARABIDOPSIS THALIANA MERISTEM LAYER 1 promoter (ATML1p) and three shallower libraries used the TOO MANY MOUTHS promoter (TMMp).

To assess depth alone, we thinned root counts by retaining individual molecules with probabilities of 0.50, 0.25 or 0.10. Additional targets matched median UMI counts for ATML1p mesophyll (2,628), TMMp mesophyll (450) and pooled TMMp cells (442). Comparisons before and after thinning included all cells and, separately, the paired subset retaining at least 200 detected genes.

Alternative labels came from CellBlaster (Du, 2026), three libraries reused in the Shahan atlas (Shahan et al., 2022) and projections from bulk profiles of sorted root cells (Li et al., 2016; Gifford et al., 2008). We quantified agreement with scPlantDB as a proportion and as Cohen’s κ, which adjusts for agreement expected from label frequencies. We evaluated existing predictions against these alternatives and refitted models using labels from fluorescence-activated cell sorting (FACS).

To test sensitivity to gene selection, we removed organellar, cytosolic ribosomal (Salih et al., 2020) or protoplasting-induced genes (Denyer et al., 2019) one panel at a time. For the last panel, ten random deletions matched the number of training HVGs removed. To explain endodermal predictions, we used coefficient-weighted inputs for regression, Shapley values for trees (Lundberg et al., 2020) and integrated gradients for neural networks (Sundararajan et al., 2017). Tests for enrichment of six endodermal markers (Shahan et al., 2022) among the 50 largest positive contributions controlled the false discovery rate across 12 tests (Benjamini and Hochberg, 1995).

### Prespecified comparison in five additional studies

The nine-study protocol was frozen locally before the outer models were fitted, without a third-party timestamp for the original plan. Each outer fold held out one study for testing. Within the other eight studies, each inner fold used seven for training and one for calibration. Only the five additional test studies contributed to the primary comparison. Four contributed six rotations each and Jean-Baptiste contributed four, giving 28 rotations, of which 23 retained endodermis as a known tissue.

Within each rotation, we subtracted the ResidualMLP MSP estimate from the LightGBM max-logit estimate. For rejection, selective risk and locked LightGBM coverage MAD, we averaged rotations within studies and then weighted studies equally. For the absolute endodermal gap, we averaged studies within each omitted tissue, then weighted tissues equally to account for the two missing root cap labels in Jean-Baptiste.

Confirmation required a gain in rejection of at least 10 pp at matched coverage, with gains in at least four of five studies. Selective risk could rise by at most 1 pp and the absolute endodermal gap by at most 2 pp. Locked coverage MAD had to remain at or below 5 pp. Decisions used unrounded estimates. Descriptive two-sided 95% t intervals use five study estimates and four degrees of freedom, giving a separate study-weighted estimate for the gap.

Section 6 of the frozen protocol listed LightGBM MSP as a secondary descriptive comparator. Before unblinding, Amendment 1 required max-logit to improve rejection over MSP within LightGBM by more than 3.0 pp. We set this margin knowing the four-study difference of +6.7 pp. Applying the four original criteria to secondary scores was a post hoc descriptive analysis with no bearing on confirmation.

To separate the contributions of classifier and score, we changed one at a time in both orders. Sensitivity analyses grouped Shahan and Nolan as one laboratory or restricted the comparison to 10x studies. For rejection alone, we also stratified Shulse libraries by sucrose treatment and examined cells passing the authors’ quality filter (COPILOT) in Shahan and Nolan.

### Exploratory comparisons planned after unblinding

SingleR, Seurat and CellTypist used the same exclusions and query cells. All three normalized counts over shared loci (30,766 for Shulse and 32,241 otherwise), including measured zeros. After normalization to 10,000 counts per cell, we took the natural logarithm of one plus each value. The original models normalized over all 32,241 loci.

SingleR (Aran et al., 2019) used the full reference, Wilcoxon marker selection and reference aggregation. For each cell, we subtracted the score of the unpruned label from the median across labels. An alternative rejection score used the negative margin to the next label (delta.next). Native pruning used the distribution of scores in the unlabeled query.

For Seurat (Stuart et al., 2019), we sampled up to 2,000 reference cells per study and tissue without replacement. A LightGBM control used the same cells with its usual preprocessing. Seurat projected queries onto reference principal components and used dimensions 1–30 for anchor search and label transfer. The highest transfer score determined the label, and one minus that score measured unfamiliarity. Both Seurat anchor transfer and native SingleR pruning draw on other query cells.

CellTypist (Domínguez Conde et al., 2022) used the full reference to assign each query cell its best match, without majority voting. We used the negative maximum decision value for ranking and the unassigned category under probability matching for native rejection.

We resampled query cells with replacement within study and tissue, sharing each of 2,000 bootstrap draws across methods and rotations. Matched boundaries were recalculated with proportional allocation of ties, while locked cutoffs stayed fixed. The 95% intervals use the linearly interpolated 2.5th and 97.5th percentiles. We also omitted each study in turn without refitting.

## Results

### Root cap assignments reverse direction between studies

With both root cap labels available, LightGBM assigned 82% of cells labeled as columella in Ryu to the lateral root cap. In Denyer, the predominant disagreement ran in the opposite direction, with 77% of LRC-labeled cells assigned to columella (Figure 1). The corresponding rates for ResidualMLP were 78% and 65% (Supplemental Figure S3).

Holding out a study reduced Macro-F1 in all 20 paired comparisons, with losses of 0.073 to 0.254 (Supplemental Figure S4 and Supplemental Table S2). Mean Macro-F1 fell from 0.955 to 0.764 for LightGBM and from 0.833 to 0.728 for the centroid classifier (Supplemental Table S3). The latter had the highest mean endodermal F1 (0.90).

Combining the root cap labels more than halved the loss for both LightGBM (from 0.191 to 0.080) and ResidualMLP (from 0.185 to 0.086). With the two labels merged, LightGBM reached a mean Macro-F1 of 0.887 on held-out studies and an F1 of 0.952 for the root cap itself.

### Overall acceptance conceals opposite shifts in endodermal retention

Setting the confidence cutoff on held-out training studies brought overall acceptance closer to 90%. Compared with random inner folds, this reduced the mean absolute deviation from 7.7 to 2.4 pp for ResidualMLP and from 15.6 to 3.4 pp for LightGBM (Supplemental Figures S5, S6 and S7 and Supplemental Table S4).

Despite this improvement, the ResidualMLP cutoff retained endodermal cells more often than average in Ryu (+6.5 pp) and Denyer (+2.4 pp), but less often in Zhang (−8.8 pp) and Wendrich (−8.5 pp). Averaging across studies reduced these opposing differences to a signed gap of −2.1 pp (Figure 2).

### Cells from a missing root cap tissue often receive the neighboring label

With columella excluded from training, LightGBM assigned 43.5% of columella cells to LRC under locked MSP cutoffs. When we excluded LRC, 72.3% of LRC cells received the columella label (Figure 3). The denominator in each case includes cells left unassigned.

Across the six omitted tissues in the four diagnostic studies, ResidualMLP MSP rejected 30.7% of unknown cells at matched coverage. The locked cutoffs rejected 26.1% while accepting 91.5% of known cells. For ResidualMLP, the 8+2 rule improved matched rejection over calibrated MSP by 2.8 pp with unit-length normalization of the 128-dimensional representation and by 3.9 pp with the raw representation. Both gains fell below the 10 pp target (Supplemental Figure S8 and Supplemental Tables S5 and S6).

### Boosted trees improve rejection across five additional studies with an endodermal trade-off

At 90% acceptance of known cells, LightGBM max-logit rejected 76.2% of cells from missing tissues, compared with 59.8% for ResidualMLP MSP. Rejection improved in all five studies, with a mean gain of +16.392 pp, while mean selective risk fell by 0.240 pp (Figure 4 and Table 1). With cutoffs fixed before testing, the two models rejected 70.9% and 43.5%, respectively, and coverage MAD for LightGBM was 4.640 pp, within the 5 pp limit.

The trade-off emerged in the 23 rotations in which endodermis remained in the reference. The tissue-weighted absolute gap between endodermal and overall acceptance widened by 2.017 pp, narrowly exceeding the prespecified 2.0 pp limit. The comparison therefore met 3 of 4 criteria, leaving the primary hypothesis unconfirmed. Within LightGBM, max-logit improved rejection over MSP by 4.875 pp, exceeding the additional 3.0 pp margin in Amendment 1.

### Four combinations met all four numerical criteria in a post hoc analysis

When we applied the four numerical criteria post hoc to all 21 model–score combinations, four met every criterion (Supplemental Table S7). At matched coverage, rejection was 71.3% for LightGBM MSP, 70.7% for LightGBM entropy, 70.5% for the ResidualMLP 8+2 rule and 75.9% for ResidualMLP Mahalanobis distance. Across these four combinations, increases in the tissue-weighted absolute endodermal gap ranged from 0.35 to 0.41 pp.

Relative to ResidualMLP MSP, LightGBM MSP increased rejection by 11.5 pp, reduced selective risk by 0.79 pp and widened the absolute endodermal gap by 0.35 pp. With locked cutoffs, coverage MAD was 3.99 pp.

Changing the classifier accounted for most of the rejection gain in either order (Figure 4). With MSP as the starting score, changing classifiers added 11.5 pp and switching to max-logit added 4.9 pp. Reversing the order attributed 1.3 pp to the score and 15.1 pp to the classifier.

### Study composition affects estimates of tissue balance and cutoff transfer

Grouping Shahan and Nolan as one laboratory reduced the gap change to +1.702 pp. All four numerical criteria and the amendment were met under this weighting (rejection +15.470 pp, risk −0.242 pp, coverage MAD 4.490 pp and within-tree gain +4.294 pp). Restricting the analysis to 10x studies also reduced the gap change (+1.673 pp), although coverage MAD rose above the limit to 5.265 pp (Supplemental Table S8).

In Shulse, LightGBM max-logit rejected 67.8% of unknown cells with sucrose and 70.4% without sucrose at matched coverage. The corresponding rates with locked cutoffs were 70.5% and 72.0%. Among cells retained by COPILOT, rejection at matched coverage was similar in Shahan (74.2%) and Nolan (73.7%), whereas locked cutoffs rejected 65.5% and 57.2%, respectively.

When the same four diagnostic studies served as queries, expanding the training set from three to eight studies raised matched rejection from 54.2% to 62.8% for LightGBM max-logit. The corresponding increases for ResidualMLP were from 30.7% to 36.0% with MSP, 33.5% to 45.9% with the 8+2 rule and 45.4% to 52.8% with Mahalanobis distance. In the four additional studies with all six classes, closed-set LightGBM Macro-F1 ranged from 0.884 to 0.938 (Supplemental Table S9).

### Sequencing depth and label source influence rejection

Shuffling counts while preserving cell and gene totals produced lower rejection than withholding a root tissue. At matched coverage, LightGBM max-logit rejected 41.3% of shuffled profiles and ResidualMLP Mahalanobis distance rejected 39.3% (Supplemental Figure S9 and Supplemental Table S10). LightGBM max-logit rejected 89.1% of leaf mesophyll cells and 93.7% of guard cells. Yet a locked cutoff on gene count alone rejected 58.3% of guard cells, particularly in the three shallow libraries (Supplemental Table S11).

Reducing root counts to 10% of their original depth increased false rejection by 20.9 pp for LightGBM max-logit, or 7.2 pp among cells retaining at least 200 detected genes. At the two shallow TMMp depth targets, the model rejected 19.5% and 19.6% of roots, far below the 92.3% observed for the 155 TMMp mesophyll cells (Supplemental Table S12).

CellBlaster and scPlantDB share an upstream source and agreed on all 48,532 shared cells. Agreement with scPlantDB was 87.7% for the 11,002 cells shared with Shahan and 60.4% for FACS projections. Training and testing on projected labels yielded Macro-F1 values of 0.854 for ResidualMLP and 0.879 for LightGBM. Under these labels, the matched advantage of LightGBM max-logit over ResidualMLP MSP narrowed from +23.5 to +13.6 pp, while locked coverage MAD rose from 3.0 to 7.9 pp (Supplemental Table S13).

Across training sets, 460–597 HVGs were induced by protoplasting and none were organellar. Removing the protoplasting panel yielded higher mean F1 than any of ten matched random deletions for each classifier, although only LightGBM improved over its full model. The three-seed neural estimate changed by −0.26 pp (Supplemental Figure S10 and Supplemental Table S14). After numerical convergence of integrated gradients from a zero reference, 7 of 12 marker enrichment tests met the false discovery threshold (Supplemental Tables S15 and S16).

### Exploratory comparisons account for reference size at matched coverage

In the exploratory comparison, six-class Macro-F1 ranged from 0.84 to 0.87 across classifiers (Supplemental Table S17). With the full reference and known-cell acceptance matched at 90%, rejection was 76.17% for LightGBM max-logit, 71.29% for LightGBM MSP, 59.78% for SingleR and 58.36% for CellTypist (Table 2). The alternative SingleR score rejected 39.27%. When LRC was missing, CellTypist AUROC fell below 0.5 in all 4 eligible studies (mean 0.2944).

Seurat used a subsampled reference. With the same reference cells and 90% matched acceptance, LightGBM max-logit rejected 73.40% of unknown cells compared with 64.60% for Seurat (Table 2). LightGBM rejected more unknown cells in all 5 studies. The difference was concentrated outside the root cap. Rejection averaged 85.80% for LightGBM and 72.39% for Seurat across rotations omitting one of the other four tissues, but only 36.84% and 37.69%, respectively, when either root cap tissue was missing.

With the full reference, LightGBM max-logit had higher selective risk than LightGBM MSP (2.48% versus 1.93%) and a larger absolute endodermal gap (5.57 versus 3.90 pp). Across scores, mean endodermal acceptance ranged from 92.7% to 96.0% when rotations received equal weight and from 92.8% to 96.2% when studies received equal weight.

Under each method’s own decision rule, acceptance of known cells ranged from 88.6% to 99.2% (Table 3). For example, native CellTypist probability matching rejected 42.18% of unknown cells while accepting 94.58% of known cells. Because calibration and acceptance of known cells differ across these rules, their rejection rates cannot be used to rank the methods.

### Influence of individual studies on the primary estimates

Paired estimates showed a wider endodermal gap in 4 studies and a narrower gap in Gala (Table 4 and Supplemental Table S18). Excluding Gala raised the estimated increase to +3.11 pp, whereas excluding any one of the other studies reduced it to between +1.67 and +1.90 pp. Coverage MAD exceeded 5 pp when we omitted Shulse (5.27 pp) or Gala (5.07 pp) (Supplemental Table S19).

### Study overlap in pretrained plant models

We audited training lists and accessions for three pretrained plant models without running them. The scPlantAnnotate list (Lu et al., 2026) included 8 of the 9 studies and omitted Shulse. The scPlantLLM supplement (Cao et al., 2025) listed all 40 accessions, but pretraining overlap was clear for only 8 studies because Shulse also featured in later testing and fine-tuning. The relevant scPlantFormer supplement (Zhang et al., 2024) was unavailable, leaving overlap unresolved for all 9 studies. Matching a study does not establish that individual cells were reused.

Access restrictions prevented verification of the official PCTE-Bench code and terminology (Yawar et al., 2026), so we omitted that comparison without substituting a different full-evidence or in situ hybridization score.

## Discussion

A transferred label determines which tissue a cell represents, while the confidence cutoff determines whether the cell enters the analysis at all. In Ryu and Denyer, disagreements between columella and lateral root cap ran in opposite directions even when the reference included both tissues. Combining the labels recovered much of the loss in cross-study agreement. When one label was missing, many cells still passed the cutoff under the neighboring label. Detection of the five loci associated with root cap layers and maturation cannot distinguish columella from lateral root cap in these data (Supplemental Table S20).

The endodermis illustrates how selection alone can alter apparent tissue abundance. A cutoff that preferentially retains endodermal cells enriches them in the accepted sample, whereas the same procedure can deplete them in another study. Because these effects can cancel across studies, the nine-study comparison assessed the absolute gap within each rotation.

### Balancing rejection of unfamiliar cells against endodermal retention

Changing classifiers accounted for most of the rejection gain, but the score affected which cells passed the cutoff. Max-logit uses the largest raw output, whereas MSP measures support for the leading label relative to the alternatives. For the same LightGBM predictions, switching from MSP to max-logit raised rejection by 4.88 percentage points at matched coverage but widened the absolute endodermal gap by 1.67 points (Tables 1 and 2).

The four combinations that met the numerical criteria post hoc had similar changes in the endodermal gap. ResidualMLP with Mahalanobis distance rejected more cells from missing tissues than LightGBM MSP (75.9% versus 71.3% at matched coverage). These descriptive results do not establish which combination will best preserve tissue representation in an independent study.

Cells from missing tissues often still received labels. For example, locked LightGBM MSP cutoffs admitted 38.7% of these cells. A high probability can indicate a clear preference among the available labels even when none fits the cell.

### Scope of the evidence

Across the four diagnostic studies, expanding the reference from three studies to eight increased mean LightGBM Macro-F1 from 0.764 to 0.823 (range 0.763–0.894, Supplemental Table S9). Each closed-set training fold also gained 208,755 cells, so the effects of reference size and study diversity cannot be separated. In the five additional studies, rejection gains were more consistent than changes in the endodermal gap. The study-based intervals for the gap change and cutoff deviation both spanned their respective limits (Table 1).

Under our training setup, LightGBM and logistic regression were deterministic for fixed inputs, whereas the nine-study evaluation used one ResidualMLP initialization. Across three seeds, the standard deviation of four-study Macro-F1 was 0.26 pp. All nine-study fits ran on one workstation. The bootstrap intervals capture variation in query cells for these fits and cutoffs. They exclude variation across training runs or new laboratories.

The benchmark covers six broad tissues in droplet-based Arabidopsis thaliana root studies. Leaf samples differ in both organ and depth, and the results may differ for nuclei, other organs or other species. The reference labels lack independent anatomical validation. Because FACS projections and the classifiers use the same single-cell profiles, agreement measures reproducibility of the projected labels.

### Practical checks for comparisons across root studies

Before comparing tissue abundance or gene expression, check that the reference includes each tissue of interest. Set cutoffs on entire studies held out from training, then report how many cells each tissue retains alongside the overall rate, using independent labels where possible. For ambiguous root cap assignments, examine marker panels or imaging evidence. If the distinction remains uncertain, reporting the root cap as a combined group can preserve a comparison that would otherwise depend on where each study drew the boundary.

## Author contributions

Mu Liang designed the study, developed the software, conducted and verified the analyses, interpreted the results and wrote the manuscript.

## Computational reproducibility

Analysis, tables and figures were produced with scripted pipelines. Fixed seeds control random sampling. Numerical results can vary across hardware and library versions.

## Funding

This research received no external funding.

## Conflicts of interest

The author declares no conflicts of interest.

## Data availability

Supplemental Table S9 lists Sequence Read Archive accessions for the nine root studies. In the same order, the source records are GSE123013, GSE123818, PRJNA517021, GSE141730, GSE121619, GSE122687, GSE152766, GSE158761 and GSE212230. Leaf data are available under GSE167135 (SRP307169) and sorted reference profiles under PRJNA323955 and GSE7631. Harmonized matrices are available from scPlantDB (He et al., 2024) and CellBlaster metadata from Zenodo (Du, 2026). The accompanying archive contains aggregate results and excludes raw matrices and individual cell annotations.

## Code availability

Analysis code and rootcell-annotate are available under the MIT License at https://github.com/Mu0531/RootCellAI/tree/v2.2.0. Model weights, count matrices and cell-level annotations are not redistributed. The utility rebuilds its model from public scPlantDB files.

## References

Abdelaal T, Michielsen L, Cats D, Hoogduin D, Mei H, Reinders MJT, Mahfouz A. 2019. A comparison of automatic cell identification methods for single-cell RNA sequencing data. Genome Biology. 20(1):194. doi:10.1186/s13059-019-1795-z.

Aran D, Looney AP, Liu L, et al. 2019. Reference-based analysis of lung single-cell sequencing reveals a transitional profibrotic macrophage. Nature Immunology. 20(2):163–172. doi:10.1038/s41590-018-0276-y.

Benjamini Y, Hochberg Y. 1995. Controlling the false discovery rate: a practical and powerful approach to multiple testing. Journal of the Royal Statistical Society: Series B. 57(1):289–300. doi:10.1111/j.2517-6161.1995.tb02031.x.

Cao G, Chao H, Zheng W, et al. 2025. scPlantLLM: A Foundation Model for Exploring Single-cell Expression Atlases in Plants. Genomics, Proteomics & Bioinformatics. 23(3):qzaf024. doi:10.1093/gpbjnl/qzaf024.

Corbetta D, Finos L, Geistlinger L, Risso D. 2026. Conformal inference for cell-type annotation with graph-structured constraints. Journal of the Royal Statistical Society Series C: Applied Statistics, qlag037. doi:10.1093/jrsssc/qlag037 (scConform, arXiv:2410.23786).

Denyer T, Ma X, Klesen S, Scacchi E, Nieselt K, Timmermans MCP. 2019. Spatiotemporal developmental trajectories in the Arabidopsis root revealed using high-throughput single-cell RNA sequencing. Developmental Cell. 48(6):840–852.e5. doi:10.1016/j.devcel.2019.02.022 (SRP173393 / GSE123818).

Domínguez Conde C, Xu C, Jarvis LB, et al. 2022. Cross-tissue immune cell analysis reveals tissue-specific features in humans. Science. 376(6594):eabl5197. doi:10.1126/science.abl5197.

Du L. 2026. CellBlaster_DataBase. Zenodo. doi:10.5281/zenodo.19347241.

Eekhout T, De Veirman L, De Block J, Persyn F, Goossens V, Audenaert D, Van Isterdael G, De Rybel B, Grones C. 2026. Benchmarking plant single cell RNA-sequencing sample processing strategies. The EMBO Journal. 45(12):4337–4359. doi:10.1038/s44318-026-00800-5.

Fernandez Burda M, Bonazzola R, Stegmayer G, Ferrante E, Milone DH. 2026. On the Robustness of scRNA-seq Foundation Models for Plants Under Cross-Domain Experimental Shift. ICLR 2026 Workshop on Learning Meaningful Representations of Life (LMRL). https://iclr.cc/virtual/2026/10017745.

Gala HP, Lanctot A, Jean-Baptiste K, Guiziou S, Chu JC, Zemke JE, et al. 2021. A single-cell view of the transcriptome during lateral root initiation in Arabidopsis thaliana. The Plant Cell. 33(7):2197–2220. doi:10.1093/plcell/koab101 (SRP285817 / GSE158761).

Gifford ML, Dean A, Gutierrez RA, Coruzzi GM, Birnbaum KD. 2008. Cell-specific nitrogen responses mediate developmental plasticity. Proceedings of the National Academy of Sciences. 105(2):803–808. doi:10.1073/pnas.0709559105 (GSE7631).

Graeff M, Rana S, Wendrich JR, Dorier J, Eekhout T, Aliaga Fandino AC, et al. 2021. A single-cell morpho-transcriptomic map of brassinosteroid action in the Arabidopsis root. Molecular Plant. 14(12):1985–1999. doi:10.1016/j.molp.2021.07.021 (SRP330542 / GSE181178; excluded mutant/rescue cohort).

Guo C, Pleiss G, Sun Y, Weinberger KQ. 2017. On calibration of modern neural networks. Proceedings of the 34th International Conference on Machine Learning (ICML), PMLR. 70:1321–1330.

He Z, Luo Y, Zhou X, Zhu T, Lan Y, Chen D. 2024. scPlantDB: a comprehensive database for exploring cell types and markers of plant cell atlases. Nucleic Acids Research, 52(D1), D1629–D1638. doi:10.1093/nar/gkad706.

Hendrycks D, Gimpel K. 2017. A baseline for detecting misclassified and out-of-distribution examples in neural networks. International Conference on Learning Representations (ICLR 2017), arXiv:1610.02136.

Hendrycks D, Basart S, Mazeika M, Zou A, Kwon J, Mostajabi M, Steinhardt J, Song D. 2022. Scaling out-of-distribution detection for real-world settings. Proceedings of the 39th International Conference on Machine Learning (ICML), PMLR. 162:8759–8773.

Jean-Baptiste K, McFaline-Figueroa JL, Alexandre CM, Dorrity MW, Saunders L, Bubb KL, et al. 2019. Dynamics of gene expression in single root cells of Arabidopsis thaliana. The Plant Cell. 31(5):993–1011. doi:10.1105/tpc.18.00785 (SRP166333 / GSE121619).

Jones E, Sagawa S, Koh PW, Kumar A, Liang P. 2021. Selective classification can magnify disparities across groups. International Conference on Learning Representations (ICLR 2021), arXiv:2010.14134.

Ke G, Meng Q, Finley T, Wang T, Chen W, Ma W, Ye Q, Liu T-Y. 2017. LightGBM: a highly efficient gradient boosting decision tree. Advances in Neural Information Processing Systems (NeurIPS). 30:3146–3154.

Khatri R, Bonn S. 2022. Uncertainty estimation for single-cell label transfer. Proceedings of the Eleventh Symposium on Conformal and Probabilistic Prediction with Applications (COPA), PMLR. 179:109–128.

Lee K, Lee K, Lee H, Shin J. 2018. A simple unified framework for detecting out-of-distribution samples and adversarial attacks. Advances in Neural Information Processing Systems (NeurIPS). 31:7167–7177.

Li S, Yamada M, Han X, Ohler U, Benfey PN. 2016. High-resolution expression map of the Arabidopsis root reveals alternative splicing and lincRNA regulation. Developmental Cell. 39(4):508–522. doi:10.1016/j.devcel.2016.10.012 (PRJNA323955).

Liu W, Wang X, Owens JD, Li Y. 2020. Energy-based out-of-distribution detection. Advances in Neural Information Processing Systems (NeurIPS). 33:21464–21475.

Lopez-Anido CB, Vaten A, Smoot NK, Sharma N, Guo V, Gong Y, et al. 2021. Single-cell resolution of lineage trajectories in the Arabidopsis stomatal lineage and developing leaf. Developmental Cell. 56(7):1043–1055.e4. doi:10.1016/j.devcel.2021.03.014 (GSE167135 / SRP307169).

Lopez-De-Castro M, Garcia-Galindo A, Gonzalez-Gomariz J, Armananzas R. 2025. Conformal inference for reliable single cell RNA-seq annotation. Bioinformatics. 41(10):btaf521. doi:10.1093/bioinformatics/btaf521.

Lu C, Immadi MS, Chan YO, Dhakal S, Xu D, Libault M, Joshi T. 2026. scPlantAnnotate: an accurate and robust transformer-based model for plant cell type annotation. Journal of Advanced Research. 88:719–730. doi:10.1016/j.jare.2026.01.035.

Lundberg SM, Erion G, Chen H, DeGrave A, Prutkin JM, Nair B, et al. 2020. From local explanations to global understanding with explainable AI for trees. Nature Machine Intelligence. 2(1):56–67. doi:10.1038/s42256-019-0138-9.

Nolan TM, Vukasinovic N, Hsu C-W, Zhang J, Vanhoutte I, Shahan R, et al. 2023. Brassinosteroid gene regulatory networks at cellular resolution in the Arabidopsis root. Science. 379(6639):eadf4721. doi:10.1126/science.adf4721 (SRP394711 / GSE212230).

Rabanser S, Papernot N. 2025. What does it take to build a performant selective classifier? Advances in Neural Information Processing Systems (NeurIPS 2025), arXiv:2510.20242.

Ryu KH, Huang L, Kang HM, Schiefelbein J. 2019. Single-cell RNA sequencing resolves molecular relationships among individual plant cells. Plant Physiology. 179(4):1444–1456. doi:10.1104/pp.18.01482 (SRP171040 / GSE123013).

Salih KJ, Duncan O, Li L, Trosch J, Millar AH. 2020. The composition and turnover of the Arabidopsis thaliana 80S cytosolic ribosome. Biochemical Journal. 477(16):3019–3032. doi:10.1042/BCJ20200385.

Serra O, Geldner N. 2022. The making of suberin. New Phytologist. 235(3):848–866. doi:10.1111/nph.18202.

Shahan R, Hsu C-W, Nolan TM, Cole BJ, Taylor IW, Greenstreet L, et al. 2022. A single-cell Arabidopsis root atlas reveals developmental trajectories in wild-type and cell identity mutants. Developmental Cell. 57(4):543–560.e9. doi:10.1016/j.devcel.2022.01.008 (SRP267870 / GSE152766).

Shulse CN, Cole BJ, Ciobanu D, Lin J, Yoshinaga Y, Gouran M, et al. 2019. High-throughput single-cell transcriptome profiling of plant cell types. Cell Reports. 27(7):2241–2247.e4. doi:10.1016/j.celrep.2019.04.054 (SRP169576 / GSE122687).

Stuart T, Butler A, Hoffman P, Hafemeister C, Papalexi E, Mauck WM III, et al. 2019. Comprehensive integration of single-cell data. Cell. 177(7):1888–1902.e21. doi:10.1016/j.cell.2019.05.031.

Sun Y, Ming Y, Zhu X, Li Y. 2022. Out-of-distribution detection with deep nearest neighbors. Proceedings of the 39th International Conference on Machine Learning (ICML), PMLR. 162:20827–20840.

Sundararajan M, Taly A, Yan Q. 2017. Axiomatic attribution for deep networks. Proceedings of the 34th International Conference on Machine Learning (ICML), PMLR. 70:3319–3328.

Wendrich JR, Yang B, Vandamme N, Verstaen K, Smet W, Van de Velde C, et al. 2020. Vascular transcription factors guide plant epidermal responses to limiting phosphate conditions. Science. 370(6518):eaay4970. doi:10.1126/science.aay4970 (SRP235541 / GSE141730).

Yawar KA, Martin S, Li M, et al. 2026. PCTE-Bench provides an experimental reference for evaluating plant cell-type annotations. Preprint. doi:10.64898/2026.12.12.773536.

Yu Y, Bates S, Ma Y, Jordan MI. 2022. Robust calibration with multi-domain temperature scaling. Advances in Neural Information Processing Systems (NeurIPS), 35, arXiv:2206.02757.

Zhang T-Q, Xu Z-G, Shang G-D, Wang J-W. 2019. A single-cell RNA sequencing profiles the developmental landscape of Arabidopsis root. Molecular Plant. 12(5):648–660. doi:10.1016/j.molp.2019.04.004 (SRP182008 / PRJNA517021).

Zhang X, Xu J, Chen D, et al. 2024. scPlantFormer: A Lightweight Foundation Model for Plant Single-Cell Omics Analysis. Research Square preprint. doi:10.21203/rs.3.rs-5219487/v1.

## Figure legends and Alt text

**Figure 1. Cross-study assignments of cells from six root tissues.** A–D, LightGBM predictions for Ryu, Denyer, Zhang and Wendrich, respectively, with each study held out in turn. Each row shows the percentage of cells with a given reference label assigned to each predicted class. Percentages are rounded independently. Col, Cor, End, Epi, LRC and Ste denote columella, cortex, endodermis, epidermis, lateral root cap and stele, respectively.

**Alt text:** In Ryu, 82% of cells labeled as columella were assigned to lateral root cap. In Denyer, 77% of cells labeled as lateral root cap were assigned to columella.

**Figure 2. Endodermal cell retention relative to overall acceptance.** A, Open circles show acceptance across all six tissues and diamonds show endodermal acceptance. ResidualMLP used an MSP cutoff set on held-out training studies. The dotted line marks the 90% target. B, Endodermal minus overall acceptance in percentage points. Positive values indicate enrichment of endodermal cells among retained cells.

**Alt text:** Endodermal acceptance exceeded overall acceptance in Ryu (+6.5 pp) and Denyer (+2.4 pp) and fell below it in Zhang (−8.8 pp) and Wendrich (−8.5 pp).

**Figure 3. Where cells are assigned when their tissue is missing from the reference.** Each row includes all cells from one omitted tissue. Green tiles show the percentage assigned to each remaining tissue and orange tiles the percentage rejected by LightGBM with a locked MSP cutoff. Values give equal weight to the four diagnostic studies. A dash marks the unavailable label. Tissue abbreviations follow Figure 1.

**Alt text:** With lateral root cap absent, 72.3% of its cells received the columella label and 22.7% were rejected. With stele absent, 80.2% of its cells were rejected.

**Figure 4. Rejection gains in five additional studies and classification across all nine studies.** A, Bars show the gain in rejection with LightGBM max-logit over ResidualMLP MSP at 90% known-cell acceptance. Circles mark omitted tissues and the dashed line marks the required mean gain. B, The orange and blue segments show the contributions of classifier and score, respectively, when changed in either order. C, Six-class Macro-F1 for each held-out study. Open diamonds show Macro-F1 for the four tissues present in Jean-Baptiste.

**Alt text:** All five study means favored LightGBM max-logit, with a gain of 16.392 percentage points on average. Changing the classifier contributed more than changing the score in either order. Restricting scoring to the four observed tissues raised Macro-F1 in Jean-Baptiste.

## Figures

![In Ryu, 82% of cells labeled as columella were assigned to lateral root cap. In Denyer, 77% of cells labeled as lateral root cap were assigned to columella.](../figures/fig1_lgbm_confusion.png)

**Figure 1. Cross-study assignments of cells from six root tissues.** A–D, LightGBM predictions for Ryu, Denyer, Zhang and Wendrich, respectively, with each study held out in turn. Each row shows the percentage of cells with a given reference label assigned to each predicted class. Percentages are rounded independently. Col, Cor, End, Epi, LRC and Ste denote columella, cortex, endodermis, epidermis, lateral root cap and stele, respectively.

![Endodermal acceptance exceeded overall acceptance in Ryu (+6.5 pp) and Denyer (+2.4 pp) and fell below it in Zhang (−8.8 pp) and Wendrich (−8.5 pp).](../figures/fig2_endodermis.png)

**Figure 2. Endodermal cell retention relative to overall acceptance.** A, Open circles show acceptance across all six tissues and diamonds show endodermal acceptance. ResidualMLP used an MSP cutoff set on held-out training studies. The dotted line marks the 90% target. B, Endodermal minus overall acceptance in percentage points. Positive values indicate enrichment of endodermal cells among retained cells.

![With lateral root cap absent, 72.3% of its cells received the columella label and 22.7% were rejected. With stele absent, 80.2% of its cells were rejected.](../figures/fig3_missing_tissue.png)

**Figure 3. Where cells are assigned when their tissue is missing from the reference.** Each row includes all cells from one omitted tissue. Green tiles show the percentage assigned to each remaining tissue and orange tiles the percentage rejected by LightGBM with a locked MSP cutoff. Values give equal weight to the four diagnostic studies. A dash marks the unavailable label. Tissue abbreviations follow Figure 1.

![All five study means favored LightGBM max-logit, with a gain of 16.392 percentage points on average. Changing the classifier contributed more than changing the score in either order. Restricting scoring to the four observed tissues raised Macro-F1 in Jean-Baptiste.](../figures/fig4_k9_validation.png)

**Figure 4. Rejection gains in five additional studies and classification across all nine studies.** A, Bars show the gain in rejection with LightGBM max-logit over ResidualMLP MSP at 90% known-cell acceptance. Circles mark omitted tissues and the dashed line marks the required mean gain. B, The orange and blue segments show the contributions of classifier and score, respectively, when changed in either order. C, Six-class Macro-F1 for each held-out study. Open diamonds show Macro-F1 for the four tissues present in Jean-Baptiste.

## Tables

#### Table 1. Prespecified comparison in five additional studies and the pre-unblinding amendment.

| Outcome | Required | Observed | 95% t interval | Result |
| --- | --- | --- | --- | --- |
| Rejection gain | ≥ +10.0 and ≥ 4/5 positive | +16.392 (5/5) | [+9.9, +22.8] | Pass |
| Selective risk change | ≤ +1.0 | −0.240 | [−0.7, +0.2] | Pass |
| Absolute endodermal gap change | ≤ +2.0 | +2.017 | [−0.6, +4.7] | Fail |
| Locked coverage MAD | ≤ 5.0 | 4.640 | [1.9, 7.4] | Pass |
| Amendment 1, score change within LightGBM | > +3.0 | +4.875 (5/5) | [+1.1, +8.6] | Pass |
| Primary decision | All four criteria | 3/4 passed | — | Unconfirmed |

Changes in percentage points compare LightGBM max-logit with ResidualMLP MSP. Amendment 1 compares max-logit with MSP within LightGBM. Rejection and risk use 28 rotations at 90% known-cell acceptance. The absolute gap uses the 23 rotations retaining endodermis. Its primary estimate weights omitted tissues equally, whereas the interval refers to the separate study-weighted estimate (+2.062 pp). Coverage MAD is the mean absolute deviation from 90% with cutoffs set in eight inner folds. Parentheses give the number of studies with a positive gain.

#### Table 2. Rejection of cells from missing tissues at 90% acceptance of known cells.

| Method and score | Rejected (%) | AUROC | Risk (%) | Gap (pp) |
| --- | --- | --- | --- | --- |
| LightGBM max-logit | 76.17 | 0.8952 | 2.48 | 5.57 |
| Subsampled LightGBM max-logit | 73.40 | 0.8724 | 2.77 | 5.86 |
| LightGBM MSP | 71.29 | 0.8894 | 1.93 | 3.90 |
| LogReg max-logit | 69.01 | 0.8827 | 4.18 | 4.84 |
| Seurat | 64.60 | 0.8454 | 2.96 | 4.02 |
| LogReg MSP | 60.14 | 0.8526 | 3.17 | 5.34 |
| SingleR | 59.78 | 0.8229 | 4.15 | 4.92 |
| SingleR secondary | 39.27 | 0.7207 | 4.68 | 5.18 |
| ResidualMLP MSP | 59.77 | 0.8542 | 2.72 | 3.55 |
| CellTypist | 58.36 | 0.7804 | 3.22 | 4.19 |

Exploratory comparison planned after unblinding in the five additional studies. Subsampled LightGBM max-logit and Seurat used identical reference cells (up to 2,000 per study and tissue), rejecting 73.40% and 64.60% of unknown cells, respectively. Other methods used the full reference. Rejected and Risk give the percentage of unknown cells left unassigned and the error rate among accepted known cells, respectively. Both use 28 rotations. Gap is the tissue-weighted absolute difference between endodermal acceptance and 90% in the 23 eligible rotations. AUROC summarizes ranking across thresholds. The secondary SingleR score is negative delta.next.

#### Table 3. Acceptance and rejection under native, customary and calibrated cutoffs.

| Method | Threshold source | Known accepted (%) | Unseen rejected (%) |
| --- | --- | --- | --- |
| SingleR | Native pruning | 99.06 | 4.97 |
| Seurat | Customary transfer score < 0.5 | 99.17 | 23.33 |
| CellTypist | Native probability < 0.5 | 94.58 | 42.18 |
| LightGBM max-logit | Locked inner folds | 93.39 | 70.87 |
| LightGBM MSP | Locked inner folds | 93.75 | 61.33 |
| LogReg max-logit | Locked inner folds | 88.58 | 70.36 |
| LogReg MSP | Locked inner folds | 91.24 | 54.71 |
| ResidualMLP MSP | Locked inner folds | 93.77 | 43.49 |

Exploratory comparison planned after unblinding. These operating points cannot rank methods because known-cell acceptance and calibration differ. Table 2 compares scores at matched coverage. The 0.5 Seurat threshold is customary. Users supply this cutoff separately from the software defaults. Both SingleR scores share the same pruning decision. External tools had no inner calibration folds and the subsampled LightGBM control had no locked cutoff.

#### Table 4. Paired bootstrap intervals for query cells and ranges across the five additional studies.

| Endpoint | Estimate | 95% interval | Study range |
| --- | --- | --- | --- |
| Rejection gain | +16.39 | [+15.89, +16.99] | +8.59 to +23.11 |
| Risk change | −0.24 | [−0.31, −0.18] | −0.82 to +0.07 |
| Gap change | +2.02 | [+1.62, +2.42] | −1.71 to +3.23 |
| Deployment MAD | 4.64 | [4.54, 4.74] | 2.14 to 7.66 |
| Model step 1 | +11.52 | [+10.98, +12.05] | +8.21 to +14.39 |
| Score step 2 | +4.88 | [+4.60, +5.24] | +0.38 to +8.73 |
| Score step 1 | +1.33 | [+1.06, +1.69] | +0.17 to +3.66 |
| Model step 2 | +15.06 | [+14.59, +15.51] | +8.16 to +21.43 |

Exploratory estimates in percentage points. Paired resampling of query cells holds the studies, fitted models and locked cutoffs fixed. Ranges span the five study estimates. The last four contrasts partition the gain in rejection by changing the classifier and then the score, or by reversing the order. Each pair sums to the same gain before rounding.

## Supplementary Material

### Supplemental Methods

### Library selection and overlap

Of the 14 root entries, five were ineligible. SRP330542 comprised brassinosteroid receptor mutants and rescue lines, SRP273996 and SRP285040 profiled nuclei or chromatin, and SRP148288 and SRP332285 used induced or sorted material. Within the diagnostic studies, we excluded rhd6, gl2 and shr-3 mutant libraries.

The five additional studies contributed two Jean-Baptiste controls, ten Shulse Drop-seq libraries (A to C with 1% sucrose and D to J without added sucrose), 13 Shahan libraries, two unbent Gala controls and four untreated Nolan controls. To prevent overlap, we excluded three Shahan libraries that reused runs from Ryu or Denyer and one Nolan library that reused a Shahan run.

Checks of accessions and count profiles covered 36 study pairs and 780 pairs of eligible libraries (40 libraries, 279 cross-cohort pairs). Including three excluded mutant libraries increased the total to 903 pairs (372 cross-cohort pairs). We found no shared identifiers or duplicate profiles across studies and retained the authors’ filtering indicators for subgroup analyses.

### Timing of the analysis plans

DigiCert issued an RFC 3161 timestamp for Amendment 1 at fold 113 of 277, during training and before unblinding. The exploratory plan, evaluator and positive control received a separate timestamp after unblinding but before calculation of the exploratory metrics. The root cap marker analysis and the screening of secondary scores against the four criteria were post hoc.

### Root cap layers and maturation

Shahan et al. (2022) grouped the two outermost root cap layers as distal and the layers nearer the quiescent center as proximal. Their spatial analysis associated AT3G61930 with distal columella and AT1G33280 with distal LRC, and associated AT2G04025 and AT1G78520 with proximal columella and AT1G79580 with proximal LRC. Their subsequent annotation used AT3G61930 for both columella regions. Their Figure 1B identifies AT1G33280 and AT1G79580 as root cap markers.

For each locus, we counted cells with at least one raw UMI within each combination of study, reference label and LightGBM assignment (Supplemental Table S20). Archived predictions reproduced the diagnostic confusion matrices. All five loci were detected in both reference groups. The atlas shares libraries with the diagnostic studies, and transcript detection varies with depth and developmental stage. These counts cannot resolve columella versus LRC identity.

Among Ryu cells labeled as columella, AT3G61930 was detected in 68.2% of cells assigned to LRC and 38.6% of those assigned to columella. Among Denyer cells labeled as LRC, AT1G33280 was detected in 56.8% of cells assigned to columella and 68.4% of those assigned to LRC.

### Calibration and rejection scores

Negative log-likelihood (NLL) averages the negative log probability of the reference class. The Brier score sums squared probability errors across classes. Expected calibration error (ECE) averages the absolute difference between confidence and accuracy across 15 bins weighted by cell count. The area under the risk–coverage curve (AURC) summarizes selective risk across acceptance levels.

Energy is the negative logarithm of the sum of exponentiated logits. Additional scores included Shannon entropy, distance to a class center adjusted for covariance, the number of detected genes and the fraction of molecules assigned to HVGs. For each proposed label, we compared its probability with the calibration probabilities for that class, either pooling cells or averaging study-specific p-values. Conformal sets retained labels with p-values above 0.10. We evaluated empty sets separately from the ranking by one minus the largest conformal p-value.

Nearest-neighbor distance (kNN) used the 50th closest training cell in either the 128-dimensional neural representation or 50 principal components (PCA), with and without scaling vectors to unit length (L2 normalization). For the 5+5 rule, distance and then MSP each excluded 5% of the original calibration weight. The 8+2 rule assigned 8% to distance and 2% to MSP. Comparisons with MSP alone used the same folds and a diagnostic target of 10 pp greater rejection.

Using held-out studies to set cutoffs reduced coverage MAD from 7.7 to 2.4 pp for ResidualMLP and from 15.6 to 3.4 pp for LightGBM (Supplemental Figure S7). Without temperature scaling, held-out-study cutoffs gave deviations of 1.9, 3.5, 2.2 and 2.4 pp for LogReg, LightGBM, ResidualMLP and the ensemble, respectively.

For ResidualMLP, NLL was 1.66 without scaling, 0.79 with in-domain scaling and 0.63 with scaling on held-out studies. The latter reduced ECE from 0.166 to 0.075 (Supplemental Figure S5 and Supplemental Table S4), although the signed endodermal gap ranged from −8.8 to +6.5 pp. Even at equal coverage, the calibration schemes retained different cells (Supplemental Figure S6).

At matched coverage, neural Mahalanobis distance rejected 45.4% of unknown cells and widened the absolute endodermal gap by 2.3 pp relative to neural MSP. With locked cutoffs it rejected 34.6%. LightGBM rejected 47.5% with MSP and 54.2% with max-logit at matched coverage, compared with 51.0% and 55.2%, respectively, under locked cutoffs. Matched max-logit rejection averaged 63.9% outside the root cap and 34.8% within it.

### Training and numerical checks

LogReg used an L2 penalty with inverse strength 1 and a limited-memory Broyden–Fletcher–Goldfarb–Shanno optimizer for up to 1,000 iterations. LightGBM ran for 200 rounds at a learning rate of 0.05, with 31 leaves, at least 20 samples per leaf, 80% feature sampling and no row sampling. ResidualMLP used widths of 256 and 128, layer normalization, sigmoid linear units, dropout of 0.2 and a bias-free linear skip connection. Training used AdamW for 30 epochs with batches of 512, a learning rate of 0.001 and weight decay of 0.0001. No classifier used class weights.

Diagnostic classification and calibration used the original network fits on a graphics processor, whereas tissue exclusions, controls and integrated gradients used separate fits on a central processor. The latter network achieved mean Macro-F1 of 0.7628 in four studies. Two ways of accumulating variance selected identical features in 96 of 100 splits. The remaining splits shared at least 1,999 of 2,000 genes. The nine-study analysis included 216 inner, 52 outer and nine closed-set splits, each with three classifiers.

The combined rejection rule used a distance limit estimated from the study-weighted calibration distribution. Among cells within this limit, the probability cutoff retained the whole tie group nearest the target. For matched coverage, each cell received the larger of two scores, the excess distance divided by the distance limit and the probability shortfall divided by one minus the probability limit. Denominators had a lower bound of one trillionth. At deployment, cells had to satisfy both limits.

With unit-length normalization of the 128-dimensional representation, distance increased matched rejection over calibrated neural MSP by 1.1 pp under the 5+5 rule and 2.8 pp under the 8+2 rule. Conformal methods returned empty sets for 0.3% to 1.7% of withheld cells.

### Label projections and integrated gradients

After excluding WOX5 and SCR, the sorted reference comprised 39 libraries from 13 lines in PRJNA323955. Nine control arrays from GSE7631 served only to screen lateral root cap markers. Label projection used Pearson correlation across 1,120 genes. Refitting under projected labels required 200 fits. Gene panel controls comprised 756 single-panel fits, 120 matched random fits and 16 additional neural fits.

Integrated gradients sum contributions along the path from a reference profile to a cell. We measured the absolute discrepancy between this sum and the change in logit, divided by the larger of one and the absolute logit change. The initial 1% of the path accounted for a median of 71.5% of variation from a zero reference but only 0.39% from real profiles. For 4,879 endodermal cells, the 64-step midpoint rule gave a 95th percentile (P95) residual of 0.6722. Raising the integration coordinate to the fourth power and weighting by its derivative concentrated nodes near zero. With 256 nodes and double precision, every cell met the 5% threshold (Supplemental Table S15).

Using 50 stratified training cells per fold as references yielded 487,900 paths across both networks. Comparing real and zero references across the union of training features with equal study weights gave Spearman correlations of 0.915 for absolute and 0.601 for signed mean contributions. The absolute rankings shared 40 of the top 50 genes. Attribution measures contributions to predictions and does not establish gene function.

### Software for the exploratory comparisons

Sampling used PCG64 with seed 20261222, retaining the packages’ internal seed defaults. In R 4.6.2, SingleR 2.16.0 aggregated reference cells and Seurat 6.0.1 used LogNormalize with 2,000 variable features selected in the reference. During SingleR aggregation, k-means produced 120 convergence warnings across 36 of 37 splits. We retained the default outputs. CellTypist 1.7.1 ran under Python 3.12.14 with scikit-learn 1.10.0. Training used the top 300 genes per class and stochastic gradient descent for 10 epochs, each comprising 100 batches of 1,000 cells. After inverse transformation, each cell total was within 0.1 of 10,000. To limit memory use, we scaled inputs in blocks, calculating reference statistics in double precision and centering and scaling in single precision in package order, with an upper limit of 10. The full query graph exceeded available memory, so we omitted majority voting in every split.

### Supplemental Figures

![Of 60,324 retained cells, 52,384 had one of six tissue labels and 7,940 were assessed separately.](../figures/figS1_cohort_splits.png)

**Supplemental Figure S1. Cell selection and tissue composition in the four diagnostic studies.** A, Cell records retained after deduplication, library selection and quality control (QC). WT indicates wild type. B, Tissue proportions and endodermal cell counts. C, Numbers of training and test cells in each outer fold. The suffix k denotes thousands.

![Only Zhang had enough endodermal cells expressing at least two markers for the planned subgroup analysis.](../figures/figS2_suberin_subgroup.png)

**Supplemental Figure S2. Detection of suberin-associated markers in endodermal cells.** Bars count cells expressing at least two of six markers. Parentheses give counts below this threshold. The dashed line marks the minimum of 50 cells for a subgroup analysis.

![ResidualMLP also showed opposing root cap disagreements in Ryu and Denyer. Endodermal precision exceeded recall for each classifier.](../figures/figS3_confusion_pr.png)

**Supplemental Figure S3. Root cap assignments and endodermal predictions.** A, ResidualMLP assignments as percentages of each reference tissue, rounded independently. Abbreviations follow Figure 1. B, Endodermal average precision on random splits (circles) and LODO splits (squares). C, Study means for F1, precision and recall. Cent. and ens. denote the centroid classifier and ensemble.

![Macro-F1 fell in every paired comparison when a study was held out. Columella and lateral root cap had the lowest mean F1 for each classifier.](../figures/figS4_generalization.png)

**Supplemental Figure S4. Classification within and across the four diagnostic studies.** A, Macro-F1 on random splits (open circles) and held-out studies (squares). B, Mean paired losses (bars) and individual study losses (symbols). C, Mean F1 by tissue, with abbreviations as in Figure 1.

![Confidence and accuracy were more closely aligned after calibration on held-out studies, although the size of the change varied by study.](../figures/figS5_calibration_reliability.png)

**Supplemental Figure S5. Calibration of predicted probabilities across studies.** A, Observed accuracy by mean ResidualMLP confidence. Open symbols mark bins with fewer than 20 cells. Insets show temperatures and expected calibration errors for the two scaling schemes. B, Bars show means and points show individual studies for three measures of calibration.

![More cells changed acceptance status when coverage could vary than when both schemes retained the same fraction of cells.](../figures/figS6_threshold_switches.png)

**Supplemental Figure S6. How calibration changes which cells receive labels.** Stacked bars show cells newly accepted by ResidualMLP after replacing in-domain calibration with calibration on held-out studies. Adjacent bars and points show changes in membership when both schemes accept 90% of cells.

![Cutoffs set on held-out studies brought mean acceptance closer to the target. Endodermal acceptance remained above average in Ryu and Denyer and below average in Zhang and Wendrich.](../figures/figS7_selective_transfer.png)

**Supplemental Figure S7. Transfer of a cutoff targeting 90% acceptance.** A, ResidualMLP risk and coverage under three calibration schemes. The dotted line marks the target. B, Absolute coverage deviation and signed endodermal gap. The mean gap changed from −1.8 pp with in-domain calibration to −2.1 pp with held-out studies (−0.3 pp). C, Endodermal acceptance and recall after calibration on held-out studies. Dashes mark the lowest possible endodermal acceptance at the observed coverage. Pink bars and triangles indicate acceptance outside the six classes.

![Both combined neural rules fell short of the ten-point target. LightGBM max-logit rejected fewer cells from omitted root cap tissues than from other omitted tissues.](../figures/figS8_ood_rejection_benchmark.png)

**Supplemental Figure S8. Rejection across 24 combinations of test study and omitted tissue.** A, Rejection gain over the same classifier with MSP. Circles represent studies. B, Rejection at matched coverage and with locked cutoffs. Mahal. denotes Mahalanobis distance. C, Distance alone or with MSP in neural or principal component space. The dashed line marks matched neural MSP. D, Rejection by tissue, with averages for the four non-cap and two root cap tissues. Abbreviations follow Figure 1.

![Reducing root counts increased false rejection. Gene counts alone distinguished many shallow leaf profiles, and sorted reference projections agreed least often with the atlas labels.](../figures/figS9_controls_depth_labels.png)

**Supplemental Figure S9. Effects of count structure, sequencing depth and label source.** A, Rejection with locked cutoffs (bars) and at matched coverage (circles). Swaps preserve cell and gene totals. B, Locked rejection by leaf library, with median UMI counts in parentheses. C, Relative thinning and absolute depth targets for roots. The star marks TMMp mesophyll cells. QC indicates at least 200 detected genes. D, Label agreement and matched gains after training on FACS projections. The dashed line marks the diagnostic target.

![Transformed quadrature reduced integration residuals. The protoplasting panel removed more highly variable genes than either of the other two panels.](../figures/figS10_ig_ablation.png)

**Supplemental Figure S10. Attribution stability and sensitivity to gene removal.** A, Median and 95th percentile (P95) integration residuals. GL denotes Gauss–Legendre quadrature, f32 single precision and f64 double precision. B, Spearman rank correlation (ρ) and overlap of the top 50 genes for four summaries of attribution. The Jaccard index divides the number shared by the size of the union. C, Training HVGs removed and ranges across splits. D, F1 changes relative to the full model. Circles and lines show means and ranges for matched deletions. The star marks the three-seed mean.

### Supplemental Tables

#### Supplemental Table S1. Diagnostic cohort and outer training sets.

| Study | Source | Rows | Closed | Outside | Endodermis | Training | Panel + / − |
| --- | --- | --- | --- | --- | --- | --- | --- |
| SRP171040 | Ryu et al. (2019) | 33,956 | 20,631 | 549 | 2,230 (10.8%) | 31,753 | 3 / 2,227 |
| SRP173393 | Denyer et al. (2019) | 13,252 | 7,750 | 3,514 | 452 (5.8%) | 44,634 | 0 / 452 |
| SRP182008 | Zhang et al. (2019) | 13,514 | 11,877 | 1,637 | 854 (7.2%) | 40,507 | 84 / 770 |
| SRP235541 | Wendrich et al. (2020) | 27,798 | 12,126 | 2,240 | 1,343 (11.1%) | 40,258 | 3 / 1,340 |
| Total | 9 libraries | 88,520 | 52,384 | 7,940 | 4,879 (9.3%) | — | 90 / 4,789 |

The column labeled Rows gives the number of original records. Closed and Outside distinguish cells with and without the six shared labels. Training excludes the test study. Panel counts separate endodermal cells above and below the threshold of two suberin-associated markers.

#### Supplemental Table S2. Closed-set classification in four studies.

| Study | Model | F1 R | F1 L | Drop | BA R | BA L | MCC R | MCC L | AP R | AP L |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| SRP171040 | Centroid | 0.858 | 0.701 | +0.157 | 0.889 | 0.771 | 0.841 | 0.718 | NA | NA |
| SRP171040 | LogReg | 0.948 | 0.726 | +0.222 | 0.951 | 0.800 | 0.940 | 0.757 | 0.996 | 0.983 |
| SRP171040 | LightGBM | 0.974 | 0.734 | +0.240 | 0.973 | 0.812 | 0.969 | 0.784 | 0.999 | 0.983 |
| SRP171040 | ResidualMLP (seed 20261222) | 0.961 | 0.711 | +0.250 | 0.963 | 0.792 | 0.953 | 0.748 | 0.998 | 0.975 |
| SRP171040 | ResidualMLP (seed 20261223) | 0.963 | 0.704 | +0.259 | 0.964 | 0.788 | 0.956 | 0.747 | 0.997 | 0.968 |
| SRP171040 | ResidualMLP (seed 20261224) | 0.962 | 0.702 | +0.260 | 0.963 | 0.786 | 0.955 | 0.745 | 0.996 | 0.963 |
| SRP171040 | MLP ensemble (3-seed) | 0.965 | 0.710 | +0.254 | 0.965 | 0.792 | 0.958 | 0.752 | 0.998 | 0.975 |
| SRP173393 | Centroid | 0.742 | 0.657 | +0.085 | 0.793 | 0.729 | 0.706 | 0.602 | NA | NA |
| SRP173393 | LogReg | 0.886 | 0.690 | +0.196 | 0.889 | 0.733 | 0.893 | 0.692 | 0.944 | 0.850 |
| SRP173393 | LightGBM | 0.930 | 0.696 | +0.235 | 0.921 | 0.744 | 0.939 | 0.722 | 0.974 | 0.898 |
| SRP173393 | ResidualMLP (seed 20261222) | 0.914 | 0.710 | +0.204 | 0.914 | 0.756 | 0.916 | 0.713 | 0.964 | 0.881 |
| SRP173393 | ResidualMLP (seed 20261223) | 0.912 | 0.713 | +0.199 | 0.907 | 0.761 | 0.917 | 0.714 | 0.962 | 0.860 |
| SRP173393 | ResidualMLP (seed 20261224) | 0.914 | 0.724 | +0.190 | 0.916 | 0.770 | 0.915 | 0.722 | 0.962 | 0.867 |
| SRP173393 | MLP ensemble (3-seed) | 0.922 | 0.720 | +0.202 | 0.919 | 0.766 | 0.925 | 0.723 | 0.968 | 0.880 |
| SRP182008 | Centroid | 0.866 | 0.793 | +0.073 | 0.882 | 0.826 | 0.862 | 0.783 | NA | NA |
| SRP182008 | LogReg | 0.888 | 0.734 | +0.154 | 0.890 | 0.747 | 0.881 | 0.729 | 0.970 | 0.840 |
| SRP182008 | LightGBM | 0.943 | 0.768 | +0.176 | 0.940 | 0.767 | 0.938 | 0.762 | 0.990 | 0.934 |
| SRP182008 | ResidualMLP (seed 20261222) | 0.916 | 0.737 | +0.179 | 0.914 | 0.748 | 0.909 | 0.735 | 0.975 | 0.874 |
| SRP182008 | ResidualMLP (seed 20261223) | 0.915 | 0.724 | +0.191 | 0.914 | 0.732 | 0.908 | 0.722 | 0.974 | 0.855 |
| SRP182008 | ResidualMLP (seed 20261224) | 0.915 | 0.726 | +0.189 | 0.914 | 0.737 | 0.907 | 0.730 | 0.974 | 0.839 |
| SRP182008 | MLP ensemble (3-seed) | 0.922 | 0.733 | +0.188 | 0.920 | 0.742 | 0.916 | 0.735 | 0.978 | 0.875 |
| SRP235541 | Centroid | 0.867 | 0.762 | +0.105 | 0.856 | 0.758 | 0.873 | 0.788 | NA | NA |
| SRP235541 | LogReg | 0.958 | 0.861 | +0.097 | 0.957 | 0.844 | 0.955 | 0.855 | 0.991 | 0.926 |
| SRP235541 | LightGBM | 0.972 | 0.857 | +0.115 | 0.971 | 0.834 | 0.970 | 0.845 | 0.996 | 0.946 |
| SRP235541 | ResidualMLP (seed 20261222) | 0.968 | 0.860 | +0.108 | 0.966 | 0.841 | 0.966 | 0.853 | 0.995 | 0.905 |
| SRP235541 | ResidualMLP (seed 20261223) | 0.966 | 0.873 | +0.093 | 0.965 | 0.856 | 0.964 | 0.867 | 0.995 | 0.927 |
| SRP235541 | ResidualMLP (seed 20261224) | 0.967 | 0.882 | +0.085 | 0.965 | 0.868 | 0.965 | 0.877 | 0.994 | 0.930 |
| SRP235541 | MLP ensemble (3-seed) | 0.970 | 0.878 | +0.092 | 0.968 | 0.861 | 0.968 | 0.871 | 0.995 | 0.931 |
| 4-study mean | Centroid | 0.833 | 0.728 | +0.105 | 0.855 | 0.771 | 0.820 | 0.723 | NA | NA |
| 4-study mean | LogReg | 0.920 | 0.753 | +0.167 | 0.922 | 0.781 | 0.917 | 0.758 | 0.975 | 0.900 |
| 4-study mean | LightGBM | 0.955 | 0.764 | +0.191 | 0.951 | 0.789 | 0.954 | 0.778 | 0.990 | 0.940 |
| 4-study mean | ResidualMLP (seed 20261222) | 0.940 | 0.755 | +0.185 | 0.939 | 0.784 | 0.936 | 0.762 | 0.983 | 0.909 |
| 4-study mean | ResidualMLP (seed 20261223) | 0.939 | 0.754 | +0.186 | 0.937 | 0.784 | 0.936 | 0.763 | 0.982 | 0.903 |
| 4-study mean | ResidualMLP (seed 20261224) | 0.939 | 0.759 | +0.181 | 0.939 | 0.790 | 0.936 | 0.768 | 0.982 | 0.900 |
| 4-study mean | MLP ensemble (3-seed) | 0.944 | 0.760 | +0.184 | 0.943 | 0.791 | 0.942 | 0.770 | 0.985 | 0.916 |
| Pooled | Centroid | 0.846 | 0.735 | +0.111 | 0.858 | 0.740 | 0.835 | 0.721 | NA | NA |
| Pooled | LogReg | 0.934 | 0.759 | +0.174 | 0.934 | 0.764 | 0.927 | 0.762 | 0.988 | 0.908 |
| Pooled | LightGBM | 0.964 | 0.772 | +0.192 | 0.962 | 0.769 | 0.960 | 0.781 | 0.995 | 0.929 |
| Pooled | ResidualMLP (seed 20261222) | 0.950 | 0.756 | +0.193 | 0.949 | 0.761 | 0.944 | 0.762 | 0.992 | 0.899 |
| Pooled | ResidualMLP (seed 20261223) | 0.950 | 0.756 | +0.194 | 0.949 | 0.762 | 0.945 | 0.763 | 0.992 | 0.901 |
| Pooled | ResidualMLP (seed 20261224) | 0.950 | 0.758 | +0.192 | 0.949 | 0.765 | 0.944 | 0.767 | 0.991 | 0.901 |
| Pooled | MLP ensemble (3-seed) | 0.954 | 0.762 | +0.192 | 0.952 | 0.767 | 0.949 | 0.770 | 0.993 | 0.909 |

R and L denote random and leave-one-study-out splits. Drop is random minus LODO Macro-F1. Balanced accuracy (BA) averages recall and the Matthews correlation coefficient (MCC) accounts for class frequencies. Endodermal average precision (AP) weights precision by successive increases in recall. NA denotes unavailable probabilities. Pooled estimates weight cells equally and means weight studies equally. Seeds identify separate fits.

#### Supplemental Table S3. Closed-set performance and transfer of the 90% cutoff.

| Model | Random F1 | LODO F1 | Drop | AP | Within | Held out | Unscaled | Gap change | Risk change |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| Centroid | 0.833 | 0.728 | +0.105 | NA | NA | NA | NA | NA | NA |
| LogReg | 0.920 | 0.753 | +0.167 | 0.900 | 4.6 | 3.1 | 1.9 | −1.5 | +2.6 |
| LightGBM | 0.955 | 0.764 | +0.191 | 0.940 | 15.6 | 3.4 | 3.5 | −2.8 | +3.5 |
| ResidualMLP (seed 20261222) | 0.940 | 0.755 | +0.185 | 0.909 | 7.7 | 2.4 | 2.2 | −0.3 | +3.0 |
| MLP ensemble (3-seed) | 0.944 | 0.760 | +0.184 | 0.916 | 9.4 | 2.8 | 2.4 | −0.9 | +3.2 |

AP denotes endodermal average precision. Within, Held out and Unscaled give mean absolute coverage deviations in percentage points. Changes in gap and risk compare held-out-study calibration with in-domain calibration.

#### Supplemental Table S4. Calibration and threshold transfer across four studies.

| Model | Scaling | T | τ | NLL | Brier | ECE | AURC | Cover | MAD | Risk | Endo | Gap | Recall |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| LogReg | Uncalibrated | 1.00 | 0.95 | 2.17 | 0.35 | 0.168 | 0.067 | 0.909 | 1.9 | 0.153 | 0.910 | +0.1 | 0.759 |
| LogReg | In-domain | 3.02 | 0.81 | 0.84 | 0.31 | 0.122 | 0.066 | 0.856 | 4.6 | 0.134 | 0.849 | −0.7 | 0.733 |
| LogReg | Held-out-study | 6.81 | 0.47 | 0.57 | 0.28 | 0.049 | 0.069 | 0.931 | 3.1 | 0.160 | 0.909 | −2.2 | 0.759 |
| LightGBM | Uncalibrated | 1.00 | 0.81 | 0.74 | 0.29 | 0.113 | 0.054 | 0.871 | 3.5 | 0.121 | 0.824 | −4.7 | 0.730 |
| LightGBM | In-domain | 1.24 | 0.92 | 0.64 | 0.28 | 0.095 | 0.055 | 0.744 | 15.6 | 0.084 | 0.705 | −3.9 | 0.667 |
| LightGBM | Held-out-study | 2.48 | 0.53 | 0.55 | 0.26 | 0.076 | 0.056 | 0.866 | 3.4 | 0.119 | 0.799 | −6.7 | 0.727 |
| ResidualMLP (seed 20261222) | Uncalibrated | 1.00 | 0.97 | 1.66 | 0.35 | 0.166 | 0.094 | 0.897 | 2.2 | 0.146 | 0.885 | −1.2 | 0.755 |
| ResidualMLP (seed 20261222) | In-domain | 2.28 | 0.92 | 0.79 | 0.32 | 0.130 | 0.101 | 0.823 | 7.7 | 0.120 | 0.804 | −1.8 | 0.723 |
| ResidualMLP (seed 20261222) | Held-out-study | 3.68 | 0.60 | 0.63 | 0.29 | 0.075 | 0.105 | 0.912 | 2.4 | 0.151 | 0.891 | −2.1 | 0.759 |
| MLP ensemble (3-seed) | Uncalibrated | 1.00 | 0.85 | 1.39 | 0.31 | 0.137 | 0.064 | 0.888 | 2.4 | 0.136 | 0.864 | −2.4 | 0.748 |
| MLP ensemble (3-seed) | In-domain | 2.02 | 0.89 | 0.76 | 0.29 | 0.105 | 0.064 | 0.806 | 9.4 | 0.110 | 0.782 | −2.4 | 0.707 |
| MLP ensemble (3-seed) | Held-out-study | 3.51 | 0.51 | 0.60 | 0.28 | 0.061 | 0.064 | 0.906 | 2.8 | 0.142 | 0.873 | −3.3 | 0.754 |

T denotes temperature and τ the MSP cutoff. NLL, Brier score and ECE quantify probability error. AURC summarizes risk across coverage levels. Cover, Risk, Endo and Recall are proportions for overall acceptance, selective risk, endodermal acceptance and endodermal recall, respectively. MAD and the signed gap are in percentage points.

#### Supplemental Table S5. Distances in neural and principal component space.

| Model | Space | Budget | AUROC | Match | Gain | Cover | Locked | Gain |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| ResidualMLP | MLP 128D L2 | Distance only | 0.749 | 38.1 | +7.4 | 91.7 | 32.1 | +6.0 |
| ResidualMLP | MLP 128D Raw | Distance only | 0.757 | 38.6 | +8.0 | 91.5 | 33.0 | +7.0 |
| ResidualMLP | PCA50 L2 | Distance only | 0.698 | 30.8 | +0.1 | 93.2 | 12.6 | −13.5 |
| ResidualMLP | PCA50 Raw | Distance only | 0.612 | 21.4 | −9.2 | 94.4 | 14.0 | −12.1 |
| ResidualMLP | MLP 128D L2 | 5+5 dual gate | 0.734 | 31.7 | +1.1 | 91.3 | 27.1 | +1.0 |
| ResidualMLP | MLP 128D Raw | 5+5 dual gate | 0.744 | 32.2 | +1.5 | 91.2 | 27.5 | +1.4 |
| ResidualMLP | PCA50 L2 | 5+5 dual gate | 0.710 | 29.7 | −0.9 | 92.1 | 20.2 | −5.8 |
| ResidualMLP | PCA50 Raw | 5+5 dual gate | 0.669 | 27.7 | −3.0 | 93.6 | 19.9 | −6.2 |
| ResidualMLP | MLP 128D L2 | 8+2 dual gate | 0.740 | 33.5 | +2.8 | 91.1 | 29.6 | +3.5 |
| ResidualMLP | MLP 128D Raw | 8+2 dual gate | 0.749 | 34.5 | +3.9 | 91.0 | 30.7 | +4.6 |
| ResidualMLP | PCA50 L2 | 8+2 dual gate | 0.706 | 30.3 | −0.3 | 92.9 | 16.1 | −9.9 |
| ResidualMLP | PCA50 Raw | 8+2 dual gate | 0.656 | 25.2 | −5.4 | 94.4 | 16.4 | −9.6 |
| Two-layer MLP | MLP 128D L2 | Distance only | 0.752 | 35.8 | +4.6 | 90.3 | 33.7 | +6.7 |
| Two-layer MLP | MLP 128D Raw | Distance only | 0.757 | 36.5 | +5.3 | 90.3 | 34.1 | +7.1 |
| Two-layer MLP | PCA50 L2 | Distance only | 0.698 | 30.8 | −0.5 | 93.2 | 12.6 | −14.3 |
| Two-layer MLP | PCA50 Raw | Distance only | 0.612 | 21.4 | −9.8 | 94.4 | 14.0 | −12.9 |
| Two-layer MLP | MLP 128D L2 | 5+5 dual gate | 0.741 | 31.7 | +0.5 | 90.7 | 27.7 | +0.8 |
| Two-layer MLP | MLP 128D Raw | 5+5 dual gate | 0.742 | 31.9 | +0.7 | 90.7 | 28.0 | +1.1 |
| Two-layer MLP | PCA50 L2 | 5+5 dual gate | 0.708 | 29.5 | −1.7 | 91.5 | 21.2 | −5.7 |
| Two-layer MLP | PCA50 Raw | 5+5 dual gate | 0.665 | 27.1 | −4.1 | 93.0 | 21.1 | −5.9 |
| Two-layer MLP | MLP 128D L2 | 8+2 dual gate | 0.743 | 32.8 | +1.6 | 90.3 | 30.2 | +3.2 |
| Two-layer MLP | MLP 128D Raw | 8+2 dual gate | 0.746 | 33.1 | +1.9 | 90.3 | 30.7 | +3.8 |
| Two-layer MLP | PCA50 L2 | 8+2 dual gate | 0.705 | 30.2 | −1.0 | 92.5 | 17.2 | −9.8 |
| Two-layer MLP | PCA50 Raw | 8+2 dual gate | 0.650 | 24.6 | −6.6 | 94.1 | 17.2 | −9.8 |

Match gives rejection at 90% known-cell acceptance. Cover and Locked give acceptance of known cells and rejection of unknown cells under fixed cutoffs. Rates are percentages and gains are percentage points relative to the same classifier with calibrated MSP. PCA50 uses 50 components. L2 denotes unit length. The two budgets refer to distance and probability, respectively.

#### Supplemental Table S6. Rejection of unseen tissues in 24 diagnostic rotations.

| Model and score | Role | AUROC | Match | Own | MLP | Cover | MAD | Locked | Status |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| ResidualMLP MSP | Baseline | 0.729 | 30.7 | +0.0 | +0.0 | 91.5 | 2.4 | 26.1 | Reference |
| ResidualMLP L2-kNN + MSP (5+5) | Primary gate | 0.734 | 31.7 | +1.1 | +1.1 | 91.3 | 2.3 | 27.1 | Below +10 pp |
| ResidualMLP L2-kNN + MSP (8+2) | Primary gate | 0.740 | 33.5 | +2.8 | +2.8 | 91.1 | 2.3 | 29.6 | Below +10 pp |
| Two-layer MLP MSP | Variant base | 0.750 | 31.2 | +0.0 | +0.6 | 90.8 | 2.6 | 27.0 | Reference |
| Two-layer MLP L2-kNN + MSP (5+5) | Variant gate | 0.741 | 31.7 | +0.5 | +1.0 | 90.7 | 2.6 | 27.7 | Below +10 pp |
| Two-layer MLP L2-kNN + MSP (8+2) | Variant gate | 0.743 | 32.8 | +1.6 | +2.1 | 90.3 | 2.6 | 30.2 | Below +10 pp |
| ResidualMLP Mahalanobis (128D) | Secondary | 0.791 | 45.4 | +14.8 | +14.8 | 92.9 | 4.0 | 34.6 | Secondary |
| ResidualMLP conformal score | Secondary | 0.730 | 33.5 | +2.8 | +2.8 | 93.1 | 3.9 | 22.8 | — |
| LogReg MSP | Aux. base | 0.755 | 34.3 | +0.0 | +3.6 | 93.2 | 3.3 | 24.3 | Reference |
| LogReg PCA50 + MSP (5+5) | Aux. gate | 0.704 | 31.7 | −2.5 | +1.1 | 94.5 | 4.9 | 19.5 | Below +10 pp |
| LightGBM MSP | Aux. base | 0.798 | 47.5 | +0.0 | +16.8 | 87.4 | 4.1 | 51.0 | Reference |
| LightGBM PCA50 + MSP (5+5) | Aux. gate | 0.758 | 43.6 | −3.9 | +13.0 | 91.0 | 3.8 | 41.5 | Below +10 pp |
| LightGBM PCA50 + MSP (8+2) | Aux. gate | 0.738 | 38.2 | −9.3 | +7.6 | 92.8 | 4.0 | 31.4 | Below +10 pp |
| LightGBM max-logit | Exploratory | 0.790 | 54.2 | +6.7 | +23.5 | 89.7 | 3.0 | 55.2 | Nine studies |
| LightGBM energy | Exploratory | 0.790 | 54.8 | +7.4 | +24.2 | 91.4 | 2.3 | 51.4 | — |
| LightGBM Shannon entropy | Exploratory | 0.812 | 54.0 | +6.5 | +23.3 | 86.9 | 4.9 | 59.6 | — |

Match gives rejection at matched coverage. Own and MLP give gains over the same classifier with MSP and over ResidualMLP MSP, respectively. Cover, MAD and Locked give coverage, mean absolute deviation and rejection with fixed cutoffs. Rates are percentages. Gains and MAD are in percentage points.

#### Supplemental Table S7. Rejection scores with eight training studies.

| Model and score | AUROC | Match | Risk | Gap | Cover | MAD | Locked | Original |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| LightGBM — Detected AGIs | 0.490 | 10.1 | 4.2 | 2.5 | 83.4 | 15.6 | 16.2 | 11.0 |
| LightGBM — Energy | 0.896 | 76.6 | 2.7 | 5.9 | 93.3 | 4.7 | 71.7 | 64.0 |
| LightGBM — Shannon entropy | 0.890 | 70.7 | 1.9 | 4.2 | 93.8 | 4.0 | 61.1 | 52.7 |
| LightGBM — Expression fraction | 0.467 | 5.7 | 4.2 | 7.0 | 90.7 | 4.7 | 4.8 | 8.4 |
| LightGBM — max-logit | 0.895 | 76.2 | 2.5 | 5.9 | 93.4 | 4.6 | 70.9 | 62.8 |
| LightGBM — MSP | 0.889 | 71.3 | 1.9 | 4.1 | 93.7 | 4.0 | 61.3 | 51.4 |
| LogReg — Detected AGIs | 0.490 | 10.1 | 5.9 | 2.5 | 83.4 | 15.6 | 16.2 | 11.0 |
| LogReg — Energy | 0.883 | 69.0 | 4.2 | 5.2 | 88.5 | 4.2 | 70.5 | 48.8 |
| LogReg — Shannon entropy | 0.827 | 50.7 | 3.0 | 6.0 | 91.7 | 3.6 | 41.3 | 29.6 |
| LogReg — Expression fraction | 0.467 | 5.7 | 6.0 | 7.0 | 90.7 | 4.7 | 4.8 | 8.4 |
| LogReg — max-logit | 0.883 | 69.0 | 4.2 | 5.2 | 88.6 | 4.2 | 70.4 | 48.8 |
| LogReg — MSP | 0.853 | 60.1 | 3.2 | 5.7 | 91.2 | 3.5 | 54.7 | 39.3 |
| ResidualMLP — L2-kNN + MSP (5+5) | 0.880 | 67.7 | 2.7 | 4.3 | 93.7 | 4.0 | 51.5 | 40.0 |
| ResidualMLP — L2-kNN + MSP (8+2) | 0.887 | 70.5 | 2.8 | 4.2 | 93.6 | 4.0 | 57.9 | 45.9 |
| ResidualMLP — Detected AGIs | 0.490 | 10.1 | 5.2 | 2.5 | 83.4 | 15.6 | 16.2 | 11.0 |
| ResidualMLP — Energy | 0.840 | 61.1 | 2.7 | 4.7 | 94.1 | 4.5 | 45.2 | 38.6 |
| ResidualMLP — Shannon entropy | 0.843 | 55.7 | 2.7 | 4.1 | 93.5 | 4.0 | 39.4 | 32.4 |
| ResidualMLP — Expression fraction | 0.467 | 5.7 | 5.2 | 7.0 | 90.7 | 4.7 | 4.8 | 8.4 |
| ResidualMLP — Mahalanobis (128D) | 0.915 | 75.9 | 3.0 | 4.1 | 94.7 | 4.9 | 61.2 | 52.8 |
| ResidualMLP — max-logit | 0.840 | 61.1 | 2.8 | 4.7 | 94.1 | 4.4 | 45.0 | 38.4 |
| ResidualMLP — MSP | 0.854 | 59.8 | 2.7 | 3.8 | 93.8 | 4.0 | 43.5 | 36.0 |

AUROC summarizes ranking. Match, Risk and Gap give rejection, selective risk and the study-weighted absolute endodermal gap at 90% known-cell acceptance in the five additional studies. Cover, MAD and Locked describe coverage, mean absolute deviation and rejection with fixed cutoffs. Original gives matched rejection in the four diagnostic studies. Rates are percentages. Gap and MAD are in percentage points. The post hoc comparison with ResidualMLP MSP weights omitted tissues equally for the gap, so subtracting the displayed study-weighted gaps gives a different contrast. In the post hoc screen, the following scores met the four numerical criteria. Values give the rejection gain, risk change, tissue-weighted gap change and locked MAD in pp. LightGBM MSP (+11.52, −0.79, +0.35, 3.99). LightGBM entropy (+10.93, −0.81, +0.41, 4.01). ResidualMLP 8+2 (+10.69, +0.10, +0.38, 3.96). ResidualMLP Mahalanobis (+16.09, +0.32, +0.41, 4.91).

#### Supplemental Table S8. Study contrasts and sensitivity to grouping.

| Study or analysis | Gain | Amendment | Risk change | Gap change | MAD |
| --- | --- | --- | --- | --- | --- |
| Jean-Baptiste (SRP166333) | +8.587 | +0.376 | +0.072 | +2.707 | 7.656 |
| Shulse (SRP169576) | +15.815 | +4.116 | +0.013 | +3.194 | 2.140 |
| Shahan (SRP267870) | +17.049 | +5.669 | −0.231 | +2.889 | 5.499 |
| Gala (SRP285817) | +17.395 | +5.487 | −0.823 | −1.714 | 2.919 |
| Nolan (SRP394711) | +23.114 | +8.728 | −0.233 | +3.233 | 4.987 |
| Primary 5-study mean (28 rot.) | +16.392 | +4.875 | −0.240 | +2.017 | 4.640 |
| Sensitivity 1: Lab clusters (4 groups, all pass) | +15.470 | +4.294 | −0.242 | +1.702 | 4.490 |
| Sensitivity 2: 10x-only (without Shulse, MAD > 5) | +16.536 | — | −0.304 | +1.673 | 5.265 |

Gain, risk and gap compare LightGBM max-logit with ResidualMLP MSP in percentage points. Amendment compares max-logit with MSP within LightGBM. The primary gap gives equal weight to omitted tissues. A dash indicates an unreported contrast.

#### Supplemental Table S9. Closed-set Macro-F1 with eight training studies.

| Study and cohort | Cells | MLP | LightGBM | LogReg | Class support |
| --- | --- | --- | --- | --- | --- |
| Ryu (SRP171040) (Diagnostic) | 20,631 | 0.816 | 0.831 | 0.809 | 6 classes |
| Denyer (SRP173393) (Diagnostic) | 7,750 | 0.742 | 0.763 | 0.731 | 6 classes |
| Zhang (SRP182008) (Diagnostic) | 11,877 | 0.783 | 0.803 | 0.753 | 6 classes |
| Wendrich (SRP235541) (Diagnostic) | 12,126 | 0.896 | 0.894 | 0.890 | 6 classes |
| Jean-Baptiste (SRP166333) (Expansion) | 10,668 | 0.652 | 0.653 | 0.650 | 4 present classes: 0.978 / 0.979 / 0.976 |
| Shulse (SRP169576) (Expansion) | 22,747 | 0.921 | 0.931 | 0.904 | 6 classes |
| Shahan (SRP267870) (Expansion) | 115,344 | 0.919 | 0.937 | 0.913 | 6 classes |
| Gala (SRP285817) (Expansion) | 5,575 | 0.921 | 0.938 | 0.901 | 6 classes |
| Nolan (SRP394711) (Expansion) | 54,421 | 0.869 | 0.884 | 0.857 | 6 classes |

Each model used the other eight studies for training. The three Macro-F1 scores include all six tissues. For Jean-Baptiste, the last column also gives Macro-F1 for the four tissues present, in the same model order. The diagnostic mean in the Discussion uses unrounded estimates.

#### Supplemental Table S10. Matched and deployed rejection of root, shuffled and leaf profiles.

| Model and score | Root | Swaps | Gene | Cell | Mesophyll | Guard |
| --- | --- | --- | --- | --- | --- | --- |
| ResidualMLP MSP | 30.7 / 26.1 | 30.9 / 26.2 | 33.1 / 28.1 | 50.0 / 43.0 | 28.2 / 23.8 | 48.8 / 41.5 |
| ResidualMLP L2-kNN + MSP (8+2) | 33.5 / 29.6 | 33.0 / 29.6 | 35.2 / 31.7 | 57.7 / 52.5 | 28.5 / 25.6 | 55.7 / 49.7 |
| ResidualMLP Mahalanobis | 45.4 / 34.6 | 39.3 / 29.1 | 42.1 / 32.0 | 71.3 / 59.2 | 26.6 / 18.8 | 69.0 / 54.8 |
| LogReg MSP | 34.3 / 24.3 | 39.6 / 29.6 | 47.5 / 35.6 | 46.5 / 33.7 | 40.4 / 30.1 | 56.6 / 43.2 |
| LightGBM MSP | 47.5 / 51.0 | 36.1 / 40.7 | 52.7 / 57.8 | 68.6 / 71.5 | 57.4 / 57.4 | 82.3 / 83.7 |
| LightGBM max-logit | 54.2 / 55.2 | 41.3 / 40.9 | 51.4 / 50.4 | 84.9 / 84.5 | 89.1 / 89.0 | 93.7 / 92.9 |
| Detected AGIs | 11.0 / 11.9 | 10.0 / 11.4 | 4.1 / 5.8 | 10.0 / 11.4 | 20.4 / 16.8 | 58.4 / 58.3 |

Each pair gives percent rejection at matched coverage and with locked cutoffs, respectively. Root denotes cells from omitted root tissues. Gene and Cell denote shuffling within genes and within cells.

#### Supplemental Table S11. Depth and rejection by leaf library.

| Leaf cells | Library | Cells | UMI | Genes | Genes only | MLP MSP | Tree MSP | Tree logit |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| Mesophyll | SRX10136411 (ATML1p) | 1,783 | 2628 | 1063 | 14.1 / 10.3 | 27.2 / 23.1 | 56.2 / 55.8 | 88.8 / 88.7 |
| Mesophyll | SRX10136412 (TMMp-1) | 46 | 475 | 378 | 87.1 / 84.1 | 38.6 / 32.9 | 73.2 / 76.7 | 94.4 / 93.9 |
| Mesophyll | SRX10136413 (TMMp-2) | 63 | 446 | 346 | 96.2 / 97.6 | 38.6 / 31.5 | 71.5 / 76.7 | 92.8 / 92.0 |
| Mesophyll | SRX10136414 (TMMp-3) | 46 | 406 | 330 | 92.4 / 90.3 | 40.5 / 33.2 | 68.6 / 73.8 | 92.1 / 91.1 |
| Leaf guard cell | SRX10136411 (ATML1p) | 1,357 | 5409 | 2029 | 3.7 / 2.9 | 49.8 / 42.5 | 87.7 / 89.3 | 94.7 / 94.6 |
| Leaf guard cell | SRX10136412 (TMMp-1) | 701 | 510 | 380 | 92.9 / 92.7 | 48.2 / 40.5 | 79.3 / 80.5 | 93.0 / 91.7 |
| Leaf guard cell | SRX10136413 (TMMp-2) | 615 | 474 | 362 | 95.7 / 96.4 | 47.9 / 40.7 | 78.7 / 80.0 | 93.1 / 91.6 |
| Leaf guard cell | SRX10136414 (TMMp-3) | 738 | 473 | 361 | 95.1 / 95.6 | 48.2 / 41.3 | 78.4 / 79.5 | 93.2 / 92.0 |

UMI and gene counts are medians. Each pair gives percent rejection at matched coverage and with a fixed cutoff, respectively. Genes only uses the number of detected genes. Tree denotes LightGBM and logit denotes max-logit. Reporter suffixes distinguish replicates.

#### Supplemental Table S12. Rejection of known roots after count thinning.

| Thinning | Failed | MLP, all | MLP, retained | Tree, all | Tree, retained |
| --- | --- | --- | --- | --- | --- |
| 100% UMI (unthinned) | 0.0% | 8.5% (+0.0) | 8.5% (+0.0) | 10.3% (+0.0) | 10.3% (+0.0) |
| 50% binomial UMI | 0.3% | 9.2% (+0.7) | 8.5% → 9.2% (+0.7) | 13.0% (+2.7) | 10.3% → 13.0% (+2.7) |
| 25% binomial UMI | 14.5% | 10.7% (+2.2) | 8.0% → 9.6% (+1.6) | 18.6% (+8.3) | 9.4% → 15.1% (+5.7) |
| 10% binomial UMI | 42.7% | 13.7% (+5.2) | 6.8% → 9.3% (+2.5) | 31.2% (+20.9) | 8.5% → 15.7% (+7.2) |
| ATML1p 2,628 (realized 2,403) | 0.0% | 8.9% (+0.4) | 8.5% → 8.9% (+0.4) | 10.9% (+0.6) | 10.3% → 10.9% (+0.6) |
| TMMp 450 | 0.2% | 11.8% (+3.3) | 8.6% → 11.8% (+3.3) | 19.5% (+9.2) | 10.3% → 19.5% (+9.2) |
| Pooled TMMp 442 | 0.2% | 11.8% (+3.3) | 8.6% → 11.8% (+3.3) | 19.6% (+9.3) | 10.3% → 19.7% (+9.4) |

Failed gives the percentage of cells with fewer than 200 detected genes after thinning. Retained compares the same cells before and after thinning. Parentheses show changes in percentage points. Tree denotes LightGBM max-logit and MLP denotes ResidualMLP MSP.

#### Supplemental Table S13. Sensitivity to the source of tissue labels.

| Source | Cells | Agree | κ | MLP | Tree | Gain A | MAD A | Gain B | MAD B | Gain C | MAD C | MSP MAD |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| scPlantDB | 52,384 | 100.0% | 1.000 | 0.763 | 0.763 | +1.1 | 2.3 | +2.8 | 2.3 | +23.5 | 3.0 | 2.4 |
| CellBlaster | 48,532 | 100.0% | 1.000 | 0.769 | 0.768 | — | — | — | — | — | — | — |
| Shahan | 11,002 | 87.7% | 0.845 | 0.755 | 0.768 | — | — | — | — | — | — | — |
| Sorted, fixed | 52,384 | 60.4% | 0.524 | 0.554 | 0.554 | +0.6 | 2.6 | +1.8 | 2.8 | +16.1 | 5.5 | 2.5 |
| Sorted, refit | 52,384 | 60.4% | 0.524 | 0.854 | 0.879 | +1.9 | 4.3 | +3.7 | 5.3 | +13.6 | 7.9 | 3.8 |

Agreement is relative to scPlantDB. MLP and Tree give Macro-F1. Shahan includes three reused libraries and CellBlaster shares the upstream labels. Sorted denotes FACS projections, evaluated with fixed predictions or after refitting. A, B and C denote the neural 5+5 rule, the neural 8+2 rule and LightGBM max-logit. Gains over ResidualMLP MSP and coverage MAD are in percentage points. MSP MAD refers to ResidualMLP. Dashes mark subsets without paired contrasts.

#### Supplemental Table S14. Changes after removing one gene panel at a time.

| Model | Full F1 | Organelle | Ribosome | Protoplast | Random | Difference | Both |
| --- | --- | --- | --- | --- | --- | --- | --- |
| LogReg | 0.753 | −0.01 (net +0.02) | −0.32 (net +0.15) | −0.91 | −2.07 | +1.15 (rank 1/11) | 2/4 |
| Two-layer MLP | 0.758 | +0.38 (net +0.83) | −0.51 (net +0.10) | −0.41 | −1.89 | +1.48 (rank 1/11) | 2/4 |
| LightGBM | 0.763 | +0.01 (net +0.14) | −0.16 (net −0.04) | +0.41 | −0.53 | +0.94 (rank 1/11) | 2/4 |

Changes from the full model are in percentage points. Net corrects for the effect of a matched random deletion. Random gives the mean change for ten deletions matched to the protoplasting panel by HVG count. Difference compares that panel with the random mean. Both counts studies in which removing the panel outperformed both controls.

#### Supplemental Table S15. Integrated gradients and numerical convergence.

| Model | Reference and rule | Count | Median | P95 | Raw P95 | ≥ 5% |
| --- | --- | --- | --- | --- | --- | --- |
| ResidualMLP | Zero: 64-pt uniform (float32) | 4,879 | 1.55e−01 | 6.72e−01 | 6.79e−01 | 3,814 |
| ResidualMLP | Zero: 64-pt uniform (float64) | 4,879 | 1.55e−01 | 6.72e−01 | 6.79e−01 | 3,814 |
| ResidualMLP | Zero: α = t⁴ GL-128 (float64) | 4,879 | 6.06e−15 | 1.78e−11 | 1.78e−11 | 0 |
| ResidualMLP | Zero: α = t⁴ GL-256 (float64) | 4,879 | 3.57e−16 | 2.17e−15 | 2.20e−15 | 0 |
| ResidualMLP | Zero: α = t⁴ GL-512 (float64) | 4,879 | 3.55e−16 | 2.13e−15 | 2.19e−15 | 0 |
| ResidualMLP | Zero: α = t⁴ GL-256 (native float32) | 4,879 | 1.16e−07 | 3.81e−07 | 3.88e−07 | 0 |
| ResidualMLP | 50 real refs: α = t⁴ GL-256 (per-path) | 243,950 | 2.24e−16 | 9.52e−16 | 9.95e−16 | 0 |
| ResidualMLP | 50 real refs: α = t⁴ GL-256 (per-cell mean) | 4,879 | 2.19e−16 | 7.75e−16 | 7.89e−16 | 0 |
| Two-layer MLP | Zero: 64-pt uniform (float32) | 4,879 | 4.12e−01 | 9.16e−01 | 9.27e−01 | 4,129 |
| Two-layer MLP | Zero: 64-pt uniform (float64) | 4,879 | 4.12e−01 | 9.16e−01 | 9.27e−01 | 4,129 |
| Two-layer MLP | Zero: α = t⁴ GL-128 (float64) | 4,879 | 3.68e−11 | 1.70e−08 | 1.75e−08 | 0 |
| Two-layer MLP | Zero: α = t⁴ GL-256 (float64) | 4,879 | 6.38e−16 | 1.89e−13 | 2.01e−13 | 0 |
| Two-layer MLP | Zero: α = t⁴ GL-512 (float64) | 4,879 | 2.72e−16 | 2.50e−15 | 2.72e−15 | 0 |
| Two-layer MLP | Zero: α = t⁴ GL-256 (native float32) | 4,879 | 1.08e−07 | 3.90e−07 | 4.23e−07 | 0 |
| Two-layer MLP | 50 real refs: α = t⁴ GL-256 (per-path) | 243,950 | 2.51e−16 | 1.04e−15 | 1.13e−15 | 0 |
| Two-layer MLP | 50 real refs: α = t⁴ GL-256 (per-cell mean) | 4,879 | 2.37e−16 | 7.53e−16 | 8.01e−16 | 0 |

The integration rule specifies the reference, nodes and precision. For transformed integration, the path coordinate α equals t raised to the fourth power as t runs from zero to one. GL denotes Gauss–Legendre quadrature. P95 gives the 95th percentile of relative residuals with the denominator bounded below by one. Raw P95 removes this bound. The final column counts cells or paths with residuals of at least 5%.

#### Supplemental Table S16. Endodermal markers among the 50 highest positive attributions.

| Study | Model | M/N | Uniform | Zero reference | Real references |
| --- | --- | --- | --- | --- | --- |
| SRP171040 | LogReg | 4/2000 | 1/50 (q=0.129, No) | 1/50 (AT1G16390, q=0.129, No) | 1/50 (AT1G16390, q=0.119, No) |
| SRP171040 | LightGBM | 4/2000 | 2/50 (q=0.00712, Yes) | 2/50 (AT1G30750, AT5G57620, q=0.0061, Yes) | 2/50 (AT1G30750, AT5G57620, q=0.0061, Yes) |
| SRP171040 | ResidualMLP | 4/2000 | 1/50 (q=0.129, No) | 2/50 (AT1G16390, AT5G57620, q=0.0061, Yes) | 2/50 (AT1G16390, AT5G57620, q=0.0061, Yes) |
| SRP173393 | LogReg | 4/2000 | 2/50 (q=0.00712, Yes) | 2/50 (AT1G30750, AT4G16270, q=0.0061, Yes) | 2/50 (AT1G30750, AT4G16270, q=0.0061, Yes) |
| SRP173393 | LightGBM | 4/2000 | 1/50 (q=0.129, No) | 1/50 (AT1G30750, q=0.129, No) | 1/50 (AT1G30750, q=0.119, No) |
| SRP173393 | ResidualMLP | 4/2000 | 3/50 (q=0.000231, Yes) | 3/50 (AT1G16390, AT4G16270, AT5G57620, q=0.000231, Yes) | 3/50 (AT1G16390, AT4G16270, AT5G57620, q=0.000231, Yes) |
| SRP182008 | LogReg | 5/2000 | 1/50 (q=0.13, No) | 1/50 (AT3G54220, q=0.13, No) | 1/50 (AT3G54220, q=0.119, No) |
| SRP182008 | LightGBM | 5/2000 | 1/50 (q=0.13, No) | 1/50 (AT1G16390, q=0.13, No) | 1/50 (AT1G16390, q=0.119, No) |
| SRP182008 | ResidualMLP | 5/2000 | 0/50 (q=1, No) | 0/50 (None, q=1, No) | 1/50 (AT5G57620, q=0.119, No) |
| SRP235541 | LogReg | 4/2000 | 2/50 (q=0.00712, Yes) | 2/50 (AT1G16390, AT1G30750, q=0.0061, Yes) | 2/50 (AT1G16390, AT1G30750, q=0.0061, Yes) |
| SRP235541 | LightGBM | 4/2000 | 3/50 (q=0.000231, Yes) | 3/50 (AT1G16390, AT1G30750, AT5G57620, q=0.000231, Yes) | 3/50 (AT1G16390, AT1G30750, AT5G57620, q=0.000231, Yes) |
| SRP235541 | ResidualMLP | 4/2000 | 3/50 (q=0.000231, Yes) | 3/50 (AT1G16390, AT4G16270, AT5G57620, q=0.000231, Yes) | 3/50 (AT1G16390, AT4G16270, AT5G57620, q=0.000231, Yes) |

M/N gives the number of markers among the training features. Entries show hits among 50 genes, the adjusted p-value q and whether q meets the 5% false discovery threshold. Only neural attributions vary with the reference and integration rule. Uniform uses 64 steps, zero uses 256 nodes and real uses 50 training references. With 256 nodes and a zero reference, 7/12 tests met the threshold.

#### Supplemental Table S17. Closed-set Macro-F1 before rejection in each cohort.

| Classifier | Five, all | Five, present | K = 9 all | K = 9 present |
| --- | --- | --- | --- | --- |
| LightGBM | 0.8685 | 0.9338 | 0.8482 | 0.8845 |
| Subsampled LightGBM | 0.8664 | 0.9311 | 0.8445 | 0.8805 |
| LogReg | 0.8452 | 0.9102 | 0.8233 | 0.8594 |
| ResidualMLP | 0.8562 | 0.9214 | 0.8355 | 0.8717 |
| Seurat | 0.8542 | 0.9192 | 0.8319 | 0.8681 |
| SingleR | 0.8401 | 0.9042 | 0.8093 | 0.8450 |
| CellTypist | 0.8522 | 0.9175 | 0.8374 | 0.8737 |

Exploratory study means for the five additional studies and all nine studies. All-class means use six classes. Present-class means include only tissues represented in each query. Jean-Baptiste lacks both root cap labels.

#### Supplemental Table S18. Paired estimates by test study.

| Endpoint | Jean-Baptiste | Shulse | Shahan | Gala | Nolan |
| --- | --- | --- | --- | --- | --- |
| Rejection gain | +8.59 | +15.82 | +17.05 | +17.40 | +23.11 |
| Risk change | +0.07 | +0.01 | −0.23 | −0.82 | −0.23 |
| Gap change | +2.71 | +3.19 | +2.89 | −1.71 | +3.23 |
| Deployment MAD | 7.66 | 2.14 | 5.50 | 2.92 | 4.99 |
| Model step 1 | +8.21 | +11.70 | +11.38 | +11.91 | +14.39 |
| Score step 2 | +0.38 | +4.12 | +5.67 | +5.49 | +8.73 |
| Score step 1 | +0.42 | +0.70 | +0.17 | +3.66 | +1.68 |
| Model step 2 | +8.16 | +15.11 | +16.88 | +13.74 | +21.43 |

Exploratory paired differences and coverage MAD in percentage points. The steps correspond to the two orders of changing classifier and score in Table 4.

#### Supplemental Table S19. Influence of omitting each test study on the paired estimates.

| Endpoint | Jean-Baptiste | Shulse | Shahan | Gala | Nolan |
| --- | --- | --- | --- | --- | --- |
| Rejection gain | +18.34 | +16.54 | +16.23 | +16.14 | +14.71 |
| Risk change | −0.32 | −0.30 | −0.24 | −0.09 | −0.24 |
| Gap change | +1.90 | +1.67 | +1.74 | +3.11 | +1.67 |
| Deployment MAD | 3.89 | 5.27 | 4.43 | 5.07 | 4.55 |
| Model step 1 | +12.34 | +11.47 | +11.55 | +11.42 | +10.80 |
| Score step 2 | +6.00 | +5.06 | +4.68 | +4.72 | +3.91 |
| Score step 1 | +1.55 | +1.48 | +1.62 | +0.74 | +1.24 |
| Model step 2 | +16.79 | +15.05 | +14.61 | +15.40 | +13.47 |

Exploratory estimates in percentage points. Each column omits one test study without refitting. Omitted tissues retain equal weight in the gap calculation.

#### Supplemental Table S20. Post hoc detection of loci associated with root cap layers and maturation.

| Study | Reference | Call | Cells | AT3G61930 | AT2G04025 | AT1G78520 | AT1G33280 | AT1G79580 |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| Ryu | Col | LRC | 2,231 | 1,521 | 39 | 140 | 1,061 | 681 |
| Ryu | Col | Col | 425 | 164 | 210 | 173 | 102 | 188 |
| Ryu | LRC | LRC | 1,193 | 898 | 12 | 4 | 706 | 64 |
| Denyer | Col | Col | 314 | 37 | 275 | 206 | 7 | 184 |
| Denyer | LRC | Col | 1,191 | 196 | 33 | 371 | 677 | 668 |
| Denyer | LRC | LRC | 285 | 124 | 3 | 47 | 195 | 124 |

Counts give cells with at least one raw UMI per locus. The Cells column gives the denominator. Col denotes columella and LRC lateral root cap. The five loci reflect root cap layer or maturation patterns described by Shahan et al. (2022). Each was detected under both labels, so these counts cannot distinguish columella from LRC. Only nonempty combinations of the two reference and predicted labels are shown. A cell can express multiple loci.

<!-- 089766c5498219dd0d32ed7f5f5f6fc78a0eb2322ec910d70c14c73283cf6cc1 -->

<!-- 9d69e5581c16759d68f67ae7480ba686a50d2f745738bd0eb904cddd8b6372db -->

<!-- 0a902e86bcc2166d0764226a321886e894141e0e3c688b5918765d078cc45af0 -->
