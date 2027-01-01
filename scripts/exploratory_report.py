"""Build the exploratory section once for both manuscript formats."""
from __future__ import annotations

from dataclasses import dataclass
from statistics import mean

from verify_exploratory import CAP, ENDPOINTS, MLP, MSP, TREE, indexed, require, verify

NAMES = {
    TREE: "LightGBM max-logit", CAP: "Subsampled LightGBM max-logit", MSP: "LightGBM MSP",
    "logreg:max_logit": "LogReg max-logit", "Seurat": "Seurat", "logreg:msp_b": "LogReg MSP",
    "SingleR": "SingleR", "SingleR:delta.next": "SingleR secondary",
    MLP: "ResidualMLP MSP", "CellTypist": "CellTypist",
}
CLOSED = {"lightgbm": "LightGBM", CAP: "Subsampled LightGBM", "logreg": "LogReg",
          "mlp11": "ResidualMLP", "Seurat": "Seurat", "SingleR": "SingleR", "CellTypist": "CellTypist"}
EFFECTS = ("Rejection gain", "Risk change", "Gap change", "Deployment MAD",
           "Model step 1", "Score step 2", "Score step 1", "Model step 2")

def pct(value, n=2):
    return f"{100 * float(value):.{n}f}"


def pp(value, n=2, signed=True):
    return format(float(value), ("+" if signed else "") + f".{n}f").replace("-", "−")


def field(rows, key):
    values = {r[key] for r in rows}
    require(len(values) == 1, (key, values))
    return values.pop()


@dataclass
class Table:
    title: str
    headers: list
    rows: list
    left: int = 1


def build():
    data = verify()
    modes = indexed(data["open_summary"], "method", "mode")
    matched = {m: modes[m, "matched"] for m in NAMES}
    main = [r for m, r in matched.items() if m != "SingleR:delta.next"]
    nominal = {m: r for (m, mode), r in modes.items() if mode != "matched"}
    closed = indexed(data["closed_summary"], "method", "cohort")
    intervals = indexed(data["bootstrap_intervals"], "endpoint")
    effects = indexed(data["study_and_leave_one_out"], "view", "study")
    studies = [s for view, s in effects if view == "study"]
    authors = {r["study"]: r["author_year"].rsplit(" ", 1)[0] for r in data["study_aliases"]}
    shulse, gala = (next(s for s in studies if authors[s] == a) for a in ("Shulse", "Gala"))
    n = len(studies)
    total = len(authors)
    n_rot = field(main, "rotations")
    applicable = field(main, "applicable_gap")
    coverage = pct(field(main, "coverage"), 0) + "%"
    f1 = [float(closed[m, "S_new"]["macro_F1"]) for m in CLOSED]
    rejection = [float(r["unknown_reject"]) for r in main]
    lo, hi = min(rejection), max(rejection)
    span = f"{pct(lo, 1)}% to {pct(hi, 1)}%"
    config, env, settings = data["compute_lock"], data["environment"], data["method_settings"]
    rver = env["r_session"].split()[2]
    packages = {r["package"]: r["version"] for r in data["R_packages"]}
    ct = config["CellTypist"]
    versions = {r["name"]: r["version"] for r in env["celltypist"]["packages"]}
    cap = config["Seurat"]["cap"]
    require(cap == config[CAP]["cap"] and config["SingleR"]["cap"] == ct["cap"] == 0, "reference sizes")
    require(not ct["majority_voting"] and ct["feature_selection"] and ct["use_SGD"] and ct["mini_batch"],
            "CellTypist mode")
    panels = data["panel_checks"]
    small, full = (int(field([r for r in panels if (r["study"] == shulse) == flag], "genes"))
                   for flag in (True, False))
    receipt = data["timestamp"]
    require(receipt["chain_verified"] and receipt["nonce_verified"] and "digicert" in receipt["endpoint"],
            "receipt metadata")
    draws = int(field(data["bootstrap_intervals"], "B"))
    low_q, high_q = settings["percentile_low"], settings["percentile_high"]
    level = f"{high_q - low_q:g}%"
    rotations = [r for r in data["open_rotations"] if r["mode"] == "matched"]
    per = indexed(data["open_by_study"], "method", "mode", "study")
    wins = sum(float(per[CAP, "matched", s]["unknown_reject"]) >
               float(per["Seurat", "matched", s]["unknown_reject"]) for s in studies)
    def subset(m, root):
        selected = [r for r in rotations if r["method"] == m and (r["held"] in ("Columella", "LRC")) == root]
        return pct(mean(float(r["unknown_reject"]) for r in selected))
    endo = [mean(float(r["endo"]) for r in rotations if r["method"] == m and r["endo"]) for m in NAMES]
    study_endo = [float(r["endo"]) for r in matched.values()]
    require(min(endo) > float(matched[TREE]["coverage"]), "mean Endodermis acceptance")
    lrc = [float(r["auroc"]) for r in rotations if r["method"] == "CellTypist" and r["held"] == "LRC"]
    below = sum(v < 0.5 for v in lrc)
    a = Table(f"Open-set scores at {coverage} known acceptance on the five additional studies ({n} studies, {n_rot} rotations)",
              ["Method and score", "Unknown rejected (%)", "AUROC", "Risk (%)", "Endo. gap (pp)"],
              [[NAMES[m], pct(r["unknown_reject"]), f"{float(r['auroc']):.4f}", pct(r["risk"]),
                pct(r["gap_tissue_equal"])] for m, r in matched.items()])
    thresholds = {
        "SingleR": "Native pruning",
        "Seurat": f"Customary transfer score < {settings['seurat_cutoff']}",
        "CellTypist": f"Native probability < {settings['celltypist_cutoff']}",
    }
    b = Table("Native, customary and locked deployment thresholds",
              ["Method", "Threshold source", "Known accepted (%)", "Unknown rejected (%)"],
              [[NAMES[m], thresholds.get(m, "Locked inner folds"), pct(nominal[m]["coverage"]),
                pct(nominal[m]["unknown_reject"])] for m in [*thresholds, TREE, MSP, "logreg:max_logit", "logreg:msp_b", MLP]], 2)
    cov = [float(r["coverage"]) for r in nominal.values()]
    accept = [float(nominal[m]["coverage"]) for m in thresholds]
    passed = [pct(1 - float(nominal[m]["unknown_reject"]), 0) + "%" for m in thresholds]
    c = Table(f"Closed-set Macro-F1 before rejection on the five additional studies ({n} studies) and K = {total} ({total} studies)",
              ["Classifier", "Five, all", "Five, present", f"K = {total} all", f"K = {total} present"],
              [[label] + [f"{float(closed[m, cohort][col]):.4f}" for cohort in ("S_new", "K9")
                          for col in ("macro_F1", "macro_F1_present")] for m, label in CLOSED.items()])
    missing = {r["study"] for r in data["closed_studies"] if not int(r["LRC_n"]) and not int(r["Columella_n"])}
    require(missing == {"SRP166333"}, "unsupported classes")
    def value(k, x, precision=2):
        return pp(x, precision, k != "locked_mad_pp")

    def view_table(view, title):
        return Table(title, ["Endpoint"] + [authors[s] for s in studies],
                     [[label] + [value(k, effects[view, s][k]) for s in studies]
                      for label, k in zip(EFFECTS, ENDPOINTS)])

    estimates = []
    for label, k in zip(EFFECTS, ENDPOINTS):
        r = intervals[k,]
        values = [float(effects["study", s][k]) for s in studies]
        bounds = f"[{value(k, r['lower95_pp'])}, {value(k, r['upper95_pp'])}]"
        estimates.append([label, value(k, r["point_pp"]), bounds,
                          f"{value(k, min(values))} to {value(k, max(values))}"])
    d = Table("Paired query-cell bootstrap and study sensitivity on the five additional studies (pp)",
              ["Endpoint", "Estimate", f"{level} interval", "Study range"], estimates)
    each = view_table("study", "Individual studies (pp)")
    omit = view_table("omit", "Recalculated after omitting the named study (pp)")
    positive = [s for s in studies if float(effects["study", s]["gap_delta_pp"]) > 0]
    require(set(studies) - set(positive) == {gala}, "gap signs")
    omission = [float(effects["omit", s]["gap_delta_pp"]) for s in positive]
    evidence = indexed(data["evidence_access"], "resource")
    overlap = indexed(data["training_overlap"], "model", "study")
    def matches(m, state):
        return {s for s in authors if overlap[m, s]["training_overlap"] == state}
    unlisted = matches("scPlantAnnotate", "absent from list")
    unknown = matches("scPlantLLM", "unresolved")
    require(unlisted == unknown == {shulse}, "Shulse evidence")
    annotated = len(matches("scPlantAnnotate", "study overlap"))
    confirmed = len(matches("scPlantLLM", "study overlap"))
    unresolved = len(matches("scPlantFormer", "unresolved"))
    aliases = data["study_aliases"]
    shared = [int(r["S1_shared_admitted_SRX"]) for r in aliases]
    admitted = [int(r["project_admitted_SRX"]) for r in aliases]
    require(shared == admitted and "Table 3" in evidence["scPlantFormer",]["result"] and
            "skipped" in evidence["PCTE-Bench",]["result"], "evidence availability")
    warnings = [int(r["kmeans_warnings"]) for r in data["runtime_by_split"] if r["method"] == "SingleR"]
    require(hi == float(matched[TREE]["unknown_reject"]), "highest matched rejection")
    def rejection_rate(m, digits=2):
        return pct(matched[m]["unknown_reject"], digits) + "%"

    def operating_rates(m):
        return pct(nominal[m]["unknown_reject"]) + "%", pct(nominal[m]["coverage"]) + "%"

    require(wins == n, "Study count for identical subsampled references")
    methods = [
        f"SingleR, Seurat and CellTypist used the same exclusions and query cells. All three normalized counts over shared loci ({small:,} for Shulse and {full:,} otherwise), including measured zeros. After normalization to {settings['normalization']:,} counts per cell, we took the natural logarithm of one plus each value. The original models normalized over all {full:,} loci.",
        "SingleR @Aran2019 used the full reference, Wilcoxon marker selection and reference aggregation. For each cell, we subtracted the score of the unpruned label from the median across labels. An alternative rejection score used the negative margin to the next label (delta.next). Native pruning used the distribution of scores in the unlabeled query.",
        f"For Seurat @Stuart2019, we sampled up to {cap:,} reference cells per study and tissue without replacement. A LightGBM control used the same cells with its usual preprocessing. Seurat projected queries onto reference principal components and used dimensions 1–{settings['pc_count']} for anchor search and label transfer. The highest transfer score determined the label, and one minus that score measured unfamiliarity. Both Seurat anchor transfer and native SingleR pruning draw on other query cells.",
        "CellTypist @Conde2022 used the full reference to assign each query cell its best match, without majority voting. We used the negative maximum decision value for ranking and the unassigned category under probability matching for native rejection.",
        f"We resampled query cells with replacement within study and tissue, sharing each of {draws:,} bootstrap draws across methods and rotations. Matched boundaries were recalculated with proportional allocation of ties, while locked cutoffs stayed fixed. The {level} intervals use the linearly interpolated {low_q}th and {high_q}th percentiles. We also omitted each study in turn without refitting.",
    ]
    details = (f"Sampling used PCG64 with seed {config['seed']}, retaining the packages’ internal seed defaults. In R {rver}, SingleR {packages['SingleR']} aggregated reference cells and Seurat {packages['Seurat']} used LogNormalize with {settings['variable_features']:,} variable features selected in the reference. During SingleR aggregation, k-means produced {sum(warnings)} convergence warnings across {sum(x > 0 for x in warnings)} of {len(warnings)} splits. We retained the default outputs. "
               f"CellTypist {versions['celltypist']} ran under Python {env['celltypist']['version']} with scikit-learn {versions['scikit-learn']}. Training used the top {ct['top_genes']} genes per class and stochastic gradient descent for {ct['epochs']} epochs, each comprising {ct['batch_number']} batches of {ct['training_batch']:,} cells. After inverse transformation, each cell total was within {settings['row_tolerance']} of {settings['normalization']:,}. To limit memory use, we scaled inputs in blocks, calculating reference statistics in double precision and centering and scaling in single precision in package order, with an upper limit of {settings['upper_clip']}. The full query graph exceeded available memory, so we omitted majority voting in every split.")
    results = [
        f"In the exploratory comparison, six-class Macro-F1 ranged from {min(f1):.2f} to {max(f1):.2f} across classifiers (Supplemental Table S17). With the full reference and known-cell acceptance matched at {coverage}, rejection was {rejection_rate(TREE)} for LightGBM max-logit, {rejection_rate(MSP)} for LightGBM MSP, {rejection_rate('SingleR')} for SingleR and {rejection_rate('CellTypist')} for CellTypist (Table 2). The alternative SingleR score rejected {rejection_rate('SingleR:delta.next')}. When LRC was missing, CellTypist AUROC fell below 0.5 in all {below} eligible studies (mean {mean(lrc):.4f}).",
        f"Seurat used a subsampled reference. With the same reference cells and {coverage} matched acceptance, LightGBM max-logit rejected {rejection_rate(CAP)} of unknown cells compared with {rejection_rate('Seurat')} for Seurat (Table 2). LightGBM rejected more unknown cells in all {wins} studies. The difference was concentrated outside the root cap. Rejection averaged {subset(CAP, False)}% for LightGBM and {subset('Seurat', False)}% for Seurat across rotations omitting one of the other four tissues, but only {subset(CAP, True)}% and {subset('Seurat', True)}%, respectively, when either root cap tissue was missing.",
        f"With the full reference, LightGBM max-logit had higher selective risk than LightGBM MSP ({pct(matched[TREE]['risk'])}% versus {pct(matched[MSP]['risk'])}%) and a larger absolute endodermal gap ({pct(matched[TREE]['gap_tissue_equal'])} versus {pct(matched[MSP]['gap_tissue_equal'])} pp). Across scores, mean endodermal acceptance ranged from {pct(min(endo), 1)}% to {pct(max(endo), 1)}% when rotations received equal weight and from {pct(min(study_endo), 1)}% to {pct(max(study_endo), 1)}% when studies received equal weight.",
        f"Under each method’s own decision rule, acceptance of known cells ranged from {pct(min(cov), 1)}% to {pct(max(cov), 1)}% (Table 3). For example, native CellTypist probability matching rejected {operating_rates('CellTypist')[0]} of unknown cells while accepting {operating_rates('CellTypist')[1]} of known cells. Because calibration and acceptance of known cells differ across these rules, their rejection rates cannot be used to rank the methods.",
        f"Paired estimates showed a wider endodermal gap in {len(positive)} studies and a narrower gap in Gala (Table 4 and Supplemental Table S18). Excluding Gala raised the estimated increase to {pp(effects['omit', gala]['gap_delta_pp'])} pp, whereas excluding any one of the other studies reduced it to between {pp(min(omission))} and {pp(max(omission))} pp. Coverage MAD exceeded 5 pp when we omitted Shulse ({pp(effects['omit', shulse]['locked_mad_pp'], signed=False)} pp) or Gala ({pp(effects['omit', gala]['locked_mad_pp'], signed=False)} pp) (Supplemental Table S19).",
        f"We audited training lists and accessions for three pretrained plant models without running them. The scPlantAnnotate list @Lu2026 included {annotated} of the {total} studies and omitted Shulse. The scPlantLLM supplement @Cao2025 listed all {sum(admitted)} accessions, but pretraining overlap was clear for only {confirmed} studies because Shulse also featured in later testing and fine-tuning. The relevant scPlantFormer supplement @Zhang2024Plant was unavailable, leaving overlap unresolved for all {unresolved} studies. Matching a study does not establish that individual cells were reused.",
        "Access restrictions prevented verification of the official PCTE-Bench code and terminology @Yawar2026, so we omitted that comparison without substituting a different full-evidence or in situ hybridization score.",
    ]
    return dict(full=full, tables=[a, b, d, c, each, omit], methods=methods, results=results, details=details, span=span)
