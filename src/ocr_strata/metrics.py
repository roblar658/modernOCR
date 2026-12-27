"""OCR Evaluation Metrics, Bootstrap 95% CIs, Symbol Confusion Matrix, and Per-Stratum Analysis."""

from __future__ import annotations

import csv
import json
import random
from collections import Counter, defaultdict
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, List, Optional, Sequence, Tuple

from .strata import SampleRecord
from .tokenizer import tokenize_expression


@dataclass
class PredictionItem:
    record: SampleRecord
    prediction: str
    pred_domain: Optional[str] = None
    pred_font: Optional[str] = None
    pred_bold: Optional[bool] = None
    pred_italic: Optional[bool] = None
    pred_underline: Optional[bool] = None


def levenshtein_distance(seq_a: Sequence[str], seq_b: Sequence[str]) -> int:
    """Exact Levenshtein edit distance between two sequences."""
    n, m = len(seq_a), len(seq_b)
    if n == 0:
        return m
    if m == 0:
        return n
    prev = list(range(m + 1))
    curr = [0] * (m + 1)
    for i in range(1, n + 1):
        curr[0] = i
        a_i = seq_a[i - 1]
        for j in range(1, m + 1):
            cost = 0 if a_i == seq_b[j - 1] else 1
            curr[j] = min(prev[j] + 1, curr[j - 1] + 1, prev[j - 1] + cost)
        prev, curr = curr, prev
    return prev[m]


def levenshtein_substitutions(ref: Sequence[str], hyp: Sequence[str]) -> List[Tuple[str, str]]:
    """Return list of (ref_token, hyp_token) substitutions via DP backtrace."""
    n, m = len(ref), len(hyp)
    dp = [[0] * (m + 1) for _ in range(n + 1)]
    for i in range(n + 1):
        dp[i][0] = i
    for j in range(m + 1):
        dp[0][j] = j
    for i in range(1, n + 1):
        for j in range(1, m + 1):
            cost = 0 if ref[i - 1] == hyp[j - 1] else 1
            dp[i][j] = min(dp[i - 1][j] + 1, dp[i][j - 1] + 1, dp[i - 1][j - 1] + cost)

    subs: List[Tuple[str, str]] = []
    i, j = n, m
    while i > 0 and j > 0:
        if ref[i - 1] == hyp[j - 1]:
            i -= 1
            j -= 1
        elif dp[i][j] == dp[i - 1][j - 1] + 1:
            subs.append((ref[i - 1], hyp[j - 1]))
            i -= 1
            j -= 1
        elif dp[i][j] == dp[i - 1][j] + 1:
            i -= 1
        else:
            j -= 1
    return subs


def compute_sample_metrics(reference: str, prediction: str) -> Dict[str, float]:
    """Compute per-sample CER, TER (token error rate), exact match, and normalized edit similarity."""
    char_dist = levenshtein_distance(list(reference), list(prediction))
    char_len = max(1, len(reference))
    cer = char_dist / char_len

    ref_toks = tokenize_expression(reference)
    hyp_toks = tokenize_expression(prediction)
    tok_dist = levenshtein_distance(ref_toks, hyp_toks)
    tok_len = max(1, len(ref_toks))
    ter = tok_dist / tok_len

    exact = 1.0 if reference == prediction else 0.0
    norm_sim = 1.0 - (tok_dist / max(len(ref_toks), len(hyp_toks), 1))
    return {
        "char_dist": float(char_dist),
        "char_len": float(char_len),
        "cer": cer,
        "tok_dist": float(tok_dist),
        "tok_len": float(tok_len),
        "ter": ter,
        "exact_match": exact,
        "norm_edit_sim": max(0.0, norm_sim),
    }


def aggregate_metrics(items: Sequence[PredictionItem]) -> Dict[str, float]:
    """Aggregate corpus-level micro CER, micro TER, Exact Match Accuracy, and auxiliary accuracies."""
    if not items:
        return {
            "count": 0,
            "cer": 0.0,
            "ter": 0.0,
            "exact_match": 0.0,
            "norm_edit_sim": 0.0,
        }
    total_cd = 0.0
    total_cl = 0.0
    total_td = 0.0
    total_tl = 0.0
    exact_sum = 0.0
    sim_sum = 0.0

    dom_ok, dom_n = 0, 0
    font_ok, font_n = 0, 0
    bold_ok, italic_ok, under_ok, style_n = 0, 0, 0, 0

    for item in items:
        m = compute_sample_metrics(item.record.target_text, item.prediction)
        total_cd += m["char_dist"]
        total_cl += m["char_len"]
        total_td += m["tok_dist"]
        total_tl += m["tok_len"]
        exact_sum += m["exact_match"]
        sim_sum += m["norm_edit_sim"]

        if item.pred_domain is not None:
            dom_n += 1
            dom_ok += int(item.pred_domain == item.record.domain)
        if item.pred_font is not None:
            font_n += 1
            font_ok += int(item.pred_font == item.record.font)
        if item.pred_bold is not None and item.pred_italic is not None and item.pred_underline is not None:
            style_n += 1
            bold_ok += int(item.pred_bold == item.record.bold)
            italic_ok += int(item.pred_italic == item.record.italic)
            under_ok += int(item.pred_underline == item.record.underline)

    n = len(items)
    res: Dict[str, float] = {
        "count": n,
        "cer": round(total_cd / max(1.0, total_cl), 5),
        "ter": round(total_td / max(1.0, total_tl), 5),
        "exact_match": round(exact_sum / n, 5),
        "norm_edit_sim": round(sim_sum / n, 5),
    }
    if dom_n > 0:
        res["aux_domain_acc"] = round(dom_ok / dom_n, 5)
    if font_n > 0:
        res["aux_font_acc"] = round(font_ok / font_n, 5)
    if style_n > 0:
        res["aux_bold_acc"] = round(bold_ok / style_n, 5)
        res["aux_italic_acc"] = round(italic_ok / style_n, 5)
        res["aux_underline_acc"] = round(under_ok / style_n, 5)
    return res


def bootstrap_confidence_intervals(
    items: Sequence[PredictionItem],
    n_bootstrap: int = 300,
    seed: int = 42,
) -> Dict[str, Tuple[float, float]]:
    """Compute 95% bootstrap confidence intervals for micro CER, TER, and Exact Match."""
    if len(items) < 2:
        m = aggregate_metrics(items)
        return {
            "cer_ci95": (m["cer"], m["cer"]),
            "ter_ci95": (m["ter"], m["ter"]),
            "exact_match_ci95": (m["exact_match"], m["exact_match"]),
        }

    # Precompute per-sample stats once for fast bootstrapping
    cached = [compute_sample_metrics(it.record.target_text, it.prediction) for it in items]
    n = len(cached)
    rng = random.Random(seed)
    cers, ters, ems = [], [], []
    for _ in range(n_bootstrap):
        cd = cl = td = tl = em = 0.0
        for _ in range(n):
            row = cached[rng.randrange(n)]
            cd += row["char_dist"]
            cl += row["char_len"]
            td += row["tok_dist"]
            tl += row["tok_len"]
            em += row["exact_match"]
        cers.append(cd / max(1.0, cl))
        ters.append(td / max(1.0, tl))
        ems.append(em / n)

    def _ci(vals: List[float]) -> Tuple[float, float]:
        s = sorted(vals)
        lo = s[int(0.025 * len(s))]
        hi = s[min(len(s) - 1, int(0.975 * len(s)))]
        return (round(lo, 5), round(hi, 5))

    return {
        "cer_ci95": _ci(cers),
        "ter_ci95": _ci(ters),
        "exact_match_ci95": _ci(ems),
    }


def compute_top_confusions(items: Sequence[PredictionItem], top_k: int = 25) -> List[Dict[str, object]]:
    """Identify the most frequent token substitution errors across the evaluation split."""
    counter: Counter[Tuple[str, str]] = Counter()
    for it in items:
        if it.record.target_text == it.prediction:
            continue
        ref_t = tokenize_expression(it.record.target_text)
        hyp_t = tokenize_expression(it.prediction)
        for pair in levenshtein_substitutions(ref_t, hyp_t):
            counter[pair] += 1
    return [
        {"reference": ref, "predicted": hyp, "count": cnt}
        for (ref, hyp), cnt in counter.most_common(top_k)
    ]


def evaluate_stratified_predictions(
    items: Sequence[PredictionItem],
    split_name: str = "test",
    n_bootstrap: int = 300,
) -> Dict[str, object]:
    """Produce a comprehensive stratified evaluation report across every single axis & stratum."""
    overall = aggregate_metrics(items)
    cis = bootstrap_confidence_intervals(items, n_bootstrap=n_bootstrap)

    def _group_by(attr: str) -> Dict[str, Dict[str, float]]:
        buckets: Dict[str, List[PredictionItem]] = defaultdict(list)
        for it in items:
            buckets[str(getattr(it.record, attr))].append(it)
        return {k: aggregate_metrics(v) for k, v in sorted(buckets.items())}

    per_stratum = _group_by("stratum_id")
    worst_strata = sorted(
        [{"stratum_id": sid, **m} for sid, m in per_stratum.items()],
        key=lambda x: (-x["ter"], -x["cer"], x["exact_match"]),
    )[:20]
    best_strata = sorted(
        [{"stratum_id": sid, **m} for sid, m in per_stratum.items()],
        key=lambda x: (x["ter"], x["cer"], -x["exact_match"]),
    )[:10]

    # Font x Style matrix and Domain x Size matrix for heatmap reporting
    font_style: Dict[str, Dict[str, float]] = {}
    fs_buckets: Dict[Tuple[str, str], List[PredictionItem]] = defaultdict(list)
    for it in items:
        fs_buckets[(it.record.font, it.record.style_label)].append(it)
    for (font, style), grp in sorted(fs_buckets.items()):
        font_style[f"{font}|{style}"] = aggregate_metrics(grp)

    domain_size: Dict[str, Dict[str, float]] = {}
    ds_buckets: Dict[Tuple[str, int], List[PredictionItem]] = defaultdict(list)
    for it in items:
        ds_buckets[(it.record.domain, it.record.size)].append(it)
    for (dom, sz), grp in sorted(ds_buckets.items()):
        domain_size[f"{dom}|sz{sz}"] = aggregate_metrics(grp)

    return {
        "split": split_name,
        "overall": overall,
        "confidence_intervals_95": cis,
        "by_domain": _group_by("domain"),
        "by_subcategory": _group_by("subcategory"),
        "by_font": _group_by("font"),
        "by_size": _group_by("size"),
        "by_style": _group_by("style_label"),
        "by_font_style": font_style,
        "by_domain_size": domain_size,
        "per_stratum_count": len(per_stratum),
        "worst_20_strata": worst_strata,
        "best_10_strata": best_strata,
        "top_token_confusions": compute_top_confusions(items, top_k=25),
        "per_stratum": per_stratum,
    }


def save_evaluation_report(report: Dict[str, object], output_dir: Path, prefix: str = "test") -> None:
    """Save JSON summary + per-stratum CSV + slice summary CSV."""
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    # Full JSON report (without massive inline per_stratum duplication in main summary)
    summary = {k: v for k, v in report.items() if k != "per_stratum"}
    with (output_dir / f"{prefix}_evaluation_summary.json").open("w", encoding="utf-8") as f:
        json.dump(summary, f, ensure_ascii=False, indent=2)

    # Export EVERY fine-grained stratum to CSV
    per_stratum: Dict[str, Dict[str, float]] = report["per_stratum"]  # type: ignore[assignment]
    if per_stratum:
        sample_keys = list(next(iter(per_stratum.values())).keys())
        fieldnames = ["stratum_id"] + sample_keys
        with (output_dir / f"{prefix}_per_stratum_metrics.csv").open("w", encoding="utf-8", newline="") as f:
            writer = csv.DictWriter(f, fieldnames=fieldnames)
            writer.writeheader()
            for sid, metrics in sorted(per_stratum.items()):
                writer.writerow({"stratum_id": sid, **metrics})
