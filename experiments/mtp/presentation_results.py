"""Format regenerated measurements as the tables and metrics used in the presentation."""

from itertools import product
from math import isclose

from experiments.mtp.case_studies import BATCH_SIZES, Case
from experiments.mtp.run import ACCEPTANCE, BATCHES, DRAFT_DEPTH, OUTPUTS
from speculative_mtp import MTPConfig


def markdown_table(headers, rows):
    lines = [headers, ["---"] * len(headers), *rows]
    return "\n".join("| " + " | ".join(line) + " |" for line in lines)


def course_results(course, original):
    runs = course["runs"]
    cases = {(row["batch"], row["output"], row["accept_prob"]): row for row in runs}
    baseline_fields = ("prefill_seconds", "decode_seconds", "first_token_seconds", "peak_gib")
    for row in original["runs"]:
        key = (row["batch"], row["output"], None)
        for field in baseline_fields:
            if not isclose(cases[key][field], row[field], rel_tol=1e-9, abs_tol=1e-10):
                raise ValueError(f"Course baseline mismatch for {key}, metric {field}")

    expected_tokens = [
        (f"{p:g}", f"{MTPConfig(DRAFT_DEPTH, p).tokens_per_round(DRAFT_DEPTH):.3f}")
        for p in ACCEPTANCE
    ]
    latency = []
    for batch, output in product(BATCHES, OUTPUTS):
        ordinary = cases[batch, output, None]
        mtp = [cases[batch, output, p] for p in ACCEPTANCE]
        latency.append((
            str(batch), str(output), f"{ordinary['decode_ms_per_token']:.2f}",
            *(f"{row['decode_ms_per_token']:.2f} ({row['speedup']:.2f}×)" for row in mtp),
        ))
    active = [row for row in runs if row["guesses"]]
    speedups = [row["speedup"] for row in active]
    peak = max(row["peak_gib"] for row in active)

    memory = []
    for batch in BATCHES:
        ordinary = cases[batch, 128, None]
        mtp = cases[batch, 128, 0.8]
        memory.append((
            str(batch), f"{ordinary['peak_gib']:.2f}", f"{mtp['peak_gib']:.2f}",
            f"{mtp['peak_gib'] - ordinary['peak_gib']:+.2f}", f"{mtp['draft_weights_gib']:.2f}",
            f"{mtp['draft_prefill_kv_gib']:.2f}",
        ))
    ordinary = cases[64, 128, None]
    mtp = cases[64, 128, 0.8]
    request_speedup = (
        (ordinary["prefill_seconds"] + ordinary["decode_seconds"])
        / (mtp["prefill_seconds"] + mtp["decode_seconds"])
    )
    return [
        "## Slide 4. Expected output per full round",
        markdown_table(("Acceptance probability", "Output tokens per round"), expected_tokens),
        "## Slides 6–7 and 12. Required workloads and decode speedup",
        f"The matrix contains {len(active)} MTP runs and {len(original['runs'])} ordinary runs. "
        "The ordinary runs match the saved results from the unmodified course code.",
        markdown_table(
            ("Batch", "Output tokens", "Ordinary ms/token", "MTP p = 0.6", "MTP p = 0.8"),
            latency,
        ),
        f"Decode speedups span {min(speedups):.2f}×–{max(speedups):.2f}×. "
        f"The highest required MTP peak is {peak:.2f} GiB.",
        "## Slide 10. Peak memory and request latency",
        markdown_table(
            ("Batch", "Ordinary peak (GiB)", "MTP peak (GiB)", "Extra (GiB)",
             "Draft weights (GiB)", "Draft prefill KV (GiB)"),
            memory,
        ),
        f"Batch 64 with 128 output tokens and p = 0.8 has {mtp['speedup']:.2f}× decode speedup "
        f"and {request_speedup:.2f}× end-to-end speedup, with "
        f"{mtp['prefill_seconds']:.2f} s of MTP prefill.",
        "[Required run data](mtp/results.json)",
        "## First-round break-even acceptance",
        markdown_table(("Batch", "Ordinary step (ms)", "MTP round (ms)", "Break-even p"), [
            (str(row["batch"]), f"{row['baseline_step_ms']:.2f}",
             f"{row['mtp_round_ms']:.2f}", f"{row['break_even_probability']:.3f}")
            for row in course["acceptance_study"]
        ]),
        "[Acceptance plot](mtp/acceptance_sweep.png)",
    ]


def sweep_results(studies):
    runs = studies["runs"]
    cases = {
        Case(row["batch"], row["guesses"], row["accept_prob"], row["hbm_scale"], row["compute_scale"]): row
        for row in runs
    }
    depth_runs = [row for row in runs if "depth" in row["studies"] and row["guesses"]]
    depth_rows = []
    for p in sorted({row["accept_prob"] for row in depth_runs}):
        group = [row for row in depth_runs if row["accept_prob"] == p]
        best = max(group, key=lambda row: row["speedup"])
        deepest = max(group, key=lambda row: row["guesses"])
        depth_rows.append((f"{p:g}", str(best["guesses"]), f"{best['speedup']:.2f}×",
                           f"{deepest['speedup']:.2f}×"))

    batch_rows = []
    for batch in BATCH_SIZES:
        ordinary = cases[Case(batch)]
        mtp = cases[Case(batch, DRAFT_DEPTH, 0.8)]
        performance = (
            f"{ordinary['decode_tokens_per_second']:,.0f}",
            f"{mtp['decode_tokens_per_second']:,.0f}",
            f"{mtp['speedup']:.2f}×",
        ) if mtp["speedup"] is not None else ("Infeasible", "Infeasible", "—")
        batch_rows.append((
            str(batch), *performance, f"{ordinary['peak_gib']:.2f}", f"{mtp['peak_gib']:.2f}",
        ))
    nominal = cases[Case(64, DRAFT_DEPTH, 0.8)]["decode_tokens_per_second"]
    hbm = cases[Case(64, DRAFT_DEPTH, 0.8, 2, 1)]["decode_tokens_per_second"]
    flops = cases[Case(64, DRAFT_DEPTH, 0.8, 1, 2)]["decode_tokens_per_second"]

    selected = []
    for hbm_scale, compute_scale in ((0.5, 2), (1, 1), (2, 2), (4, 2)):
        ordinary = cases[Case(64, hbm_scale=hbm_scale, compute_scale=compute_scale)]
        mtp = cases[Case(64, DRAFT_DEPTH, 0.8, hbm_scale, compute_scale)]
        selected.append((
            f"{hbm_scale:g}×", f"{compute_scale:g}×", f"{compute_scale / hbm_scale:g}×",
            f"{ordinary['decode_tokens_per_second']:,.0f}", f"{mtp['decode_tokens_per_second']:,.0f}",
            f"{mtp['speedup']:.2f}×",
        ))
    hardware_peak = max(
        row["decode_tokens_per_second"] for row in runs
        if "hardware" in row["studies"] and row["batch"] == 64 and row["guesses"]
    )
    return [
        "## Slide 8. Optimal speculation depth",
        markdown_table(("p", "Fastest depth", "Best speedup", "Speedup at D = 8"), depth_rows),
        "[Speedup vs. speculation depth](mtp_case_studies/case1_depth.png)",
        "## Slide 9. Batch size and the performance bottleneck",
        markdown_table(
            ("Batch", "Ordinary tok/s", "MTP tok/s at p = 0.8", "Speedup",
             "Ordinary peak (GiB)", "MTP peak (GiB)"),
            batch_rows,
        ),
        f"At batch 64 and p = 0.8, doubling HBM raises MTP throughput by {hbm / nominal - 1:.0%}. "
        f"Doubling peak FLOPS raises it by {flops / nominal - 1:.0%}.",
        "[Speedup and throughput vs. batch size](mtp_case_studies/case2_batch.png)",
        "## Slide 11. Hardware balance and decode throughput",
        markdown_table(
            ("HBM", "Peak FLOPS", "Relative FLOPS/HBM", "Ordinary tok/s", "MTP tok/s", "Speedup"),
            selected,
        ),
        f"The fastest simulated MTP configuration at batch 64 reaches {hardware_peak:,.0f} tok/s.",
        "[Hardware speedup heatmaps](mtp_case_studies/case3_hardware.png) and "
        "[throughput vs. FLOPS/HBM](mtp_case_studies/case3_ratio.png)",
        f"[Sweep data for {len(runs)} configurations](mtp_case_studies/results.json)",
    ]


def public_results(public):
    runs = public["runs"]
    relative_errors = [row["speedup"] / row["paper_speedup"] - 1 for row in runs if row["guesses"]]
    return [
        "## Slides 12–13. FastMTP comparison",
        f"The reported rates are approximate readings from [FastMTP Figure 3]({public['reference']}). "
        "The simulator uses the corresponding reported output lengths per round to set acceptance.",
        markdown_table(
            ("Depth", "Reported tokens/round", "Simulated tok/s", "Reported tok/s",
             "Simulated speedup", "Reported speedup"),
            [
                (str(row["guesses"]), f"{row['paper_tokens_per_round']:.2f}",
                 f"{row['decode_tokens_per_second']:.1f}", f"≈{row['paper_tokens_per_second']:.0f}",
                 f"{row['speedup']:.2f}×", f"≈{row['paper_speedup']:.2f}×")
                for row in runs
            ],
        ),
        f"Simulated MTP speedups exceed the reported values by about "
        f"{min(relative_errors):.0%}–{max(relative_errors):.0%}.",
        "[Public comparison data](mtp_public/public_check.json)",
    ]


def write_report(path, course, original, studies, public):
    sections = [
        "# Reproduced presentation results",
        "RAPID-LLM models MiMo-7B in BF16. All simulator timings and memory estimates "
        "are analytical results for the supplied GPU configurations.",
        *course_results(course, original),
        *sweep_results(studies),
        *public_results(public),
    ]
    path.write_text("\n\n".join(sections) + "\n", encoding="utf-8")
