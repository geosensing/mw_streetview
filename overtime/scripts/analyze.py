"""Offline over-time analysis for the 5-city matched major-road panel."""

from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

CITY_LABELS = {
    "bangkok": "Bangkok",
    "dhaka": "Dhaka",
    "jakarta": "Jakarta",
    "lagos": "Lagos",
    "wayne2": "Wayne, MI",
}


def paired_share_bootstrap(df_city: pd.DataFrame, w_col: str, m_col: str, n_boot=4000):
    """Paired location-level cluster bootstrap for change in women's share (pp)."""
    piv = df_city.pivot(index="start_id", columns="wave", values=[w_col, m_col]).fillna(
        0
    )
    w0 = piv[(w_col, "baseline")].to_numpy(dtype=float)
    m0 = piv[(m_col, "baseline")].to_numpy(dtype=float)
    w1 = piv[(w_col, "followup")].to_numpy(dtype=float)
    m1 = piv[(m_col, "followup")].to_numpy(dtype=float)

    n0, n1 = w0.sum() + m0.sum(), w1.sum() + m1.sum()
    p0 = 100.0 * w0.sum() / n0 if n0 > 0 else np.nan
    p1 = 100.0 * w1.sum() / n1 if n1 > 0 else np.nan
    diff = p1 - p0

    rng = np.random.default_rng(42)
    idx = rng.integers(0, len(w0), size=(n_boot, len(w0)))
    bw0, bm0 = w0[idx].sum(axis=1), m0[idx].sum(axis=1)
    bw1, bm1 = w1[idx].sum(axis=1), m1[idx].sum(axis=1)
    valid = (bw0 + bm0 > 0) & (bw1 + bm1 > 0)
    bp0 = np.where(valid, 100.0 * bw0 / np.where(valid, bw0 + bm0, 1.0), np.nan)
    bp1 = np.where(valid, 100.0 * bw1 / np.where(valid, bw1 + bm1, 1.0), np.nan)
    bdiff = bp1 - bp0
    bdiff = bdiff[~np.isnan(bdiff)]
    lo, hi = np.percentile(bdiff, [2.5, 97.5]) if len(bdiff) else (np.nan, np.nan)
    se = float(np.std(bdiff, ddof=1)) if len(bdiff) > 1 else np.nan
    return p0, p1, diff, se, lo, hi, int(n0), int(n1)


def main():
    root = Path("overtime")
    tabs = root / "tabs"
    figs = root / "figs"
    tabs.mkdir(parents=True, exist_ok=True)
    figs.mkdir(parents=True, exist_ok=True)

    loc = pd.read_csv(root / "data/locations.csv.gz", keep_default_na=False)
    img = pd.read_csv(root / "data/images.csv.gz")

    # 1. Refresh table by city
    loc["cov_2017"] = loc.archive_pano_key.ne("")
    loc["cov_2026"] = loc.new_pano_key.ne("")
    loc["refreshed"] = loc.refresh_state.eq("refreshed")
    loc["new_cov"] = loc.refresh_state.eq("new_coverage")
    loc["old_yr"] = pd.to_numeric(loc.archive_month.str[:4], errors="coerce")
    loc["new_yr"] = pd.to_numeric(loc.new_month.str[:4], errors="coerce")
    loc["gap_yr"] = loc["new_yr"] - loc["old_yr"]

    ref_loc = loc[loc.refreshed]
    med_gap = ref_loc.groupby("city").gap_yr.median()
    refresh = (
        loc.groupby("city", sort=True)
        .agg(
            starts=("start_id", "size"),
            cov_2017=("cov_2017", "sum"),
            cov_2026=("cov_2026", "sum"),
            refreshed=("refreshed", "sum"),
            new_cov=("new_cov", "sum"),
        )
        .reset_index()
    )
    refresh["refresh_pct"] = 100.0 * refresh.refreshed / refresh.cov_2017
    refresh["median_gap_yr"] = refresh.city.map(med_gap)
    refresh.to_csv(tabs / "refresh_by_city.csv", index=False)

    # 2. Strictly paired analysis on refreshed coordinates (both waves present)
    paired = img[img.refresh_state.eq("refreshed")].copy()
    counts_per_loc = paired.groupby(["city", "start_id"]).wave.nunique()
    assert counts_per_loc.eq(2).all(), "Expected exactly 2 waves per refreshed location"

    rows = []
    for city, grp in paired.groupby("city", sort=True):
        p0, p1, diff, se, lo, hi, n0, n1 = paired_share_bootstrap(
            grp, "women_count", "men_count"
        )
        r0, r1, rdiff, rse, rlo, rhi, rn0, rn1 = paired_share_bootstrap(
            grp, "women_twowheeler", "men_twowheeler"
        )
        b = grp[grp.wave.eq("baseline")]
        f = grp[grp.wave.eq("followup")]
        rows.append(
            {
                "city": city,
                "label": CITY_LABELS[city],
                "pairs": len(b),
                "median_gap_yr": float(med_gap[city]),
                "base_pos": int(b.n_person.gt(0).sum()),
                "fup_pos": int(f.n_person.gt(0).sum()),
                "base_ped_n": n0,
                "fup_ped_n": n1,
                "base_ped_women_pct": p0,
                "fup_ped_women_pct": p1,
                "ped_diff_pp": diff,
                "ped_se_pp": se,
                "ped_ci_lo": lo,
                "ped_ci_hi": hi,
                "base_rider_n": rn0,
                "fup_rider_n": rn1,
                "base_rider_women_pct": r0,
                "fup_rider_women_pct": r1,
                "rider_diff_pp": rdiff,
                "rider_se_pp": rse,
                "rider_ci_lo": rlo,
                "rider_ci_hi": rhi,
                "base_unclear": int(b.unclear_count.fillna(0).sum()),
                "fup_unclear": int(f.unclear_count.fillna(0).sum()),
            }
        )
    summary = pd.DataFrame(rows)
    summary.to_csv(tabs / "overtime_by_city.csv", index=False)

    # Compact LaTeX table for paper
    tex_df = summary[
        [
            "label",
            "pairs",
            "median_gap_yr",
            "base_ped_women_pct",
            "fup_ped_women_pct",
            "ped_diff_pp",
        ]
    ].copy()
    tex_df["ped_ci"] = [
        f"[{lo:+.1f}, {hi:+.1f}]"
        for lo, hi in zip(summary.ped_ci_lo, summary.ped_ci_hi, strict=True)
    ]
    tex_df["rider_change"] = [
        (f"{r0:.1f} $\\to$ {r1:.1f} ({rd:+.1f})" if rn0 >= 10 and rn1 >= 10 else "---")
        for r0, r1, rd, rn0, rn1 in zip(
            summary.base_rider_women_pct,
            summary.fup_rider_women_pct,
            summary.rider_diff_pp,
            summary.base_rider_n,
            summary.fup_rider_n,
            strict=True,
        )
    ]
    tex_df.to_latex(
        tabs / "overtime.tex",
        index=False,
        escape=False,
        column_format="lrrrrrcr",
        header=[
            "City",
            "Pairs",
            "Gap (yr)",
            "2017 (\\%)",
            "2026 (\\%)",
            "Diff (pp)",
            "95\\% CI",
            "Riders (\\%, $\\Delta$ pp)",
        ],
        formatters={
            "pairs": "{:,}".format,
            "median_gap_yr": "{:.0f}".format,
            "base_ped_women_pct": "{:.1f}".format,
            "fup_ped_women_pct": "{:.1f}".format,
            "ped_diff_pp": "{:+.1f}".format,
        },
    )

    # 3. Dhaka 2026 cross-section check: refreshed vs new_coverage streets
    dhaka_2026 = img[img.city.eq("dhaka") & img.wave.eq("followup")]
    dhaka_grp = (
        dhaka_2026.groupby("refresh_state")
        .agg(
            images=("start_id", "size"),
            pos=("n_person", lambda s: int(s.gt(0).sum())),
            women_ped=("women_count", "sum"),
            men_ped=("men_count", "sum"),
            women_rider=("women_twowheeler", "sum"),
            men_rider=("men_twowheeler", "sum"),
            unclear=("unclear_count", "sum"),
        )
        .reset_index()
    )
    dhaka_grp["ped_n"] = (dhaka_grp.women_ped + dhaka_grp.men_ped).astype(int)
    dhaka_grp["ped_women_pct"] = 100.0 * dhaka_grp.women_ped / dhaka_grp.ped_n
    dhaka_grp.to_csv(tabs / "dhaka_cross_section.csv", index=False)

    d_ref = dhaka_2026[dhaka_2026.refresh_state.eq("refreshed")]
    d_new = dhaka_2026[dhaka_2026.refresh_state.eq("new_coverage")]
    wr = d_ref.women_count.fillna(0).to_numpy(dtype=float)
    mr = d_ref.men_count.fillna(0).to_numpy(dtype=float)
    wn = d_new.women_count.fillna(0).to_numpy(dtype=float)
    mn = d_new.men_count.fillna(0).to_numpy(dtype=float)
    rng = np.random.default_rng(42)
    ir = rng.integers(0, len(wr), size=(4000, len(wr)))
    in_ = rng.integers(0, len(wn), size=(4000, len(wn)))
    b_ref = 100.0 * wr[ir].sum(axis=1) / (wr[ir].sum(axis=1) + mr[ir].sum(axis=1))
    b_new = 100.0 * wn[in_].sum(axis=1) / (wn[in_].sum(axis=1) + mn[in_].sum(axis=1))
    d_diff = b_new - b_ref
    dhaka_diff_pp = float(
        dhaka_grp.set_index("refresh_state").at["new_coverage", "ped_women_pct"]
        - dhaka_grp.set_index("refresh_state").at["refreshed", "ped_women_pct"]
    )
    dhaka_se_pp = float(np.std(d_diff, ddof=1))
    dhaka_ci_lo, dhaka_ci_hi = np.percentile(d_diff, [2.5, 97.5])

    # 4. Two-panel figure: pedestrians (5 cities) & two-wheeler riders (4 cities)
    plt.switch_backend("Agg")
    order = summary.sort_values("fup_ped_women_pct").reset_index(drop=True)
    rider_order = order[order.city.ne("wayne2")].reset_index(drop=True)

    fig, (ax1, ax2) = plt.subplots(
        1, 2, figsize=(8.2, 3.1), layout="constrained", sharex=False
    )
    for ax, data, c0, c1, title in [
        (
            ax1,
            order,
            "base_ped_women_pct",
            "fup_ped_women_pct",
            "Pedestrians (all 5 cities)",
        ),
        (
            ax2,
            rider_order,
            "base_rider_women_pct",
            "fup_rider_women_pct",
            "Two-wheeler riders (4 cities)",
        ),
    ]:
        y = np.arange(len(data))
        for idx, row in data.iterrows():
            ax.plot(
                [row[c0], row[c1]],
                [idx, idx],
                color="#8a9ba8",
                linewidth=2.0,
                zorder=1,
            )
        ax.scatter(
            data[c0],
            y,
            s=52,
            color="white",
            edgecolor="#496579",
            linewidth=1.8,
            label="Baseline (2013–2017)",
            zorder=3,
        )
        ax.scatter(
            data[c1],
            y,
            s=52,
            color="#496579",
            label="Follow-up (2024–2026)",
            zorder=4,
        )
        ax.set_yticks(y)
        ax.set_yticklabels(data.label, fontsize=9.5)
        ax.set_title(title, fontsize=10)
        ax.set_xlim(0, 45)
        ax.set_xticks([0, 10, 20, 30, 40])
        ax.tick_params(labelsize=9)
        ax.grid(axis="x", color=".91", linewidth=0.6)
        ax.set_axisbelow(True)
        ax.spines[["right", "top"]].set_visible(False)
    ax1.legend(frameon=False, loc="lower right", fontsize=8.5)
    fig.supxlabel("Women's share of classified sightings (%)", fontsize=10.5)
    fig.savefig(figs / "overtime_change.pdf")
    fig.savefig(figs / "overtime_change.png", dpi=160)
    plt.close(fig)

    # 5. LaTeX macros for overtime section
    by_city = summary.set_index("city")
    ref_city = refresh.set_index("city")
    dhaka_cs = dhaka_grp.set_index("refresh_state")
    values = {
        "OTStarts": len(loc),
        "OTBaseCovered": int(loc.cov_2017.sum()),
        "OTRefreshed": int(loc.refreshed.sum()),
        "OTRefreshPct": f"{100 * loc.refreshed.sum() / loc.cov_2017.sum():.1f}",
        "OTFupAcquired": int(img.wave.eq("followup").sum()),
        "OTFupSent": int((img.wave.eq("followup") & img.n_person.gt(0)).sum()),
        "OTDhakaCovOld": f"{100 * ref_city.at['dhaka', 'cov_2017'] / 1000:.1f}",
        "OTDhakaCovNew": f"{100 * ref_city.at['dhaka', 'cov_2026'] / 1000:.1f}",
        "OTDhakaNewCov": int(ref_city.at["dhaka", "new_cov"]),
        "OTDhakaRefPct": f"{dhaka_cs.at['refreshed', 'ped_women_pct']:.1f}",
        "OTDhakaNewPct": f"{dhaka_cs.at['new_coverage', 'ped_women_pct']:.1f}",
        "OTDhakaRefN": int(dhaka_cs.at["refreshed", "ped_n"]),
        "OTDhakaNewN": int(dhaka_cs.at["new_coverage", "ped_n"]),
        "OTDhakaDiff": f"{dhaka_diff_pp:+.1f}",
        "OTDhakaSE": f"{dhaka_se_pp:.1f}",
        "OTDhakaCILo": f"{dhaka_ci_lo:+.1f}",
        "OTDhakaCIHi": f"{dhaka_ci_hi:+.1f}",
        "OTJakartaRiderOld": f"{by_city.at['jakarta', 'base_rider_women_pct']:.1f}",
        "OTJakartaRiderNew": f"{by_city.at['jakarta', 'fup_rider_women_pct']:.1f}",
        "OTJakartaRiderDiff": f"{by_city.at['jakarta', 'rider_diff_pp']:+.1f}",
        "OTJakartaRiderSE": f"{by_city.at['jakarta', 'rider_se_pp']:.1f}",
        "OTJakartaRiderOldN": int(by_city.at["jakarta", "base_rider_n"]),
        "OTJakartaRiderNewN": int(by_city.at["jakarta", "fup_rider_n"]),
    }
    lines = [
        r"\newcommand{"
        + chr(92)
        + name
        + "}{"
        + (f"{v:,}" if isinstance(v, (int, np.integer)) else v)
        + "}"
        for name, v in values.items()
    ]
    (tabs / "numbers.tex").write_text("\n".join(lines) + "\n")
    print("Wrote overtime/tabs/numbers.tex, overtime.tex, and overtime_change.pdf")


if __name__ == "__main__":
    main()
