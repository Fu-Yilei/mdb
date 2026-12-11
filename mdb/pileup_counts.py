"""Import the caller's integer X/N columns alongside the reported methylation percentage."""

from __future__ import annotations

import numpy as np
import polars as pl

from mdb.ont_bed_parsing import discover_ont_beds
from mdb.pacbio_bed_parsing import discover_pacbio_beds
from mdb.schema import MAX_READ_COUNT, SampleTrack, TrackKey, encode_percent


def _count_scan(path, platform):
    if platform == "ont":
        scan = pl.scan_csv(path, separator="\t", has_header=False, infer_schema=False)
        if "column_12" not in scan.collect_schema().names():
            raise ValueError(
                f"{path}: --store-counts requires modkit N_mod (column 12) and N_valid_cov (column 10)"
            )
        fields = ["column_1", "column_2", "column_4", "column_6", "column_11", "column_12", "column_10"]
        scan = scan.select(fields).filter(pl.col("column_4").is_in(["m", "h"]))
        source = "modkit.N_mod"
    else:
        scan = pl.scan_csv(path, separator="\t", comment_prefix="##", infer_schema=False)
        names = scan.collect_schema().names()
        count = next((name for name in ("mod_count", "est_mod_count") if name in names), None)
        if not count:
            raise ValueError(f"{path}: --store-counts requires pb-cpg-tools mod_count or est_mod_count")
        score = "discretized_mod_score" if "discretized_mod_score" in names else "mod_score"
        fields = ["#chrom" if "#chrom" in names else "chrom", "begin", "code", "strand", score, count, "cov"]
        scan = scan.with_columns(pl.lit("m").alias("code"), pl.lit(".").alias("strand")).select(fields)
        source = f"pb-cpg-tools.{count}"
    scan = scan.rename(dict(zip(fields, ["chrom", "start", "code", "strand", "pct", "x", "n"])))
    return scan.with_columns(pl.col("start", "x", "n").cast(pl.Int64), pl.col("pct").cast(pl.Float64)), source


def read_paired_tracks(path, platform, chrom_slices, pos0):
    beds = discover_ont_beds(path) if platform == "ont" else discover_pacbio_beds(path)
    tracks = {}
    for hap, bed in beds.items():
        scan, source = _count_scan(bed, platform)
        parts = {TrackKey("5mC", hap, "combined"): []} if platform == "pacbio" else {}
        batches = (
            scan.collect_batches(chunk_size=250_000)
            if hasattr(scan, "collect_batches")
            else [scan.collect(engine="streaming")]
        )
        for batch in batches:
            if any(batch.null_count().row(0)):
                raise ValueError(f"{bed}: missing values in required pileup columns")
            if batch.filter(
                (pl.col("x") < 0) | (pl.col("n") > int(MAX_READ_COUNT)) | (pl.col("x") > pl.col("n"))
            ).height:
                raise ValueError(f"{bed}: invalid methylated-read count or coverage")
            # With no valid reads there is no methylation call to pair with counts.
            if batch.filter(
                (pl.col("n") > 0) & (~pl.col("pct").is_finite() | ~pl.col("pct").is_between(0, 100))
            ).height:
                raise ValueError(f"{bed}: invalid methylation percentage")
            for (chrom, code, symbol), group in batch.group_by(
                ["chrom", "code", "strand"], maintain_order=True
            ):
                strand = {"+": "plus", "-": "minus", ".": "combined", "*": "combined"}.get(symbol)
                if strand is None:
                    raise ValueError(f"{bed}: unsupported strand {symbol!r}")
                key = TrackKey({"m": "5mC", "h": "5hmC"}[code], hap, strand)
                chunks = parts.setdefault(key, [])
                if chrom not in chrom_slices:
                    continue
                group = group.filter(pl.col("n") > 0)
                lo, hi = chrom_slices[chrom]
                positions = pos0[lo:hi]
                starts = group["start"].to_numpy() - (strand == "minus")
                offsets = np.searchsorted(positions, starts)
                hits = np.flatnonzero(offsets < len(positions))
                hits = hits[positions[offsets[hits]] == starts[hits]]
                chunks.append(
                    (
                        (lo + offsets[hits]).astype(np.uint32),
                        encode_percent(group["pct"].to_numpy()[hits]),
                        group["n"].to_numpy()[hits].astype(np.uint32),
                        group["x"].to_numpy()[hits].astype(np.uint32),
                    )
                )
        for key, chunks in parts.items():
            if chunks:
                rows, values, coverage, methylated = (np.concatenate(col) for col in zip(*chunks))
            else:
                rows, values, coverage, methylated = (
                    np.empty(0, dtype) for dtype in (np.uint32, np.uint16, np.uint32, np.uint32)
                )
            order = np.argsort(rows, kind="stable")
            rows = rows[order]
            if np.any(rows[1:] == rows[:-1]):
                raise ValueError(f"{bed}: duplicate CpG within {key.name()}")
            tracks[key] = SampleTrack(
                key, rows, values[order], coverage[order], platform, hap, bed, 0, methylated[order], source
            )
    return tracks, beds
