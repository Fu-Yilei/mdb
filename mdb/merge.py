from __future__ import annotations

import glob
import os
from contextlib import ExitStack
from pathlib import Path
from concurrent.futures import ThreadPoolExecutor, as_completed
from dataclasses import dataclass
from typing import Any

import numpy as np

from mdb.create import load_index
from mdb.schema import TrackKey, VALUE_MISSING, VALUE_DENOMINATOR, pack_counts, unpack_counts
from mdb.store_transaction import staged_store
from mdb.storage import (
    append_view_columns,
    cohort_backend,
    create_cohort_store,
    create_view_store,
    encode_cohort_dense,
    paired_count_writer,
    load_cohort_index,
    load_cohort_manifest,
    load_track_manifest,
    load_view_columns,
    read_track,
    sample_manifest,
)


@dataclass
class ColumnEntry:
    sample_id: str
    bundle_path: str
    platform: str
    source_path: str
    input_tag: str
    sources: tuple[tuple[TrackKey, ...], ...]
    count_source: str | None


def _normalize_backend(value: str | None) -> str:
    backend = (value or "zarr").strip().lower()
    if backend not in {"npy", "zarr"}:
        raise ValueError(f"Unsupported cohort backend: {value}")
    return backend


def _zarr_config_from_args(args) -> dict[str, Any]:
    return {
        "row_chunk": max(int(getattr(args, "zarr_row_chunk", 65536)), 1),
        "codec": str(getattr(args, "zarr_codec", "zstd")),
        "clevel": int(getattr(args, "zarr_clevel", 5)),
        "shuffle": str(getattr(args, "zarr_shuffle", "bitshuffle")),
        "codec_threads": max(int(getattr(args, "zarr_codec_threads", 4)), 1),
    }


def _configure_zarr_threads(zarr_config: dict[str, Any], backend: str) -> None:
    if backend != "zarr":
        return
    try:
        from numcodecs import blosc  # type: ignore[import-not-found]
    except ImportError as exc:
        raise RuntimeError(
            "zarr backend requested but numcodecs is not installed. "
            "Install dependencies: zarr>=3.1.1 and numcodecs>=0.12."
        ) from exc
    blosc.set_nthreads(int(zarr_config["codec_threads"]))


def _expand_inputs(inputs: list[str]) -> list[str]:
    expanded: list[str] = []
    for item in inputs:
        hits = glob.glob(item)
        expanded.extend(sorted(hits) if hits else [item])
    if len(expanded) == 1 and os.path.isfile(expanded[0]) and expanded[0].endswith(".txt"):
        with open(expanded[0], "r") as f:
            expanded = [line.strip() for line in f if line.strip()]
    out = [os.path.abspath(p) for p in expanded if os.path.isdir(p)]
    if not out:
        raise FileNotFoundError("No valid input sample bundles found.")
    return out


def _sample_views(keys, mode, modifiedc):
    """Resolve native versus pooled haplotypes for this sample before joining cohort columns."""
    groups = {}
    for source in keys:
        if modifiedc and source.assay not in {"5mC", "5hmC"}:
            continue
        assay = "modifiedC" if modifiedc else source.assay
        haps = groups.setdefault((assay, source.strand), {})
        haps.setdefault(source.haplotype, []).append(source)
    views = {}
    for (assay, strand), haps in groups.items():
        for hap, sources in haps.items():
            if mode != "combined-only" or hap == "combined":
                views[TrackKey(assay, hap, strand)] = (tuple(sources),)
        if mode != "as-is" and "combined" not in haps:
            phased = tuple(tuple(haps[h]) for h in ("hp1", "hp2") if h in haps)
            if phased:
                views[TrackKey(assay, "combined", strand)] = phased
    return views


def _collect_track_entries(paths, mode, modifiedc):
    index_path = None
    paired = None
    entries = {}
    for path in paths:
        manifest = sample_manifest(path)
        sample = manifest["sample_id"]
        has_counts = bool(manifest.get("count_encoding"))
        if paired is not None and has_counts != paired:
            raise ValueError(f"Sample {sample}: cannot mix count-enabled and call-only bundles in one cohort")
        paired = has_counts
        if index_path is not None and index_path != manifest["index_path"]:
            raise ValueError("All sample bundles must use the same index path")
        index_path = manifest["index_path"]
        meta = {key: load_track_manifest(path, key) for key in map(TrackKey.from_name, manifest["tracks"])}
        for key, groups in _sample_views(meta, mode, modifiedc).items():
            sources = [src for group in groups for src in group]
            phased = sorted({src.haplotype for src in sources if src.haplotype != key.haplotype})
            if phased and not paired:
                raise ValueError(
                    f"Sample {sample}: synthesizing {key.name()} requires paired read counts. "
                    "Re-import the source pileup with --store-counts."
                )
            if phased:
                tag = "phased-only:" + "+".join(phased)
            else:
                tag = key.haplotype if modifiedc else meta[sources[0]]["input_tag"]
            source = (
                path
                if modifiedc and not paired
                else " | ".join(dict.fromkeys(meta[src]["source_path"] for src in sources))
            )
            count_source = (
                " + ".join(sorted({meta[src]["count_source"] for src in sources})) if paired else None
            )
            entry = ColumnEntry(sample, path, manifest["platform"], source, tag, tuple(groups), count_source)
            entries.setdefault(key, []).append(entry)
    for key, columns in entries.items():
        ids = [e.sample_id for e in columns]
        if len(set(ids)) != len(ids):
            raise ValueError(f"View {key.name()} has duplicate sample ids")
    return index_path, entries, paired


def _calls_from_counts(packed):
    x, n = unpack_counts(packed)
    calls = np.full(packed.shape, VALUE_MISSING, np.uint16)
    present = n > 0
    calls[present] = np.rint(x[present].astype(np.float64) * VALUE_DENOMINATOR / n[present]).astype(np.uint16)
    return calls


def _combine_counts(left, right, *, same_reads):
    if left is None:
        return right
    ax, an = unpack_counts(left)
    bx, bn = unpack_counts(right)
    if same_reads:
        if np.any((an > 0) & (bn > 0) & (an != bn)):
            raise ValueError(
                "Cannot combine modification counts with different valid coverage at the same CpG"
            )
        depth = np.maximum(an, bn)
    else:
        depth = an.astype(np.uint64) + bn
    return pack_counts(ax.astype(np.uint64) + bx, depth)


def _column_chunk(groups, key, chrom, lo, hi, paired):
    pooled = groups[0][0].key.haplotype != key.haplotype
    counts = None
    for group in groups:
        hap_calls, hap_counts = None, None
        for reader in group:
            if chrom not in reader.chroms_present:
                continue
            native = reader.chrom_values(chrom)[lo:hi]
            if paired:
                raw = reader.chrom_counts(chrom)[lo:hi]
                if not np.array_equal(raw != 0, native != VALUE_MISSING):
                    raise ValueError(
                        f"Call/count mask mismatch in {reader.path}, {reader.key.name()}, {chrom}"
                    )
                # Modification classes within a haplotype share the same valid reads.
                hap_counts = _combine_counts(hap_counts, raw, same_reads=True)
            if hap_calls is None:
                hap_calls = native
            elif paired:
                hap_calls = _calls_from_counts(hap_counts)
            else:
                present = hap_calls != VALUE_MISSING
                both = present & (native != VALUE_MISSING)
                hap_calls = np.where(present, hap_calls, native)
                hap_calls[both] = np.minimum(hap_calls[both].astype(np.uint32) + native[both], 10000)
        if not pooled:
            return hap_calls, hap_counts
        if hap_counts is not None:
            counts = _combine_counts(counts, hap_counts, same_reads=False)
    return (_calls_from_counts(counts), counts) if counts is not None else (None, None)


def _write_view(path, key, entries, chroms, offsets, n_rows, block_size, row_chunk, append=False):
    paired = entries[0].count_source is not None
    metadata = dict(
        sample_ids=[e.sample_id for e in entries],
        bundle_paths=[e.bundle_path for e in entries],
        platforms=[e.platform for e in entries],
        source_paths=[e.source_path for e in entries],
        input_tags=[e.input_tag for e in entries],
        count_sources=[e.count_source for e in entries] if paired else None,
    )
    start_col = 0
    if append and (Path(path) / "views" / key.name()).is_dir():
        old_ids = set(load_view_columns(path, key)["sample_id"])
        overlap = old_ids.intersection(metadata["sample_ids"])
        if overlap:
            raise ValueError(f"View {key.name()} already contains sample ids: {', '.join(sorted(overlap))}")
        writer, start_col = append_view_columns(path, key, **metadata)
    else:
        writer = create_view_store(path, key, chroms, offsets, n_rows, block_size=block_size, **metadata)
    with ExitStack() as stack:
        stack.callback(writer.close)
        count_writer = paired_count_writer(writer) if paired else None
        if count_writer:
            stack.callback(count_writer.close)
        for layer in (writer, count_writer):
            if hasattr(layer, "ensure_all_chromosomes"):
                layer.ensure_all_chromosomes()
        for start in range(0, len(entries), block_size):
            chunk = entries[start : start + block_size]
            with ExitStack() as readers:
                columns = []
                for entry in chunk:
                    groups = []
                    for sources in entry.sources:
                        group = []
                        for source in sources:
                            reader = read_track(entry.bundle_path, source, cache_chromosomes=1)
                            readers.callback(reader.close)
                            group.append(reader)
                        groups.append(group)
                    columns.append(groups)
                for chrom, length in writer.chrom_row_counts.items():
                    if not any(
                        chrom in reader.chroms_present
                        for groups in columns
                        for group in groups
                        for reader in group
                    ):
                        continue
                    for lo in range(0, length, row_chunk):
                        hi = min(lo + row_chunk, length)
                        slab = np.zeros((hi - lo, len(columns)), np.uint16)
                        count_slab = np.zeros(slab.shape, np.uint64) if paired else None
                        for col, groups in enumerate(columns):
                            values, counts = _column_chunk(groups, key, chrom, lo, hi, paired)
                            if values is not None:
                                slab[:, col] = encode_cohort_dense(values)
                                if paired:
                                    count_slab[:, col] = counts
                        if slab.any():
                            target = (chrom, lo, hi, start_col + start, start_col + start + len(chunk))
                            writer.write_dense_chrom_block(*target, slab)
                            if paired:
                                count_writer.write_dense_chrom_block(*target, count_slab)
        writer.flush()
        if count_writer:
            count_writer.flush()


def _check_output(path, inputs):
    dest = Path(path).resolve()
    for input_path in inputs:
        source = Path(input_path).resolve()
        if source == dest or dest in source.parents or source in dest.parents:
            raise ValueError("Cohort output must be separate from input stores and the reference index")


def merge_main(args):
    paths = _expand_inputs(list(args.inputs))
    mode = getattr(args, "haplotype_mode", "as-is")
    modifiedc = bool(args.modifiedc)
    index, entries, paired = _collect_track_entries(paths, mode, modifiedc)
    if not entries:
        raise ValueError("No input tracks match the requested merge")
    _check_output(args.output, [*paths, index])
    block = max(int(getattr(args, "block_size", 64)), 1)
    backend = _normalize_backend(getattr(args, "cohort_backend", None))
    config = _zarr_config_from_args(args)
    _configure_zarr_threads(config, backend)
    chroms, offsets, positions, *_ = load_index(index)
    with staged_store(args.output) as stage:
        create_cohort_store(
            stage,
            chroms,
            offsets,
            positions,
            index_path=index,
            block_size=block,
            backend=backend,
            zarr_row_chunk=config["row_chunk"],
            zarr_codec=config["codec"],
            zarr_clevel=config["clevel"],
            zarr_shuffle=config["shuffle"],
            haplotype_mode=mode,
            store_counts=paired,
            modifiedc=modifiedc,
        )
        workers = min(max(int(getattr(args, "workers", 1)), 1), len(entries))
        tasks = [
            (stage, key, cols, chroms, offsets, len(positions), block, config["row_chunk"])
            for key, cols in sorted(entries.items())
        ]
        if workers == 1:
            for task in tasks:
                _write_view(*task)
        else:
            with ThreadPoolExecutor(max_workers=workers) as pool:
                futures = [pool.submit(_write_view, *task) for task in tasks]
                for future in as_completed(futures):
                    future.result()
    print(f"Wrote {len(entries)} cohort views to {args.output}")


def append_main(args):
    paths = _expand_inputs(list(args.inputs))
    path = args.cohort
    _check_output(path, paths)
    with staged_store(path, append=True) as stage:
        manifest = load_cohort_manifest(stage)
        mode = manifest.get("haplotype_mode", "as-is")
        modifiedc = bool(args.modifiedc or manifest.get("modifiedc", False))
        index, entries, paired = _collect_track_entries(paths, mode, modifiedc)
        if bool(manifest.get("count_encoding")) != paired:
            raise ValueError("Appended samples and the cohort must agree on paired count storage")
        if (manifest.get("index_path") or index) != index:
            raise ValueError("Cohort and appended samples must use the same reference index")
        if paired and modifiedc != bool(manifest.get("modifiedc")):
            raise ValueError("Appended count-enabled samples must use the cohort's modification policy")
        config = _zarr_config_from_args(args)
        _configure_zarr_threads(config, cohort_backend(stage))
        chroms, offsets, positions = load_cohort_index(stage)
        for key, cols in sorted(entries.items()):
            _write_view(
                stage,
                key,
                cols,
                chroms,
                offsets,
                len(positions),
                manifest["block_size"],
                int(manifest.get("zarr_row_chunk", config["row_chunk"])),
                append=True,
            )
    print(f"Appended {len(paths)} sample bundles into {path}")
