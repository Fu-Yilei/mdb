"""Public CLI regression tests for read counts and haplotype pooling."""

import json

import numpy as np
import pytest

from mdb.main import main
from mdb.schema import TrackKey
from mdb.storage import (
    available_views,
    list_tracks,
    load_view_columns,
    load_view_reader,
    query_cohort_point,
    query_sample_track,
    read_view_counts,
)

KEY = TrackKey("5mC", "combined", "combined")


def index(root):
    out = root / "index.npz"
    np.savez(out, chroms=["chr1"], chrom_offsets=[0], pos0=[10, 20, 30, 40])
    return out


def beds(root, platform, native=False, estimated=False):
    root.mkdir()
    data = {
        "hp1": [(10, 2, 2), (20, 0, 1), (40, 40000, 50000)],
        "hp2": [(10, 0, 8), (30, 1, 3), (40, 20000, 50000)],
    }
    if native:
        data["combined"] = [(10, 3, 12), (40, 60000, 100000)]
    for hap, rows in data.items():
        if platform == "ont":
            path = root / f"{hap}.bed"
            path.write_text(
                "".join(
                    f"chr1\t{p}\t{p + 1}\tm\t1000\t.\t{p}\t{p + 1}\t0\t{n}\t{100 * x / n:.2f}\t{x}\n"
                    for p, x, n in rows
                )
            )
        else:
            tag = {"hp1": "hap1", "hp2": "hap2", "combined": "combined"}[hap]
            x_col = "est_mod_count" if estimated else "mod_count"
            path = root / f"pb.{tag}.bed"
            path.write_text(
                f"#chrom\tbegin\tmod_score\tcov\t{x_col}\n"
                + "".join(f"chr1\t{p}\t{100 * x / n:.2f}\t{n}\t{x}\n" for p, x, n in rows)
            )
    return root if platform == "ont" else root / "pb"


def create(idx, bed, sample, platform, *opts):
    output = idx.parent / f"{sample}.smdb"
    main(["create", "-n", str(idx), "-p", platform, "-b", str(bed), "-o", str(output), *opts])
    return output


@pytest.mark.parametrize("platform", ["ont", "pacbio"])
@pytest.mark.parametrize("flag,value", [("-c", "0"), ("--min_coverage", "5"), ("--min-coverage", "1")])
def test_cutoff_conflict_precedes_writes(tmp_path, capsys, platform, flag, value):
    idx = index(tmp_path)
    bed = beds(tmp_path / "bed", platform)
    with pytest.raises(SystemExit) as err:
        create(idx, bed, "sample", platform, flag, value, "--store-counts")
    assert err.value.code == 2
    assert "--store-counts cannot be used with -c" in capsys.readouterr().err
    assert not (tmp_path / "sample.smdb").exists()


@pytest.mark.parametrize("backend", ["npy", "zarr"])
@pytest.mark.parametrize("mode", ["as-is", "add-combined", "combined-only"])
def test_merge_and_append_counts_follow_calls(tmp_path, backend, mode, capsys):
    idx = index(tmp_path)
    ont = create(idx, beds(tmp_path / "ont", "ont"), "B", "ont", "--store-counts")
    pb = create(
        idx, beds(tmp_path / "pb", "pacbio", native=True, estimated=True), "A", "pacbio", "--store-counts"
    )
    assert KEY not in list_tracks(str(ont))
    site = query_sample_track(str(ont), TrackKey("5mC", "hp1", "combined"), "chr1", 20)
    assert (site["methylated_reads"], site["coverage"], site["value_percent"]) == (0, 1, 0)
    cohort = tmp_path / "out.mmdb"
    opts = [] if mode == "as-is" else ["--haplotype-mode", mode]
    main(
        [
            "merge",
            "-i",
            str(ont),
            str(pb),
            "-o",
            str(cohort),
            "--cohort-backend",
            backend,
            "--block-size",
            "2",
            "--zarr-row-chunk",
            "2",
            *opts,
        ]
    )
    keys = available_views(str(cohort))
    assert {k.haplotype for k in keys} == (
        {"combined"} if mode == "combined-only" else {"combined", "hp1", "hp2"}
    )
    assert load_view_columns(str(cohort), KEY)["sample_id"] == (["A"] if mode == "as-is" else ["B", "A"])
    x, n = read_view_counts(str(cohort), KEY, slice(0, 4))
    assert x[:, -1].tolist() == [3, 0, 0, 60000]
    assert n[:, -1].tolist() == [12, 0, 0, 100000]
    assert query_cohort_point(str(cohort), KEY, "A", "chr1", 20) is None
    native = query_cohort_point(str(cohort), KEY, "A", "chr1", 10)
    assert (native["count_source"], native["value_percent"]) == ("pb-cpg-tools.est_mod_count", 25)
    if mode != "as-is":
        assert x[:, 0].tolist() == [2, 0, 1, 60000]
        assert n[:, 0].tolist() == [10, 1, 3, 100000]
        assert query_cohort_point(str(cohort), KEY, "B", "chr1", 10)["value_percent"] == 20
    more = create(idx, tmp_path / "ont", "C", "ont", "--store-counts")
    main(["append", "-c", str(cohort), "-i", str(more)])
    view = TrackKey("5mC", "hp1", "combined") if mode == "as-is" else KEY
    assert load_view_columns(str(cohort), view)["sample_id"][-1] == "C"
    with pytest.raises(ValueError, match="already contains"):
        main(["append", "-c", str(cohort), "-i", str(more)])
    for key in available_views(str(cohort)):
        _, depth = read_view_counts(str(cohort), key, slice(None))
        reader, _, _ = load_view_reader(str(cohort), key)
        try:
            np.testing.assert_array_equal(np.isfinite(reader.get_block(slice(None))), depth > 0)
        finally:
            reader.close()
    assert not list((cohort / "counts").rglob("columns.tsv"))
    capsys.readouterr()
    main(
        [
            "query",
            "-i",
            str(cohort),
            "--sample-id",
            "C",
            "--haplotype",
            view.haplotype,
            "-r",
            "chr1:10-40",
            "--min-coverage",
            "5",
        ]
    )
    records = json.loads(capsys.readouterr().out)["records"]
    assert records[1] == dict(
        pos0=20, value_fraction=None, value_percent=None, methylated_reads=None, coverage=None
    )
    assert query_cohort_point(str(cohort), view, "C", "chr1", 20)["coverage"] == 1


def test_legacy_and_absent_counts(tmp_path):
    idx = index(tmp_path)
    bed = beds(tmp_path / "input", "ont")
    paired = create(idx, bed, "paired", "ont", "--store-counts")
    legacy = create(idx, bed, "legacy", "ont")
    out = tmp_path / "cohort.mmdb"
    with pytest.raises(ValueError, match="requires paired"):
        main(["merge", "-i", str(legacy), "-o", str(out), "--haplotype-mode", "combined-only"])
    with pytest.raises(ValueError, match="cannot mix"):
        main(["merge", "-i", str(paired), str(legacy), "-o", str(out)])
    assert not out.exists()
    # Neither estimated counts nor a raw numerator may be reconstructed from a percentage.
    short = tmp_path / "score.bed"
    short.write_text("#chrom\tbegin\tcov\tmod_score\nchr1\t10\t30\t50\n")
    with pytest.raises(ValueError, match="requires pb-cpg-tools mod_count or est_mod_count"):
        create(idx, short, "bad", "pacbio", "--store-counts")


@pytest.mark.parametrize("backend", ["npy", "zarr"])
def test_modifiedc_counts_share_depth_only_within_a_haplotype(tmp_path, backend):
    idx = index(tmp_path)
    directory = tmp_path / "ont"
    directory.mkdir()

    def line(pos, code, x, n, strand="."):
        return f"chr1\t{pos}\t{pos + 1}\t{code}\t10\t{strand}\t{pos}\t{pos + 1}\t0\t{n}\t{100 * x / n:.2f}\t{x}\n"

    (directory / "hp1.bed").write_text(line(10, "m", 2, 5) + line(20, "m", 1, 4) + line(20, "h", 2, 4))
    (directory / "hp2.bed").write_text(line(10, "h", 3, 5) + line(20, "h", 1, 2))
    bundle = create(idx, directory, "sample", "ont", "--store-counts")
    out = tmp_path / "modc.mmdb"
    main(
        [
            "merge",
            "-i",
            str(bundle),
            "-o",
            str(out),
            "--modifiedc",
            "--haplotype-mode",
            "combined-only",
            "--cohort-backend",
            backend,
        ]
    )
    k = TrackKey("modifiedC", "combined", "combined")
    x, n = read_view_counts(str(out), k, [1, 0])
    assert x[:, 0].tolist() == [4, 5] and n[:, 0].tolist() == [6, 10]
    # Incompatible denominators fail without replacing an already usable cohort.
    (directory / "hp1.bed").write_text(line(20, "m", 1, 4) + line(20, "h", 2, 3))
    bad = create(idx, directory, "bad", "ont", "--store-counts")
    with pytest.raises(ValueError, match="different valid coverage"):
        main(
            [
                "merge",
                "-i",
                str(bad),
                "-o",
                str(out),
                "--modifiedc",
                "--haplotype-mode",
                "combined-only",
                "--cohort-backend",
                backend,
            ]
        )
    assert load_view_columns(str(out), k)["sample_id"] == ["sample"]
    assert query_cohort_point(str(out), k, "sample", "chr1", 10)["coverage"] == 10


def test_methbat_and_strand_specific_pooling(tmp_path):
    from test_methbat_workflow import row, write_bed

    idx = index(tmp_path)
    path = tmp_path / "sample.5hmC.bed"
    records = []
    for hap, strand, x, n in [("hap1", "+", 2, 3), ("hap2", "+", 1, 4), ("hap2", "-", 0, 2)]:
        record = row(
            start=10 if strand == "+" else 11,
            track=hap,
            cov=n,
            pct=100 * x / n,
            code="h",
            strand=strand,
            chrom="chr1",
        )
        record[9] = x
        records.append(record)
    write_bed(path, records, assay="5hmC")
    smdb = create(idx, path, "methbat", "pacbio", "--input-format", "methbat", "--store-counts")
    out = tmp_path / "cohort.mmdb"
    main(
        [
            "merge",
            "-i",
            str(smdb),
            "-o",
            str(out),
            "--haplotype-mode",
            "combined-only",
            "--workers",
            "2",
            "--cohort-backend",
            "npy",
        ]
    )
    for strand, x, n in [("plus", 3, 7), ("minus", 0, 2)]:
        result = query_cohort_point(str(out), TrackKey("5hmC", "combined", strand), "methbat", "chr1", 10)
        assert (result["methylated_reads"], result["coverage"], result["count_source"]) == (
            x,
            n,
            "methbat.mod_count",
        )


@pytest.mark.parametrize("platform", ["ont", "pacbio"])
def test_supplied_combined_track_with_no_indexed_calls_has_precedence(tmp_path, platform):
    idx = index(tmp_path)
    folder = tmp_path / "input"
    bed = beds(folder, platform, native=True)
    native = folder / ("combined.bed" if platform == "ont" else "pb.combined.bed")
    native.write_text(native.read_text().replace("chr1\t", "chrUn\t"))
    sample = create(idx, bed, "sample", platform, "--store-counts")
    out = tmp_path / "cohort.mmdb"
    main(
        [
            "merge",
            "-i",
            str(sample),
            "-o",
            str(out),
            "--haplotype-mode",
            "combined-only",
            "--cohort-backend",
            "npy",
        ]
    )
    x, n = read_view_counts(str(out), KEY, slice(None))
    assert not x.any() and not n.any()
    assert load_view_columns(str(out), KEY)["input_tag"] == ["combined"]


def test_native_combined_without_read_counts(tmp_path):
    idx = index(tmp_path)
    bed = beds(tmp_path / "pb", "pacbio", native=True)
    sample = create(idx, bed, "sample", "pacbio")
    out = tmp_path / "native.mmdb"
    main(["merge", "-i", str(sample), "-o", str(out), "--haplotype-mode", "combined-only"])
    assert available_views(str(out)) == [KEY]
    assert query_cohort_point(str(out), KEY, "sample", "chr1", 10)["value_percent"] == 25
    assert not (out / "counts").exists()


def test_overflow_during_pooling_never_wraps(tmp_path):
    idx = index(tmp_path)
    for hap, count in [("hap1", 4294967295), ("hap2", 1)]:
        (tmp_path / f"pb.{hap}.bed").write_text(
            f"#chrom\tbegin\tmod_score\tcov\tmod_count\nchr1\t10\t100\t{count}\t{count}\n"
        )
    sample = create(idx, tmp_path / "pb", "sample", "pacbio", "--store-counts")
    out = tmp_path / "overflow.mmdb"
    with pytest.raises(ValueError, match="4294967295"):
        main(["merge", "-i", str(sample), "-o", str(out), "--haplotype-mode", "combined-only"])
    assert not out.exists()


@pytest.mark.parametrize("backend", ["npy", "zarr"])
def test_interrupted_paired_append_can_be_retried(tmp_path, monkeypatch, backend):
    from mdb.storage import NpyViewBlockWriter, ZarrViewBlockWriter

    idx = index(tmp_path)
    bed = beds(tmp_path / "pb", "pacbio")
    samples = [create(idx, bed, name, "pacbio", "--store-counts") for name in ("A", "B")]
    cohort = tmp_path / "cohort.mmdb"
    main(
        [
            "merge",
            "-i",
            str(samples[0]),
            "-o",
            str(cohort),
            "--block-size",
            "2",
            "--cohort-backend",
            backend,
            "--haplotype-mode",
            "combined-only",
        ]
    )
    writer = NpyViewBlockWriter if backend == "npy" else ZarrViewBlockWriter
    original = writer.write_dense_chrom_block

    def fail_count_write(self, *args):
        if self.dtype == np.uint64:
            raise OSError("simulated count write failure")
        original(self, *args)

    with monkeypatch.context() as patch:
        patch.setattr(writer, "write_dense_chrom_block", fail_count_write)
        with pytest.raises(OSError, match="simulated count write failure"):
            main(["append", "-c", str(cohort), "-i", str(samples[1])])
    assert load_view_columns(str(cohort), KEY)["sample_id"] == ["A"]
    x, n = read_view_counts(str(cohort), KEY, slice(0, 1))
    assert (x.tolist(), n.tolist()) == ([[2]], [[10]])
    main(["append", "-c", str(cohort), "-i", str(samples[1])])
    assert load_view_columns(str(cohort), KEY)["sample_id"] == ["A", "B"]
    x, n = read_view_counts(str(cohort), KEY, slice(0, 1))
    assert (x.tolist(), n.tolist()) == ([[2, 2]], [[10, 10]])
