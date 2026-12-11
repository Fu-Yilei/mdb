#!/usr/bin/env python

import argparse
import sys

from mdb.__init__ import __version__ as version


def parse_args(argv):
    parser = argparse.ArgumentParser(
        prog="mdb",
        description="Population-scale DNA methylation storage and analysis toolkit.",
        epilog=f"Version {version}",
    )
    parser.add_argument("-v", "--version", action="version", version=f"mdb {version}")
    subparsers = parser.add_subparsers(dest="command", required=True)

    index_parser = subparsers.add_parser("index", help="Index all CpG locations on the reference genome")
    index_parser.add_argument("-r", "--reference", required=True, help="Reference FASTA file")
    index_parser.add_argument("-o", "--output", required=True, help="Output NPZ file for indexed CpG locations")
    index_parser.add_argument("-s", "--sex", default=False, action="store_true", help="Include chrX and chrY in the index")

    create_parser = subparsers.add_parser("create", help="Create a sample bundle directory (.smdb)")
    create_parser.add_argument("-p", "--platform", required=True, help="Input platform: ont|pacbio")
    create_parser.add_argument(
        "--input-format", choices=("modkit", "pb-cpg-tools", "methbat"),
        help="BED format; default=modkit for ont, pb-cpg-tools for pacbio. Use methbat for unified MethBat pileups",
    )
    create_parser.add_argument("-n", "--npz", required=True, help="Reference NPZ file from mdb index")
    create_parser.add_argument("-b", "--bed", required=True, help="Input BED file, BED prefix, or BED directory")
    create_parser.add_argument("-o", "--output", required=True, help="Output sample bundle directory path")
    create_parser.add_argument("-c", "--min_coverage", "--min-coverage", type=int,
                               help="Minimum coverage threshold, default=5 without --store-counts")
    create_parser.add_argument("--store-counts", action="store_true",
                               help="Keep all called sites and store their methylated-read counts and coverage")
    create_parser.add_argument("--sample-id", help="Explicit sample id to store in the output bundle")
    create_parser.add_argument(
        "--reader",
        choices=("auto", "scan", "tabix"),
        default="scan",
        help="BED reader implementation, default=scan (current create path uses scan)",
    )
    create_parser.add_argument(
        "-w",
        "--workers",
        type=int,
        default=1,
        help="Per-file workers for tabix-backed chromosome fetch, default=1",
    )

    merge_parser = subparsers.add_parser(
        "merge", help="Merge sample bundles into a cohort store directory (.mmdb)",
        description="Merge sample methylation calls and their attached read counts using one sample column order.",
    )
    merge_parser.add_argument("--haplotype-mode", choices=("as-is", "add-combined", "combined-only"),
                              default="as-is", help="Keep input tracks (default), add missing combined tracks, or keep only combined. "
                              "Building a missing track requires samples created with --store-counts.")
    merge_parser.add_argument("-i", "--inputs", nargs="+", required=True, help="Input sample bundle directories, globs, or a .txt manifest")
    merge_parser.add_argument("-m", "--modifiedc", action="store_true", help="Build modifiedC cohort views by combining 5mC and 5hmC")
    merge_parser.add_argument("-o", "--output", required=True, help="Output cohort store directory path")
    merge_parser.add_argument("-w", "--workers", type=int, default=1, help="Parallel workers for per-view merge assembly, default=1")
    merge_parser.add_argument("--block-size", type=int, default=64, help="Samples per cohort block shard, default=64")
    merge_parser.add_argument("--cohort-backend", choices=("npy", "zarr"), default="zarr", help="Cohort storage backend, default=zarr")
    merge_parser.add_argument("--zarr-row-chunk", type=int, default=65536, help="Row chunk size for zarr cohort backend, default=65536")
    merge_parser.add_argument("--zarr-codec", choices=("zstd",), default="zstd", help="Compression codec for zarr backend, default=zstd")
    merge_parser.add_argument("--zarr-clevel", type=int, default=5, help="Compression level for zarr backend, default=5")
    merge_parser.add_argument(
        "--zarr-shuffle",
        choices=("none", "shuffle", "bitshuffle"),
        default="bitshuffle",
        help="Shuffle mode for zarr backend compression, default=bitshuffle",
    )
    merge_parser.add_argument("--zarr-codec-threads", type=int, default=4, help="Codec threads for zarr backend, default=4")

    atlas_parser = subparsers.add_parser(
        "atlas",
        help="Build one MDB atlas from a legacy SniffCell Loyfer NPY matrix and grouped MDB cohorts",
    )
    atlas_parser.add_argument("--legacy-npy", required=True, help="Legacy SniffCell rows-by-samples NPY matrix")
    atlas_parser.add_argument("--legacy-index", required=True, help="Companion five-column SniffCell Loyfer index TSV/TSV.GZ")
    atlas_parser.add_argument("--legacy-samples", required=True, help="Companion one-sample-id-per-line metadata file")
    atlas_parser.add_argument(
        "--legacy-assay",
        default="modifiedC",
        help="Assay label for the unresolved legacy matrix, default=modifiedC",
    )
    atlas_parser.add_argument(
        "--cohorts",
        nargs="+",
        required=True,
        help="Grouped MDB cohort(s) whose rows exactly match a subset of the legacy Loyfer index",
    )
    atlas_parser.add_argument("-o", "--output", required=True, help="Output combined atlas .mmdb directory")
    atlas_parser.add_argument("--batch-rows", type=int, default=32768, help="Rows encoded per streaming batch, default=32768")
    atlas_parser.add_argument("--block-size", type=int, default=64, help="Samples per Zarr column chunk, default=64")
    atlas_parser.add_argument("--cohort-backend", choices=("npy", "zarr"), default="zarr", help="Output backend, default=zarr")
    atlas_parser.add_argument("--zarr-row-chunk", type=int, default=32768, help="Zarr row chunk size, default=32768")
    atlas_parser.add_argument("--zarr-codec", choices=("zstd",), default="zstd", help="Zarr codec, default=zstd")
    atlas_parser.add_argument("--zarr-clevel", type=int, default=5, help="Zarr compression level, default=5")
    atlas_parser.add_argument(
        "--zarr-shuffle",
        choices=("none", "shuffle", "bitshuffle"),
        default="bitshuffle",
        help="Zarr shuffle mode, default=bitshuffle",
    )

    group_parser = subparsers.add_parser(
        "group",
        help="Build a reduced CpG-grouped cohort database from a merged .mmdb",
    )
    group_parser.add_argument("-i", "--input", required=True, help="Input merged cohort store (.mmdb)")
    group_parser.add_argument("-o", "--output", required=True, help="Output grouped cohort store (ordinary .mmdb format)")
    group_parser.add_argument(
        "-g",
        "--grouping",
        required=True,
        type=str.lower,
        choices=("loyfer", "decode", "denovo"),
        help="CpG grouping definition: Loyfer atlas blocks, DECODE 10-bp units, or data-driven de novo groups",
    )
    group_parser.add_argument(
        "--predefined-index-dir",
        help="Optional directory containing the versioned built-in index files; default=packaged indexes",
    )
    group_parser.add_argument("--denovo-assay", default="5mC", help="Assay view used to learn de novo groups, default=5mC")
    group_parser.add_argument("--denovo-haplotype", default="combined", help="Haplotype view used to learn de novo groups, default=combined")
    group_parser.add_argument("--denovo-strand", default="combined", help="Strand view used to learn de novo groups, default=combined")
    group_parser.add_argument(
        "--denovo-min-correlation",
        type=float,
        default=0.8,
        help="Minimum Pearson correlation between adjacent CpG sample profiles, default=0.8",
    )
    group_parser.add_argument(
        "--denovo-max-gap-bp",
        type=int,
        default=200,
        help="Maximum distance between adjacent CpGs in a de novo group, default=200",
    )
    group_parser.add_argument(
        "--denovo-min-shared-samples",
        type=int,
        default=3,
        help="Minimum samples observed at both adjacent CpGs for correlation, default=3",
    )
    group_parser.add_argument(
        "--min-observed-cpgs",
        type=int,
        default=1,
        help="Minimum observed CpGs required to emit a group value per sample, default=1",
    )
    group_parser.add_argument(
        "--min-group-cpgs",
        type=int,
        default=2,
        help="Minimum CpGs in a materialized group; must be >=2 so singleton CpG views are never copied, default=2",
    )
    group_parser.add_argument(
        "--write-group-table",
        action="store_true",
        help="Also write the large human-readable groups.tsv.gz; groups.npz is always written",
    )
    group_parser.add_argument(
        "--batch-rows",
        type=int,
        default=10_000,
        help="Source CpG rows per de novo correlation block, default=10,000",
    )
    group_parser.add_argument(
        "--batch-groups",
        type=int,
        default=8_192,
        help="Groups aggregated per output block, default=8,192",
    )
    group_parser.add_argument(
        "-t",
        "--threads",
        type=int,
        default=1,
        help="Concurrent chromosome workers for de novo discovery and view workers for aggregation, default=1",
    )
    group_parser.add_argument(
        "--cohort-backend",
        choices=("same", "npy", "zarr"),
        default="same",
        help="Output storage backend, default=same as input",
    )
    group_parser.add_argument("--verbose", action="store_true", help="More stderr logging")

    export_parser = subparsers.add_parser(
        "export-tensorqtl",
        help="Export individual or grouped CpG methylation as TensorQTL phenotype BED",
    )
    export_parser.add_argument("-i", "--input", required=True, help="Input cohort store (.mmdb), individual or grouped CpGs")
    export_parser.add_argument("-o", "--output", required=True, help="Output phenotype .bed or .bed.gz file")
    export_parser.add_argument("--assay", default="5mC", help="Assay view to export, default=5mC")
    export_parser.add_argument("--haplotype", default="combined", help="Haplotype view to export, default=combined")
    export_parser.add_argument("--strand", default="combined", help="Strand view to export, default=combined")
    export_parser.add_argument(
        "--region",
        help="Restrict phenotype export to chrom:start-end (0-based, half-open); overlapping groups retain full bounds",
    )
    export_parser.add_argument("--sample-file", help="One source sample ID per line, selecting samples in the requested order")
    export_parser.add_argument("--sample-map", help="TSV with sample_id and genotype_id headers, renaming sample columns")
    export_parser.add_argument(
        "--min-frac-present", type=float, default=1.0,
        help="Minimum observed fraction of selected samples per phenotype, default=1.0",
    )
    export_parser.add_argument(
        "--missing", choices=("drop", "mean"), default="drop",
        help="Drop rows with missing values, or explicitly impute their observed row mean after filtering, default=drop",
    )
    export_parser.add_argument("--batch-rows", type=int, default=8192, help="Rows per streaming batch, default=8192")
    export_parser.add_argument("--overwrite", action="store_true", help="Replace existing export files after a successful export")

    append_parser = subparsers.add_parser("append", help="Append sample bundles into an existing cohort store")
    append_parser.add_argument("-c", "--cohort", required=True, help="Existing cohort store path to update in place")
    append_parser.add_argument("-i", "--inputs", nargs="+", required=True, help="Input sample bundle directories, globs, or a .txt manifest")
    append_parser.add_argument("-m", "--modifiedc", action="store_true", help="Append into modifiedC views by combining 5mC and 5hmC")
    append_parser.add_argument(
        "--cohort-backend",
        choices=("npy", "zarr"),
        default=None,
        help="Cohort storage backend override; default=existing cohort backend",
    )
    append_parser.add_argument("--zarr-row-chunk", type=int, default=65536, help="Row chunk size for zarr cohort backend, default=65536")
    append_parser.add_argument("--zarr-codec", choices=("zstd",), default="zstd", help="Compression codec for zarr backend, default=zstd")
    append_parser.add_argument("--zarr-clevel", type=int, default=5, help="Compression level for zarr backend, default=5")
    append_parser.add_argument(
        "--zarr-shuffle",
        choices=("none", "shuffle", "bitshuffle"),
        default="bitshuffle",
        help="Shuffle mode for zarr backend compression, default=bitshuffle",
    )
    append_parser.add_argument("--zarr-codec-threads", type=int, default=4, help="Codec threads for zarr backend, default=4")

    pca_parser = subparsers.add_parser("pca", help="PCA on cohort store view or legacy flat merged .npy folder")
    pca_parser.add_argument(
        "-i",
        "--input",
        required=True,
        help="Input cohort store (.mmdb) or legacy merged folder with columns.tsv/txt and *.npy",
    )
    pca_parser.add_argument("-o", "--outdir", required=True, help="Output directory for PCA results")
    pca_parser.add_argument("-m", "--metadata", help="Metadata TSV/CSV with sample_id or id column")
    pca_parser.add_argument("--assay", default="5mC", help="Track assay to analyze, default=5mC")
    pca_parser.add_argument("--haplotype", default="combined", help="Track haplotype to analyze, default=combined")
    pca_parser.add_argument("--strand", default="combined", help="Track strand to analyze, default=combined")
    pca_parser.add_argument("-pn", "--pairplot_pcs_n", type=int, default=5, help="Top n PCs to include in pairplot, default=5")
    pca_parser.add_argument("--frac_cpgs", type=float, default=0.1, help="Fraction of eligible CpGs to sample for PCA fit, default=0.1")
    pca_parser.add_argument("--cpg-bed", dest="cpg_bed", default=None, help="BED file of regions; restrict CpG selection to only these loci before PCA (cohort store only)")
    pca_parser.add_argument(
        "--cpg-bed-agg",
        dest="cpg_bed_agg",
        action="store_true",
        help="Requires --cpg-bed. Instead of filtering CpGs, compute per-region average methylation "
             "across all CpGs in each BED region per sample, write a region×sample TSV (region_avg.tsv), "
             "and run PCA on that regions×samples matrix. Not available in genome-wide mode.",
    )
    pca_parser.add_argument("--n_pcs", type=int, default=10, help="Number of PCs to compute, default=10")
    pca_parser.add_argument("--min_frac_present", type=float, default=0.8, help="Min fraction of samples with non-missing data at a CpG")
    pca_parser.add_argument("--batch_rows", type=int, default=400_000, help="Rows per streaming block, default=400,000")
    pca_parser.add_argument("--seed", type=int, default=1, help="Random seed, default=1")
    pca_parser.add_argument("-u", "--umap", action="store_true", help="Perform UMAP embedding")
    pca_parser.add_argument("--umap_neighbors", type=int, default=15, help="UMAP number of neighbors, default=15")
    pca_parser.add_argument("--umap_min_dist", type=float, default=0.1, help="UMAP minimum distance, default=0.1")
    pca_parser.add_argument("--umap_metric", type=str, default="euclidean", help="UMAP metric, default=euclidean")
    pca_parser.add_argument(
        "--pairplot-mode",
        choices=("metadata", "sample", "none"),
        help="Pairplot coloring mode: metadata, sample, or none; default auto",
    )
    pca_parser.add_argument(
        "--pairplot-hue",
        help="Preferred metadata column for initial PCA and pairplot coloring when --pairplot-mode metadata",
    )
    pca_parser.add_argument("--pairplot_diag_kind", choices=("kde", "hist"), default="kde", help="Pairplot diagonal kind, default=kde")
    pca_parser.add_argument("--pairplot_corner", action="store_true", help="Use lower triangle only for pairplot")
    pca_parser.add_argument(
        "--outlier_detect",
        action="store_true",
        help="Enable outlier detection and emit outlier/no-outlier reports and plots",
    )
    pca_parser.add_argument(
        "--outlier_alpha",
        type=float,
        default=0.999,
        help="Chi-square alpha cutoff for Mahalanobis outlier detection (0<alpha<1), default=0.999",
    )
    pca_parser.add_argument(
        "--outlier_n_pcs",
        type=int,
        default=10,
        help="Number of leading PCs used for outlier detection, default=10",
    )
    pca_parser.add_argument(
        "--plot_style",
        choices=("studio", "sunrise", "paper"),
        default="studio",
        help="Plot style preset for PCA/UMAP HTML, default=studio",
    )
    pca_parser.add_argument(
        "--plot_style_variants",
        action="store_true",
        help="Write additional style-variant HTML files for visual comparison",
    )
    pca_parser.add_argument("--verbose", action="store_true", help="More stderr logging (DEBUG)")

    stats_parser = subparsers.add_parser("stats", help="Summarize observed CpG counts across cohort views")
    stats_parser.add_argument("-i", "--input", required=True, help="Input merged cohort store (.mmdb)")
    stats_parser.add_argument("-o", "--outdir", required=True, help="Output directory for stats results")
    stats_parser.add_argument(
        "-m",
        "--metadata",
        help="Metadata TSV/CSV with sample_id or id column for stratified summaries and plot coloring",
    )
    stats_parser.add_argument(
        "--assay",
        default="all",
        help="Assay selector: exact value, comma-separated list, or all; default=all",
    )
    stats_parser.add_argument(
        "--haplotype",
        default="all",
        help="Haplotype selector: exact value, comma-separated list, or all; default=all",
    )
    stats_parser.add_argument(
        "--strand",
        default="all",
        help="Strand selector: exact value, comma-separated list, or all; default=all",
    )
    stats_parser.add_argument(
        "--batch_rows",
        type=int,
        default=65536,
        help="Rows per block for fallback cohort scans, default=65,536",
    )
    stats_parser.add_argument(
        "--plot_style",
        choices=("studio", "sunrise", "paper"),
        default="studio",
        help="Plot style preset for HTML plots, default=studio",
    )
    stats_parser.add_argument(
        "--plot_style_variants",
        action="store_true",
        help="Write additional style-variant HTML files for visual comparison",
    )
    stats_parser.add_argument("--verbose", action="store_true", help="More stderr logging (DEBUG)")

    viz_parser = subparsers.add_parser("viz", help="Build interactive binned methylation profile HTML from sample bundles or a cohort store")
    viz_parser.add_argument(
        "-i",
        "--inputs",
        nargs="+",
        required=True,
        help="Input sample bundles, a directory containing .smdb bundles, globs, a .txt manifest, or one cohort store (.mmdb)",
    )
    viz_parser.add_argument("-o", "--outdir", required=True, help="Output directory for HTML and binned profile artifacts")
    viz_parser.add_argument(
        "-m",
        "--metadata",
        "--manifest",
        dest="metadata",
        help="Metadata TSV/CSV for grouping and sample annotations (for example tissue_name or tissue_broad)",
    )
    viz_parser.add_argument(
        "--assay",
        default="5mC,5hmC",
        help="Assay selector: exact value, comma-separated list, or all; default=5mC,5hmC",
    )
    viz_parser.add_argument("--haplotype", default="combined", help="Track haplotype selector, default=combined")
    viz_parser.add_argument("--strand", default="combined", help="Track strand selector, default=combined")
    viz_parser.add_argument(
        "--bin-length",
        type=int,
        required=True,
        help="Required genomic bin length in bases for profile aggregation (for example 100000)",
    )
    viz_parser.add_argument("-w", "--workers", type=int, default=1, help="Parallel sample workers for bundle aggregation, default=1")
    viz_parser.add_argument("--verbose", action="store_true", help="More stderr logging (DEBUG)")

    plot_parser = subparsers.add_parser("plot", help="Plot locus-focused methylation profiles from a cohort store (.mmdb)")
    plot_parser.add_argument("-i", "--input", required=True, help="Input cohort store (.mmdb)")
    plot_parser.add_argument("-o", "--outdir", required=True, help="Output directory for plot HTML and profile artifacts")
    plot_parser.add_argument(
        "-r",
        "--region",
        required=True,
        help="Genomic interval as chrom:start-end using 0-based inclusive coordinates",
    )
    plot_parser.add_argument(
        "-m",
        "--metadata",
        "--manifest",
        dest="metadata",
        help="Metadata TSV/CSV for sample coloring and grouping controls",
    )
    plot_parser.add_argument(
        "-s",
        "--sample-id",
        action="append",
        help="Sample id(s) to plot; repeat or use comma-separated values, default=all samples shared by the selected tracks",
    )
    plot_parser.add_argument(
        "--sample-file",
        help="Optional text file with one sample id per line",
    )
    plot_parser.add_argument(
        "--assay",
        default="5mC,5hmC",
        help="Assay selector: exact value, comma-separated list, or all; default=5mC,5hmC",
    )
    plot_parser.add_argument("--haplotype", default="combined", help="Track haplotype selector, default=combined")
    plot_parser.add_argument("--strand", default="combined", help="Track strand selector, default=combined")
    plot_parser.add_argument(
        "--combine-tracks",
        choices=("none", "sum", "mean"),
        default="none",
        help="Add a synthetic combined profile across the selected tracks; sum is useful for 5mC+5hmC, default=none",
    )
    plot_parser.add_argument(
        "--window-size",
        type=int,
        default=20,
        help="Initial sliding-window size in CpG points for smoothing, default=20",
    )
    plot_parser.add_argument(
        "--min-points-for-smooth",
        type=int,
        default=3,
        help="Minimum observed CpGs required before smoothing is applied, default=3",
    )
    plot_parser.add_argument(
        "--color-by",
        help="Initial metadata column used for coloring/grouped rendering in the HTML; default=auto",
    )
    plot_parser.add_argument(
        "--plot_style",
        choices=("studio", "sunrise", "paper"),
        default="studio",
        help="Visual style preset for the HTML report, default=studio",
    )
    plot_parser.add_argument("--verbose", action="store_true", help="More stderr logging (DEBUG)")

    asmpca_parser = subparsers.add_parser("asmpca", help="PCA on ONT ASM segment BEDs using DMR regions")
    asmpca_parser.add_argument(
        "-i",
        "--inputs",
        nargs="+",
        required=True,
        help="Input ASM segment BEDs, directories, globs, or a .txt manifest of paths",
    )
    asmpca_parser.add_argument("-o", "--outdir", required=True, help="Output directory for ASM PCA results")
    asmpca_parser.add_argument(
        "--dmr-regions",
        help="Optional BED of DMR regions; default is merged union of name=different rows from the input segment BEDs",
    )
    asmpca_parser.add_argument(
        "--exclude-sex-chromosomes",
        action="store_true",
        help="Exclude chrX/chrY cohort DMR regions before PCA",
    )
    asmpca_parser.add_argument(
        "--feature-mode",
        choices=("dmr_location", "segment_metric"),
        default="dmr_location",
        help="ASM feature encoding for PCA: binary DMR-location presence or projected segment metric, default=dmr_location",
    )
    asmpca_parser.add_argument(
        "--metric",
        choices=("effect_size", "cohen_h", "score"),
        default="effect_size",
        help="ASM segment metric to project onto regions when --feature-mode=segment_metric, default=effect_size",
    )
    asmpca_parser.add_argument(
        "--min-region-samples",
        type=int,
        default=2,
        help="Require each DMR region to be observed in at least this many samples for PCA fit, default=2",
    )
    asmpca_parser.add_argument(
        "--min-frac-present",
        type=float,
        default=0.1,
        help="Minimum fraction of samples with non-missing values at a DMR region, default=0.1",
    )
    asmpca_parser.add_argument("--n-pcs", type=int, default=10, help="Number of PCs to compute, default=10")
    asmpca_parser.add_argument("-pn", "--pairplot_pcs_n", type=int, default=5, help="Top n PCs to include in pairplot, default=5")
    asmpca_parser.add_argument(
        "--pairplot-mode",
        choices=("metadata", "sample", "none"),
        help="Pairplot coloring mode: metadata, sample, or none; default auto",
    )
    asmpca_parser.add_argument("--pairplot-hue", help="Preferred metadata column for pairplot hue when --pairplot-mode metadata")
    asmpca_parser.add_argument("--pairplot_diag_kind", choices=("kde", "hist"), default="kde", help="Pairplot diagonal kind, default=kde")
    asmpca_parser.add_argument("--pairplot_corner", action="store_true", help="Use lower triangle only for pairplot")
    asmpca_parser.add_argument(
        "--merge-gap",
        type=int,
        default=0,
        help="Merge DMR intervals whose gap is <= this many bases when defining cohort regions, default=0",
    )
    asmpca_parser.add_argument(
        "-m",
        "--metadata",
        "--manifest",
        dest="metadata",
        help="Metadata/manifest TSV/CSV with sample_id or id column",
    )
    asmpca_parser.add_argument(
        "--batch-rows",
        type=int,
        default=50_000,
        help="Rows per block for PCA fitting, default=50,000",
    )
    asmpca_parser.add_argument("--seed", type=int, default=1, help="Random seed, default=1")
    asmpca_parser.add_argument(
        "--plot_style",
        choices=("studio", "sunrise", "paper"),
        default="studio",
        help="Plot style preset for PCA HTML, default=studio",
    )
    asmpca_parser.add_argument(
        "--plot_style_variants",
        action="store_true",
        help="Write additional style-variant HTML files for visual comparison",
    )
    asmpca_parser.add_argument("--verbose", action="store_true", help="More stderr logging (DEBUG)")

    query_parser = subparsers.add_parser("query", help="Query a sample bundle or cohort store at one CpG locus")
    query_parser.add_argument("-i", "--input", required=True, help="Input sample bundle directory or cohort store")
    query_parser.add_argument("--sample-id", help="Required for cohort queries; ignored for sample bundle queries")
    query_parser.add_argument("--assay", default="5mC", help="Track assay to query, default=5mC")
    query_parser.add_argument("--haplotype", default="combined", help="Track haplotype to query, default=combined")
    query_parser.add_argument("--strand", default="combined", help="Track strand to query, default=combined")
    query_parser.add_argument("--min-coverage", type=int, help="Mask calls below this depth in a count-enabled store")
    query_target = query_parser.add_mutually_exclusive_group(required=True)
    query_target.add_argument("-l", "--locus", help="Genomic locus as chrom:pos0")
    query_target.add_argument("-r", "--region", help="Genomic interval as chrom:start-end using 0-based inclusive coordinates")

    strand_parser = subparsers.add_parser(
        "strand",
        help="Detect strand-biased DNA methylation hotspot loci in a cohort store",
    )
    strand_parser.add_argument(
        "-i", "--input", required=True,
        help="Input cohort store (.mmdb) with paired plus/minus strand views",
    )
    strand_parser.add_argument(
        "-o", "--outdir", required=True,
        help="Output directory",
    )
    strand_parser.add_argument(
        "-m", "--metadata",
        help="Metadata TSV/CSV with an 'id' column matching sample IDs",
    )
    strand_parser.add_argument(
        "--group-by", dest="group_by",
        help="Metadata column for per-category hotspot calling (e.g. tissue_broad); requires --metadata",
    )
    strand_parser.add_argument(
        "--assay", default="5hmC",
        help="Assay to use for hotspot detection, default=5hmC",
    )
    strand_parser.add_argument(
        "--haplotype", default="combined",
        help="Haplotype track to use, default=combined",
    )
    strand_parser.add_argument(
        "--min-paired-frac", dest="min_paired_frac", type=float, default=0.8,
        help="Min fraction of samples in a category that must have both strands "
             "covered at a CpG for it to be eligible as a hotspot candidate, default=0.8",
    )
    strand_parser.add_argument(
        "--min-mean-total", dest="min_mean_total", type=float, default=0.005,
        help="Min mean total methylation (plus+minus)/2 at a CpG to be eligible, default=0.005",
    )
    strand_parser.add_argument(
        "--cluster-gap-bp", dest="cluster_gap_bp", type=int, default=1_000,
        help="Max gap in bp between adjacent CpGs in the same hotspot cluster, default=1000",
    )
    strand_parser.add_argument(
        "--min-cluster-cpgs", dest="min_cluster_cpgs", type=int, default=1,
        help="Minimum number of CpGs required for a hotspot cluster to be reported, default=1",
    )
    strand_parser.add_argument(
        "--top-n-hotspots", dest="top_n_hotspots", type=int, default=500,
        help="Maximum hotspot clusters to report per category, default=500",
    )
    strand_parser.add_argument(
        "--batch-rows", dest="batch_rows", type=int, default=65_536,
        help="CpG rows per streaming block, default=65536",
    )
    strand_parser.add_argument(
        "--workers", type=int, default=1,
        help="Parallel genome-chunk workers (ProcessPoolExecutor), default=1",
    )
    strand_parser.add_argument(
        "--plot-style", dest="plot_style",
        choices=("studio", "sunrise", "paper"), default="studio",
        help="Plot style preset for HTML output, default=studio",
    )
    strand_parser.add_argument(
        "--plot-style-variants", dest="plot_style_variants", action="store_true",
        help="Also write HTML files for all other style variants",
    )
    strand_parser.add_argument(
        "--verbose", action="store_true",
        help="Enable DEBUG-level logging to stderr",
    )

    if len(argv) == 0:
        parser.print_help(sys.stderr)
        sys.exit(1)
    args = parser.parse_args(argv)
    if args.command == "create" and args.store_counts and args.min_coverage is not None:
        create_parser.error("--store-counts cannot be used with -c/--min_coverage. Remove the coverage cutoff "
                            "to store all reported calls and their counts. You can filter by coverage later.")
    if args.command == "create" and not args.store_counts and args.min_coverage is None:
        args.min_coverage = 5
    return args
