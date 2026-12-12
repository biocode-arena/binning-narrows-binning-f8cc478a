# Narrows Binning 0.1.0

## Algorithm

Narrows Binning groups assembled DNA contigs using sequence composition, depth, and exact terminal overlaps. It fits its features and distance scales separately for each assembly.

### Features

- **Composition.** Count the 512 reverse-complement classes of 5-mers, skipping words that cross ambiguous bases. Draw up to 16,000 whole-contig profiles for the between-contig covariance. Estimate within-contig variation from pairs of disjoint 4,096 bp windows. Solve a regularized generalized eigenproblem to select up to 40 directions with high between-contig variation relative to within-contig variation. Project the normalized 5-mer frequencies of every contig into these directions.
- **Depth.** Convert each sample mean to `log(depth + 0.5)`. Use contig length and the reported per-sample variance to estimate uncertainty in each log mean. For a pair, estimate a shared log fold change by inverse-variance weighting, then measure the remaining disagreement across samples. Score the common fold change and differential profile separately. A single sample supplies only the fold-change term. Zero-depth values are valid observations, and all-zero or wholly missing sample columns carry no weight. Among linked long contigs, typical composition differences and depth shifts calibrate the distance scales when enough pairs are available.
- **Terminal overlaps.** Index oriented 31 bp keys from contig ends and verify exact reverse-complement overlap candidates over 35–224 bp. Filter low-complexity keys and cap shared-key multiplicity. Rank overlap links using length, endpoint degree, composition, and coverage consistency. Agglomerate compatible links while checking the centroids of both groups on each join. Condense these groups into length-weighted feature vectors.

### Clustering and recruitment

Long contigs and condensed groups seed the bins. The usual seed threshold is 6 kb. The threshold drops adaptively for fragmented assemblies. Approximate nearest-neighbor searches in joint, composition, and depth spaces generate candidate pairs, which are rescored using the entire composition projection and the uncertainty-aware depth distance. Small seed sets use all pairs. A length-weighted agglomeration checks the current centroids before every union. It gives tighter join tolerances to pairs of established groups. A bin with two well-supported depth modes can be split at a clear coverage valley when strong overlap links do not cross it.

Seed groups of at least 85 kb are preferred as the recruitment prototypes. Shorter contigs and groups compete for these prototypes using the same feature distances with a more permissive model for depth shifts caused by repeats. Composition uncertainty increases as the sequence becomes shorter. The usual lower length limit in recruitment is 750 bp. Exact overlaps can carry shorter contigs into groups, and a final contact vote can recruit small groups with a clear neighboring bin. Fractional and variable coverage, competing links and weak centroid matches can leave contigs unbinned.

Everything runs on the CPU. Native worker threads handle sequence features and the overlap search. The launch script bounds the numerical-library thread count, and the nearest-neighbor queries use the requested thread count.

## Workflow

1. `build.sh` compiles `native.cpp` with C++17 and writes `narrows.so` beside the source.
2. `run.sh <contigs.fna> <depth.tsv> <bams> <out.tsv> <threads>` sets worker limits and launches `binner.py`. Use the supplied BAM manifest path, a manifest holding `-`, or the literal argument `-`. All alignment-derived features come from the depth TSV, so runtime is independent of BAM and BAI size.
3. `native.cpp` parses the DNA FASTA, computes counts and window contrasts, extracts the overlap graph, and performs centroid-constrained unions. `binner.py` joins the depth data to FASTA IDs, fits the feature transform, scores neighbors, checks coverage modes and recruits contigs.
4. `binner.py` writes one headerless `contig<TAB>bin` row per assigned contig. The entry points need Python with NumPy and SciPy and the shared object built in step 1. `tool.json` declares the CPU DNA profile.

## References

- Karlin describes species-associated oligonucleotide composition and regional compositional heterogeneity. [Global dinucleotide signatures and analysis of genomic heterogeneity](https://pubmed.ncbi.nlm.nih.gov/10066522/)
- Wiskott and Sejnowski describe extracting directions invariant to variation within related observations. The regularized window-contrast projection uses a related covariance criterion. [Slow feature analysis](https://doi.org/10.1162/089976602317318938)
- The Binnacle study discusses the complementarity of adjacency, composition, and depth evidence. Narrows Binning obtains adjacency candidates from FASTA terminal overlaps. [Binnacle](https://pmc.ncbi.nlm.nih.gov/articles/PMC7945042/)

## Development results

The supplied mini assembly contains 187 contigs from six genomes. The four one-sample checks retained the full assembly and truth and each kept one mean/variance pair. The zero-depth and header-only checks removed usable depth information from the same assembly.

| Depth input | HQ bins | Chimeric bins | HQ contiguity per genome | Pooled overshoot | Pooled missing | Wall time | Peak RSS |
|---|---:|---:|---:|---:|---:|---:|---:|
| All four samples | 6/6 | 0 | 0.915625 | 0.0000% | 0.4245% | 1.28 s | 92,544 KiB |
| Sample 1 | 6/6 | 0 | 0.913647 | 0.0369% | 0.9589% | 1.22 s | 78,144 KiB |
| Sample 2 | 6/6 | 0 | 0.913394 | 0.0326% | 1.0597% | 1.31 s | 77,108 KiB |
| Sample 3 | 6/6 | 0 | 0.913663 | 0.0275% | 1.0090% | 1.24 s | 92,784 KiB |
| Sample 4 | 6/6 | 0 | 0.913885 | 0.0103% | 0.9451% | 1.24 s | 91,520 KiB |
| All depths zero | 6/6 | 0 | 0.913526 | 0.0542% | 0.8939% | 0.99 s | 91,972 KiB |
| Header only | 6/6 | 0 | 0.913526 | 0.0542% | 0.8939% | 0.99 s | 92,452 KiB |

All seven runs emitted six bins. Wall time and peak RSS are single observations from GNU `time` at eight threads. They cover feature extraction through output writing. The full-depth output was byte-identical when rerun at one thread with the literal `-` manifest argument. A prototype without terminal-overlap grouping and with tighter fixed composition distances recovered 5/6 HQ bins on the full-depth input, with 6.2246% pooled missing sequence. An early overlap prototype paired with the same tight clustering thresholds recovered 3/6 HQ bins. Calibrated feature distances and more permissive recruitment improved recovery.

The 117,660,561 bp derived workload used only fragments of mini contigs with their parent depth rows. It exercised the indexed neighbor path, emitted assignments for 20,285 of 20,367 fragments, and took 1.73 s and 167,576 KiB peak RSS. Its repeated sequence and inherited depth make it a workload check. A separate end-trimming check retained the original contig IDs and depth rows and was scored with the original mini lengths and truth. It recovered 6/6 HQ bins with 0.915625 HQ contiguity in 1.25 s at 91,432 KiB peak RSS.

The local scorer import failed because `nbb.contiguity` was unavailable. I ran the supplied `score_run` with a development-only implementation of its two helper functions using the task's contiguity formula and standard length-weighted N50. The scorer and its input truth were kept unchanged.

### Mini checks

I generated the single-sample inputs and depth controls from `work/`.

```sh
python - <<'PY'
from pathlib import Path
src = Path('../dev/mini/depth.tsv')
lines = [line.split() for line in src.read_text().splitlines()]
for sample in range(4):
    field = 3 + 2 * sample
    with Path(f'mini-depth-s{sample + 1}.tsv').open('w') as fh:
        for row in lines:
            print(row[0], row[1], 'totalAvgDepth' if row is lines[0] else row[field],
                  *row[field:field + 2], sep='\t', file=fh)
    bam = Path('../dev/mini/bams').read_text().splitlines()[sample]
    Path(f'mini-bams-s{sample + 1}').write_text(f'../dev/mini/{bam}\n')
PY
awk 'BEGIN{OFS="\t"} NR==1{print $1,$2,$3} NR>1{print $1,$2,0}' ../dev/mini/depth.tsv > mini-depth-zero.tsv
head -1 mini-depth-zero.tsv > mini-depth-empty.tsv
printf '%s\n' - > mini-no-bams
```

I built from a source-only copy and ran the end-to-end checks with these commands.

```sh
mkdir -p narrows-fresh
cp -p binner/build.sh binner/run.sh binner/binner.py binner/native.cpp binner/tool.json narrows-fresh/
narrows-fresh/build.sh
for case in full s1 s2 s3 s4 zero empty; do
  case "$case" in
    full) depth=../dev/mini/depth.tsv; manifest=../dev/mini/bams ;;
    s*) depth="mini-depth-$case.tsv"; manifest="mini-bams-$case" ;;
    *) depth="mini-depth-$case.tsv"; manifest=mini-no-bams ;;
  esac
  /usr/bin/time -f "$case wall=%e s rss=%M KiB" narrows-fresh/run.sh \
    ../dev/mini/contigs.fna "$depth" "$manifest" "mini-final-$case.tsv" 8
done
narrows-fresh/run.sh ../dev/mini/contigs.fna ../dev/mini/depth.tsv - mini-final-one-thread.tsv 1
cmp mini-final-full.tsv mini-final-one-thread.tsv
g++ -std=c++17 -Wall -Wextra -Wpedantic -fsyntax-only -pthread binner/native.cpp
sh -n binner/run.sh
sh -n binner/build.sh
```

I created the local scoring support and invoked the supplied scorer with these files and commands.

```sh
mkdir -p score-support/nbb
cat > score-support/nbb/contiguity.py <<'PY'
"""Local development helper for the two metric functions score.py imports."""

def capped_contiguity(correct_lengths, total_length):
    if not total_length:
        return 0.0
    return sum(length * min(length, 50000) for length in correct_lengths
               if length >= 2000) / (50000 * total_length)


def n50(lengths):
    half = sum(lengths) / 2
    cumulative = 0
    for length in sorted(lengths, reverse=True):
        cumulative += length
        if cumulative >= half:
            return length
    return 0
PY
cat > score-mini.py <<'PY'
import runpy
import sys
from pathlib import Path

score_run = runpy.run_path("../score.py")["score_run"]
dev = Path("../dev/mini")
for arg in sys.argv[1:]:
    p = Path(arg)
    r = score_run(dev, p, dev, None)
    print(p, {k:r[k] for k in ['bins_high', 'bins_chimeric', 'n_bins_emitted',
          'hq_contiguity_per_genome', 'overshoot_pooled_pct', 'missing_pooled_pct', 'ari_bp']})
    print({g:(x['completeness'], x['overshoot_pct']) for g,x in r['per_genome'].items()})
PY
PYTHONPATH=score-support python score-mini.py mini-final-{full,s1,s2,s3,s4,zero,empty}.tsv
```

### Fragment workload and trimmed ends

```sh
cat > make-mini-checks.py <<'PY'
from pathlib import Path

dev = Path('../dev/mini')
fasta = dev / 'contigs.fna'
depth = dev / 'depth.tsv'
sequences = {}
with fasta.open() as source:
    for line in source:
        if line.startswith('>'):
            name = line[1:].split()[0]
            sequences[name] = []
        else:
            sequences[name].append(line.strip())
sequences = {name: ''.join(parts) for name, parts in sequences.items()}
with Path('mini-trimmed.fna').open('w') as out:
    for i, (name, seq) in enumerate(sequences.items()):
        print(f'>{name}', seq[2+i%17:-(3+i%23)], sep='\n', file=out)
with depth.open() as source, Path('mini-fragments.fna').open('w') as fna, Path('mini-fragments-depth.tsv').open('w') as tsv:
    tsv.write(next(source))
    rows = {fields[0]:fields[2:] for line in source if (fields:=line.rstrip().split('\t'))}
    count = bp = 0
    for replicate in range(12):
        for j, (name, seq) in enumerate(sequences.items()):
            start = 13 * replicate
            step = 5200 + ((29 * replicate + 157 * j) % 1700)
            for i in range(start, len(seq), step):
                frag = seq[i:i + step + 81]
                if len(frag) < 1000:
                    continue
                count += 1
                bp += len(frag)
                key = f'segment_{count}'
                print(f'>{key}', frag, sep='\n', file=fna)
                print(key, len(frag), *rows[name], sep='\t', file=tsv)
print('fragment load:', count, 'contigs', bp, 'bp')
PY
python make-mini-checks.py
/usr/bin/time -f 'fragments wall=%e s rss=%M KiB' narrows-fresh/run.sh \
  mini-fragments.fna mini-fragments-depth.tsv mini-no-bams mini-fragments-final.tsv 8
wc -l mini-fragments-final.tsv
/usr/bin/time -f 'trimmed wall=%e s rss=%M KiB' narrows-fresh/run.sh \
  mini-trimmed.fna ../dev/mini/depth.tsv mini-no-bams mini-trimmed-final.tsv 8
PYTHONPATH=score-support python score-mini.py mini-trimmed-final.tsv
```

## Limits

Strains with near-identical composition and coverage can merge, especially with one sample or with many zero-depth contigs. Repeat-derived end matches can link contigs from different genomes. Conversely, trimming, breaks longer than the overlap, and transposon-mediated assembly branches can remove useful evidence. Abundance modes can also reflect copy number or uneven depth, and heterogeneous large genomes may split. The model uses assembly-derived features and has no reference marker database.

Hidden-set quality, large-assembly runtime and memory, and head-to-head results against the benchmark reference tools were unmeasured because only mini and its derived checks were available in development. Quality was unmeasured on the 117.7 Mb fragment workload since it was constructed to exercise code paths. GPU performance was unmeasured because the tool and the development environment are CPU-only.
