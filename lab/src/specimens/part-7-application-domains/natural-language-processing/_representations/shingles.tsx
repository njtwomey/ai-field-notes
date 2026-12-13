/**
 * Shingles, MinHash and LSH on the page's corpus: two documents' shingle sets and their Jaccard similarity
 * (`characterShingles`, `wShingling`, `jaccard`), the MinHash estimate as hashes are added (`minhash`,
 * `minhashJaccard`), and the banding curve 1 − (1 − sʳ)ᵇ (`lshCollisionProbability`) against the share of the
 * corpus's pairs that `lshCandidates` makes candidates. All from omai-engine/text and omai-engine/sketches.
 */
import { useCallback, useMemo, useState } from 'react'
import { band, cartesian, lines, points } from 'omai-render/charts'
import type { Figure } from 'omai-render/figure'
import { FigureFrame, NumberField, ResponsiveChart, useParams, useTokens, Choice } from 'omai-render/react'
import { keyFromPath } from 'omai-engine/random'
import { lshCollisionProbability } from 'omai-engine/sketches'
import {
  characterShingles,
  jaccard,
  lshCandidates,
  minhash,
  minhashJaccard,
  minhashPermutations,
  wShingling,
} from 'omai-engine/text'
import type { Corpus } from './showcase'

/** The candidate list for B: the documents most similar to A. */
const CANDIDATES = 8
/** Similarity bins for the empirical candidate rate. */
const BINS = 10
type Unit = 'characters' | 'words'

export function ShingleFigure({ corpus }: { corpus: Corpus }) {
  const t = useTokens()
  const { values, set } = useParams({ unit: 'characters' as Unit, k: 4, w: 2, hashes: 256, bands: 16, rows: 4 })
  const { unit, k, w, hashes, bands, rows } = values
  const D = corpus.docs.length
  const [aRaw, setA] = useState(0)
  const [bPick, setB] = useState<number | null>(null)
  const a = Math.min(aRaw, Math.max(0, D - 1))

  const sets = useMemo(
    () =>
      corpus.docs.map((d, i) => [
        ...(unit === 'characters' ? characterShingles(d, k) : wShingling(corpus.tokens[i] ?? [], w)),
      ]),
    [corpus, unit, k, w],
  )
  // Documents ranked by true Jaccard similarity to A.
  const ranked = useMemo(
    () =>
      sets
        .map((s, i) => ({ i, j: i === a ? -1 : jaccard(sets[a] ?? [], s) }))
        .filter((e) => e.i !== a)
        .sort((p, q) => q.j - p.j || p.i - q.i),
    [sets, a],
  )
  const b = bPick !== null && bPick !== a && bPick < D ? bPick : (ranked[0]?.i ?? a)
  const truth = D > 1 ? jaccard(sets[a], sets[b]) : 0

  const length = Math.max(hashes, bands * rows)
  const permutations = useMemo(() => minhashPermutations(keyFromPath(0, 'lab/minhash'), length), [length])
  const pair = useMemo(() => {
    if (D < 2) return null
    const sa = minhash(sets[a], permutations)
    const sb = minhash(sets[b], permutations)
    const js = Array.from({ length: hashes }, (_, j) => j + 1)
    const estimate = js.map((j) => minhashJaccard(sa.subarray(0, j), sb.subarray(0, j)))
    return { js, estimate }
  }, [sets, a, b, hashes, permutations, D])

  // The whole corpus under banding: which pairs become candidates, against their true similarity.
  const corpusLsh = useMemo(() => {
    if (D < 2 || D > 1000) return null
    const sig = sets.map((s) => minhash(s, permutations))
    const candidates = new Set(lshCandidates(sig, bands, rows).map(([i, j]) => i * D + j))
    const seen = new Array<number>(BINS).fill(0)
    const hit = new Array<number>(BINS).fill(0)
    const threshold = (1 / bands) ** (1 / rows)
    let near = 0
    let found = 0
    for (let i = 0; i < D; i++)
      for (let j = i + 1; j < D; j++) {
        const s = jaccard(sets[i], sets[j])
        const bin = Math.min(BINS - 1, Math.floor(s * BINS))
        const isCandidate = candidates.has(i * D + j)
        seen[bin]++
        if (isCandidate) hit[bin]++
        if (s >= threshold) {
          near++
          if (isCandidate) found++
        }
      }
    const x: number[] = []
    const y: number[] = []
    seen.forEach((count, bin) => {
      if (count > 0) {
        x.push((bin + 0.5) / BINS)
        y.push(hit[bin] / count)
      }
    })
    return { candidates: candidates.size, pairs: (D * (D - 1)) / 2, near, found, x, y }
  }, [sets, bands, rows, D, permutations])

  const sGrid = useMemo(() => Array.from({ length: 101 }, (_, i) => i / 100), [])
  const sCurve = useMemo(() => sGrid.map((s) => lshCollisionProbability(s, bands, rows)), [sGrid, bands, rows])
  const threshold = (1 / bands) ** (1 / rows)
  const pAB = lshCollisionProbability(truth, bands, rows)
  // MinHash's standard error with j hashes, √(J(1 − J)/j).
  const halfWidth = pair ? pair.js.map((j) => 2 * Math.sqrt((truth * (1 - truth)) / j)) : []

  const buildEstimate = useCallback(
    (fig: Figure) =>
      cartesian(
        pair
          ? [
              band([
                {
                  name: '±2 standard errors',
                  x: pair.js,
                  lower: halfWidth.map((e) => Math.max(0, truth - e)),
                  upper: halfWidth.map((e) => Math.min(1, truth + e)),
                  colour: t.muted,
                  opacity: 0.25,
                },
              ]),
              lines([
                { name: 'true J', x: [1, hashes], y: [truth, truth], colour: t.fg, dash: 'dashed' },
                { name: 'estimate', x: pair.js, y: pair.estimate, colour: t.tab0 },
              ]),
            ]
          : [],
        {
          figure: fig,
          title: 'MinHash estimate as hashes grow',
          x: { label: 'hashes used', limits: [1, hashes] },
          y: { label: 'Jaccard similarity', limits: [0, 1] },
        },
      ),
    [pair, halfWidth, truth, hashes, t],
  )
  const buildBanding = useCallback(
    (fig: Figure) =>
      cartesian(
        [
          lines([
            { name: '1 − (1 − sʳ)ᵇ', x: sGrid, y: sCurve, colour: t.tab0 },
            { name: 'threshold', x: [threshold, threshold], y: [0, 1], colour: t.muted, dash: 'dashed', width: 1 },
          ]),
          ...(corpusLsh
            ? [
                points([
                  { name: 'corpus pairs, share that are candidates', x: corpusLsh.x, y: corpusLsh.y, colour: t.tab1 },
                ]),
              ]
            : []),
          points([{ name: 'A, B', x: [truth], y: [pAB], colour: t.fg, symbol: 'diamond', size: 11 }]),
        ],
        {
          figure: fig,
          title: `banding: b = ${bands}, r = ${rows}`,
          x: { label: 'true Jaccard similarity s', limits: [0, 1] },
          y: { label: 'P(candidate)', limits: [0, 1] },
        },
      ),
    [sGrid, sCurve, threshold, corpusLsh, truth, pAB, bands, rows, t],
  )

  const shared = new Set((sets[a] ?? []).filter((x) => (sets[b] ?? []).includes(x)))
  const step = (d: number) => {
    setA((x) => (Math.min(x, D - 1) + d + D) % D)
    setB(null)
  }
  const button = 'rounded-md border border-input px-2 py-0.5 hover:bg-muted'

  return (
    <FigureFrame
      width="fill"
      height="auto"
      title="Shingles, MinHash and LSH"
      purpose="Near-duplicate detection compares shingle sets by Jaccard similarity; MinHash estimates it from k hashes, and banding the signature turns that estimate into an S-shaped chance of being compared at all."
      controls={
        <>
          <Choice
            label="shingles of"
            value={unit}
            options={[
              { value: 'characters' as Unit, label: 'characters' },
              { value: 'words' as Unit, label: 'words' },
            ]}
            onChange={(v) => set({ unit: v })}
          />
          {unit === 'characters' ? (
            <NumberField
              label="k (characters)"
              value={k}
              onChange={(v) => set({ k: v })}
              min={2}
              max={8}
              step={1}
              integer
            />
          ) : (
            <NumberField label="w (words)" value={w} onChange={(v) => set({ w: v })} min={1} max={4} step={1} integer />
          )}
          <NumberField
            label="hashes k"
            value={hashes}
            onChange={(v) => set({ hashes: v })}
            min={16}
            max={512}
            step={16}
            integer
          />
          <NumberField
            label="bands b"
            value={bands}
            onChange={(v) => set({ bands: v })}
            min={1}
            max={40}
            step={1}
            integer
          />
          <NumberField
            label="rows per band r"
            value={rows}
            onChange={(v) => set({ rows: v })}
            min={1}
            max={10}
            step={1}
            integer
          />
        </>
      }
      readouts={
        D > 1
          ? [
              { label: 'true Jaccard J(A, B)', value: truth.toFixed(3) },
              { label: `MinHash estimate, k = ${hashes}`, value: pair ? pair.estimate[hashes - 1].toFixed(3) : '–' },
              { label: 'threshold (1/b)^{1/r}', value: threshold.toFixed(3) },
              { label: 'P(A, B candidate)', value: pAB.toFixed(3) },
              ...(corpusLsh
                ? [
                    {
                      label: 'corpus: candidates / pairs',
                      value: `${corpusLsh.candidates} / ${corpusLsh.pairs}, ${corpusLsh.found} of ${corpusLsh.near} with s ≥ threshold`,
                    },
                  ]
                : []),
            ]
          : []
      }
      caption="Step document A with the arrows; B is the document most similar to A, or click another in the list (ranked by true Jaccard similarity). Shingles both documents share are filled. Left: the MinHash estimate (share of agreeing minima among the first j hashes) converges to the true Jaccard similarity J, inside ±2√(J(1 − J)/j). Right: with b bands of r rows, a pair becomes a candidate when any band agrees, with probability 1 − (1 − sʳ)ᵇ; the dots are the share of the corpus's pairs in each similarity bin that did become candidates, and the ink diamond is the pair A, B. More rows per band sharpen the curve and move it right; more bands move it left."
    >
      {D < 2 ? (
        <div className="text-sm text-muted-foreground">At least two documents are needed.</div>
      ) : (
        <div className="flex w-full flex-col gap-3">
          <div className="grid gap-3 text-xs md:grid-cols-[minmax(0,2fr)_minmax(0,1fr)]">
            <div className="flex flex-col gap-2">
              <div className="flex items-center gap-2">
                <button type="button" className={button} onClick={() => step(-1)} aria-label="previous document">
                  ‹
                </button>
                <button type="button" className={button} onClick={() => step(1)} aria-label="next document">
                  ›
                </button>
                <span className="text-muted-foreground">A = d{a + 1}</span>
                <span className="font-mono">{corpus.docs[a]}</span>
              </div>
              <ShingleChips label={`A: ${sets[a].length} shingles`} items={sets[a]} shared={shared} />
              <div className="flex items-center gap-2">
                <span className="text-muted-foreground">B = d{b + 1}</span>
                <span className="font-mono">{corpus.docs[b]}</span>
              </div>
              <ShingleChips label={`B: ${sets[b].length} shingles`} items={sets[b]} shared={shared} />
            </div>
            <div className="flex max-h-40 flex-col gap-0.5 overflow-auto">
              <span className="text-muted-foreground">most similar to A</span>
              {ranked.slice(0, CANDIDATES).map(({ i, j }) => (
                <button
                  key={i}
                  type="button"
                  onClick={() => setB(i)}
                  className={
                    'flex gap-2 rounded px-1 text-left hover:bg-muted ' + (i === b ? 'bg-muted font-semibold' : '')
                  }
                >
                  <span className="w-10 shrink-0 font-mono tabular-nums">{j.toFixed(2)}</span>
                  <span className="truncate font-mono">{corpus.docs[i]}</span>
                </button>
              ))}
            </div>
          </div>
          {pair && (
            <div className="grid w-full gap-3 md:grid-cols-2">
              <ResponsiveChart aspect={1.5} build={buildEstimate} />
              <ResponsiveChart aspect={1.5} build={buildBanding} />
            </div>
          )}
        </div>
      )}
    </FigureFrame>
  )
}

function ShingleChips({
  label,
  items,
  shared,
}: {
  label: string
  items: readonly string[]
  shared: ReadonlySet<string>
}) {
  return (
    <div className="flex max-h-20 flex-wrap items-center gap-1 overflow-auto">
      <span className="mr-1 text-muted-foreground">{label}</span>
      {items.map((x) => (
        <span
          key={x}
          className={
            'rounded border px-1 font-mono whitespace-pre ' +
            (shared.has(x) ? 'border-primary bg-primary/20' : 'border-border text-muted-foreground')
          }
        >
          {x.replaceAll(' ', '␣')}
        </span>
      ))}
    </div>
  )
}
