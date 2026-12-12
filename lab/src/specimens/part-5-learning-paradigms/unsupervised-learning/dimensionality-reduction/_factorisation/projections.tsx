/**
 * Random projections and the Johnson–Lindenstrauss lemma on omai-engine: Gaussian points in d dimensions projected to
 * k by Gaussian and sparse random matrices (`randomProjectionMatrix`); the ratios of squared pairwise distances after
 * and before (`pdist`), against the distortion ε the lemma guarantees at that k (the root of the lemma's bound in ε,
 * `brentq`); and the lemma's dimension against n (`johnsonLindenstraussDim`).
 */
import { useCallback, useMemo, useState } from 'react'
import { pdist } from 'omai-engine/numerics/geometry'
import { johnsonLindenstraussDim, randomProjectionMatrix } from 'omai-engine/numerics/linalg'
import { brentq } from 'omai-engine/numerics/roots'
import { keyFromPath, normal } from 'omai-engine/random'
import { matmul, toFlat, transpose, type Tensor } from 'omai-engine/tensor'
import { band, cartesian, histogram, lines, points } from 'omai-render/charts'
import type { Figure } from 'omai-render/figure'
import {
  ControlPanel,
  DraggableLine,
  FigureFrame,
  NumberField,
  ResponsiveChart,
  Select,
  useJob,
  useParams,
  useTokens,
} from 'omai-render/react'
import { formatNumber } from 'omai-render/theme'

const fmt = (v: number, digits = 3) => (Number.isFinite(v) ? formatNumber(Number(v.toPrecision(digits))) : '—')

const KINDS = [
  { value: 'gaussian', label: 'Gaussian N(0, 1/k)' },
  { value: 'sparse', label: 'sparse ±1/√(sk), s = 1/√d' },
  { value: 'achlioptas', label: 'Achlioptas ±√(3/k) or 0' },
] as const
type Kind = (typeof KINDS)[number]['value']
const KS = [4, 8, 16, 32, 64, 100, 150, 200, 300, 400, 600]
const EPSILONS = [0.1, 0.25, 0.5]
const BOUND_K = Array.from({ length: 120 }, (_, i) => 4 * (600 / 4) ** (i / 119))
const NS = Array.from({ length: 50 }, (_, i) => 10 * 10 ** ((5 * i) / 49))

const optionsOf = (kind: Kind) =>
  kind === 'sparse'
    ? { kind: 'sparse' as const }
    : kind === 'achlioptas'
      ? { kind: 'sparse' as const, density: 1 / 3 }
      : {}

/** The ε of the lemma at n points and k dimensions: the root of 4 ln n / (ε²/2 − ε³/3) = k; none when k < 24 ln n. */
function jlEpsilon(n: number, k: number): number {
  if (k < 24 * Math.log(n)) return Number.NaN
  return brentq((e) => (4 * Math.log(n)) / (e ** 2 / 2 - e ** 3 / 3) - k, 1e-12, 1 - 1e-12, { xtol: 1e-14 }).root
}

/** Ratios ‖Rxᵢ − Rxⱼ‖² / ‖xᵢ − xⱼ‖² over all pairs for one random matrix R of k rows. */
function ratiosAt(x: Tensor, before: Float64Array, d: number, k: number, kind: Kind, seed: number): Float64Array {
  const r = randomProjectionMatrix(keyFromPath(0, `jl-${kind}-${seed}-${k}`), k, d, optionsOf(kind))
  const after = toFlat(pdist(matmul(x, transpose(r))))
  return Float64Array.from(before, (b, i) => (after[i] / b) ** 2)
}

const quantile = (sorted: Float64Array, p: number) => {
  const h = (sorted.length - 1) * p
  const lo = Math.floor(h)
  return sorted[lo] + (h - lo) * ((sorted[Math.min(lo + 1, sorted.length - 1)] ?? sorted[lo]) - sorted[lo])
}

type Sweep = {
  x: Tensor
  before: Float64Array
  rows: { k: number; lo: number; mid: number; hi: number; min: number; max: number; worst: number }[]
}

/** The last finished result of a job, kept while a new one runs (React's derived-state pattern). */
function useLast<R>(result: R | undefined): R | undefined {
  const [last, setLast] = useState<R | undefined>(result)
  if (result !== undefined && result !== last) setLast(result)
  return result ?? last
}

export function JohnsonLindenstraussSpecimen() {
  const t = useTokens()
  const { values, set } = useParams({ n: 80, d: 1000, seed: 0, kind: 'gaussian' as Kind, k: 100 })
  const { n, d, seed, kind, k } = values
  // The sweep over k: one random matrix per k, sliced so the page paints between them.
  const sweepJob = useJob<Sweep>({
    inputs: [n, d, seed, kind],
    stages: [
      {
        name: 'projecting',
        run: function* () {
          const x = normal(keyFromPath(0, `jl-points-${seed}`), [n, d])
          const before = Float64Array.from(toFlat(pdist(x)))
          const rows: Sweep['rows'] = []
          for (const [i, kk] of KS.entries()) {
            const sorted = ratiosAt(x, before, d, kk, kind, seed).sort()
            let worst = 0
            for (const v of sorted) worst = Math.max(worst, Math.abs(v - 1))
            rows.push({
              k: kk,
              lo: quantile(sorted, 0.025),
              mid: quantile(sorted, 0.5),
              hi: quantile(sorted, 0.975),
              min: sorted[0],
              max: sorted[sorted.length - 1],
              worst,
            })
            yield (i + 1) / KS.length
          }
          return { x, before, rows }
        },
      },
    ],
  })
  const sweep = useLast(sweepJob.result)
  const sweepStale = sweepJob.phase === 'running'
  const atJob = useJob<Float64Array>({
    active: sweepJob.result !== undefined,
    inputs: [sweepJob.result, k],
    stages: [
      {
        name: 'projecting at k',
        run: () =>
          sweepJob.result ? ratiosAt(sweepJob.result.x, sweepJob.result.before, d, k, kind, seed) : new Float64Array(),
      },
    ],
  })
  const at = useLast(atJob.result)
  const atStale = atJob.phase !== 'done'
  const maxDistortion = useMemo(() => (at ? Math.max(...Array.from(at, (v) => Math.abs(v - 1))) : Number.NaN), [at])
  const boundEps = useMemo(() => BOUND_K.map((kk) => jlEpsilon(n, kk)), [n])
  const epsNow = jlEpsilon(n, k)
  const rows = sweep?.rows ?? []
  const setK = (v: number) => set({ k: Math.max(4, Math.min(600, Math.round(v))) })

  const buildSweep = useCallback(
    (fig: Figure) => {
      const ks = rows.map((r) => r.k)
      const fade = sweepStale ? 0.4 : 1
      return cartesian(
        [
          ...(rows.length
            ? [
                band([
                  {
                    name: '2.5–97.5% of pairs',
                    x: ks,
                    lower: rows.map((r) => r.lo),
                    upper: rows.map((r) => r.hi),
                    colour: t.tab0,
                    opacity: 0.2 * fade,
                  },
                ]),
                lines([{ name: 'median ratio', x: ks, y: rows.map((r) => r.mid), colour: t.tab0, opacity: fade }]),
                points([
                  {
                    name: 'smallest and largest ratio',
                    x: [...ks, ...ks],
                    y: [...rows.map((r) => r.min), ...rows.map((r) => r.max)],
                    colour: t.tab0,
                    size: 6,
                    opacity: fade,
                  },
                ]),
              ]
            : []),
          lines([
            { name: '1 ± ε (JL)', x: BOUND_K, y: boundEps.map((e) => 1 + e), colour: t.fg, dash: 'dashed', width: 1.5 },
            { name: '1 ± ε (JL)', x: BOUND_K, y: boundEps.map((e) => 1 - e), colour: t.fg, dash: 'dashed', width: 1.5 },
          ]),
        ],
        {
          figure: fig,
          x: { label: 'target dimension k', scale: 'log', limits: [1, 1000] },
          y: { label: '‖Rxᵢ − Rxⱼ‖² / ‖xᵢ − xⱼ‖²', limits: [0, 3] },
        },
      )
    },
    [rows, sweepStale, boundEps, t],
  )
  const buildLemma = useCallback(
    (fig: Figure) =>
      cartesian(
        [
          lines(
            EPSILONS.map((e, i) => ({
              name: `ε = ${e}`,
              x: NS,
              y: NS.map((m) => johnsonLindenstraussDim(Math.round(m), e)),
              colour: [t.tab2, t.tab3, t.tab4][i],
            })),
          ),
          points([
            {
              name: 'this n',
              x: EPSILONS.map(() => n),
              y: EPSILONS.map((e) => johnsonLindenstraussDim(n, e)),
              colour: t.fg,
              symbol: 'diamond',
              size: 10,
            },
          ]),
        ],
        {
          figure: fig,
          x: { label: 'points n', scale: 'log', limits: [10, 1e6] },
          y: { label: 'JL dimension k', scale: 'log', limits: [10, 1e6] },
        },
      ),
    [n, t],
  )
  const buildHist = useCallback(
    (fig: Figure) =>
      cartesian(
        at && at.length
          ? [histogram(at, { bins: 40, density: true, name: 'pairs', colour: t.tab0, opacity: atStale ? 0.4 : 0.85 })]
          : [lines([{ x: [0, 3], y: [0, 0], colour: t.muted }])],
        {
          figure: fig,
          legend: false,
          x: { label: `ratio at k = ${k}`, limits: [0, 3] },
          y: { label: 'density of pairs', limits: { kind: 'auto', includeZero: true } },
        },
      ),
    [at, atStale, k, t],
  )
  const buildWorst = useCallback(
    (fig: Figure) =>
      cartesian(
        [
          ...(rows.length
            ? [
                lines([
                  {
                    name: 'largest |ratio − 1|',
                    x: rows.map((r) => r.k),
                    y: rows.map((r) => 1 + r.worst),
                    colour: t.tab1,
                    markers: true,
                    opacity: sweepStale ? 0.4 : 1,
                  },
                ]),
              ]
            : []),
          lines([
            { name: '1 + ε (JL)', x: BOUND_K, y: boundEps.map((e) => 1 + e), colour: t.fg, dash: 'dashed', width: 1.5 },
          ]),
        ],
        {
          figure: fig,
          x: { label: 'target dimension k', scale: 'log', limits: [1, 1000] },
          y: { label: '1 + largest |ratio − 1|', limits: [1, 3] },
        },
      ),
    [rows, sweepStale, boundEps, t],
  )
  return (
    <FigureFrame
      width="fill"
      height="auto"
      title="Random projections keep every distance within 1 ± ε once k grows like log n"
      purpose="A random k × d matrix scaled so that E‖Rx‖² = ‖x‖² preserves each squared distance in expectation; the Johnson–Lindenstrauss lemma bounds the worst pair's distortion by an ε that depends on k and the number of points n, not on d."
      controls={
        <div className="flex w-full flex-col gap-3">
          <ControlPanel title="1 · points" columns={3}>
            <NumberField
              label="points n"
              value={n}
              onChange={(v) => set({ n: v })}
              min={5}
              max={400}
              step={1}
              integer
              ladder={[20, 80, 200]}
            />
            <NumberField
              label="input dimension d"
              value={d}
              onChange={(v) => set({ d: v })}
              min={10}
              max={5000}
              step={1}
              integer
              ladder={[100, 1000, 3000]}
            />
            <NumberField
              label="seed"
              value={seed}
              onChange={(v) => set({ seed: v })}
              min={0}
              max={20}
              step={1}
              integer
            />
          </ControlPanel>
          <ControlPanel title="2 · projection" columns={2}>
            <Select label="matrix" value={kind} options={KINDS} onChange={(v) => set({ kind: v })} />
            <NumberField label="target dimension k" value={k} onChange={setK} min={4} max={600} step={1} integer />
          </ControlPanel>
        </div>
      }
      readouts={[
        { label: `largest |ratio − 1| at k = ${k}`, value: atStale && !at ? 'computing…' : fmt(maxDistortion) },
        { label: 'JL guarantee ε', value: Number.isFinite(epsNow) ? fmt(epsNow) : 'none (k < 24 ln n)' },
        { label: 'pairs', value: String((n * (n - 1)) / 2) },
        ...EPSILONS.map((e) => ({ label: `k for ε = ${e}, n = ${n}`, value: String(johnsonLindenstraussDim(n, e)) })),
        ...(sweepStale ? [{ label: 'sweep', value: `computing… ${Math.round(100 * sweepJob.progress)}%` }] : []),
      ]}
      caption={`Data: ${n} points with independent standard normal coordinates in d = ${d} dimensions (seeded), projected by a fresh random matrix at each k. Top: the 2.5–97.5% band (shaded), median and extremes (points) of the ratio of squared distances after and before over all ${(n * (n - 1)) / 2} pairs, with the band 1 ± ε the lemma guarantees (dashed; it exists only once k ≥ 24 ln n). The extremes stay inside the guarantee, which is loose by a constant factor. Drag the vertical line (or set k) to see the ratios at that k, bottom left; bottom right, the largest deviation against the guarantee. Top right: the lemma's dimension 4 ln n / (ε²/2 − ε³/3) against n; it grows like log n and does not depend on d. Computed in slices, the old result faded while a new one runs.`}
    >
      <div className="flex flex-col gap-2">
        <div className="grid grid-cols-1 gap-2 md:grid-cols-[3fr_2fr]">
          <ResponsiveChart
            aspect={430 / 300}
            build={buildSweep}
            overlay={<DraggableLine axis="x" value={k} min={4} max={600} step={1} label="k" onChange={setK} />}
          />
          <ResponsiveChart aspect={290 / 300} build={buildLemma} />
        </div>
        <div className="grid grid-cols-1 gap-2 md:grid-cols-[3fr_2fr]">
          <ResponsiveChart aspect={430 / 240} build={buildHist} />
          <ResponsiveChart aspect={290 / 240} build={buildWorst} />
        </div>
      </div>
    </FigureFrame>
  )
}
