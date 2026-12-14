import { useCallback, useMemo, useState } from 'react'
import { band, cartesian, histogram, lines, points } from 'omai-render/charts'
import type { Figure } from 'omai-render/figure'
import {
  DraggableLine,
  FigureFrame,
  NumberField,
  ResponsiveChart,
  useTokens,
  useHeldRange,
  Select,
} from 'omai-render/react'
import { pdist } from 'omai-engine/numerics/geometry'
import { johnsonLindenstraussDim, randomProjectionMatrix } from 'omai-engine/numerics/linalg'
import { Generator, keyFromPath } from 'omai-engine/random'
import { abs, div, item, matmul, max, sub, toFlat, transpose, type Tensor, type Value } from 'omai-engine/tensor'
import { slotColour } from '../../_shared/charts'
import { jlEpsilon } from './jl'

const KINDS = [
  { value: 'gaussian', label: 'Gaussian $\\mathcal{N}(0, 1/k)$' },
  { value: 'sparse', label: 'sparse $\\pm 1/\\sqrt{sk}$, $s = 1/\\sqrt{d}$' },
  { value: 'achlioptas', label: 'Achlioptas $\\pm\\sqrt{3/k}$ or 0' },
] as const

type MatrixKind = (typeof KINDS)[number]['value']

const quantile = (sorted: Float64Array, p: number) => {
  const h = (sorted.length - 1) * p
  const lo = Math.floor(h)
  return sorted[lo] + (h - lo) * ((sorted[Math.min(lo + 1, sorted.length - 1)] ?? sorted[lo]) - sorted[lo])
}

const KS = [4, 8, 16, 32, 64, 100, 150, 200, 300, 400, 600]

/** The JL target dimension (sklearn's johnson_lindenstrauss_min_dim). */
const johnsonLindenstraussDimension = johnsonLindenstraussDim

/**
 * Project the rows of X (n × d) to kk dimensions with a random matrix keyed by (kind, seed, kk), and the ratio of every squared
 * pairwise distance after to before (pairs i < j in condensed order), with the largest |ratio − 1|.
 */
function distortion(
  X: Tensor,
  before: Value,
  kk: number,
  kind: string,
  seed: number,
  options: { kind?: 'sparse'; density?: number },
) {
  const R = randomProjectionMatrix(keyFromPath(0, 'jl', kind, seed, kk), kk, X.shape[1], options)
  const ratios = div(pdist(matmul(X, transpose(R)), 'sqeuclidean'), before)
  return { ratios: toFlat(ratios), maxDistortion: item(max(abs(sub(ratios, 1)))) }
}

const KIND_OPTIONS = KINDS.map((x) => ({ value: x.value, label: x.label }))
const BOUND_K = Array.from({ length: 120 }, (_, i) => 4 * (600 / 4) ** (i / 119))
const NS = Array.from({ length: 50 }, (_, i) => 10 * 10 ** ((5 * i) / 49))
const EPSILONS = [0.1, 0.25, 0.5]
const HIST_RANGE: [number, number] = [0, 3]

export function RandomProjectionExplorer() {
  const [kind, setKind] = useState<MatrixKind>('gaussian')
  const [k, setK] = useState(100)
  const [n, setN] = useState(80)
  const [d, setD] = useState(1000)
  const seed = 0
  const tk = useTokens()

  const options = (knd: string) =>
    knd === 'sparse'
      ? { kind: 'sparse' as const }
      : knd === 'achlioptas'
        ? { kind: 'sparse' as const, density: 1 / 3 }
        : {}

  const sweep = useMemo(() => {
    const X = new Generator(keyFromPath(0, 'jl-points', seed)).normal([n, d])
    const before = pdist(X, 'sqeuclidean')
    const rows = KS.map((kk) => {
      const r = distortion(X, before, kk, kind, seed, options(kind))
      const sorted = Float64Array.from(r.ratios).sort()
      return {
        k: kk,
        lo: quantile(sorted, 0.025),
        mid: quantile(sorted, 0.5),
        hi: quantile(sorted, 0.975),
        min: sorted[0],
        max: sorted[sorted.length - 1],
        worst: r.maxDistortion,
      }
    })
    return { X, before, rows }
  }, [n, d, seed, kind])

  const at = useMemo(() => distortion(sweep.X, sweep.before, k, kind, seed, options(kind)), [sweep, k, kind, seed])

  const boundEps = useMemo(() => BOUND_K.map((kk) => jlEpsilon(n, kk)), [n])
  const epsNow = jlEpsilon(n, k)
  const rows = sweep.rows
  const ks = rows.map((r) => r.k)

  const setKClamped = (v: number) => setK(Math.max(4, Math.min(600, Math.round(v))))

  const buildRatios = useCallback(
    (fig: Figure) =>
      cartesian(
        [
          band([
            {
              name: '2.5%–97.5% quantile band',
              x: ks,
              lower: rows.map((r) => r.lo),
              upper: rows.map((r) => r.hi),
              colour: tk.tab0,
              opacity: 0.2,
            },
          ]),
          lines([
            { name: 'median ratio', x: ks, y: rows.map((r) => r.mid), colour: tk.tab0, width: 2 },
            {
              name: '$1 + \\varepsilon$ (JL bound)',
              x: BOUND_K,
              y: boundEps.map((e) => 1 + e),
              colour: tk.fg,
              width: 1.5,
              dash: 'dashed',
            },
            {
              name: '$1 - \\varepsilon$ (JL bound)',
              x: BOUND_K,
              y: boundEps.map((e) => 1 - e),
              colour: tk.fg,
              width: 1.5,
              dash: 'dashed',
            },
          ]),
          points([
            {
              name: 'min and max ratios',
              x: [...ks, ...ks],
              y: [...rows.map((r) => r.min), ...rows.map((r) => r.max)],
              colour: tk.tab0,
              size: 6,
            },
          ]),
        ],
        {
          figure: fig,
          title: 'Distance ratio against target dimension $k$',
          x: { label: 'target dimension $k$', scale: 'log', limits: [1, 1000] },
          y: { label: '$\\lVert R x_i - R x_j \\rVert^2 / \\lVert x_i - x_j \\rVert^2$', limits: [0, 3] },
        },
      ),
    [rows, ks, boundEps, tk],
  )
  const buildDimension = useCallback(
    (fig: Figure) =>
      cartesian(
        [
          lines(
            EPSILONS.map((e, i) => ({
              name: `$\\varepsilon = ${e}$`,
              x: NS,
              y: NS.map((m) => johnsonLindenstraussDimension(Math.round(m), e)),
              colour: slotColour(tk, i + 2),
              width: 2,
            })),
          ),
          points([
            {
              name: 'current $n$',
              x: EPSILONS.map(() => n),
              y: EPSILONS.map((e) => johnsonLindenstraussDimension(n, e)),
              colour: tk.fg,
              symbol: 'diamond',
              size: 16,
            },
          ]),
        ],
        {
          figure: fig,
          title: 'JL dimension $k$ against $n$',
          x: { label: 'points $n$', scale: 'log', limits: [10, 1e6] },
          y: { label: 'JL dimension $k$', scale: 'log', limits: [10, 1e6] },
        },
      ),
    [n, tk],
  )
  const ratioHistogram = useMemo(
    () =>
      histogram(Array.from(at.ratios), {
        bins: 60,
        range: HIST_RANGE,
        density: true,
        name: 'pairs',
        colour: tk.tab0,
        opacity: 0.45,
      }),
    [at, tk],
  )
  const countTop = useHeldRange([0, ratioHistogram.extent.y?.[1] ?? 1], `${n}-${d}-${kind}-${seed}`)
  const buildHistogram = useCallback(
    (fig: Figure) =>
      cartesian([ratioHistogram], {
        figure: fig,
        title: `Pairwise ratios at $k = ${k}$`,
        x: { label: `ratio at $k = ${k}$`, limits: HIST_RANGE },
        y: { label: 'density of pairs', limits: [0, countTop[1] * 1.05] },
      }),
    [ratioHistogram, k, countTop],
  )
  const buildWorst = useCallback(
    (fig: Figure) =>
      cartesian(
        [
          lines([
            {
              name: 'largest $|\\text{ratio} - 1|$',
              x: ks,
              y: rows.map((r) => 1 + r.worst),
              colour: tk.tab1,
              width: 2,
              markers: true,
            },
            {
              name: '$1 + \\varepsilon$ (JL)',
              x: BOUND_K,
              y: boundEps.map((e) => 1 + e),
              colour: tk.fg,
              width: 1.5,
              dash: 'dashed',
            },
          ]),
        ],
        {
          figure: fig,
          title: 'Worst-case distortion vs JL bound',
          x: { label: 'target dimension $k$', scale: 'log', limits: [1, 1000] },
          y: { label: '$1 + $ largest $|\\text{ratio} - 1|$', limits: [1, 3] },
        },
      ),
    [rows, ks, boundEps, tk],
  )

  return (
    <FigureFrame
      width="fill"
      height="auto"
      title="Random projections and the Johnson–Lindenstrauss lemma"
      purpose="A random k × d projection matrix preserves all pairwise squared Euclidean distances within 1 ± ε with high probability once k = O(log n / ε²), completely independent of the ambient dimension d."
      controls={
        <>
          <Select label="random matrix distribution" value={kind} onChange={setKind} options={KIND_OPTIONS} />
          <NumberField
            label="target dimension $k$"
            value={k}
            onChange={setKClamped}
            min={4}
            max={600}
            step={10}
            integer
            ladder={[20, 50, 100, 200, 400]}
          />
          <NumberField
            label="points $n$"
            value={n}
            onChange={setN}
            min={20}
            max={150}
            step={10}
            integer
            ladder={[40, 80, 120]}
          />
          <NumberField
            label="input dimension $d$"
            value={d}
            onChange={setD}
            min={100}
            max={3000}
            step={100}
            integer
            ladder={[500, 1000, 2000]}
          />
        </>
      }
      readouts={[
        { label: 'largest |ratio − 1| at k', value: at.maxDistortion.toFixed(3) },
        {
          label: 'JL theoretical bound $\\varepsilon$',
          value: Number.isFinite(epsNow) ? epsNow.toFixed(3) : 'none (k < 24 ln n)',
        },
        { label: 'evaluated pairs', value: String(at.ratios.length) },
        { label: `$k$ for $\\varepsilon = 0.25$ ($n = ${n}$)`, value: String(johnsonLindenstraussDimension(n, 0.25)) },
      ]}
      caption="Top left: the ratio of each pair's squared distance after projection to its squared distance before, over all pairs, against the target dimension $k$: the 2.5%–97.5% quantile band (shaded blue), the median (blue line) and the smallest and largest ratios (blue dots), with the Johnson–Lindenstrauss envelope $1 \pm \varepsilon(k, n)$ (ink, dashed). Drag the purple vertical line to set $k$ for the ratio histogram (bottom left). Bottom right: the worst-case distortion $1 + \max |\text{ratio} - 1|$ (orange) against the bound $1 + \varepsilon$ (ink, dashed). Top right: the target dimension $k$ the lemma requires as a function of $n$ for $\varepsilon \in \{0.1, 0.25, 0.5\}$ (green, amber, pink), with the current $n$ as ink diamonds; it grows as $\log n$."
    >
      <div className="grid gap-3 md:grid-cols-[3fr_2fr]">
        <ResponsiveChart
          className="min-w-0"
          aspect={1.5}
          build={buildRatios}
          overlay={
            <DraggableLine
              colour={tk.tab6}
              axis="x"
              value={k}
              onChange={setKClamped}
              min={4}
              max={600}
              step={1}
              label={`k = ${k}`}
            />
          }
        />
        <ResponsiveChart className="min-w-0" aspect={1} build={buildDimension} />
        <ResponsiveChart className="min-w-0" aspect={1.85} build={buildHistogram} />
        <ResponsiveChart className="min-w-0" aspect={1.25} build={buildWorst} />
      </div>
    </FigureFrame>
  )
}

export { RandomProjectionExplorer as DistortionHistogram }
