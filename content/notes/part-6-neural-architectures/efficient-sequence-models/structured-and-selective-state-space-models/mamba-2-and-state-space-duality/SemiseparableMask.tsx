import { useCallback, useMemo } from 'react'
import { cartesian, heatmap, lines, points, referenceLines, columns, segments, type Segment } from 'omai-render/charts'
import type { Figure } from 'omai-render/figure'
import {
  DraggableLine,
  FigureFrame,
  NumberField,
  ResponsiveChart,
  useParams,
  useTokens,
  useHeldRange,
  Select,
} from 'omai-render/react'
import { formatNumber } from 'omai-render/theme'
import { fitRange } from 'omai-render/figure'
import palette from '@design/palette.json'
import { decayedLinearAttention, selectiveScan } from 'omai-engine/nn'
import { Generator, keyFromPath } from 'omai-engine/random'
import { item, toArray, toFlat } from 'omai-engine/tensor'
import { semiseparableMask, ssdCost } from '../_shared/ssm'

const T = 24
const N = 4
const P = 2
const STEPS = Array.from({ length: T }, (_, t) => t + 1)
const CHUNKS = Array.from({ length: T }, (_, i) => i + 1)

type Pattern = 'constant' | 'gated'
const PATTERNS: { value: Pattern; label: string }[] = [
  { value: 'gated', label: 'input-dependent (a few resets)' },
  { value: 'constant', label: 'constant decay' },
]

/**
 * The SSD outputs y_t = Σ_{s ≤ t} (a_{s+1} ⋯ a_t) (C_t · B_s) x_s, as attention with a decaying state: `parallel` is
 * the quadratic (masked attention) form, `chunked` the quadratic form inside chunks of length Q and the recurrence
 * between them.
 */
function ssdOutputs(
  x: number[][],
  a: number[],
  B: number[][],
  C: number[][],
  form: 'parallel' | 'chunked',
  chunk?: number,
) {
  const run = decayedLinearAttention({ q: [[C]], k: [[B]], v: [[x]], logDecay: [[a.map(Math.log)]] }, form, chunk)
  return (toArray(run.output) as number[][][][])[0][0]
}

/**
 * The 1-semiseparable mask of Mamba-2 built from per-token decays a_t, the chunked SSD algorithm that splits it into
 * diagonal blocks (computed as attention-like matrix products) and off-diagonal blocks (passed through chunk states),
 * and three computations of the same outputs: the quadratic form, the chunked algorithm and the engine's selective
 * scan.
 */
export function SemiseparableMask() {
  const tk = useTokens()
  const { values, set } = useParams({ pattern: 'gated' as Pattern, base: 0.9, chunk: 6, seed: 2 })
  const { pattern, base, chunk, seed } = values

  const problem = useMemo(() => {
    const rd = new Generator(keyFromPath(0, seed, 'decays'))
    const draw = () => item(rd.uniform([]))
    const a = STEPS.map(() => {
      if (pattern === 'constant') return base
      const u = draw()
      return u < 0.15 ? 0.05 + 0.1 * draw() : Math.min(1, base + 0.08 * (draw() - 0.5))
    })
    const rx = new Generator(keyFromPath(0, seed, 'inputs'))
    const x = toArray(rx.normal([T, P])) as number[][]
    const B = toArray(rx.normal([T, N], 0, 1 / Math.sqrt(N))) as number[][]
    const C = toArray(rx.normal([T, N], 0, 1 / Math.sqrt(N))) as number[][]
    const mask = semiseparableMask(a)
    const quadratic = ssdOutputs(x, a, B, C, 'parallel')
    // The engine's selective scan with Δ_t = −log a_t, A = −1 and B_t / Δ_t (its Euler rule multiplies B by Δ_t).
    const delta = a.map((v) => -Math.log(v) || 1e-12)
    const scan = toFlat(
      selectiveScan({
        x: [x],
        dt: [delta.map((d) => Array(P).fill(d))],
        a: Array.from({ length: P }, () => Array(N).fill(-1)),
        b: [B.map((row, t) => row.map((b) => b / delta[t]))],
        c: [C],
      }).y,
    )
    const costs = CHUNKS.map((q) => ssdCost(T, N, P, q))
    return { a, x, B, C, mask, quadratic, scan, costs }
  }, [pattern, base, seed])

  const chunked = useMemo(() => {
    const y = ssdOutputs(problem.x, problem.a, problem.B, problem.C, 'chunked', chunk)
    return { y, cost: problem.costs[Math.min(T, Math.max(1, Math.round(chunk))) - 1] }
  }, [problem, chunk])
  // Rows drawn top first: display y = T − j, so output position 0 sits at the top as in the matrix.
  const surface = useMemo(
    () =>
      heatmap(problem.mask.map((row, j) => row.map((v, i) => (i <= j ? v : NaN))).reverse(), {
        x: [0.5, T - 0.5],
        y: [0.5, T - 0.5],
        smooth: 'cells',
        ramp: palette.sequential,
        range: [0, 1],
        label: '$L_{ji}$',
      }),
    [problem.mask],
  )
  const grid = useMemo(() => {
    const edges: Segment[] = []
    for (let k = chunk; k < T; k += chunk) {
      edges.push({ from: [k, T - k], to: [k, 0] })
      edges.push({ from: [0, T - k], to: [k, T - k] })
    }
    return edges
  }, [chunk])

  const quadY = problem.quadratic.map((r) => r[0])
  const chunkY = chunked.y.map((r) => r[0])
  const scanY = STEPS.map((_, t) => problem.scan[t * P])
  const errChunk = Math.max(...problem.quadratic.flatMap((r, t) => r.map((v, p) => Math.abs(v - chunked.y[t][p]))))
  const errScan = Math.max(
    ...problem.quadratic.flatMap((r, t) => r.map((v, p) => Math.abs(v - problem.scan[t * P + p]))),
  )
  const cost = chunked.cost

  const yRange = useHeldRange(fitRange([...quadY, ...chunkY, ...scanY]), `${seed}-${pattern}`)

  const buildMask = useCallback(
    (fig: Figure) =>
      cartesian([surface, ...(grid.length > 0 ? [segments(grid, { colour: tk.fg, width: 1.5 })] : [])], {
        figure: fig,
        // Square cells by shrinking the box, not by widening the ranges (which padded the rows to −1…29).
        aspect: 'equal',
        adjustable: 'box',
        legend: false,
        x: { label: 'source position $i$', limits: [0, T], ticks: { interval: 4 } },
        y: {
          label: 'output position $j$',
          limits: [0, T],
          ticks: { interval: 4 },
          format: (v: number) => formatNumber(T - v),
        },
      }),
    [surface, grid, tk],
  )
  const buildDecays = useCallback(
    (fig: Figure) =>
      cartesian(
        [columns([{ x: STEPS, height: problem.a, width: 0.8, name: 'decay $a_t$', colour: tk.tab0, opacity: 1 }])],
        {
          figure: fig,
          x: { label: 'position $t$', limits: [0.5, T + 0.5], ticks: { interval: 4 } },
          y: { label: 'decay $a_t$', limits: [0, 1] },
        },
      ),
    [problem.a, tk],
  )
  const buildCosts = useCallback(
    (fig: Figure) =>
      cartesian(
        [
          lines([
            {
              name: 'multiplies, diagonal blocks',
              x: CHUNKS,
              y: problem.costs.map((c) => c.intraChunk),
              colour: tk.tab0,
            },
            {
              name: 'multiplies, chunk states',
              x: CHUNKS,
              y: problem.costs.map((c) => c.stateProducts),
              colour: tk.tab1,
            },
            {
              name: 'sequential steps',
              x: CHUNKS,
              y: problem.costs.map((c) => c.sequentialSteps),
              colour: tk.tab2,
              dash: 'dashed',
            },
          ]),
          referenceLines({ x: [{ value: chunk, label: `$Q$ = ${chunk}` }] }, { colour: tk.muted, dash: 'dashed' }),
        ],
        {
          figure: fig,
          x: { label: 'chunk length $Q$', limits: [1, T], ticks: { interval: 4 } },
          y: { label: 'count', scale: 'log' },
        },
      ),
    [problem.costs, chunk, tk],
  )
  const buildOutputs = useCallback(
    (fig: Figure) =>
      cartesian(
        [
          points([{ name: 'quadratic form', x: STEPS, y: quadY, colour: tk.tab0 }]),
          lines([
            { name: 'chunked', x: STEPS, y: chunkY, colour: tk.tab1 },
            { name: 'selective scan', x: STEPS, y: scanY, colour: tk.tab2, dash: 'dashed' },
          ]),
        ],
        {
          figure: fig,
          x: { label: 'position $t$', limits: [0.5, T + 0.5], ticks: { interval: 4 } },
          y: { label: '$y_t$ (channel 1)', limits: yRange },
        },
      ),
    [quadY, chunkY, scanY, yRange, tk],
  )

  return (
    <FigureFrame
      width="fill"
      height="auto"
      title="The semiseparable mask and its chunks"
      caption="Each entry $L_{ji}$ of the mask is the product of the decays $a_{i+1} \cdots a_j$ between source $i$ and output $j$. A reset (a small $a_t$) cuts every entry that spans it, so the mask falls to near zero below and to the left of that position. Drag the line labelled $Q$ to change the chunk length. Diagonal blocks are computed as small attention-like matrix products; each off-diagonal block has rank $N$ and is passed through the chunk states, one sequential step per chunk. $Q = 1$ is the pure recurrence (24 sequential steps), $Q = 24$ is the pure quadratic form (one step, the most multiplies). The quadratic form (dots), the chunked algorithm (line) and the engine's selective scan (dashed) give the same outputs."
      controls={
        <>
          <Select label="decays" value={pattern} options={PATTERNS} onChange={(v) => set({ pattern: v })} />
          <NumberField
            label="typical decay $a$"
            value={base}
            onChange={(v) => set({ base: v })}
            min={0.3}
            max={1}
            step={0.01}
          />
          <NumberField
            label="seed"
            value={seed}
            onChange={(v) => set({ seed: v })}
            min={0}
            max={99}
            step={1}
            integer
            ladder={[1, 2, 3]}
          />
        </>
      }
      readouts={[
        { label: 'multiplies in diagonal blocks', value: formatNumber(cost.intraChunk) },
        { label: 'multiplies through chunk states', value: formatNumber(cost.stateProducts) },
        { label: 'sequential steps', value: `${cost.sequentialSteps}` },
        { label: 'max |chunked − quadratic|', value: errChunk.toExponential(1) },
        { label: 'max |selective scan − quadratic|', value: errScan.toExponential(1) },
      ]}
    >
      <div className="grid gap-2 md:grid-cols-2">
        <ResponsiveChart
          className="min-w-0"
          square
          build={buildMask}
          overlay={
            <DraggableLine
              colour={tk.tab3}
              axis="x"
              value={chunk}
              onChange={(v) => set({ chunk: Math.min(T, Math.max(1, Math.round(v))) })}
              min={1}
              max={T}
              step={1}
              label="$Q$"
            />
          }
        />
        <ResponsiveChart className="min-w-0" aspect={1.3} build={buildDecays} />
        <ResponsiveChart className="min-w-0" aspect={1.3} build={buildCosts} />
        <ResponsiveChart className="min-w-0" aspect={1.3} build={buildOutputs} />
      </div>
    </FigureFrame>
  )
}
