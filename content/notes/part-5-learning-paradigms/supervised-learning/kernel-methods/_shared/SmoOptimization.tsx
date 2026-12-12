import { useCallback, useMemo } from 'react'
import palette from '@design/palette.json'
import { cartesian, contours, heatmap, lines, points } from 'omai-render/charts'
import type { Figure } from 'omai-render/figure'
import {
  ControlPanel,
  FigureFrame,
  NumberField,
  Player,
  Readouts,
  ResponsiveChart,
  useColourMode,
  useParams,
  usePlayback,
  useTokens,
  type ReadoutItem,
} from 'omai-render/react'
import { formatNumber } from 'omai-render/theme'
import { generate } from 'omai-engine/data'
import { moons } from 'omai-engine/datasets'
import { crossGram, gram, rbfKernel } from 'omai-engine/kernels'
import { smoAlgorithm, smoRho } from 'omai-engine/optim'
import { keyFromPath } from 'omai-engine/random'
import { linspace, matmul, meshgrid, toArray, toFlat } from 'omai-engine/tensor'
import { iterate } from 'omai-engine/trace'

const MAX_STEPS = 400
const FIELD_X = toFlat(linspace(-1.6, 2.6, 70))
const FIELD_Y = toFlat(linspace(-1.1, 1.6, 70))
/** The 70 × 70 grid of the decision field, x fastest. */
const FIELD_POINTS = (() => {
  const [mx, my] = meshgrid([FIELD_X, FIELD_Y]).map(toFlat)
  return mx.map((v, i) => [v, my[i]])
})()

/** One SMO state as the figure reads it. */
type Frame = {
  alpha: Float64Array
  bias: number
  /** The working pair updated to reach this state ([−1, −1] at the start). */
  pair: [number, number]
  /** Whether the pair's step was clipped to the box (one of the pair lands on 0 or C). */
  clipped: boolean
  /** The dual objective to maximise, 1ᵀα − ½ αᵀQα. */
  dualObjective: number
  /** The maximal KKT violation m(α) − M(α) at this α. */
  gap: number
}

/** Readouts in titled groups, drawn under the charts. */
function ReadoutGroups({ groups }: { groups: { title: string; items: ReadoutItem[] }[] }) {
  return (
    <div className="flex flex-wrap gap-x-8 gap-y-2">
      {groups.map((g) => (
        <div key={g.title} className="flex flex-col gap-1">
          <div className="text-xs text-muted-foreground">{g.title}</div>
          <Readouts items={g.items} />
        </div>
      ))}
    </div>
  )
}

export function SmoOptimization() {
  const t = useTokens()
  const mode = useColourMode()
  const { values, set } = useParams({ C: 1, lengthscale: 0.6 })
  const { C, lengthscale } = values

  // Subsample moons dataset for clear visualization of working pairs
  const data = useMemo(() => {
    const { data: d } = generate(moons, { knobs: { n: 160, noise: 0.15 }, key: keyFromPath(0, 'lab/classify/moons') })
    const rows = toArray(d.x) as number[][]
    const y = toFlat(d.y)
    // Every other point keeps the working pairs easily readable
    const keep = rows.map((_, i) => i).filter((i) => i % 2 === 0)
    return { x: keep.map((i) => rows[i]), y: keep.map((i) => (y[i] === 1 ? 1 : -1)) }
  }, [])

  const kernel = useMemo(() => rbfKernel({ lengthScale: lengthscale }), [lengthscale])
  // The field's kernel rows k(x_grid, x_t), [4900, n]: f on the grid is one product with α ∘ y per step.
  const fieldKernel = useMemo(() => crossGram(kernel, FIELD_POINTS, data.x), [kernel, data])

  const run = useMemo(() => {
    const n = data.y.length
    const K = toArray(gram(kernel, data.x)) as number[][]
    const Q = K.map((r, i) => r.map((v, j) => v * data.y[i] * data.y[j]))
    const y = Float64Array.from(data.y)
    const upper = new Float64Array(n).fill(C)
    // Without shrinking the gradient Qα − 1 stays complete, so every state gives its bias and objective.
    const states = Array.from(
      iterate(smoAlgorithm({ Q, p: Array<number>(n).fill(-1), y: data.y, C }, { shrinking: false }), {
        maxSteps: MAX_STEPS,
      }),
      (e) => e.state,
    )
    // A state's violation is measured at the selection that follows it, so the gap at α_t is read from state t + 1;
    // the last state only confirms convergence and repeats the α before it.
    const last = states[states.length - 1]
    const frames = states.slice(0, last.finished ? -1 : undefined)
    const steps: Frame[] = frames.map((s, t) => {
      const pair: [number, number] = s.pair ? [s.pair[0], s.pair[1]] : [-1, -1]
      const atBound = (i: number) => s.alpha[i] <= 0 || s.alpha[i] >= C
      let dual = 0
      for (let i = 0; i < n; i++) dual += s.alpha[i] - 0.5 * s.alpha[i] * (s.grad[i] + 1)
      return {
        alpha: s.alpha,
        bias: -smoRho(s.alpha, s.grad, y, upper),
        pair,
        clipped: pair[0] >= 0 && (atBound(pair[0]) || atBound(pair[1])),
        dualObjective: dual,
        gap: states[t + 1]?.violation ?? s.violation,
      }
    })
    return { steps, index: steps.map((_, t) => t), gap: steps.map((s) => s.gap) }
  }, [data, C, kernel])

  const pb = usePlayback(run.steps.length, { fps: 60 })
  const k = Math.min(pb.frame, run.steps.length - 1)
  const state = run.steps[k]
  const rows = data.x
  const [pi, pj] = state.pair

  const f = useMemo(() => {
    const coef = Array.from(state.alpha, (a, i) => a * data.y[i])
    const values = toFlat(matmul(fieldKernel, coef)).map((v) => v + state.bias)
    const nx = FIELD_X.length
    return Array.from({ length: FIELD_Y.length }, (_, i) => values.slice(i * nx, (i + 1) * nx))
  }, [state, data, fieldKernel])

  const sv = useMemo(() => {
    const idx = Array.from(state.alpha).flatMap((a, i) => (a > 1e-9 ? [i] : []))
    return { n: idx.length, x: idx.map((i) => rows[i][0]), y: idx.map((i) => rows[i][1]) }
  }, [state, rows])

  const buildField = useCallback(
    (fig: Figure) => {
      const of = (s: number) => rows.filter((_, i) => data.y[i] === s)
      const [neg, pos] = [of(-1), of(1)]
      return cartesian(
        [
          heatmap(f, {
            x: FIELD_X,
            y: FIELD_Y,
            ramp: [...palette.diverging.negative, palette.diverging.midpoint[mode], ...palette.diverging.positive],
            range: [-2, 2],
            centre: 0,
            label: 'f(x)',
          }),
          contours(f, { x: FIELD_X, y: FIELD_Y, levels: [0], colour: t.fg, labels: false }),
          // An ink disc under each support vector's marker, which reads as a ring.
          points([{ name: 'α > 0', x: sv.x, y: sv.y, colour: t.fg, size: 13 }]),
          points([
            { name: 'y = −1', x: neg.map((p) => p[0]), y: neg.map((p) => p[1]), colour: t.tab0 },
            { name: 'y = +1', x: pos.map((p) => p[0]), y: pos.map((p) => p[1]), colour: t.tab1, symbol: 'rect' },
          ]),
          ...(pi >= 0
            ? [
                lines([
                  {
                    name: 'working pair',
                    x: [rows[pi][0], rows[pj][0]],
                    y: [rows[pi][1], rows[pj][1]],
                    colour: t.fg,
                    width: 2,
                    markers: true,
                  },
                ]),
              ]
            : []),
        ],
        {
          figure: fig,
          aspect: 'equal',
          x: { label: 'x₀', limits: [-1.6, 2.6] },
          y: { label: 'x₁', limits: [-1.1, 1.6] },
        },
      )
    },
    [f, rows, data, sv, pi, pj, mode, t],
  )

  // Fixed for a run, so the axes do not move while it plays.
  const gapLimits = useMemo(() => {
    const finite = run.gap.filter(Number.isFinite)
    return {
      x: [0, Math.max(run.steps.length - 1, 1)] as [number, number],
      y: [Math.min(0, ...finite), Math.max(...finite, 1e-3)] as [number, number],
    }
  }, [run])
  const buildGap = useCallback(
    (fig: Figure) =>
      cartesian(
        [
          lines([{ name: 'KKT gap', x: run.index, y: run.gap, colour: t.tab0 }]),
          points([{ name: 'now', x: [run.index[k]], y: [run.gap[k]], colour: t.fg, symbol: 'diamond', size: 12 }]),
        ],
        {
          figure: fig,
          legend: false,
          x: { label: 'step', limits: gapLimits.x },
          y: { label: 'KKT gap m(α) − M(α)', limits: gapLimits.y },
        },
      ),
    [run, k, gapLimits, t],
  )

  return (
    <FigureFrame
      width="fill"
      height="auto"
      title="Sequential Minimal Optimisation (SMO) step by step"
      purpose="SMO optimizes the SVM dual by selecting a violating pair of multipliers at each step and solving the 2D subproblem analytically along yᵢαᵢ + yⱼαⱼ = const."
      playback={pb}
      controls={
        <div className="flex w-full flex-col gap-3">
          <ControlPanel title="Model Parameters" columns={2}>
            <NumberField label="penalty C" value={C} onChange={(v) => set({ C: v })} min={0.05} max={10} log />
            <NumberField
              label="RBF length-scale ℓ"
              value={lengthscale}
              onChange={(v) => set({ lengthscale: v })}
              min={0.2}
              max={2}
              step={0.1}
            />
          </ControlPanel>
          <ControlPanel title="Optimization Playback">
            <div className="w-full" aria-label="SMO step">
              <Player controller={pb} stamp={(v) => `${v} of ${run.steps.length - 1}`} />
            </div>
          </ControlPanel>
        </div>
      }
      caption="Step through the run: the line highlights the working pair (xᵢ, xⱼ) updated at this step; ringed points have αᵢ > 0 (support vectors). The heatmap shows the continuous decision field f(x) with the solid black curve as the decision boundary f(x) = 0. Below, the KKT optimality gap m(α) − M(α) contracts steadily until it meets the tolerance 10⁻³, where optimization terminates."
    >
      <div className="flex flex-col gap-2">
        <ResponsiveChart aspect={1.6} build={buildField} />
        <ResponsiveChart aspect={3.2} narrowAspect={2.2} build={buildGap} />
        <ReadoutGroups
          groups={[
            {
              title: 'This Step',
              items: [
                { label: 'step', value: `${k} of ${run.steps.length - 1}` },
                { label: 'working pair', value: pi < 0 ? '—' : `(${pi}, ${pj})` },
                { label: 'clipped at bound', value: pi < 0 ? '—' : state.clipped ? 'yes' : 'no' },
              ],
            },
            {
              title: 'Convergence',
              items: [
                { label: 'dual objective', value: formatNumber(state.dualObjective) },
                { label: 'KKT gap', value: formatNumber(state.gap) },
                { label: 'support vectors (α > 0)', value: sv.n },
                { label: 'bias b', value: formatNumber(state.bias) },
              ],
            },
          ]}
        />
      </div>
    </FigureFrame>
  )
}
