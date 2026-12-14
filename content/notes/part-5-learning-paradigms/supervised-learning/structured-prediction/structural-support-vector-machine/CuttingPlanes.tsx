import { useCallback, useEffect, useMemo } from 'react'
import { cartesian, heatmap, lines, points, type Curve } from 'omai-render/charts'
import type { Figure } from 'omai-render/figure'
import {
  alongAxis,
  chain,
  DraggablePoints,
  FigureFrame,
  inBox,
  NumberField,
  onGrid,
  Player,
  ResponsiveChart,
  useParams,
  usePlayback,
  useTokens,
  Choice,
} from 'omai-render/react'
import { formatNumber } from 'omai-render/theme'
import palette from '@design/palette.json'
import {
  boundarySegment,
  hamming,
  marginConstraints,
  objectiveAt,
  predict,
  trainTrace,
  type Labels,
  type SvmSolver,
} from '../_shared/structural-svm'

type Preset = 'three' | 'six'
const PRESETS: Record<Preset, { x: number[]; truth: Labels }> = {
  three: { x: [1, -1, 1], truth: [1, 1, 1] },
  six: { x: [0.8, -0.6, 1, 0.4, -1, -0.8], truth: [1, 1, 1, 1, 0, 0] },
}
const PRESET_OPTIONS: { value: Preset; label: string }[] = [
  { value: 'three', label: 'N = 3 (worked example)' },
  { value: 'six', label: 'N = 6' },
]
const SOLVER_OPTIONS: { value: SvmSolver; label: string }[] = [
  { value: 'n-slack', label: 'cutting planes' },
  { value: 'subgradient', label: 'subgradient' },
  { value: 'bcfw', label: 'Frank–Wolfe' },
]

const LO = -1
const HI = 5
const GRID = Array.from({ length: 73 }, (_, i) => LO + ((HI - LO) * i) / 72)
const XMAX = 1.5
const show = (y: readonly number[]) => y.map((v) => v + 1).join(' ')
const sign = (y: number) => (y === 1 ? 1 : -1)

/**
 * A structural SVM with two weights (emission λ₁, transition λ₂) trained on one short sequence by an omai-engine
 * solver. Top: the weight plane, shaded by the objective, with the boundary of every margin constraint and the path of
 * the iterates. Bottom: the sequence, its true labels, the plain Viterbi prediction and the loss-augmented maximiser at
 * the current iterate.
 */
export function CuttingPlanes() {
  const t = useTokens()
  const { values, set } = useParams({
    preset: 'three' as Preset,
    solver: 'n-slack' as SvmSolver,
    C: 10,
    steps: 50,
    x1: 1,
    x2: -1,
    x3: 1,
    x4: 0.4,
    x5: -1,
    x6: -0.8,
  })
  const { preset, solver, C, steps } = values
  const truth = PRESETS[preset].truth
  const n = truth.length
  const x = useMemo(
    () => [values.x1, values.x2, values.x3, values.x4, values.x5, values.x6].slice(0, n),
    [values.x1, values.x2, values.x3, values.x4, values.x5, values.x6, n],
  )

  const cons = useMemo(() => marginConstraints(x, truth), [x, truth])
  const trace = useMemo(() => trainTrace(x, truth, C, solver, steps), [x, truth, C, solver, steps])
  const surface = useMemo(
    () =>
      heatmap(
        GRID.map((w2) => GRID.map((w1) => Math.log10(objectiveAt(cons, C, [w1, w2])))),
        { x: GRID, y: GRID, smooth: 'cells', ramp: palette.sequential, label: 'log₁₀ objective' },
      ),
    [cons, C],
  )

  const playback = usePlayback(trace.length, { fps: 60 })
  const { pause, seek } = playback
  useEffect(() => {
    pause()
    seek(0)
  }, [trace, pause, seek])
  const k = Math.min(playback.frame, trace.length - 1)
  const now = trace[k]
  const prediction = useMemo(() => predict(x, now.w), [x, now])

  // The constraints loss-augmented inference has returned at the iterates before this one: for cutting planes, the
  // working set.
  const used = useMemo(() => {
    const keys = new Set<number>()
    for (const s of trace.slice(0, k)) {
      if (s.violation <= 1e-6) continue
      const at = cons.findIndex((c) => c.labellings.some((y) => hamming(y, s.violator) === 0))
      if (at >= 0) keys.add(at)
    }
    return keys
  }, [trace, k, cons])

  const buildPlane = useCallback(
    (fig: Figure) => {
      const bounds: Curve[] = []
      cons.forEach((c, i) => {
        const seg = boundarySegment(c, LO, HI)
        if (!seg) return
        const on = used.has(i)
        bounds.push({
          name: on ? `constraint ${show(c.labellings[0])} (used)` : `constraint ${show(c.labellings[0])}`,
          x: [seg[0][0], seg[1][0]],
          y: [seg[0][1], seg[1][1]],
          colour: on ? t.tab1 : t.muted,
          width: on ? 2.5 : 1,
          dash: on ? undefined : 'dashed',
        })
      })
      const path = trace.slice(0, k + 1)
      return cartesian(
        [
          surface,
          lines([
            ...bounds,
            {
              name: 'iterates',
              x: path.map((s) => s.w[0]),
              y: path.map((s) => s.w[1]),
              colour: t.tab0,
              width: 2,
              markers: true,
            },
          ]),
          points([
            { name: 'current weights', x: [now.w[0]], y: [now.w[1]], colour: t.fg, symbol: 'diamond', size: 14 },
          ]),
        ],
        {
          figure: fig,
          aspect: 'equal',
          x: { label: 'emission weight $\\lambda_1$', limits: [LO, HI] },
          y: { label: 'transition weight $\\lambda_2$', limits: [LO, HI] },
        },
      )
    },
    [cons, used, trace, k, now, surface, t],
  )

  const positions = useMemo(() => x.map((_, i) => i + 1), [x])
  const buildSequence = useCallback(
    (fig: Figure) =>
      cartesian(
        [
          lines([
            { name: 'zero', x: [0.5, n + 0.5], y: [0, 0], colour: t.muted, width: 1 },
            {
              name: 'prediction (Viterbi)',
              x: positions,
              y: prediction.map(sign),
              colour: t.tab0,
              width: 2,
              markers: true,
            },
            ...(now.violation > 1e-6
              ? [
                  {
                    name: 'most violated labelling',
                    x: positions,
                    y: now.violator.map(sign),
                    colour: t.tab1,
                    width: 2,
                    dash: 'dashed' as const,
                    markers: true,
                  },
                ]
              : []),
          ]),
          points([
            { name: 'true label', x: positions, y: truth.map(sign), colour: t.fg, symbol: 'diamond', size: 12 },
            { name: 'observation $x_n$', x: positions, y: x, colour: t.tab2, size: 8 },
          ]),
        ],
        {
          figure: fig,
          x: { label: 'position $n$', limits: [0.5, n + 0.5], ticks: { interval: 1 } },
          y: { label: '$x_n$, and label sign (+1 = label 2)', limits: [-XMAX - 0.2, XMAX + 0.2] },
        },
      ),
    [positions, prediction, now, truth, x, n, t],
  )

  const handles = useMemo(() => x.map((v, i) => [i + 1, v] as [number, number]), [x])
  const keepOn = useCallback(
    (i: number) => chain(onGrid(0.1), inBox([0.5, n + 0.5], [-XMAX, XMAX]), alongAxis('y', i + 1)),
    [n],
  )
  const isCutting = solver === 'n-slack'

  return (
    <FigureFrame
      width="fill"
      height="auto"
      playback={playback}
      title="Training a structural SVM on one sequence"
      caption="Top: the weight plane of a two-weight chain model, shaded by the objective $\frac{1}{2}\lVert\lambda\rVert^2 + C\,\mathrm{hinge}$. Each line is the boundary $\lambda^\top \delta\Phi = \Delta$ of one margin constraint, one per group of wrong labellings; the hard-margin solution is the point nearest the origin on the side of every line. The blue path is the engine solver's iterates and the ink diamond the current one. Constraints drawn heavy in orange are those loss-augmented Viterbi has returned so far, and the rest are dashed grey: for cutting planes, the working set, which reaches the optimum with two of the five constraints in the worked example. Bottom: drag the observations $x_n$ (green) up or down. Ink diamonds are the true labels, the solid blue line the Viterbi prediction at the current weights and the dashed orange line the most violated labelling, the next cutting plane. Lower $C$ to see the solution give up on the noisy middle observation."
      controls={
        <>
          <Player controller={playback} stamp={(f) => `${isCutting ? 'round' : 'epoch'} ${f}`} />
          <Choice
            label="sequence"
            value={preset}
            options={PRESET_OPTIONS}
            onChange={(v) => {
              const p = PRESETS[v].x
              set({
                preset: v,
                x1: p[0],
                x2: p[1],
                x3: p[2],
                ...(p.length > 3 ? { x4: p[3], x5: p[4], x6: p[5] } : {}),
              })
            }}
          />
          <Choice label="solver" value={solver} options={SOLVER_OPTIONS} onChange={(v) => set({ solver: v })} />
          <NumberField
            label="$C$"
            value={C}
            onChange={(v) => set({ C: v })}
            min={0.05}
            max={100}
            step={0.05}
            ladder={[0.5, 1, 10]}
          />
          <NumberField
            label="steps (rounds or epochs)"
            value={steps}
            onChange={(v) => set({ steps: v })}
            min={1}
            max={500}
            step={1}
            integer
            ladder={[10, 50, 200]}
          />
        </>
      }
      readouts={[
        { label: 'λ = (λ₁, λ₂)', value: `(${formatNumber(now.w[0])}, ${formatNumber(now.w[1])})` },
        { label: 'objective', value: formatNumber(now.objective) },
        { label: 'hinge ξ', value: formatNumber(now.hinge) },
        {
          label: 'most violated',
          value: now.violation > 1e-6 ? `${show(now.violator)} (by ${formatNumber(now.violation)})` : 'none',
        },
        { label: 'prediction', value: `${show(prediction)} (${hamming(truth, prediction)} wrong)` },
        ...(isCutting ? [{ label: 'working set', value: String(now.constraints) }] : []),
      ]}
    >
      <div className="mx-auto w-full max-w-md">
        <ResponsiveChart square build={buildPlane} />
      </div>
      <ResponsiveChart
        aspect={720 / 220}
        narrowAspect={1.6}
        build={buildSequence}
        overlay={
          <DraggablePoints
            points={handles}
            onChange={(ps) => {
              const v = ps.map((p) => Number(p[1].toFixed(2)))
              set({ x1: v[0], x2: v[1], x3: v[2], ...(v.length > 3 ? { x4: v[3], x5: v[4], x6: v[5] } : {}) })
            }}
            constrainEach={keepOn}
            colour={t.tab2}
            labels={x.map((_, i) => `observation x${i + 1}`)}
          />
        }
      />
    </FigureFrame>
  )
}
