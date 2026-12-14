import { useCallback, useMemo } from 'react'
import palette from '@design/palette.json'
import { cartesian, heatmap, lines, points } from 'omai-render/charts'
import type { Figure } from 'omai-render/figure'
import {
  DraggableLine,
  DraggablePoints,
  FigureFrame,
  inBox,
  NumberField,
  Player,
  ResponsiveChart,
  useParams,
  useTokens,
  Choice,
} from 'omai-render/react'
import { formatNumber } from 'omai-render/theme'
import { linspace, toFlat } from 'omai-engine/tensor'
import { pathTo, useTracePlayback } from '@/components/widgets/trace-playback'
import { CLIFF, cliffLoss, descend, type ClipMode, type Vec } from '../_shared/cliff'

const X_RANGE: Vec = [-3, 11]
const Y_RANGE: Vec = [-3, 7]
/** The start can be dragged over the plateau left of the cliff and the well. */
const START_BOX: [Vec, Vec] = [
  [-2.8, 2.8],
  [-2.8, 2.8],
]
/** Gradient sizes below this are drawn at the floor of the log axis. */
const FLOOR = 1e-4
const snap = (v: number) => Math.round(v * 20) / 20

const MODES: { value: ClipMode; label: string }[] = [
  { value: 'norm', label: 'clip the norm' },
  { value: 'value', label: 'clip each entry' },
]

/** Gradient descent on a loss with a cliff, with and without clipping. */
export function CliffClipping() {
  const t = useTokens()
  const { values, set } = useParams({
    start: [-2, 0] as Vec,
    lr: 1,
    threshold: 1,
    mode: 'norm' as ClipMode,
    steps: 150,
  })
  const { start, lr, threshold, mode, steps } = values

  const field = useMemo(() => {
    const x = toFlat(linspace(X_RANGE[0], X_RANGE[1], 141))
    const y = toFlat(linspace(Y_RANGE[0], Y_RANGE[1], 101))
    const z = y.map((yv) => x.map((xv) => cliffLoss([xv, yv]).loss))
    return heatmap(z, { x, y, ramp: palette.sequential, range: [0, 3], label: 'loss $L$' })
  }, [])

  const plain = useMemo(() => descend(start, lr, steps, mode, Infinity), [start, lr, steps, mode])
  const clipped = useMemo(() => descend(start, lr, steps, mode, threshold), [start, lr, steps, mode, threshold])

  // The size the rule compares with the threshold: the norm, or the largest entry.
  const sizeOf = useCallback(
    (path: Vec[]) =>
      path.slice(0, -1).map((p) => {
        const g = cliffLoss(p).grad
        const size = mode === 'norm' ? Math.hypot(g[0], g[1]) : Math.max(Math.abs(g[0]), Math.abs(g[1]))
        return Math.max(size, FLOOR)
      }),
    [mode],
  )
  const plainSizes = useMemo(() => sizeOf(plain.path), [plain, sizeOf])
  const clippedSizes = useMemo(() => sizeOf(clipped.path), [clipped, sizeOf])

  // Play both runs step by step; a new start, rule, step size, threshold or length returns to step 0.
  const runs = useMemo(() => [plain, clipped], [plain, clipped])
  const { playback, index: k, frac, sampleAt } = useTracePlayback(steps + 1, runs)
  const coords = useMemo(() => runs.map((r) => ({ x: r.path.map((p) => p[0]), y: r.path.map((p) => p[1]) })), [runs])

  const buildPaths = useCallback(
    (fig: Figure) =>
      cartesian(
        [
          field,
          lines([
            ...coords.map((c, i) => ({ x: c.x, y: c.y, colour: i === 0 ? t.tab0 : t.tab1, width: 1, opacity: 0.3 })),
            {
              name: 'no clipping',
              x: pathTo(coords[0].x, k, frac),
              y: pathTo(coords[0].y, k, frac),
              colour: t.tab0,
              width: 2,
            },
            {
              name: mode === 'norm' ? 'norm clipped' : 'value clipped',
              x: pathTo(coords[1].x, k, frac),
              y: pathTo(coords[1].y, k, frac),
              colour: t.tab1,
              width: 2,
            },
          ]),
          points(
            coords.map((c, i) => ({
              x: pathTo(c.x, k, frac).slice(-1),
              y: pathTo(c.y, k, frac).slice(-1),
              colour: i === 0 ? t.tab0 : t.tab1,
              size: 8,
            })),
          ),
          points([
            { name: 'minimum', x: [CLIFF.centre[0]], y: [CLIFF.centre[1]], colour: t.fg, symbol: 'diamond', size: 10 },
          ]),
          points([
            {
              x: [start[0]],
              y: [start[1]],
              symbol: 'none',
              labels: ['start'],
              labelOffset: [6, -10],
              labelColour: t.fg,
            },
          ]),
        ],
        {
          figure: fig,
          aspect: 'equal',
          x: { label: '$\\theta_1$', limits: X_RANGE },
          y: { label: '$\\theta_2$', limits: Y_RANGE },
        },
      ),
    [field, coords, k, frac, mode, start, t],
  )

  const buildSizes = useCallback(
    (fig: Figure) =>
      cartesian(
        [
          lines([
            { x: plainSizes.map((_, j) => j), y: plainSizes, colour: t.tab0, width: 1, opacity: 0.3 },
            { x: clippedSizes.map((_, j) => j), y: clippedSizes, colour: t.tab1, width: 1, opacity: 0.3 },
            {
              name: 'no clipping',
              x: plainSizes.slice(0, k + 1).map((_, j) => j),
              y: plainSizes.slice(0, k + 1),
              colour: t.tab0,
            },
            {
              name: 'clipped',
              x: clippedSizes.slice(0, k + 1).map((_, j) => j),
              y: clippedSizes.slice(0, k + 1),
              colour: t.tab1,
            },
          ]),
        ],
        {
          figure: fig,
          x: { label: 'step', limits: [0, steps] },
          y: {
            label: mode === 'norm' ? 'gradient norm $\\lVert g \\rVert$' : 'largest entry $\\max_i |g_i|$',
            scale: 'log',
            limits: [FLOOR, 100],
          },
        },
      ),
    [plainSizes, clippedSizes, k, steps, mode, t],
  )

  const largest = (d: { stepLengths: number[] }) => Math.max(0, ...d.stepLengths)
  const last = (d: { losses: number[] }) => d.losses[d.losses.length - 1] ?? 0

  return (
    <FigureFrame
      width="fill"
      height="auto"
      title="Gradient descent over a cliff"
      caption={`Left: the loss over two parameters, a wide well with its minimum at (3, 0) (diamond) and a cliff of height ${CLIFF.height} along the line $\\theta_1 + ${CLIFF.tilt}\\theta_2 = 0$. Both runs start at the same point; drag it. Without clipping (blue) the step that lands on the cliff face is about 40 times longer than any other and throws the parameters onto the flat plateau far to the upper right, where the gradient vanishes and training stalls. With clipping (orange) the same step is cut to length $\\eta c$ and the run descends the cliff and reaches the minimum. Right: the size of the raw gradient at every step on a log scale, and the threshold $c$; drag the line to change $c$. Clipping each entry changes the direction of the step as well as its length. Play to watch both runs step by step (dots mark the current parameters, over the full paths drawn faint).`}
      controls={
        <>
          <Choice label="rule" value={mode} options={MODES} onChange={(v) => set({ mode: v })} />
          <NumberField
            label="step size $\eta$"
            value={lr}
            onChange={(v) => set({ lr: v })}
            min={0.05}
            max={3}
            log
            ladder={[0.1, 0.3, 1, 2]}
          />
          <NumberField
            label="threshold $c$"
            value={threshold}
            onChange={(v) => set({ threshold: v })}
            min={0.01}
            max={50}
            log
            ladder={[0.1, 0.3, 1, 3, 10]}
          />
          <NumberField
            label="steps"
            value={steps}
            onChange={(v) => set({ steps: v })}
            min={20}
            max={400}
            integer
            ladder={[50, 150, 400]}
          />
          <Player controller={playback} stamp={(f) => `step ${Math.floor(sampleAt(f))}`} />
        </>
      }
      playback={playback}
      readouts={[
        { label: 'no clipping: final loss', value: formatNumber(last(plain)) },
        { label: 'no clipping: longest step', value: formatNumber(largest(plain)) },
        { label: 'clipped: final loss', value: formatNumber(last(clipped)) },
        { label: 'clipped: longest step', value: formatNumber(largest(clipped)) },
        { label: 'steps clipped', value: String(clipped.clipped) },
      ]}
    >
      <div className="grid gap-4 md:grid-cols-2">
        <ResponsiveChart
          className="min-w-0"
          aspect={720 / 560}
          build={buildPaths}
          overlay={
            <DraggablePoints
              points={[start]}
              labels={['start']}
              colour={t.tab2}
              constrain={inBox(START_BOX[0], START_BOX[1])}
              onChange={(pts) => {
                const p = pts[0]
                if (p) set({ start: [snap(p[0]), snap(p[1])] })
              }}
            />
          }
        />
        <ResponsiveChart
          className="min-w-0"
          aspect={720 / 560}
          build={buildSizes}
          overlay={
            <DraggableLine
              axis="y"
              value={threshold}
              onChange={(v) => set({ threshold: Math.min(50, Math.max(0.01, Number(v.toPrecision(2)))) })}
              min={0.01}
              max={50}
              label="$c$"
              colour={t.tab2}
            />
          }
        />
      </div>
    </FigureFrame>
  )
}
