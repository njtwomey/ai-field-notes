import { useCallback, useEffect, useMemo, useState } from 'react'
import { cartesian, lines, points } from 'omai-render/charts'
import type { Figure } from 'omai-render/figure'
import {
  DraggableLine,
  FigureFrame,
  NumberField,
  Player,
  ResponsiveChart,
  useJob,
  useParams,
  usePlayback,
  useTokens,
  Select,
} from 'omai-render/react'
import { formatNumber } from 'omai-render/theme'
import { foldIn, keyFromPath } from 'omai-engine/random'
import { contentStage } from '@/workers/stage'
import {
  adaptationPath,
  fromPlain,
  initialParams,
  METHOD_LABELS,
  type Method,
  taskPoints,
  X_GRID,
} from '../_shared/sine-meta'

const MAX_STEPS = 10
const STEPS = Array.from({ length: MAX_STEPS + 1 }, (_, i) => i)
/** Player frames per gradient step: the curves morph smoothly from one step's snapshot to the next. */
const SUB = 12

/** The snapshot at the fractional step `pos`, interpolated linearly between the two steps around it. */
function curveAt(curves: readonly (readonly number[])[], pos: number): readonly number[] {
  const lo = Math.min(Math.floor(pos), curves.length - 1)
  const hi = Math.min(lo + 1, curves.length - 1)
  const w = pos - lo
  const a = curves[lo] ?? []
  const b = curves[hi] ?? a
  return w === 0 ? a : a.map((v, j) => v + w * ((b[j] ?? v) - v))
}
type Inits = { meta: unknown; pretrained: unknown }
const META_METHODS: { value: Method; label: string }[] = (['maml', 'fomaml', 'reptile'] as const).map((m) => ({
  value: m,
  label: METHOD_LABELS[m],
}))

/** The last defined value, kept on screen while the next one is computed. */
function useLast<R>(value: R | undefined): R | undefined {
  const [held, setHeld] = useState(value)
  useEffect(() => {
    if (value !== undefined) setHeld(value)
  }, [value])
  return value ?? held
}

/**
 * Sine-wave regression (Finn et al., 2017): a new task is fitted by the same gradient steps from a meta-learned, a
 * pretrained and a random initialisation. Meta-training runs in the stage worker (sine-meta.stage.ts); adaptation is
 * cheap and runs on the page.
 */
export function MetaSine() {
  const t = useTokens()
  const { values, set } = useParams({
    method: 'maml' as Method,
    iterations: 1000,
    amplitude: 3,
    phase: 1,
    k: 10,
    draw: 0,
  })
  const { method, iterations, amplitude, phase, k, draw } = values

  const stages = useMemo(
    () => [
      contentStage<undefined, Inits>({
        name: 'meta-training',
        module: 'multi-task-and-meta-learning/_shared/sine-meta',
        fn: 'trainInitialisations',
        input: () => ({ method, iterations, seed: 1 }),
      }),
    ],
    [method, iterations],
  )
  const job = useJob<Inits>({ stages, inputs: [stages] })
  const inits = useLast(job.phase === 'done' ? job.result : undefined)

  const task = useMemo(() => ({ amplitude, phase }), [amplitude, phase])
  const support = useMemo(() => {
    // A fresh draw of x positions for the chosen task (engine `curve` with no noise).
    return taskPoints(task, foldIn(keyFromPath(100, draw), k), k)
  }, [task, draw, k])

  // Adapt each initialisation for MAX_STEPS steps once; the player only chooses which snapshot to show.
  const paths = useMemo(() => {
    const starts = [
      inits ? fromPlain(inits.meta) : undefined,
      inits ? fromPlain(inits.pretrained) : undefined,
      initialParams(7),
    ]
    return starts.map((p) => (p ? adaptationPath(p, task, support, MAX_STEPS) : undefined))
  }, [inits, task, support])

  const playback = usePlayback(MAX_STEPS * SUB + 1, { fps: 60 })
  const { pause, seek } = playback
  useEffect(() => {
    pause()
    seek(0)
  }, [task, support, method, iterations, pause, seek])
  const pos = playback.frame / SUB
  const s = Math.round(pos)

  const names = [`meta-learned (${METHOD_LABELS[method]})`, 'pretrained on pooled tasks', 'random initialisation']
  const colours = [t.tab0, t.tab1, t.tab2]
  const truthCurve = X_GRID.map((x) => amplitude * Math.sin(x - phase))

  const buildFit = useCallback(
    (fig: Figure) =>
      cartesian(
        [
          lines([
            { name: 'task', x: X_GRID, y: truthCurve, colour: t.fg, width: 2 },
            ...paths.map((p, i) => ({
              name: names[i] ?? '',
              x: p ? X_GRID : [],
              y: p ? curveAt(p.curves, pos) : [],
              colour: colours[i] ?? t.fg,
              width: 2,
            })),
          ]),
          points([
            { name: `${k} support points`, x: support.x, y: support.y, colour: t.fg, symbol: 'diamond', size: 10 },
          ]),
        ],
        { figure: fig, x: { label: '$x$', limits: [-5, 5] }, y: { label: '$y$', limits: [-6, 6] } },
      ),
    // eslint-disable-next-line react-hooks/exhaustive-deps
    [paths, pos, truthCurve, support, k, t, method],
  )

  const top = Math.max(1, ...paths.flatMap((p) => p?.mse ?? []))
  const buildLoss = useCallback(
    (fig: Figure) =>
      cartesian(
        [
          lines(
            paths.map((p, i) => ({
              name: names[i] ?? '',
              x: p ? STEPS : [],
              y: p ? p.mse : [],
              colour: colours[i] ?? t.fg,
              width: 2,
            })),
          ),
        ],
        {
          figure: fig,
          x: { label: 'gradient steps', limits: [0, MAX_STEPS] },
          y: { label: 'mean squared error', limits: [0, top * 1.05] },
        },
      ),
    // eslint-disable-next-line react-hooks/exhaustive-deps
    [paths, top, t, method],
  )

  return (
    <FigureFrame
      width="fill"
      height="auto"
      title="Adapting to a new sine wave from three initialisations"
      playback={playback}
      caption="A network with two hidden layers of 40 ReLU units is adapted to a new task by the same gradient steps (learning rate 0.01) on its $K$ support points (ink diamonds), from three starting points: meta-learned (blue), pretrained (orange) and random (green); the task's sine wave is ink. The meta-learned one was trained on a stream of random sine tasks (amplitude 0.1 to 5, phase 0 to $\pi$) by the chosen method; the pretrained one by Adam on the pooled points of the same tasks, which learns their average, close to the zero function. Training runs in the background when the method or its length changes. Play to watch the three fits move towards the task over ten gradient steps (the curves are interpolated between steps), or drag the line on the loss chart to a step."
      controls={
        <>
          <Select
            label="meta-learning method"
            value={method}
            options={META_METHODS}
            onChange={(v) => set({ method: v as Method })}
          />
          <NumberField
            label="meta-training iterations"
            value={iterations}
            onChange={(v) => set({ iterations: v })}
            min={100}
            max={5000}
            step={100}
            integer
            ladder={[500, 1000, 2000]}
          />
          <NumberField
            label="task amplitude $A$"
            value={amplitude}
            onChange={(v) => set({ amplitude: v })}
            min={0.1}
            max={5}
            step={0.1}
          />
          <NumberField
            label="task phase $\varphi$"
            value={phase}
            onChange={(v) => set({ phase: v })}
            min={0}
            max={3.1}
            step={0.05}
          />
          <NumberField
            label="support points $K$"
            value={k}
            onChange={(v) => set({ k: v })}
            min={2}
            max={20}
            step={1}
            integer
          />
          <NumberField
            label="seed"
            value={draw}
            onChange={(v) => set({ draw: v })}
            min={0}
            step={1}
            integer
            slider={false}
          />
          <div className="w-full">
            <Player controller={playback} stamp={(f) => `step ${(f / SUB).toFixed(1)}`} />
          </div>
        </>
      }
      readouts={[
        ...paths.map((p, i) => ({
          label: `MSE, ${names[i] ?? ''}`,
          value: p ? formatNumber(p.mse[s] ?? NaN) : job.phase === 'running' ? 'training…' : '—',
        })),
      ]}
    >
      <div className="grid grid-cols-1 gap-4 md:grid-cols-2">
        <ResponsiveChart className="min-w-0" aspect={360 / 300} narrowAspect={1.2} build={buildFit} />
        <ResponsiveChart
          className="min-w-0"
          aspect={360 / 300}
          narrowAspect={1.2}
          build={buildLoss}
          overlay={
            <DraggableLine
              colour={t.tab3}
              axis="x"
              value={pos}
              onChange={(v) => seek(Math.round(Math.min(MAX_STEPS, Math.max(0, v))) * SUB)}
              min={0}
              max={MAX_STEPS}
              step={1}
              label="step"
            />
          }
        />
      </div>
    </FigureFrame>
  )
}
