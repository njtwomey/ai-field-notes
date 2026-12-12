import { useCallback, useMemo, useState } from 'react'
import { cartesian, lines, points, type Curve, type Layer } from 'omai-render/charts'
import type { Figure } from 'omai-render/figure'
import {
  chain,
  DraggableLine,
  DraggablePoints,
  FigureFrame,
  inBox,
  NumberField,
  onGrid,
  Player,
  ResponsiveChart,
  useJob,
  useParams,
  useTokens,
  useSettled,
} from 'omai-render/react'
import { formatNumber } from 'omai-render/theme'
import { contentStage } from '@/workers/stage'
import { useKeptPlayback } from '../_shared/figure'
import { frameSteps, MASSES, pathSteps, START } from './pythagorean'
import type { TimedRun } from './pythagorean.stage'

/** Frame spacing in time units: 80 time units play in about 27 s at 60 frames per second. */
const DT = 0.05
const SIZES = [9, 11, 13]

const fmtE = (v: number) => (v > 0 ? v.toExponential(1) : '0')

/** The latest finished run, held while a new one computes. */
function useLastResult<R>(result: R | undefined): R | undefined {
  const [held, setHeld] = useState<R | undefined>(result)
  if (result !== undefined && result !== held) setHeld(result)
  return result ?? held
}

export function PythagoreanProblem() {
  const tk = useTokens()
  const { values, set } = useParams({
    tEnd: 80,
    rtol: 1e-11,
    delta: 1e-6,
    softening: 0,
    x3: START[0] as number,
    y3: START[1] as number,
    x4: START[2] as number,
    y4: START[3] as number,
    x5: START[4] as number,
    y5: START[5] as number,
  })
  const { tEnd, rtol, delta, softening, x3, y3, x4, y4, x5, y5 } = values
  const massColour = [tk.tab0, tk.tab1, tk.tab2]

  // The run (Dormand–Prince on both copies, about 0.7 s at the defaults) goes to the stage worker once the settings
  // have rested for 200 ms; the last run stays drawn, faded, while a new one computes.
  const input = useMemo(
    () => ({ tEnd, rtol, delta, softening, start: [x3, y3, x4, y4, x5, y5] }),
    [tEnd, rtol, delta, softening, x3, y3, x4, y4, x5, y5],
  )
  const settled = useSettled(input)
  const stages = useMemo(
    () => [
      contentStage<undefined, TimedRun>({
        name: 'integrating',
        module: 'three-body-problem/pythagorean',
        fn: 'pythagorean',
        input: () => settled,
      }),
    ],
    [settled],
  )
  const job = useJob<TimedRun>({ stages, inputs: [settled] })
  const timed = useLastResult(job.phase === 'done' ? job.result : undefined)
  const run = timed?.run
  const stale = job.phase === 'running' || settled !== input
  const opacity = stale ? 0.4 : 1

  const view = useMemo(() => {
    if (!run)
      return {
        frames: [0],
        pathA: [] as number[],
        pathB: [] as number[],
        ft: [] as number[],
        fsep: [] as number[],
        ferr: [] as number[],
      }
    const frames = frameSteps(run.time, DT)
    const pathA = pathSteps(run.qa, 0.03)
    const pathB = pathSteps(run.qb, 0.05)
    // One point per frame for the log panel: separation at the frame's step, worst energy error since the last frame.
    const ft: number[] = []
    const fsep: number[] = []
    const ferr: number[] = []
    let from = 0
    frames.forEach((i, k) => {
      let worst = 0
      for (let j = from; j <= i; j++) worst = Math.max(worst, run.energyError[j])
      from = i + 1
      ft.push(k * DT)
      fsep.push(run.separation[i])
      ferr.push(worst)
    })
    return { frames, pathA, pathB, ft, fsep, ferr }
  }, [run])

  const playback = useKeptPlayback(view.frames.length)
  const frame = Math.min(playback.frame, view.frames.length - 1)
  const { seek } = playback
  const step = view.frames[frame]
  const now = frame * DT

  const trail = (path: number[], q: number[][], b: number) => {
    const xs: number[] = []
    const ys: number[] = []
    for (const i of path) {
      if (i > step) break
      xs.push(q[i][2 * b])
      ys.push(q[i][2 * b + 1])
    }
    xs.push(q[step][2 * b])
    ys.push(q[step][2 * b + 1])
    return { x: xs, y: ys }
  }

  let closest = Infinity
  let closestAt = 0
  let worstE = 0
  if (run) {
    for (let j = 0; j <= step; j++) {
      if (run.closest[j] < closest) {
        closest = run.closest[j]
        closestAt = run.time[j]
      }
      worstE = Math.max(worstE, run.energyError[j])
    }
  }

  // The log panel cannot show zeros: the energy error is exactly 0 at t = 0.
  const errShown = view.ft.flatMap((t, k) => (view.ferr[k] > 0 ? [[t, view.ferr[k]]] : []))
  const sepShown = view.ft.flatMap((t, k) => (view.fsep[k] > 0 ? [[t, view.fsep[k]]] : []))

  const buildBodies = useCallback(
    (fig: Figure) => {
      const layers: Layer[] = []
      if (run) {
        const curves: Curve[] = []
        MASSES.forEach((m, b) => {
          const a = trail(view.pathA, run.qa, b)
          curves.push({ name: `mass ${m}`, x: a.x, y: a.y, colour: massColour[b], width: 1, opacity })
        })
        MASSES.forEach((m, b) => {
          const t = trail(view.pathB, run.qb, b)
          curves.push({
            name: `mass ${m}, copy B`,
            x: t.x,
            y: t.y,
            colour: massColour[b],
            width: 1,
            dash: 'dashed',
            opacity,
          })
        })
        layers.push(
          lines(curves),
          points(
            MASSES.map((m, b) => ({
              name: `mass ${m}`,
              x: [run.qa[step][2 * b]],
              y: [run.qa[step][2 * b + 1]],
              colour: massColour[b],
              size: SIZES[b],
              opacity,
            })),
          ),
        )
      }
      return cartesian(layers, {
        figure: fig,
        aspect: 'equal',
        x: { label: 'x', limits: [-5, 5] },
        y: { label: 'y', limits: [-5, 5] },
      })
    },
    [run, view, step, opacity, tk],
  )
  const buildLog = useCallback(
    (fig: Figure) =>
      cartesian(
        [
          lines([
            {
              name: 'distance between copies',
              x: sepShown.map((p) => p[0]),
              y: sepShown.map((p) => p[1]),
              colour: tk.fg,
              opacity,
            },
            {
              name: 'energy error of copy A',
              x: errShown.map((p) => p[0]),
              y: errShown.map((p) => p[1]),
              colour: tk.muted,
              dash: 'dashed',
              opacity,
            },
          ]),
        ],
        {
          figure: fig,
          x: { label: 'time t', limits: [0, tEnd] },
          y: { label: 'size (log scale)', scale: 'log', limits: [1e-14, 1e2] },
        },
      ),
    [sepShown, errShown, tEnd, opacity, tk],
  )

  const starts = [
    [x3, y3],
    [x4, y4],
    [x5, y5],
  ] as const

  return (
    <FigureFrame
      title="Burrau's Pythagorean problem and two copies 10⁻⁶ apart"
      width="fill"
      height="auto"
      playback={playback}
      caption={`Masses 3, 4 and 5 start at rest on a 3-4-5 triangle (G = 1). Solid lines are copy A; dashed lines are copy B, identical except that mass 3 starts δ further along x. Both are integrated as one system by the Dormand–Prince 5(4) method, so they share every step. Right, on a log scale: the distance between the copies (ink) and the relative energy error of copy A (grey). The distance jumps at each close encounter and reaches the size of the system near t = 57; the energy error stays near the tolerance. At step 0, drag a body to change its start. Drag the time line on the right to scrub. Zoom out on the left to follow the ejection.${run?.failure ? ` The run ${run.failure}.` : ''}`}
      controls={
        <div className="flex w-full flex-col gap-3">
          <div className="flex flex-wrap items-end gap-3">
            <NumberField
              label="end time t"
              value={tEnd}
              onChange={(v) => set({ tEnd: v })}
              min={1}
              max={150}
              ladder={[20, 80, 120]}
              slider={false}
            />
            <NumberField
              label="relative tolerance"
              value={rtol}
              onChange={(v) => set({ rtol: v })}
              min={1e-14}
              max={1e-4}
              log
              ladder={[1e-6, 1e-8, 1e-10, 1e-11, 1e-12]}
              slider={false}
            />
            <NumberField
              label="offset δ of copy B"
              value={delta}
              onChange={(v) => set({ delta: v })}
              min={1e-15}
              max={0.1}
              log
              ladder={[1e-9, 1e-6, 1e-3]}
              slider={false}
            />
            <NumberField
              label="softening length ε"
              value={softening}
              onChange={(v) => set({ softening: v })}
              min={0}
              max={0.5}
              ladder={[0, 0.01, 0.1]}
              slider={false}
            />
          </div>
          <div className="flex flex-col gap-1">
            <span className="text-xs text-muted-foreground">time</span>
            <Player
              controller={playback}
              stamp={(k) => (run ? `t = ${(k * DT).toFixed(2)}` : `computing… ${Math.round(100 * job.progress)}%`)}
            />
          </div>
        </div>
      }
      readouts={[
        { label: 'time t', value: now.toFixed(2) },
        { label: 'energy error |E/E₀ − 1| now', value: run ? fmtE(run.energyError[step]) : '—' },
        { label: 'largest energy error so far', value: run ? fmtE(worstE) : '—' },
        { label: 'distance between copies', value: run ? fmtE(run.separation[step]) : '—' },
        {
          label: 'closest approach so far',
          value: run ? `${closest.toExponential(2)} at t = ${closestAt.toFixed(3)}` : '—',
        },
        {
          label: 'accepted steps (both copies)',
          value: run && timed ? `${run.time.length} in ${formatNumber(timed.ms / 1000)} s` : '—',
        },
      ]}
    >
      <div className="grid grid-cols-1 gap-4 md:grid-cols-[3fr_2fr]">
        <ResponsiveChart
          className="min-w-0"
          aspect={1.33}
          narrowAspect={1}
          build={buildBodies}
          overlay={
            frame === 0 ? (
              <DraggablePoints
                points={starts}
                constrain={chain(onGrid(0.01), inBox([-4, 4], [-4, 4]))}
                onChange={(pts) => {
                  const [a, b, c] = pts
                  if (!a || !b || !c) return
                  set({ x3: a[0], y3: a[1], x4: b[0], y4: b[1], x5: c[0], y5: c[1] })
                }}
                colour={(i) => massColour[i] ?? tk.fg}
                labels={MASSES.map((m) => `start of mass ${m}`)}
              />
            ) : undefined
          }
        />
        <ResponsiveChart
          className="min-w-0"
          aspect={1.4}
          narrowAspect={0.62}
          narrowBelow={400}
          build={buildLog}
          overlay={
            <DraggableLine
              axis="x"
              value={now}
              onChange={(t) => seek(Math.min(view.frames.length - 1, Math.round(Math.max(0, t) / DT)))}
              min={0}
              max={tEnd}
              label="t"
            />
          }
        />
      </div>
    </FigureFrame>
  )
}
