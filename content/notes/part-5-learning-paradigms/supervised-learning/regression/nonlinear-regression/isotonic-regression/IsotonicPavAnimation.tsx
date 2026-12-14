import { useCallback, useEffect, useMemo } from 'react'
import { cartesian, lines, points, type Curve, type PointSet } from 'omai-render/charts'
import type { Figure } from 'omai-render/figure'
import {
  ControlPanel,
  FigureFrame,
  Player,
  ResponsiveChart,
  Toggle,
  useParams,
  usePlayback,
  useTokens,
  Select,
} from 'omai-render/react'
import { formatNumber } from 'omai-render/theme'
import { pavaAlgorithm, pavaMeans } from 'omai-engine/learn'
import { lstsq } from 'omai-engine/numerics/linalg'
import { toFlat } from 'omai-engine/tensor'
import { iterate } from 'omai-engine/trace'

const fmt = (v: number) => formatNumber(v)

/** One recorded PAVA state: the blocks on the stack, their means, the points pushed, the error and the last action. */
type PavStep = {
  event: 'start' | 'add' | 'pool' | 'done'
  starts: number[]
  values: number[]
  next: number
  sse: number
  done: boolean
}

/** Every state of omai's stepped PAVA, copied as it goes (the algorithm updates its state in place). */
function pavaSteps(y: number[], increasing: boolean): PavStep[] {
  const sign = increasing ? 1 : -1
  const alg = pavaAlgorithm(y, { direction: { kind: increasing ? 'increasing' : 'decreasing' } })
  return Array.from(iterate(alg, { maxSteps: 200 }), ({ t, state, status }): PavStep => ({
    event: t === 0 ? 'start' : status !== undefined ? 'done' : state.merged ? 'pool' : 'add',
    starts: [...state.starts],
    values: pavaMeans(state, sign),
    next: state.pushed,
    sse: Math.max(0, state.error),
    done: status !== undefined,
  }))
}

type PresetKey = 'worked-example' | 'noisy-sigmoid' | 'plateaus' | 'dips'

type Dataset = {
  label: string
  x: number[]
  y: number[]
}

const PRESETS: Record<PresetKey, Dataset> = {
  'worked-example': {
    label: 'Worked example: (2, 5, 3, 1, 6, 4)',
    x: [0, 1, 2, 3, 4, 5],
    y: [2, 5, 3, 1, 6, 4],
  },
  'noisy-sigmoid': {
    label: 'Noisy sigmoid with local inversions ($n = 14$)',
    x: [0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13],
    y: [0.8, 1.4, 1.1, 2.8, 2.3, 4.6, 5.2, 4.8, 7.1, 6.9, 8.5, 8.2, 9.4, 9.7],
  },
  plateaus: {
    label: 'Three plateaus with fluctuations ($n = 12$)',
    x: [1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12],
    y: [2.1, 1.8, 2.4, 1.9, 5.2, 4.7, 5.5, 5.0, 8.3, 7.8, 8.6, 8.4],
  },
  dips: {
    label: 'Concave growth with sharp dip ($n = 10$)',
    x: [1, 2, 3, 4, 5, 6, 7, 8, 9, 10],
    y: [1.5, 3.2, 4.1, 4.8, 2.2, 5.7, 6.4, 5.9, 7.5, 8.0],
  },
}

const PRESET_OPTIONS: { value: PresetKey; label: string }[] = (Object.keys(PRESETS) as PresetKey[]).map((k) => ({
  value: k,
  label: PRESETS[k].label,
}))

export function IsotonicPavAnimation() {
  const t = useTokens()
  const { values: state, set } = useParams({
    preset: 'worked-example' as PresetKey,
    increasing: true as boolean,
    showLinear: true as boolean,
    showFinal: true as boolean,
  })

  const presetKey = state.preset
  const { increasing, showLinear, showFinal } = state

  const data = PRESETS[presetKey]
  const n = data.x.length

  // Run the full trace of PAV
  const tr = useMemo(() => {
    const steps = pavaSteps(data.y, increasing)
    return { steps, final: steps[steps.length - 1] }
  }, [data.y, increasing])

  // One player over the trace, opening at step 0 and sent back there when the trace changes.
  const playback = usePlayback(tr.steps.length, { fps: 60 })
  const { pause, seek } = playback
  useEffect(() => {
    pause()
    seek(0)
  }, [tr, pause, seek])
  const currentStep = Math.min(playback.frame, tr.steps.length - 1)
  const step = tr.steps[currentStep]

  // Step data unpacking
  const starts = step.starts
  const values = step.values

  // Ordinary least squares for comparison: omai's lstsq on the design matrix [xᵢ, 1].
  const ols = useMemo(() => {
    const x = data.x
    const [slope, intercept] = toFlat(
      lstsq(
        x.map((xi) => [xi, 1]),
        data.y,
      ),
    )
    const xMin = Math.min(...x)
    const xMax = Math.max(...x)
    return {
      x: [xMin, xMax],
      y: [intercept + slope * xMin, intercept + slope * xMax],
    }
  }, [data])

  // Current step segments for the active blocks
  const blockSegments = useMemo(() => {
    const segs: { x: number[]; y: number[]; block: number }[] = []
    const padding = 0.4
    for (let b = 0; b < starts.length; b++) {
      const iStart = starts[b]
      const iEnd = b + 1 < starts.length ? starts[b + 1] - 1 : step.next - 1
      if (iEnd < iStart) continue

      const x0 = data.x[iStart] - (iStart === 0 ? 0 : padding)
      const x1 = data.x[iEnd] + (iEnd === n - 1 ? 0 : padding)
      const yVal = values[b]

      segs.push({
        x: [x0, x1],
        y: [yVal, yVal],
        block: b,
      })
    }
    return segs
  }, [starts, values, step.next, data.x, n])

  // Full final step function curve
  const finalCurve = useMemo(() => {
    const xs: number[] = []
    const ys: number[] = []
    const finalStarts = tr.final.starts
    const finalValues = tr.final.values

    for (let b = 0; b < finalStarts.length; b++) {
      const iStart = finalStarts[b]
      const iEnd = b + 1 < finalStarts.length ? finalStarts[b + 1] - 1 : n - 1
      const x0 = data.x[iStart] - 0.3
      const x1 = data.x[iEnd] + 0.3
      const y = finalValues[b]

      if (xs.length > 0) {
        // Step vertical connector
        xs.push(x0)
        ys.push(ys[ys.length - 1])
      }
      xs.push(x0, x1)
      ys.push(y, y)
    }
    return { x: xs, y: ys }
  }, [tr.final, data.x, n])

  // Active / processed points vs pending points
  const activePoints = useMemo(() => {
    const processedX: number[] = []
    const processedY: number[] = []
    const pendingX: number[] = []
    const pendingY: number[] = []

    for (let i = 0; i < n; i++) {
      if (i < step.next) {
        processedX.push(data.x[i])
        processedY.push(data.y[i])
      } else {
        pendingX.push(data.x[i])
        pendingY.push(data.y[i])
      }
    }
    return { processedX, processedY, pendingX, pendingY }
  }, [data, step.next, n])

  // Error tracking curve over steps
  const sseCurve = useMemo(() => {
    const xs = tr.steps.map((_, i) => i)
    const ys = tr.steps.map((s) => s.sse)
    return { x: xs, y: ys }
  }, [tr.steps])

  // Axes
  const xRange: [number, number] = [Math.min(...data.x) - 0.5, Math.max(...data.x) + 0.5]
  const yRange: [number, number] = [Math.min(...data.y) - 1, Math.max(...data.y) + 1]

  // Detailed event description
  const eventDescription = useMemo(() => {
    if (step.event === 'start') return 'Initialise: empty stack of blocks.'
    if (step.event === 'done') return `Done! Optimal monotonic projection found in ${tr.steps.length - 1} steps.`
    if (step.event === 'add') {
      const idx = step.next - 1
      return `Add point ${idx} (x = ${data.x[idx]}, y = ${data.y[idx]}) as a new block on top of stack.`
    }
    if (step.event === 'pool') {
      return `Pool violation! Top block violated order; merged adjacent blocks into weighted mean.`
    }
    return ''
  }, [step.event, step.next, data.x, data.y, tr.steps.length])

  const buildFit = useCallback(
    (fig: Figure) => {
      const curves: Curve[] = [
        ...(showFinal
          ? [{ name: 'final isotonic fit', x: finalCurve.x, y: finalCurve.y, colour: t.tab0, width: 1, opacity: 0.45 }]
          : []),
        ...(showLinear
          ? [
              {
                name: 'OLS linear regression',
                x: ols.x,
                y: ols.y,
                colour: t.tab1,
                width: 1,
                opacity: 0.7,
                dash: 'dashed' as const,
              },
            ]
          : []),
        // The current blocks, as one NaN-broken curve so the legend lists them once.
        ...(blockSegments.length
          ? [
              {
                name: 'current blocks',
                x: blockSegments.flatMap((s) => [...s.x, NaN]),
                y: blockSegments.flatMap((s) => [...s.y, NaN]),
                colour: t.tab2,
                width: 3,
              },
            ]
          : []),
      ]
      const sets: PointSet[] = [
        ...(activePoints.processedX.length
          ? [
              {
                name: 'processed observations',
                x: activePoints.processedX,
                y: activePoints.processedY,
                colour: t.tab0,
                size: 9,
              },
            ]
          : []),
        ...(activePoints.pendingX.length
          ? [
              {
                name: 'pending observations',
                x: activePoints.pendingX,
                y: activePoints.pendingY,
                colour: t.muted,
                opacity: 0.7,
              },
            ]
          : []),
        ...(step.event === 'add' && step.next > 0
          ? [
              {
                name: 'newly added point',
                x: [data.x[step.next - 1]],
                y: [data.y[step.next - 1]],
                colour: t.tab3,
                size: 11,
              },
            ]
          : []),
      ]
      return cartesian([...(curves.length ? [lines(curves)] : []), ...(sets.length ? [points(sets)] : [])], {
        figure: fig,
        x: { label: 'covariate $x$', limits: xRange },
        y: { label: 'response $y$ and fit $\\hat{f}(x)$', limits: yRange },
      })
    },
    [showFinal, showLinear, finalCurve, ols, blockSegments, activePoints, step, data, xRange, yRange, t],
  )
  const buildSse = useCallback(
    (fig: Figure) =>
      cartesian(
        [
          lines([{ name: 'SSE', x: sseCurve.x, y: sseCurve.y, colour: t.tab0 }]),
          points([{ name: 'current step SSE', x: [currentStep], y: [step.sse], colour: t.tab3 }]),
        ],
        {
          figure: fig,
          legend: false,
          x: { label: 'PAVA step', limits: [0, tr.steps.length - 1] },
          y: { label: 'SSE $\\sum w_i(y_i - \\hat{f}_i)^2$' },
        },
      ),
    [sseCurve, currentStep, step.sse, tr.steps.length, t],
  )

  return (
    <FigureFrame
      width="fill"
      height="auto"
      title="Pool Adjacent Violators Algorithm (PAVA) step-by-step"
      purpose="Visualise how isotonic regression solves the order-restricted least squares problem. Observations are pushed onto a stack; whenever adjacent blocks violate monotonicity, they are popped, merged to their weighted mean, and cascaded backwards until order is restored."
      playback={playback}
      controls={
        <div className="flex w-full flex-col gap-3">
          <ControlPanel title="Data" columns={2} collapsible={false}>
            <Select label="dataset" value={presetKey} options={PRESET_OPTIONS} onChange={(v) => set({ preset: v })} />
            <Toggle label="monotonically non-decreasing" value={increasing} onChange={(v) => set({ increasing: v })} />
          </ControlPanel>
          <ControlPanel title="Display" columns={2} collapsible={false}>
            <Toggle
              label="show unconstrained linear regression (OLS)"
              value={showLinear}
              onChange={(v) => set({ showLinear: v })}
            />
            <Toggle
              label="show final isotonic step function"
              value={showFinal}
              onChange={(v) => set({ showFinal: v })}
            />
          </ControlPanel>
          <ControlPanel title="Playback" collapsible={false}>
            <Player controller={playback} stamp={(k) => `step ${k} of ${tr.steps.length - 1}`} />
          </ControlPanel>
        </div>
      }
      readouts={[
        { label: 'event', value: step.event.toUpperCase() },
        { label: 'active blocks in stack', value: String(starts.length) },
        { label: 'points processed', value: `${step.next} of ${n}` },
        { label: 'residual sum of squares (SSE)', value: fmt(step.sse) },
        { label: 'status', value: step.done ? 'Optimal solution' : eventDescription },
      ]}
      caption="Step through the Pool Adjacent Violators Algorithm (PAVA) with the player. Circles are training observations: blue once added, grey while pending, amber for the point just added. Thick green bars are the current block means in the stack. Whenever an added point falls below the preceding block (a pool step), the algorithm merges the two adjacent blocks into their weighted average, and cascades backwards while the merged block still violates the order. The faint blue step function is the final isotonic fit and the dashed orange line is least squares. The lower plot tracks the residual SSE across steps."
    >
      <div className="flex flex-col gap-2">
        <ResponsiveChart aspect={2.25} narrowAspect={1.3} build={buildFit} />
        <ResponsiveChart aspect={4.95} narrowAspect={2.9} build={buildSse} />
      </div>
    </FigureFrame>
  )
}
