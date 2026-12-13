import { useCallback, useMemo } from 'react'
import palette from '@design/palette.json'
import { cartesian, heatmap, lines } from 'omai-render/charts'
import type { Figure } from 'omai-render/figure'
import {
  DraggablePoints,
  FigureFrame,
  inBox,
  NumberField,
  ResponsiveChart,
  useParams,
  useTokens,
} from 'omai-render/react'
import { formatNumber } from 'omai-render/theme'
import { elmanWeights, rescale, unrollElman } from '../_shared/recurrent'

/** Hidden units, time steps and the largest pulse height. */
const N = 12
const T = 40
const PEAK = 2
const BASE = elmanWeights(N, 1, 1, 4)
const STEPS = Array.from({ length: T }, (_, t) => t + 1)
const UNITS = Array.from({ length: N }, (_, i) => i + 1)

/** Root mean square of a state vector. */
const rms = (h: readonly number[]) => Math.sqrt(h.reduce((s, v) => s + v * v, 0) / h.length)

/**
 * A 12-unit tanh recurrent network unrolled over 40 steps. One input pulse, at a draggable step and height, enters the
 * state; the heat map shows every unit at every step, and the line above it the state's size.
 */
export function UnrolledState() {
  const t = useTokens()
  const { values, set } = useParams({ rho: 0.9, pulseAt: 6, pulseSize: 1.5 })
  const { rho, pulseAt, pulseSize } = values

  const inputs = useMemo(() => STEPS.map((s) => [s === pulseAt ? pulseSize : 0]), [pulseAt, pulseSize])
  const weights = useMemo(() => rescale(BASE, rho), [rho])
  const states = useMemo(() => unrollElman(weights, inputs), [weights, inputs])
  const sizes = useMemo(() => states.map(rms), [states])

  const at = sizes[pulseAt - 1] ?? 0
  const later = sizes[pulseAt + 9]
  const perStep = later !== undefined && at > 0 ? (later / at) ** (1 / 10) : Number.NaN
  const span = useMemo(() => {
    const peak = Math.max(...sizes)
    if (!(peak > 0)) return undefined
    const from = sizes.indexOf(peak)
    const k = sizes.findIndex((v, i) => i > from && v < 0.01 * peak)
    return k < 0 ? undefined : k - from
  }, [sizes])

  const buildInput = useCallback(
    (fig: Figure) =>
      cartesian(
        [
          lines([
            { name: 'input $x_t$', x: STEPS, y: inputs.map((x) => x[0] ?? 0), colour: t.tab0, markers: true },
            { name: 'RMS of $\\mathbf{h}_t$', x: STEPS, y: sizes, colour: t.tab1, width: 2.5 },
          ]),
        ],
        {
          figure: fig,
          x: { label: 'step $t$', limits: [0.5, T + 0.5] },
          y: { label: 'value', limits: [-PEAK - 0.3, PEAK + 0.3] },
        },
      ),
    [inputs, sizes, t],
  )

  const field = useMemo(() => UNITS.map((_, i) => states.map((h) => h[i] ?? 0)), [states])
  const buildStates = useCallback(
    (fig: Figure) =>
      cartesian(
        [
          heatmap(field, {
            x: STEPS,
            y: UNITS,
            smooth: 'cells',
            ramp: [...palette.diverging.negative, palette.diverging.midpoint[t.mode], ...palette.diverging.positive],
            centre: 0,
            range: [-1, 1],
            label: '$h_{t,i}$',
            cellText: (v, row, col) => `unit ${row + 1}, step ${col + 1}: ${formatNumber(v)}`,
          }),
        ],
        {
          figure: fig,
          x: { label: 'step $t$', limits: [0.5, T + 0.5] },
          y: { label: 'hidden unit $i$', limits: [0.5, N + 0.5] },
        },
      ),
    [field, t],
  )

  return (
    <FigureFrame
      width="fill"
      height="auto"
      title="One input, remembered by the hidden state"
      caption={`A recurrent network with 12 tanh units and random recurrent weights rescaled to spectral radius $\\rho$ reads a sequence that is zero except for one pulse. Drag the pulse on the top chart to change its step and height. The heat map shows every hidden unit at every step: the pulse writes a pattern into the state, and the recurrence carries it forward while it fades. With $\\rho$ below 1 the state shrinks by roughly a constant factor per step, so the input is forgotten geometrically. Near $\\rho = 1$ the trace lasts for tens of steps. Above 1 the state no longer fades: the network keeps itself active after the pulse, at a level that no longer depends on how large the pulse was.`}
      controls={
        <NumberField
          label="spectral radius $\rho$"
          value={rho}
          onChange={(v) => set({ rho: v })}
          min={0.1}
          max={2}
          step={0.05}
        />
      }
      readouts={[
        { label: 'RMS of $\\mathbf{h}$ at the pulse', value: formatNumber(at) },
        { label: '10 steps later', value: later === undefined ? '–' : formatNumber(later) },
        { label: 'factor per step', value: Number.isFinite(perStep) ? formatNumber(perStep) : '–' },
        { label: 'steps until below 1% of the peak', value: span === undefined ? 'not within 40 steps' : String(span) },
      ]}
    >
      <div className="flex flex-col gap-4">
        <ResponsiveChart
          aspect={720 / 220}
          narrowAspect={1.6}
          build={buildInput}
          overlay={
            <DraggablePoints
              points={[[pulseAt, pulseSize]]}
              constrain={inBox([1, T - 10], [-PEAK, PEAK])}
              onChange={(pts) => {
                const p = pts[0]
                if (p) set({ pulseAt: Math.round(p[0]), pulseSize: Math.round(p[1] * 10) / 10 })
              }}
              colour={() => t.tab0}
              labels={['input pulse: step and height']}
            />
          }
        />
        <ResponsiveChart aspect={720 / 260} narrowAspect={1.3} build={buildStates} />
      </div>
    </FigureFrame>
  )
}
