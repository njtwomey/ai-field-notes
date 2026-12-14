import { useCallback, useMemo } from 'react'
import { cartesian, histogram, lines, points } from 'omai-render/charts'
import type { Figure } from 'omai-render/figure'
import { DraggableLine, FigureFrame, ResponsiveChart, useParams, useTokens, Select } from 'omai-render/react'
import { formatNumber } from 'omai-render/theme'
import { avgPool, conv1d, maxPool } from 'omai-engine/nn'
import { tensor, toFlat, type Value } from 'omai-engine/tensor'

const L = 48
const SHIFTS = 16

/** A one-pixel spike, a two-pixel bar and a patch of fine texture, shifted right by t. */
const base = (n: number) =>
  (n === 10 ? 1 : 0) + (n >= 18 && n <= 19 ? 1 : 0) + (n >= 28 && n <= 35 ? 0.5 + 0.5 * Math.cos(Math.PI * n * 0.9) : 0)
const signal = (t: number) => Array.from({ length: L }, (_, n) => base(n - t))

const BLUR = tensor([[[0.25, 0.5, 0.25]]])
const PICK = tensor([[[1]]])

type Method = 'subsample' | 'max' | 'average' | 'blur'
const METHODS: { value: Method; label: string }[] = [
  { value: 'subsample', label: 'keep every 2nd sample (stride-2 1 × 1)' },
  { value: 'max', label: 'max pool 2, stride 2' },
  { value: 'average', label: 'average pool 2, stride 2' },
  { value: 'blur', label: 'max (stride 1), blur [1, 2, 1]/4, then keep every 2nd' },
]

/** Each downsampler as engine calls on a [1, L] signal (one channel, unbatched); every one halves the length. */
const downsample: Record<Method, (x: Value) => Value> = {
  subsample: (x) => conv1d(x, PICK, { stride: 2 }),
  max: (x) => maxPool(x, [2]),
  average: (x) => avgPool(x, [2]),
  blur: (x) => conv1d(maxPool(x, [2], { stride: 1 }), BLUR, { stride: 2, padding: 1 }),
}

const run = (m: Method, t: number) => toFlat(downsample[m](tensor([signal(t)])))
const energy = (y: readonly number[]) => y.reduce((a, v) => a + v * v, 0)

/**
 * Four ways to halve a signal, applied to the same signal shifted by t positions. A shift-equivariant downsampler
 * gives the same output, moved, for every even shift, and an output of nearly constant energy for every shift.
 */
export function ShiftSensitivity() {
  const tk = useTokens()
  const { values, set } = useParams({ method: 'max' as Method, shift: 0 })
  const t = values.shift

  const sweeps = useMemo(
    () =>
      METHODS.map(({ value }) => {
        const e = Array.from({ length: SHIFTS }, (_, s) => energy(run(value, s)))
        const lo = Math.min(...e)
        const hi = Math.max(...e)
        return { method: value, e, spread: (hi - lo) / ((hi + lo) / 2) }
      }),
    [],
  )
  const x = useMemo(() => signal(t), [t])
  const y = useMemo(() => run(values.method, t), [values.method, t])
  // Output m summarises input positions 2m and 2m + 1, so draw it at 2m + 0.5.
  const outX = y.map((_, m) => 2 * m + 0.5)

  const buildSignal = useCallback(
    (fig: Figure) =>
      cartesian(
        [
          histogram(
            x.map((_, n) => n),
            { bins: x.flatMap((_, n) => [n - 0.4, n + 0.4]), weights: x, colour: tk.muted, opacity: 1, name: 'input' },
          ),
          points([{ x: outX, y, colour: tk.fg, name: 'output' }]),
        ],
        {
          figure: fig,
          x: { label: 'position (input samples)', limits: [-0.5, L - 0.5] },
          y: { label: 'value', limits: [-0.05, 1.1] },
        },
      ),
    [x, y, outX, tk],
  )
  const shifts = useMemo(() => Array.from({ length: SHIFTS }, (_, s) => s), [])
  const buildEnergy = useCallback(
    (fig: Figure) => {
      const slots = [tk.tab0, tk.tab1, tk.tab2, tk.tab3]
      return cartesian(
        [
          lines(
            sweeps.map((s, k) => ({
              x: shifts,
              y: s.e,
              name: METHODS[k]?.label ?? s.method,
              colour: slots[k] ?? tk.fg,
              width: s.method === values.method ? 3 : 1.5,
              markers: true,
            })),
          ),
        ],
        {
          figure: fig,
          x: { label: 'input shift t', limits: [-0.5, SHIFTS - 0.5], ticks: { interval: 1 } },
          y: { label: 'output energy Σ y²' },
        },
      )
    },
    [sweeps, shifts, values.method, tk],
  )
  return (
    <FigureFrame
      width="fill"
      height="auto"
      title="Downsampling and shifts"
      caption="Top: the input, a one-sample spike, a two-sample bar and a patch of fine texture, shifted right by $t$ (bars), and the downsampled output at half the rate (points, drawn between the two input samples each output summarises). Bottom: the energy of the output for every shift, one curve per downsampler. Drag the guide line in the lower chart to shift the input. Keeping every second sample loses the spike at odd shifts, and max pooling changes the bar's width with the shift's parity: both energies swing between two values. Blurring before subsampling, as in anti-aliased pooling, keeps the energy almost constant."
      controls={
        <Select label="downsampler" value={values.method} options={METHODS} onChange={(v) => set({ method: v })} />
      }
      readouts={[
        { label: 'shift', value: t },
        { label: 'output energy', value: formatNumber(energy(y)) },
        ...sweeps.map((s) => ({
          label: `energy swing, ${METHODS.find((m) => m.value === s.method)?.label ?? s.method}`,
          value: `${formatNumber(100 * s.spread)} %`,
        })),
      ]}
    >
      <ResponsiveChart aspect={720 / 200} narrowAspect={350 / 200} build={buildSignal} />
      <div className="mt-3">
        <ResponsiveChart
          aspect={720 / 200}
          narrowAspect={350 / 200}
          build={buildEnergy}
          overlay={
            <DraggableLine
              colour={tk.tab4}
              axis="x"
              value={t}
              onChange={(v) => set({ shift: Math.min(SHIFTS - 1, Math.max(0, Math.round(v))) })}
              min={0}
              max={SHIFTS - 1}
              step={1}
              label="shift $t$"
            />
          }
        />
      </div>
    </FigureFrame>
  )
}
