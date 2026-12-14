import { useCallback, useMemo, useState } from 'react'
import { cartesian, heatmap, lines, points } from 'omai-render/charts'
import type { Figure } from 'omai-render/figure'
import {
  alongAxis,
  chain,
  DraggablePoints,
  FigureFrame,
  NumberField,
  onGrid,
  ResponsiveChart,
  useColourMode,
  useJob,
  useParams,
  useTokens,
  Choice,
} from 'omai-render/react'
import { formatNumber } from 'omai-render/theme'
import palette from '@design/palette.json'
import { contentStage } from '@/workers/stage'
import {
  CLASS_NAMES,
  ENCODERS,
  type EncoderId,
  LABELLED,
  makeEncoders,
  type Measures,
  roll,
  SENSORS,
  TEMPLATES,
} from '../_shared/invariance'
import type { InvarianceInput } from '../_shared/invariance.stage'

const CLASS_OPTIONS = CLASS_NAMES.map((label, value) => ({ value, label }))
const SENSOR_AXIS = Array.from({ length: SENSORS }, (_, i) => i)
const mod = (a: number, n: number) => ((a % n) + n) % n

function useLastResult<R>(result: R | undefined): R | undefined {
  const [held, setHeld] = useState<R | undefined>(undefined)
  if (result !== undefined && result !== held) setHeld(result)
  return result ?? held
}

/**
 * Measuring the invariance and equivariance of a representation on signals round a ring of twelve sensors. Left: one
 * clean signal, shifted by g, with a draggable peak. Middle: the chosen encoder's code for that signal under every shift,
 * one row per shift. Right: what nearest-neighbour probes recover from each encoder's code.
 */
export function ShiftProbe() {
  const t = useTokens()
  const mode = useColourMode()
  const { values, set } = useParams({ encoder: 'conv' as EncoderId, cls: 0, shift: 3, noise: 0.15 })
  const { encoder, cls, shift, noise } = values

  const encoders = useMemo(() => makeEncoders(1), [])
  const template = TEMPLATES[cls] ?? TEMPLATES[0]!
  const signal = useMemo(() => roll(template, shift), [template, shift])
  const peak = template.indexOf(Math.max(...template))
  const orbit = useMemo(
    () => encoders[encoder](Array.from({ length: SENSORS }, (_, s) => roll(template, s))),
    [encoders, encoder, template],
  )
  const extent = useMemo(() => Math.max(1e-9, ...orbit.flat().map((v) => Math.abs(v))), [orbit])

  const stages = useMemo(() => {
    const input: InvarianceInput = { noise, seed: 1 }
    return [
      contentStage<undefined, Record<EncoderId, Measures>>({
        name: 'measuring five encoders',
        module: 'foundations-of-representation-learning/_shared/invariance',
        fn: 'invarianceMeasures',
        input: () => input,
      }),
    ]
  }, [noise])
  const job = useJob<Record<EncoderId, Measures>>({ stages, inputs: [noise] })
  const measures = useLastResult(job.phase === 'done' ? job.result : undefined)
  const stale = job.phase === 'running'
  const chosen = measures?.[encoder]

  const buildSignal = useCallback(
    (fig: Figure) =>
      cartesian(
        [
          lines([
            { name: 'unshifted', x: SENSOR_AXIS, y: template, colour: t.muted, dash: 'dashed' },
            { name: `shifted by ${shift}`, x: SENSOR_AXIS, y: signal, colour: t.tab0, width: 2, markers: true },
          ]),
        ],
        {
          figure: fig,
          x: { label: 'sensor', limits: [-0.5, SENSORS - 0.5] },
          y: { label: 'reading', limits: [-1.5, 3.5] },
        },
      ),
    [template, signal, shift, t],
  )

  const buildOrbit = useCallback(
    (fig: Figure) =>
      cartesian(
        [
          heatmap(orbit, {
            x: Array.from({ length: orbit[0]?.length ?? 0 }, (_, j) => j + 1),
            y: SENSOR_AXIS,
            ramp: [...palette.diverging.negative, palette.diverging.midpoint[mode], ...palette.diverging.positive],
            centre: 0,
            range: [-extent, extent],
            label: 'feature value',
            cellText: (v, row, col) => `shift ${row}, feature ${col + 1}: ${formatNumber(v)}`,
          }),
          lines([
            {
              name: 'current shift',
              x: [0.5, (orbit[0]?.length ?? 1) + 0.5, Number.NaN, 0.5, (orbit[0]?.length ?? 1) + 0.5],
              y: [shift - 0.5, shift - 0.5, Number.NaN, shift + 0.5, shift + 0.5],
              colour: t.fg,
              width: 2,
            },
          ]),
        ],
        {
          figure: fig,
          x: { label: 'feature' },
          y: { label: 'shift $g$', limits: [-0.5, SENSORS - 0.5] },
        },
      ),
    [orbit, extent, shift, mode, t],
  )

  const buildProbes = useCallback(
    (fig: Figure) => {
      const rows = measures ? ENCODERS.map((e) => ({ ...e, m: measures[e.value] })) : []
      const others = rows.filter((r) => r.value !== encoder)
      const mine = rows.filter((r) => r.value === encoder)
      return cartesian(
        [
          lines([
            { name: 'chance, class', x: [1 / 3, 1 / 3], y: [0, 1.05], colour: t.muted, dash: 'dotted' },
            { name: 'chance, shift', x: [0, 1.05], y: [1 / SENSORS, 1 / SENSORS], colour: t.muted, dash: 'dotted' },
          ]),
          ...(others.length > 0
            ? [
                points([
                  {
                    name: 'encoders',
                    x: others.map((r) => r.m.classAccuracy),
                    y: others.map((r) => r.m.shiftAccuracy),
                    colour: t.tab0,
                    opacity: stale ? 0.4 : 1,
                  },
                ]),
              ]
            : []),
          ...(mine.length > 0
            ? [
                points([
                  {
                    name: 'chosen encoder',
                    x: mine.map((r) => r.m.classAccuracy),
                    y: mine.map((r) => r.m.shiftAccuracy),
                    labels: mine.map((r) => r.label),
                    colour: t.fg,
                    symbol: 'diamond',
                    size: 11,
                  },
                ]),
              ]
            : []),
        ],
        {
          figure: fig,
          x: { label: `class accuracy, ${LABELLED} labels per class`, limits: [0, 1.05] },
          y: { label: 'shift accuracy', limits: [0, 1.05] },
        },
      )
    },
    [measures, encoder, stale, t],
  )

  return (
    <FigureFrame
      width="fill"
      height="auto"
      title="Measuring invariance and equivariance"
      caption={`Signals on a ring of ${SENSORS} sensors come in three shapes, ${CLASS_NAMES.join(', ')}, recorded at one position with a random scale between 0.8 and 1.2 and sensor noise of standard deviation ${formatNumber(noise)}; a shift moves a signal round the ring. Five encoders with fixed random weights: the raw signal; a dense layer with ReLU, which shares no weights across positions; a circular convolution with four filters and ReLU, which is equivariant; the same averaged over positions, which is invariant; and the pooled features beside the phase of the signal's first Fourier coefficient, a point on a circle that a shift of $g$ sensors turns by $30g$ degrees. Middle: the chosen encoder's code for the clean signal under every shift. An invariant code gives identical rows; the convolution's code moves along each filter's block of twelve features as the signal moves. Right: one dot per encoder, the chosen one as a diamond, placed by one-nearest-neighbour probes on noisy signals at random shifts, for the class from ${LABELLED} labelled signals per class and for the shift from 150; the split code's class probe reads its pooled part and its shift probe reads its phase. Invariance buys the class from few labels and loses the shift; the split code keeps both. Drag the peak of the signal to shift it.${stale ? ` (Measuring: ${Math.round(100 * job.progress)}%.)` : ''}${job.phase === 'error' ? ` (The measurement failed: ${String(job.error)}.)` : ''}`}
      controls={
        <>
          <Choice
            label="encoder"
            value={encoder}
            options={ENCODERS}
            onChange={(v) => set({ encoder: v })}
            width="auto"
          />
          <Choice label="shape" value={cls} options={CLASS_OPTIONS} onChange={(v) => set({ cls: v })} width="auto" />
          <NumberField
            label="shift $g$"
            value={shift}
            onChange={(v) => set({ shift: mod(Math.round(v), SENSORS) })}
            min={0}
            max={SENSORS - 1}
            step={1}
            integer
          />
          <NumberField
            label="noise $\sigma$"
            value={noise}
            onChange={(v) => set({ noise: v })}
            min={0}
            max={0.6}
            step={0.05}
            ladder={[0, 0.15, 0.3, 0.6]}
          />
        </>
      }
      readouts={[
        { label: 'invariance error', value: chosen ? formatNumber(chosen.invarianceError, { digits: 3 }) : '…' },
        { label: 'equivariance error', value: chosen ? formatNumber(chosen.equivarianceError, { digits: 3 }) : '…' },
        { label: 'class accuracy', value: chosen ? formatNumber(chosen.classAccuracy, { digits: 2 }) : '…' },
        { label: 'shift accuracy', value: chosen ? formatNumber(chosen.shiftAccuracy, { digits: 2 }) : '…' },
      ]}
    >
      <div className="grid grid-cols-1 gap-4 md:grid-cols-3">
        <ResponsiveChart
          aspect={1}
          build={buildSignal}
          overlay={
            <DraggablePoints
              points={[[mod(peak + shift, SENSORS), template[peak] ?? 0]]}
              labels={['peak of the signal']}
              colour={t.tab1}
              constrain={chain(alongAxis('y', template[peak] ?? 0), onGrid(1))}
              onChange={(pts) => {
                const p = pts[0]
                if (p === undefined) return
                set({ shift: mod(Math.round(p[0]) - peak, SENSORS) })
              }}
            />
          }
        />
        <ResponsiveChart aspect={1} build={buildOrbit} />
        <ResponsiveChart aspect={1} build={buildProbes} />
      </div>
    </FigureFrame>
  )
}
