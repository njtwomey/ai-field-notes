import { type ReactNode, useCallback, useMemo, useState } from 'react'
import { cartesian, type Curve, lines, points } from 'omai-render/charts'
import { extentOf, type Figure, padRange, type Range, unionRange } from 'omai-render/figure'
import {
  chain,
  Choice,
  DraggablePoints,
  FigureFrame,
  inBox,
  NumberField,
  onGrid,
  type ReadoutItem,
  ResponsiveChart,
  Select,
  Toggle,
  useParams,
  useTokens,
} from 'omai-render/react'
import { formatNumber } from 'omai-render/theme'
import { emd, findExtrema, RILLING, rillingStats, sdCriterion, sift, type StopRule } from '../_shared/emd'

const N = 400
const SIFTS = 10
const TIME = Array.from({ length: N }, (_, n) => n)
const BURST: [number, number] = [130, 270]

type RuleName = 'sd' | 'snumber' | 'rilling' | 'fixed'
const RULES: Record<RuleName, StopRule> = {
  sd: { kind: 'sd', threshold: 0.2 },
  snumber: { kind: 'snumber', s: 4 },
  rilling: RILLING,
  fixed: { kind: 'fixed', sifts: 10 },
}

/** Two tones (frequencies in cycles per sample) and a slow linear trend; the faster tone optionally a burst. */
function makeSignal(f1: number, a1: number, f2: number, a2: number, burst: boolean) {
  const fast = Float64Array.from(TIME, (n) =>
    !burst || (n >= BURST[0] && n < BURST[1]) ? a1 * Math.cos(2 * Math.PI * f1 * n) : 0,
  )
  const slow = Float64Array.from(TIME, (n) => a2 * Math.cos(2 * Math.PI * f2 * n + 0.7))
  const trend = Float64Array.from(TIME, (n) => 0.8 * (n / N - 0.5))
  const x = Float64Array.from(TIME, (n) => fast[n] + slow[n] + trend[n])
  return { x, parts: [fast, slow, trend] }
}

type Which = '0' | '1' | '2'

const WHICH: { value: Which; label: string }[] = [
  { value: '0', label: 'IMF 1' },
  { value: '1', label: 'IMF 2' },
  { value: '2', label: 'IMF 3' },
]
const RULE_OPTIONS: { value: RuleName; label: string }[] = [
  { value: 'sd', label: 'SD' },
  { value: 'snumber', label: 'S-number' },
  { value: 'rilling', label: 'Rilling' },
  { value: 'fixed', label: 'fixed' },
]

/** A tone handle: snapped to the old slider steps (0.001 in frequency, 0.01 in amplitude) and kept in their ranges. */
const TONE = chain(onGrid(0.001, 0.01), inBox([0.005, 0.15], [0.1, 1.5]))

/** A range that only grows: the union of every range it has been given. */
function useHeldRange(fit: Range): Range {
  const [held, setHeld] = useState<Range>(fit)
  const next = unionRange([held, fit]) ?? fit
  if (next[0] !== held[0] || next[1] !== held[1]) setHeld(next)
  return next
}

/** A curve whose samples are a plain array, so a chart can read its range. */
type Line = Curve & { readonly y: readonly number[] }

/** A line over the samples. */
const line = (name: string, y: ArrayLike<number>, extra: Partial<Omit<Curve, 'y'>> = {}): Line => ({
  name,
  x: TIME,
  y: Array.from(y),
  ...extra,
})

/** Lines and point sets on one chart over the samples, with a y range that only grows. */
function SamplePlot(props: {
  readonly curves: readonly Line[]
  readonly marks?: readonly { name: string; x: number[]; y: number[]; colour: string }[]
  readonly label?: string
  readonly aspect: number
}): ReactNode {
  const { curves, marks, label, aspect } = props
  const ys = useMemo(() => curves.flatMap((c) => c.y), [curves])
  const range = useHeldRange(padRange(extentOf(ys) ?? [-1, 1], 0.05))
  const build = useCallback(
    (fig: Figure) =>
      cartesian([lines(curves), ...(marks && marks.length > 0 ? [points(marks)] : [])], {
        figure: fig,
        x: { ...(label === undefined ? {} : { label }), limits: [0, N - 1] },
        y: { limits: range },
      }),
    [curves, marks, label, range],
  )
  return <ResponsiveChart aspect={aspect} narrowAspect={2} build={build} />
}

/** One component of the decomposition on its own small chart. */
function PartPlot({ name, y, emphasis }: { name: string; y: ArrayLike<number>; emphasis: boolean }) {
  const tokens = useTokens()
  const curves = useMemo(
    () => [line(name, y, { colour: emphasis ? tokens.fg : tokens.tab0 })],
    [name, y, emphasis, tokens],
  )
  return <SamplePlot curves={curves} aspect={360 / 150} />
}

/**
 * Step through the sifting of one IMF: extrema, cubic-spline envelopes through them, their mean, and the candidate
 * IMF left after subtracting it. The tones' frequencies and amplitudes are handles on a line spectrum.
 */
export function SiftingExplorer() {
  const tokens = useTokens()
  const { values, set } = useParams({
    step: 1,
    which: '0' as Which,
    ruleName: 'sd' as RuleName,
    mirror: true as boolean,
    burst: false as boolean,
    f1: 0.06,
    a1: 1,
    f2: 0.015,
    a2: 0.8,
  })

  const signal = useMemo(
    () => makeSignal(values.f1, values.a1, values.f2, values.a2, values.burst),
    [values.f1, values.a1, values.f2, values.a2, values.burst],
  )

  const result = useMemo(() => {
    const rule = RULES[values.ruleName]
    const d = emd(signal.x, { rule, mirror: values.mirror, maxImfs: 5 })
    // The signal the chosen IMF is sifted from: x minus the IMFs before it.
    const j = Math.min(Number(values.which), d.imfs.length)
    const start = Float64Array.from(signal.x, (v, i) => v - d.imfs.slice(0, j).reduce((s, c) => s + c[i], 0))
    const shown = sift(start, { kind: 'fixed', sifts: SIFTS }, values.mirror)
    const stopsAt = sift(start, rule, values.mirror).steps.length
    return { d, j, steps: shown.steps, stopsAt }
  }, [signal, values.ruleName, values.mirror, values.which])

  const k = Math.min(values.step, result.steps.length)
  const s = k > 0 ? result.steps[k - 1] : null

  const readout = useMemo(() => {
    if (!s) return null
    const e = findExtrema(s.next)
    const next = result.steps[k]
    const r = next ? rillingStats(next, 0.05) : null
    return {
      sd: sdCriterion(s.h, s.next),
      extrema: e.maxima.length + e.minima.length,
      zeros: e.zeroCrossings,
      frac: r?.fractionAbove,
      maxSigma: r?.maxSigma,
    }
  }, [s, result.steps, k])

  const siftCurves = useMemo(
    (): Line[] =>
      s
        ? [
            line('h (being sifted)', s.h, { colour: tokens.tab0 }),
            line('upper envelope', s.upper, { colour: tokens.tab1 }),
            line('lower envelope', s.lower, { colour: tokens.tab1, dash: 'dashed' }),
            line('mean of envelopes', s.mean, { colour: tokens.fg }),
          ]
        : [],
    [s, tokens],
  )
  const siftMarks = useMemo(
    () =>
      s
        ? [
            { name: 'maxima', x: s.maxima, y: s.maxima.map((i) => s.h[i]), colour: tokens.tab1 },
            { name: 'minima', x: s.minima, y: s.minima.map((i) => s.h[i]), colour: tokens.tab2 },
          ]
        : [],
    [s, tokens],
  )

  const truth = result.j < 2 ? signal.parts[result.j] : null
  const candidateCurves = useMemo(
    (): Line[] =>
      s
        ? [
            ...(truth
              ? [
                  line(result.j === 0 ? 'faster tone' : 'slower tone', truth, {
                    colour: tokens.muted,
                    width: 1,
                    opacity: 0.7,
                    dash: 'dashed',
                  }),
                ]
              : []),
            line(`candidate IMF after sift ${k}`, s.next, { colour: tokens.tab0 }),
          ]
        : [],
    [s, truth, result.j, k, tokens],
  )

  const parts = [
    ...result.d.imfs.map((c, i) => ({ name: `IMF ${i + 1}`, y: c })),
    { name: 'residue', y: result.d.residue },
  ]

  const buildSpectrum = useCallback(
    (fig: Figure) =>
      cartesian(
        [
          lines([
            {
              x: [values.f1, values.f1, values.f1, values.f2, values.f2, values.f2],
              y: [0, values.a1, Number.NaN, 0, values.a2, Number.NaN],
              colour: tokens.muted,
              width: 1,
            },
          ]),
          points([
            { name: 'faster tone', x: [values.f1], y: [values.a1], colour: tokens.tab0 },
            { name: 'slower tone', x: [values.f2], y: [values.a2], colour: tokens.tab0 },
          ]),
        ],
        {
          figure: fig,
          x: { label: 'frequency (cycles/sample)', limits: [0, 0.15] },
          y: { label: 'amplitude', limits: [0, 1.5] },
        },
      ),
    [values.f1, values.a1, values.f2, values.a2, tokens],
  )

  const readouts: ReadoutItem[] = readout
    ? [
        { label: 'SD this sift', value: formatNumber(readout.sd) },
        { label: 'extrema / zero crossings', value: `${readout.extrema} / ${readout.zeros}` },
        ...(readout.frac !== undefined
          ? [
              {
                label: 'Rilling: share with σ > 0.05, max σ',
                value: `${formatNumber(readout.frac)}, ${formatNumber(readout.maxSigma ?? 0)}`,
              },
            ]
          : []),
        { label: 'chosen rule stops after', value: `${result.stopsAt} sifts` },
      ]
    : []

  return (
    <FigureFrame
      width="fill"
      height="auto"
      title="Sifting, one step at a time"
      caption="Drag the two tones on the line spectrum to set their frequencies (cycles per sample) and amplitudes; a slow linear trend is always added. Step through the sifts: the top panel shows the signal being sifted, its maxima and minima, the not-a-knot cubic-spline envelopes through them, and their mean (black). The middle panel shows what is left after the mean is subtracted, against the true component. The bottom panels show the full decomposition under the chosen stopping rule. Stopping rules: SD below 0.2, S-number 4, Rilling's thresholds, or a fixed 10 sifts. Switch off mirroring to see the envelopes swing at the ends, turn on the burst to see mode mixing, and bring the tones within a frequency ratio of about 0.7 to see them extracted as one IMF."
      controls={
        <>
          <NumberField
            label="sift"
            value={values.step}
            onChange={(v) => set({ step: v })}
            min={1}
            max={SIFTS}
            step={1}
            integer
          />
          <Choice label="sifting for" value={values.which} onChange={(v) => set({ which: v })} options={WHICH} />
          <Select
            label="stopping rule"
            value={values.ruleName}
            onChange={(v) => set({ ruleName: v })}
            options={RULE_OPTIONS}
          />
          <Toggle label="mirror extrema at the ends" value={values.mirror} onChange={(v) => set({ mirror: v })} />
          <Toggle label="faster tone as a burst" value={values.burst} onChange={(v) => set({ burst: v })} />
        </>
      }
      readouts={readouts}
    >
      <div className="flex flex-col gap-4">
        <div className="grid gap-4 md:grid-cols-[1fr_2fr]">
          <div className="min-w-0 space-y-1">
            <div className="text-center text-xs text-muted-foreground">line spectrum (drag the tones)</div>
            <ResponsiveChart
              aspect={240 / 260}
              narrowAspect={1.4}
              build={buildSpectrum}
              overlay={
                <>
                  <DraggablePoints
                    points={[[values.f1, values.a1]]}
                    constrain={TONE}
                    colour={tokens.tab0}
                    labels={['tone 1']}
                    onChange={(pts) => {
                      const q = pts[0]
                      if (q) set({ f1: q[0], a1: q[1] })
                    }}
                  />
                  <DraggablePoints
                    points={[[values.f2, values.a2]]}
                    constrain={TONE}
                    colour={tokens.tab0}
                    labels={['tone 2']}
                    onChange={(pts) => {
                      const q = pts[0]
                      if (q) set({ f2: q[0], a2: q[1] })
                    }}
                  />
                </>
              }
            />
          </div>
          <div className="min-w-0 space-y-1">
            <div className="text-center text-xs text-muted-foreground">
              {s ? `sift ${k} of IMF ${result.j + 1}: extrema, envelopes and their mean` : 'no extrema left to sift'}
            </div>
            <SamplePlot curves={siftCurves} marks={siftMarks} label="sample" aspect={480 / 260} />
          </div>
        </div>
        <div className="min-w-0 space-y-1">
          <div className="text-center text-xs text-muted-foreground">candidate IMF: h minus the mean</div>
          <SamplePlot curves={candidateCurves} aspect={720 / 170} />
        </div>
        <div className="grid gap-2 sm:grid-cols-2">
          {parts.map((p, i) => (
            <div key={p.name} className="min-w-0">
              <div className="text-center text-xs text-muted-foreground">{p.name}</div>
              <PartPlot name={p.name} y={p.y} emphasis={i === parts.length - 1} />
            </div>
          ))}
        </div>
      </div>
    </FigureFrame>
  )
}
