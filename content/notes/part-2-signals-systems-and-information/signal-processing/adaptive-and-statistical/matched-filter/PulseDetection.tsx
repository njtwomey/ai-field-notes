import { useCallback, useMemo, useState } from 'react'
import { cartesian, lines, points } from 'omai-render/charts'
import { extentOf, type Figure, niceRange, padRange, type Range, unionRange } from 'omai-render/figure'
import { Choice, Controls, FigureFrame, NumberField, ResponsiveChart, useParams, useTokens } from 'omai-render/react'
import { formatNumber } from 'omai-render/theme'
import { Generator, keyFromPath } from 'omai-engine/random'
import { matchedFilter } from 'omai-engine/signal'
import { item, toFlat } from 'omai-engine/tensor'

const N = 600
const L = 48

type Template = 'chirp' | 'rectangle' | 'sinc'

function template(kind: Template): number[] {
  const t = Array.from({ length: L }, (_, n) => n / (L - 1))
  const raw =
    kind === 'chirp'
      ? t.map((u) => Math.sin(2 * Math.PI * (2 * u + 6 * u * u)))
      : kind === 'rectangle'
        ? t.map(() => 1)
        : t.map((u) => {
            const z = 8 * (u - 0.5)
            return z === 0 ? 1 : Math.sin(Math.PI * z) / (Math.PI * z)
          })
  const energy = raw.reduce((s, v) => s + v * v, 0)
  return raw.map((v) => v / Math.sqrt(energy)) // unit energy
}

const TEMPLATES: { value: Template; label: string }[] = [
  { value: 'chirp', label: 'chirp' },
  { value: 'rectangle', label: 'rectangle' },
  { value: 'sinc', label: 'sinc' },
]
const T = Array.from({ length: N }, (_, n) => n)

/**
 * A known pulse buried in white noise, and the matched filter's output: correlation with the template, which is
 * convolution with the time-reversed template. The output peak marks the pulse's arrival.
 */
export function PulseDetection() {
  const { values, set } = useParams({ kind: 'chirp' as Template, snrDb: 10, seed: 3 })
  const tokens = useTokens()

  const r = useMemo(() => {
    const s = template(values.kind)
    const g = new Generator(keyFromPath(0, values.seed))
    const arrival = 150 + Math.floor(item(g.uniform([])) * 300)
    // Unit-energy pulse scaled to energy E; noise variance 1, so the peak output SNR is E/σ² = E.
    const energy = 10 ** (values.snrDb / 10)
    const x = Array.from({ length: N }, () => item(g.normal([])))
    for (let n = 0; n < L; n++) x[arrival + n] += Math.sqrt(energy) * s[n]
    // y[n] = Σ_k s[k] x[n + k]: the matched filter h[n] = s[L−1−n] with its delay removed.
    const y = toFlat(matchedFilter(x, s, 'valid')).slice(0, N - L)
    const peak = y.reduce((best, v, n) => (v > y[best] ? n : best), 0)
    return { x, y, arrival, peak, energy }
  }, [values.kind, values.snrDb, values.seed])

  const outT = useMemo(() => T.slice(0, r.y.length), [r])
  // Every axis only grows.
  const xRange = useHeldRange(T)
  const inRange = useHeldRange(r.x)
  const outRange = useHeldRange([...r.y, Math.sqrt(r.energy)])

  const buildInput = useCallback(
    (fig: Figure) =>
      cartesian([lines([{ name: 'received x[n]', x: T, y: r.x, colour: tokens.tab0 }])], {
        figure: fig,
        x: { label: 'n', limits: xRange },
        y: { label: 'x[n]', limits: inRange },
      }),
    [r, xRange, inRange, tokens],
  )
  const buildOutput = useCallback(
    (fig: Figure) =>
      cartesian(
        [
          lines([{ name: 'matched-filter output', x: outT, y: r.y, colour: tokens.tab1 }]),
          points([{ name: 'true arrival', x: [r.arrival], y: [Math.sqrt(r.energy)], colour: tokens.fg }]),
        ],
        { figure: fig, x: { label: 'n', limits: xRange }, y: { label: 'output', limits: outRange } },
      ),
    [r, outT, xRange, outRange, tokens],
  )

  return (
    <FigureFrame
      width="fill"
      height="auto"
      title="Finding a known pulse in noise"
      caption="A unit-energy pulse scaled to energy E arrives at an unknown time in unit-variance white noise, so the matched filter's peak SNR is E/σ². Top: the received signal, where the pulse is often invisible. Bottom: the correlation with the template, peaking at the arrival time with height about √E against noise of standard deviation 1. The chirp and the rectangle have the same energy and the same peak SNR; the chirp's narrower correlation peak locates the arrival more precisely."
      controls={
        <Controls>
          <Choice label="pulse" value={values.kind} options={TEMPLATES} onChange={(v) => set({ kind: v })} />
          <NumberField
            label="E/σ² (dB)"
            value={values.snrDb}
            onChange={(v) => set({ snrDb: v })}
            min={-5}
            max={25}
            integer
          />
          <NumberField label="seed" value={values.seed} onChange={(v) => set({ seed: v })} min={1} max={30} integer />
        </Controls>
      }
      readouts={[
        { label: 'true arrival', value: r.arrival },
        { label: 'output peak at', value: r.peak },
        { label: 'expected peak height √E', value: formatNumber(Math.sqrt(r.energy)) },
        { label: 'detected', value: Math.abs(r.peak - r.arrival) <= 2 ? 'yes' : 'no' },
      ]}
    >
      <div className="space-y-4">
        <ResponsiveChart aspect={3.6} narrowAspect={2} build={buildInput} />
        <ResponsiveChart aspect={3.3} narrowAspect={2} build={buildOutput} />
      </div>
    </FigureFrame>
  )
}

/** An axis range that only grows: the union of every data range seen so far, made nice. */
function useHeldRange(values: readonly number[]): Range {
  const fit = niceRange(padRange(extentOf(values.filter(Number.isFinite)) ?? [0, 1], 0.04))
  const [held, setHeld] = useState<Range>(fit)
  const next = unionRange([held, fit]) ?? fit
  if (next[0] !== held[0] || next[1] !== held[1]) setHeld(next)
  return next
}
