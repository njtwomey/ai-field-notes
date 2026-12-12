import { useCallback, useMemo, useState } from 'react'
import { cartesian, type Curve, lines } from 'omai-render/charts'
import { extentOf, type Figure, padRange, type Range, unionRange } from 'omai-render/figure'
import { Choice, FigureFrame, NumberField, ResponsiveChart, useParams, useTokens } from 'omai-render/react'
import { formatNumber, type Tokens } from 'omai-render/theme'
import { FILTERS, wavedec, waverec, type Family } from '../_shared/wavelets'

type Shape = 'steps' | 'chirp'

const SHAPES: { value: Shape; label: string }[] = [
  { value: 'steps', label: 'steps and a tone' },
  { value: 'chirp', label: 'chirp' },
]
const FAMILIES: { value: Family; label: string }[] = [
  { value: 'haar', label: 'Haar' },
  { value: 'db2', label: 'db2' },
  { value: 'db4', label: 'db4' },
]

/** The palette colour of slot k. */
const slotColour = (t: Tokens, k: number): string =>
  [t.tab0, t.tab1, t.tab2, t.tab3, t.tab4, t.tab5, t.tab6, t.tab7][k] ?? t.fg

/** A range that only grows: the union of every range it has been given. */
function useHeldRange(fit: Range): Range {
  const [held, setHeld] = useState<Range>(fit)
  const next = unionRange([held, fit]) ?? fit
  if (next[0] !== held[0] || next[1] !== held[1]) setHeld(next)
  return next
}

const N = 512
const T = Array.from({ length: N }, (_, n) => n / N)

function makeSignal(shape: Shape): Float64Array {
  const x = new Float64Array(N)
  for (let n = 0; n < N; n++) {
    const t = T[n]
    x[n] =
      shape === 'steps'
        ? (t > 0.25 ? 1 : 0) - (t > 0.6 ? 1.5 : 0) + 0.8 * t + 0.25 * Math.sin(2 * Math.PI * 24 * t)
        : Math.sin(2 * Math.PI * (2 * t + 30 * t * t)) * (1 - 0.5 * t) + 0.5 * Math.cos(2 * Math.PI * 1.5 * t)
  }
  return x
}

/**
 * A J-level orthogonal wavelet decomposition splits a signal into a coarse approximation A_J and details D_1 … D_J,
 * each projected back to full length. They sum exactly to the signal, and their energies add.
 */
export function MraComponents() {
  const tokens = useTokens()
  const { values, set } = useParams({ shape: 'steps' as Shape, family: 'db4' as Family, levels: 4 })

  const r = useMemo(() => {
    const x = makeSignal(values.shape)
    const h = FILTERS[values.family]
    const { approx, details } = wavedec(x, h, values.levels)
    const zero = (v: Float64Array) => new Float64Array(v.length)
    // Each component: reconstruct with every other coefficient set zeroed.
    const a = waverec(approx, details.map(zero), h)
    const ds = details.map((_, j) =>
      waverec(
        zero(approx),
        details.map((d, i) => (i === j ? d : zero(d))),
        h,
      ),
    )
    const energy = (v: ArrayLike<number>) => Array.from(v).reduce((s, u) => s + u * u, 0)
    const total = energy(x)
    const coeffEnergy = [energy(approx), ...details.map(energy)]
    const sum = Float64Array.from(x, (_, n) => a[n] + ds.reduce((s, d) => s + d[n], 0))
    const error = Math.max(...Array.from(x, (v, n) => Math.abs(v - sum[n])))
    return { x, a, ds, total, coeffEnergy, error }
  }, [values.shape, values.family, values.levels])

  // Stack the components with vertical offsets so each has its own band.
  const gap = 2.2
  const J = values.levels
  const stack = useMemo(
    () => [
      { name: 'signal', y: Array.from(r.x), slot: 0 },
      { name: `A${J}`, y: Array.from(r.a, (v) => v - gap), slot: 1 },
      ...r.ds
        .map((d, j) => ({ d, j }))
        .reverse()
        .map(({ d, j }, i) => ({
          name: `D${j + 1}`,
          y: Array.from(d, (v) => v - gap * (i + 2)),
          slot: 2 + (J - 1 - j),
        })),
    ],
    [r, J],
  )
  const series = useMemo(
    () => stack.map((s): Curve => ({ name: s.name, x: T, y: s.y, colour: slotColour(tokens, s.slot) })),
    [stack, tokens],
  )
  const yRange = useHeldRange(padRange(extentOf(stack.flatMap((s) => s.y)) ?? [-1, 1], 0.03))

  const build = useCallback(
    (fig: Figure) =>
      cartesian([lines(series)], {
        figure: fig,
        x: { label: 't', limits: [0, 1] },
        y: { label: 'components (offset)', limits: yRange },
      }),
    [series, yRange],
  )

  return (
    <FigureFrame
      width="fill"
      height="auto"
      title="A signal as approximation plus details"
      caption="Top: the signal. Below, offset for legibility: the level-J approximation A_J, then the details D_J (coarsest) down to D_1 (finest), each reconstructed to full length with every other coefficient zeroed. The components add up to the signal exactly, and, because the transform is orthogonal, the coefficient energies add up to the signal's energy. Steps and kinks put detail energy at every level near the discontinuity; smooth parts go to the approximation."
      controls={
        <>
          <Choice label="signal" value={values.shape} onChange={(v) => set({ shape: v })} options={SHAPES} />
          <Choice label="wavelet" value={values.family} onChange={(v) => set({ family: v })} options={FAMILIES} />
          <NumberField
            label="levels J"
            value={values.levels}
            onChange={(v) => set({ levels: v })}
            min={1}
            max={5}
            step={1}
            integer
          />
        </>
      }
      readouts={[
        {
          label: 'energy share A, then D_J … D_1',
          value: [r.coeffEnergy[0], ...r.coeffEnergy.slice(1).reverse()]
            .map((e) => `${formatNumber((100 * e) / r.total)}%`)
            .join(', '),
        },
        { label: 'max reconstruction error', value: r.error.toExponential(1) },
      ]}
    >
      <ResponsiveChart aspect={720 / 420} narrowAspect={1} build={build} />
    </FigureFrame>
  )
}
