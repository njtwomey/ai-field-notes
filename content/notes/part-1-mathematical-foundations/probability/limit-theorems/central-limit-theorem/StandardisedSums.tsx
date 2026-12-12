import { useCallback, useMemo, useState } from 'react'
import { cartesian, histogram, lines } from 'omai-render/charts'
import { type Figure, niceRange, type Range, unionRange } from 'omai-render/figure'
import { Choice, FigureFrame, NumberField, ResponsiveChart, useParams, useTokens } from 'omai-render/react'
import { formatNumber } from 'omai-render/theme'
import { Generator } from 'omai-engine/random'
import { ndtr, normalPdf } from 'omai-engine/numerics/special'
import { item, linspace, toFlat } from 'omai-engine/tensor'

/** An axis range that grows to cover each new fit of the data and never shrinks, so the axis holds still. */
function useHeldRange(fit: Range): Range {
  const [held, setHeld] = useState<Range>(fit)
  const next = unionRange([held, fit]) ?? fit
  if (next[0] !== held[0] || next[1] !== held[1]) setHeld(next)
  return next
}

type DistId = 'uniform' | 'exponential' | 'lognormal'

type Law = {
  label: string
  mean: number
  sd: number
  skew: number
  /** E|X − μ|³ / σ³, the ratio in the Berry–Esseen bound. */
  rho: number
  draw: (r: Generator) => number
}

const LAWS: Record<DistId, Law> = {
  uniform: {
    label: 'uniform',
    mean: 0.5,
    sd: Math.sqrt(1 / 12),
    skew: 0,
    rho: 1.299,
    draw: (r) => item(r.uniform([])),
  },
  exponential: {
    label: 'exponential',
    mean: 1,
    sd: 1,
    skew: 2,
    rho: 2.415,
    draw: (r) => -Math.log(1 - item(r.uniform([]))),
  },
  lognormal: {
    label: 'log-normal',
    mean: Math.exp(0.5),
    sd: Math.sqrt((Math.E - 1) * Math.E),
    skew: 6.185,
    rho: 6.35,
    draw: (r) => Math.exp(item(r.normal([]))),
  },
}

const REPS = 20000
const MAX_N = 60
/** Shevtsova's constant for identically distributed summands. */
const BERRY_ESSEEN_C = 0.4748
const LO = -4
const HI = 4
const BINS = 64
const WIDTH = (HI - LO) / BINS
const CENTRES = Array.from({ length: BINS }, (_, i) => LO + (i + 0.5) * WIDTH)
const GRID = toFlat(linspace(LO, HI, 200))
const NORMAL = toFlat(normalPdf(GRID))
/** Bars 0.8 of a bin wide, as weighted bins with empty gaps between. */
const BAR_EDGES = CENTRES.flatMap((c) => [c - 0.4 * WIDTH, c + 0.4 * WIDTH])
const BAR_CENTRES = BAR_EDGES.slice(0, -1).map((e, i) => (e + (BAR_EDGES[i + 1] ?? e)) / 2)

/** Histogram of standardised sums of n draws against the standard normal density. */
export function StandardisedSums() {
  const tk = useTokens()
  const { values: state, set } = useParams({ id: 'exponential' as DistId, n: 1 })
  const law = LAWS[state.id]

  // Partial sums for every replicate and every n up to MAX_N, simulated once per distribution.
  const sums = useMemo(() => {
    const r = new Generator(7)
    const out = new Float64Array(REPS * MAX_N)
    for (let k = 0; k < REPS; k++) {
      let s = 0
      for (let j = 0; j < MAX_N; j++) {
        s += law.draw(r)
        out[k * MAX_N + j] = s
      }
    }
    return out
  }, [law])

  const { heights, ks } = useMemo(() => {
    const z = new Float64Array(REPS)
    const scale = law.sd * Math.sqrt(state.n)
    for (let k = 0; k < REPS; k++) z[k] = (sums[k * MAX_N + state.n - 1] - state.n * law.mean) / scale
    const counts = new Array<number>(BINS).fill(0)
    for (const v of z) {
      const b = Math.floor((v - LO) / WIDTH)
      if (b >= 0 && b < BINS) counts[b]++
    }
    // Kolmogorov distance between the empirical distribution of the standardised sums and Φ.
    const sorted = Float64Array.from(z).sort()
    const phis = toFlat(ndtr(sorted))
    let d = 0
    for (let k = 0; k < REPS; k++) {
      const phi = phis[k] ?? 0
      d = Math.max(d, Math.abs((k + 1) / REPS - phi), Math.abs(k / REPS - phi))
    }
    return { heights: counts.map((c) => c / (REPS * WIDTH)), ks: d }
  }, [sums, law, state.n])

  const top = useHeldRange(niceRange([0, Math.max(0.45, ...heights) * 1.04]))

  const build = useCallback(
    (fig: Figure) =>
      cartesian(
        [
          histogram(BAR_CENTRES, {
            bins: BAR_EDGES,
            weights: heights.flatMap((h) => [h, 0]).slice(0, -1),
            name: 'standardised sums',
            colour: tk.tab0,
          }),
          lines([{ name: 'standard normal', x: GRID, y: NORMAL, colour: tk.fg }]),
        ],
        { figure: fig, x: { label: 'standardised sum z', limits: [LO, HI] }, y: { label: 'density', limits: top } },
      ),
    [heights, top, tk],
  )

  return (
    <FigureFrame
      width="fill"
      height="auto"
      title="Standardised sums approach the normal"
      caption="Histogram of (Sₙ − nμ)/(σ√n) over 20,000 simulated sums of n draws, with the standard normal density. The uniform sum looks normal by n ≈ 5. The exponential needs tens of draws, and the heavily skewed log-normal needs far more. The distance to the normal shrinks like skewness/√n."
      controls={
        <>
          <Choice
            label="distribution of one draw"
            value={state.id}
            onChange={(id) => set({ id })}
            options={(Object.keys(LAWS) as DistId[]).map((k) => ({ value: k, label: LAWS[k].label }))}
            width="auto"
          />
          <NumberField
            label="n (draws per sum)"
            value={state.n}
            onChange={(n) => set({ n })}
            min={1}
            max={MAX_N}
            integer
          />
        </>
      }
      readouts={[
        { label: 'skewness of the sum', value: formatNumber(law.skew / Math.sqrt(state.n)) },
        { label: 'sup |Fₙ − Φ| (simulated)', value: formatNumber(ks) },
        { label: 'Berry–Esseen bound', value: formatNumber((BERRY_ESSEEN_C * law.rho) / Math.sqrt(state.n)) },
      ]}
    >
      <ResponsiveChart aspect={720 / 320} narrowAspect={1.4} build={build} />
    </FigureFrame>
  )
}
