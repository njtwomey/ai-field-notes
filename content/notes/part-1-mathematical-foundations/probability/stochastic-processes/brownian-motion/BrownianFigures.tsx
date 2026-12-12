import { useCallback, useMemo, useState } from 'react'
import { cartesian, type Curve, lines } from 'omai-render/charts'
import { extentOf, type Figure, niceRange, padRange, type Range, unionRange } from 'omai-render/figure'
import { FigureFrame, NumberField, ResponsiveChart, Select, useParams, useTokens } from 'omai-render/react'
import { formatNumber } from 'omai-render/theme'
import { Generator, keyFromPath } from 'omai-engine/random'
import { item, linspace, toFlat } from 'omai-engine/tensor'

const STEP_CHOICES = ['4', '16', '64', '256', '4096'] as const
type Steps = (typeof STEP_CHOICES)[number]
/** Longest walk drawn as an exact step function; longer walks are sampled at this many points for drawing only. */
const DRAWN_STEPS = 256
const T = toFlat(linspace(0, 1, 101))
const STEP_OPTIONS: { value: Steps; label: string }[] = STEP_CHOICES.map((s) => ({ value: s, label: s }))

/** An axis range that grows to cover each new fit of the data and never shrinks, so the axis holds still. */
function useHeldRange(fit: Range): Range {
  const [held, setHeld] = useState<Range>(fit)
  const next = unionRange([held, fit]) ?? fit
  if (next[0] !== held[0] || next[1] !== held[1]) setHeld(next)
  return next
}

/** Scaled simple random walks W(t) = S⌊nt⌋/√n on [0, 1]: jagged for small n, Brownian-looking for large n. */
export function ScaledWalks() {
  const tk = useTokens()
  const { values: state, set } = useParams({ steps: '16' as Steps, paths: 3 })
  const n = Number(state.steps)

  const count = state.paths

  const curves = useMemo((): Curve[] => {
    const many = count > 1
    const walks: { x: number[]; y: number[] }[] = []
    const stride = Math.max(1, n / DRAWN_STEPS)
    for (let p = 0; p < count; p++) {
      // Each walk has its own stream, so adding walks leaves the existing ones unchanged.
      const rs = new Generator(keyFromPath(0, 40 + p))
      const x = [0]
      const y = [0]
      let s = 0
      for (let k = 1; k <= n; k++) {
        s += item(rs.uniform([])) < 0.5 ? 1 : -1
        if (stride === 1) {
          // The walk is constant between steps, so draw it as a step function.
          x.push(k / n, k / n)
          y.push(y[y.length - 1], s / Math.sqrt(n))
        } else if (k % stride === 0) {
          x.push(k / n)
          y.push(s / Math.sqrt(n))
        }
      }
      walks.push({ x, y })
    }
    const faint = { colour: tk.muted, width: 1, opacity: 0.7, dash: 'dashed' as const }
    return [
      {
        name: many ? 'scaled walks' : 'scaled walk',
        // One series of all the walks, each ended by a break (NaN) so they are not joined.
        x: walks.flatMap((w) => [...w.x, NaN]),
        y: walks.flatMap((w) => [...w.y, NaN]),
        colour: tk.tab0,
        ...(many ? { width: 1, opacity: 0.45 } : {}),
      },
      { name: '+2√t', x: T, y: T.map((t) => 2 * Math.sqrt(t)), ...faint },
      { name: '−2√t', x: T, y: T.map((t) => -2 * Math.sqrt(t)), ...faint },
    ]
  }, [n, count, tk])

  const build = useCallback(
    (fig: Figure) =>
      cartesian([lines(curves)], {
        figure: fig,
        x: { label: 't', limits: [0, 1] },
        y: { label: 'W(t)', limits: [-3, 3] },
      }),
    [curves],
  )
  return (
    <FigureFrame
      width="fill"
      height="auto"
      title="Scaled random walks converge to Brownian motion"
      caption="Simple random walks with n steps of ±1, squeezed into time [0, 1] and scaled by 1/√n, drawn as light lines; the paths field sets how many. At every n the value at time t has mean 0 and variance ⌊nt⌋/n ≈ t; the dashed curves are ±2√t, and about 95% of the walks lie between them at any t. As n grows the steps vanish and the paths take the rough, self-similar look of Brownian motion. Walks with more than 256 steps are drawn at 256 evenly spaced times."
      controls={
        <>
          <Select label="steps n" value={state.steps} options={STEP_OPTIONS} onChange={(v) => set({ steps: v })} />
          <NumberField
            label="paths"
            value={state.paths}
            onChange={(v) => set({ paths: v })}
            min={1}
            max={30}
            step={1}
            integer
          />
        </>
      }
      readouts={[{ label: 'step size in space 1/√n', value: formatNumber(1 / Math.sqrt(n)) }]}
    >
      <ResponsiveChart aspect={720 / 300} narrowAspect={1.4} build={build} />
    </FigureFrame>
  )
}

const FINE = 2 ** 14

/**
 * One Brownian path on a fine grid, sampled on a coarser partition with 2^k intervals. The sum of squared increments
 * settles at t = 1 (quadratic variation); the sum of absolute increments grows like √(2^k) (infinite total variation).
 */
export function QuadraticVariation() {
  const tk = useTokens()
  const { values: state, set } = useParams({ k: 4 })
  const path = useMemo(() => {
    const rs = new Generator(11)
    const b = new Float64Array(FINE + 1)
    const sd = Math.sqrt(1 / FINE)
    for (let i = 1; i <= FINE; i++) b[i] = b[i - 1] + sd * item(rs.normal([]))
    return b
  }, [])

  const m = 2 ** state.k
  const {
    curves,
    qv,
    tv,
    ys: allY,
  } = useMemo(() => {
    const stride = FINE / m
    let q = 0
    let v = 0
    const xs: number[] = []
    const ys: number[] = []
    for (let j = 0; j <= m; j++) {
      xs.push(j / m)
      ys.push(path[j * stride])
      if (j > 0) {
        const d = path[j * stride] - path[(j - 1) * stride]
        q += d * d
        v += Math.abs(d)
      }
    }
    // Draw the fine path thinned to 2048 points; it is the background the partition samples.
    const thin = 8
    const fx: number[] = []
    const fy: number[] = []
    for (let i = 0; i <= FINE; i += thin) {
      fx.push(i / FINE)
      fy.push(path[i])
    }
    const c: Curve[] = [
      { name: 'Brownian path', x: fx, y: fy, colour: tk.muted, width: 1, opacity: 0.7 },
      { name: `partition with ${m} intervals`, x: xs, y: ys, colour: tk.tab0 },
    ]
    return { curves: c, qv: q, tv: v, ys: [...fy, ...ys] }
  }, [path, m, tk])

  const yRange = useHeldRange(niceRange(padRange(extentOf(allY) ?? [-1, 1], 0.04)))
  const build = useCallback(
    (fig: Figure) =>
      cartesian([lines(curves)], {
        figure: fig,
        x: { label: 't', limits: [0, 1] },
        y: { label: 'B(t)', limits: yRange },
      }),
    [curves, yRange],
  )
  return (
    <FigureFrame
      width="fill"
      height="auto"
      title="Quadratic variation of a Brownian path"
      caption="A Brownian path on [0, 1] and its values on a partition into 2ᵏ equal intervals. As the partition refines, the sum of squared increments settles at 1, the length of the time interval. The sum of absolute increments keeps growing like √(2ᵏ · 2/π): the path has infinite length."
      controls={
        <NumberField
          label="k (2ᵏ intervals)"
          value={state.k}
          onChange={(v) => set({ k: v })}
          min={1}
          max={14}
          step={1}
          integer
        />
      }
      readouts={[
        { label: 'Σ (ΔB)²', value: formatNumber(qv) },
        { label: 'Σ |ΔB|', value: formatNumber(tv) },
        { label: '√(2ᵏ · 2/π)', value: formatNumber(Math.sqrt((m * 2) / Math.PI)) },
      ]}
    >
      <ResponsiveChart aspect={720 / 300} narrowAspect={1.4} build={build} />
    </FigureFrame>
  )
}
