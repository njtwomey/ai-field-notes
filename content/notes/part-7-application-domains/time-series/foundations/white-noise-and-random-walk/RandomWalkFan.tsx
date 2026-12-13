import { useCallback, useMemo } from 'react'
import { cartesian, lines } from 'omai-render/charts'
import { extentOf, type Figure, niceRange, padRange } from 'omai-render/figure'
import { FigureFrame, NumberField, ResponsiveChart, useParams, useTokens, useHeldRange } from 'omai-render/react'
import { formatNumber } from 'omai-render/theme'
import { Generator, keyFromPath } from 'omai-engine/random'
import { item } from 'omai-engine/tensor'

const T = 200
const TIMES = Array.from({ length: T }, (_, t) => t + 1)

/** Paths of x_t = δ + φx_{t−1} + ε_t from x_0 = 0: a stationary AR(1) for φ < 1, a random walk at φ = 1. */
export function RandomWalkFan() {
  const t = useTokens()
  const { values, set } = useParams({ phi: 1, drift: 0, count: 15, seed: 1 })
  const { phi, drift, count, seed } = values

  const r = useMemo(() => {
    // Path k has its own stream, so adding paths leaves the existing ones unchanged.
    const paths = Array.from({ length: count }, (_, k) => {
      const g = new Generator(keyFromPath(0, seed * 1000 + k))
      let x = 0
      return TIMES.map(() => (x = drift + phi * x + item(g.normal([]))))
    })
    // Mean and variance of x_t from x_0 = 0: sums of the geometric series in φ and φ².
    let m = 0
    let v = 0
    const mean: number[] = []
    const sd: number[] = []
    for (let s = 0; s < T; s++) {
      m = drift + phi * m
      v = phi * phi * v + 1
      mean.push(m)
      sd.push(Math.sqrt(v))
    }
    // All paths as one curve broken by NaN, so the legend has one entry.
    const joinedX = paths.flatMap((_, k) => (k === 0 ? TIMES : [Number.NaN, ...TIMES]))
    const joinedY = paths.flatMap((p, k) => (k === 0 ? p : [Number.NaN, ...p]))
    const upper = mean.map((u, s) => u + 2 * sd[s])
    const lower = mean.map((u, s) => u - 2 * sd[s])
    return { paths, joinedX, joinedY, mean, upper, lower, sdEnd: sd[T - 1], sd10: sd[9] }
  }, [phi, drift, seed, count])

  const many = count > 1
  const yRange = useHeldRange(
    niceRange(padRange(extentOf([...r.joinedY.filter(Number.isFinite), ...r.upper, ...r.lower]) ?? [-1, 1], 0.04)),
  )
  const build = useCallback(
    (fig: Figure) =>
      cartesian(
        [
          lines([
            {
              name: many ? 'sample paths' : 'sample path',
              x: r.joinedX,
              y: r.joinedY,
              colour: t.tab0,
              ...(many ? { width: 1, opacity: 0.45 } : { width: 2 }),
            },
            { name: 'mean', x: TIMES, y: r.mean, colour: t.fg, width: 2, dash: 'dashed' },
            {
              name: 'mean $\\pm$ 2 sd',
              x: [...TIMES, Number.NaN, ...TIMES],
              y: [...r.upper, Number.NaN, ...r.lower],
              colour: t.tab1,
              width: 2,
              dash: 'dashed',
            },
          ]),
        ],
        { figure: fig, x: { label: '$t$', limits: [0, T + 1] }, y: { label: '$x_t$', limits: yRange } },
      ),
    [r, t, many, yRange],
  )

  const limit = phi < 1 ? formatNumber(1 / Math.sqrt(1 - phi ** 2)) : '∞ (grows as √t)'
  return (
    <FigureFrame
      width="fill"
      height="auto"
      title="From AR(1) to a random walk"
      caption="Sample paths of $x_t = \delta + \phi x_{t-1} + \varepsilon_t$, all started at $x_0 = 0$, with unit-variance Gaussian shocks, drawn as light lines; the paths slider sets how many. The dashed lines are the mean and the mean $\pm$ 2 standard deviations at each $t$. For $\phi < 1$ the band stops widening at $\pm 2/\sqrt{1 - \phi^2}$ and the paths keep returning to the mean: the process forgets its start. At $\phi = 1$ the process is a random walk, the band widens as $\sqrt{t}$ and never stabilises, and a drift $\delta$ adds a straight-line trend $\delta t$."
      controls={
        <>
          <NumberField label="$\phi$" value={phi} onChange={(v) => set({ phi: v })} min={0} max={1} step={0.01} />
          <NumberField
            label="drift $\delta$"
            value={drift}
            onChange={(v) => set({ drift: v })}
            min={-0.3}
            max={0.3}
            step={0.01}
          />
          <NumberField
            label="paths"
            value={count}
            onChange={(v) => set({ count: v })}
            min={1}
            max={50}
            step={1}
            integer
          />
          <NumberField label="seed" value={seed} onChange={(v) => set({ seed: v })} min={1} max={30} step={1} integer />
        </>
      }
      readouts={[
        { label: 'sd of $x_{10}$', value: formatNumber(r.sd10) },
        { label: 'sd of $x_{200}$', value: formatNumber(r.sdEnd) },
        { label: 'limiting sd $1/\\sqrt{1 - \\phi^2}$', value: limit },
      ]}
    >
      <ResponsiveChart aspect={720 / 320} narrowAspect={1.4} build={build} />
    </FigureFrame>
  )
}
