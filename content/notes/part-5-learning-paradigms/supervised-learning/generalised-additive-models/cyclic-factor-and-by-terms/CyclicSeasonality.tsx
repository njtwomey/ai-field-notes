import { useCallback, useMemo } from 'react'
import { cartesian, lines, points } from 'omai-render/charts'
import type { Figure } from 'omai-render/figure'
import { FigureFrame, NumberField, ResponsiveChart, useParams, useTokens } from 'omai-render/react'
import { formatNumber } from 'omai-render/theme'
import {
  addScaled,
  cholesky,
  cholSolve,
  crossprod,
  crossprodY,
  cyclicSecondDiff,
  diffMatrix,
  dot,
  gram,
  periodicRow,
  psplineRow,
  traceSolve,
} from '../_shared/terms-psplines'
import { Generator, keyFromPath } from 'omai-engine/random'
import { item, linspace, toFlat } from 'omai-engine/tensor'

const N = 200
const YEAR = 365
const NOISE = 1.5
// A seasonal cycle whose low point falls near the turn of the year, where the two ends of an ordinary spline meet.
const truth = (d: number) =>
  8 + 6 * Math.cos((2 * Math.PI * (d - 200)) / YEAR) + 1.5 * Math.sin((4 * Math.PI * d) / YEAR)
const GRID = toFlat(linspace(0, 2 * YEAR, 293))

export function CyclicSeasonality() {
  const { values, set } = useParams({ logLambda: 0, k: 12, seed: 7 })
  const tk = useTokens()

  const data = useMemo(() => {
    const r = new Generator(keyFromPath(0, values.seed))
    const day = Array.from({ length: N }, () => item(r.uniform([])) * YEAR)
    return { day, y: day.map((d) => truth(d) + NOISE * item(r.normal([]))) }
  }, [values.seed])

  const bases = useMemo(() => {
    const ordinary = data.day.map((d) => psplineRow(d, 0, YEAR, values.k))
    const cyclic = data.day.map((d) => periodicRow(d, 0, YEAR, values.k))
    return {
      ordinary: { G: crossprod(ordinary), b: crossprodY(ordinary, data.y), S: gram(diffMatrix(values.k, 2)) },
      cyclic: { G: crossprod(cyclic), b: crossprodY(cyclic, data.y), S: gram(cyclicSecondDiff(values.k)) },
    }
  }, [data, values.k])

  const lambda = 10 ** values.logLambda
  const fits = useMemo(() => {
    const fit = ({ G, b, S }: { G: number[][]; b: number[]; S: number[][] }) => {
      const L = cholesky(addScaled(G, [lambda, S]))
      return { beta: cholSolve(L, b), edf: traceSolve(L, G) }
    }
    return { ordinary: fit(bases.ordinary), cyclic: fit(bases.cyclic) }
  }, [bases, lambda])

  // Both fits are defined on one year; the second year repeats the first, as a model of day-of-year does.
  const ordinaryAt = (d: number) => dot(psplineRow(d % YEAR, 0, YEAR, values.k), fits.ordinary.beta)
  const cyclicAt = (d: number) => dot(periodicRow(d % YEAR, 0, YEAR, values.k), fits.cyclic.beta)
  const ordinaryEnd = dot(psplineRow(YEAR, 0, YEAR, values.k), fits.ordinary.beta)
  const jump = ordinaryAt(0) - ordinaryEnd
  const eps = 0.01
  const slopeJump =
    (ordinaryAt(eps) - ordinaryAt(0)) / eps -
    (ordinaryEnd - dot(psplineRow(YEAR - eps, 0, YEAR, values.k), fits.ordinary.beta)) / eps

  const ordinaryCurve = GRID.map(ordinaryAt)
  const cyclicCurve = GRID.map(cyclicAt)
  const build = useCallback(
    (fig: Figure) =>
      cartesian(
        [
          points([
            {
              name: 'data',
              x: [...data.day, ...data.day.map((d) => d + YEAR)],
              y: [...data.y, ...data.y],
              colour: tk.muted,
            },
          ]),
          lines([
            { name: 'ordinary spline', x: GRID, y: ordinaryCurve, colour: tk.tab0 },
            { name: 'cyclic spline', x: GRID, y: cyclicCurve, colour: tk.tab1 },
          ]),
        ],
        {
          figure: fig,
          x: { label: 'day (two years)', limits: [0, 2 * YEAR] },
          y: { label: 'y', limits: [-2, 18] },
        },
      ),
    [data, ordinaryCurve, cyclicCurve, tk],
  )

  return (
    <FigureFrame
      width="fill"
      height="auto"
      title="Day-of-year seasonality: cyclic versus ordinary spline"
      caption={
        <>
          Two hundred noisy observations of a seasonal cycle, plotted for two consecutive years because day of year
          wraps from 365 back to 0. Both fits use k evenly spaced cubic B-splines and a second-difference penalty. The
          ordinary spline treats 31 December and 1 January as the two far ends of its range, so it jumps where the years
          meet. The cyclic spline wraps its basis and its penalty around the circle, so its value, slope and curvature
          match at the join. As λ grows the cyclic fit flattens to the mean, while the ordinary fit tends to a straight
          line with a jump of its full rise at the boundary.
        </>
      }
      controls={
        <>
          <NumberField
            label="log₁₀ λ"
            value={values.logLambda}
            onChange={(v) => set({ logLambda: v })}
            min={-2}
            max={5}
            step={0.1}
            format={(v) => v.toFixed(1)}
          />
          <NumberField
            label="basis size k"
            value={values.k}
            onChange={(v) => set({ k: v })}
            min={6}
            max={24}
            step={1}
            integer
          />
          <NumberField label="seed" value={values.seed} onChange={(v) => set({ seed: v })} min={0} integer />
        </>
      }
      readouts={[
        { label: 'ordinary: jump f(0) − f(365)', value: formatNumber(jump) },
        { label: 'ordinary: slope jump per day', value: formatNumber(slopeJump) },
        { label: 'cyclic: jump', value: '0' },
        {
          label: 'edf ordinary, cyclic',
          value: `${formatNumber(fits.ordinary.edf)}, ${formatNumber(fits.cyclic.edf)}`,
        },
      ]}
    >
      <ResponsiveChart aspect={720 / 320} narrowAspect={1.3} build={build} />
    </FigureFrame>
  )
}
