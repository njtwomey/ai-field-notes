import { useCallback, useMemo, useState } from 'react'
import { Button } from '@/components/ui/button'
import { cartesian, type Curve, lines, points } from 'omai-render/charts'
import type { Figure } from 'omai-render/figure'
import {
  DraggablePoints,
  FigureFrame,
  inBox,
  NumberField,
  ResponsiveChart,
  Toggle,
  useParams,
  useTokens,
  Select,
} from 'omai-render/react'
import { formatNumber } from 'omai-render/theme'
import {
  KERNEL_OPTIONS,
  addDiagonal,
  cholesky,
  makeKernel,
  posterior,
  samplesFromFactor,
  type KernelName,
} from '../_shared/gp'
import { Generator, keyFromPath } from 'omai-engine/random'
import { item, linspace, toFlat } from 'omai-engine/tensor'

const GRID = toFlat(linspace(-5, 5, 101))
const X_RANGE: [number, number] = [-5, 5]
const Y_RANGE: [number, number] = [-3, 3]
const INITIAL: [number, number][] = [
  [-4, -1.2],
  [-2.5, 0.6],
  [-1, 1.1],
  [0.5, 0.2],
  [2, -0.8],
  [3.2, -0.3],
  [4.2, 0.9],
  [-3.2, -0.2],
]
const MAX_SAMPLES = 30
/**
 * Fixed standard normals, so posterior samples deform smoothly instead of jumping when a parameter moves. Draw k has
 * its own stream, so raising the count adds draws without changing the earlier ones.
 */
const NORMALS = Array.from({ length: MAX_SAMPLES }, (_, k) => {
  const g = new Generator(keyFromPath(0, 11 * 1000 + k))
  return GRID.map(() => item(g.normal([])))
})

/** The draws as one curve, joined with breaks, so the legend has one entry for them. */
function joined(draws: number[][]): { x: number[]; y: number[] } {
  const x: number[] = []
  const y: number[] = []
  draws.forEach((d, k) => {
    if (k > 0) {
      x.push(NaN)
      y.push(NaN)
    }
    x.push(...GRID)
    y.push(...d)
  })
  return { x, y }
}

/** GP regression on draggable training points: posterior mean, a band of ±2 posterior sd of f, and samples. */
export function GpRegression() {
  const t = useTokens()
  const [pts, setPoints] = useState<[number, number][]>(INITIAL)
  const { values: state, set } = useParams({
    name: 'se' as KernelName,
    sf: 1,
    sn: 0.1,
    showSamples: true as boolean,
    n: 5,
    ell: 1,
    count: MAX_SAMPLES,
  })
  const ell = state.ell
  const data = useMemo(() => pts.slice(0, state.n), [pts, state.n])

  const r = useMemo(() => {
    const k = makeKernel(state.name, { ell, sf: state.sf, period: 3 })
    const x = data.map((p) => p[0])
    const y = data.map((p) => p[1])
    const post = posterior(k, x, y, state.sn ** 2, GRID, true)
    // The Cholesky factor is computed once per posterior; changing the number of draws reuses it.
    const factor = cholesky(addDiagonal(post.covariance!, 1e-6))
    const sd = post.variance.map(Math.sqrt)
    const meanSd = sd.reduce((s, v) => s + v, 0) / sd.length
    return { post, factor, sd, meanSd }
  }, [data, state.name, ell, state.sf, state.sn])
  const draws = useMemo(
    () => (state.showSamples ? samplesFromFactor(r.post.mean, r.factor, NORMALS.slice(0, state.count)) : []),
    [r, state.count, state.showSamples],
  )
  const many = draws.length > 1

  const build = useCallback(
    (fig: Figure) => {
      const curves: Curve[] = []
      if (draws.length > 0)
        curves.push({
          name: many ? 'posterior samples' : 'posterior sample',
          ...joined(draws),
          colour: t.tab2,
          ...(many ? { width: 1, opacity: 0.45 } : {}),
        })
      curves.push(
        {
          name: 'mean + 2 sd',
          x: GRID,
          y: r.post.mean.map((m, i) => m + 2 * r.sd[i]),
          colour: t.tab0,
          dash: 'dashed',
        },
        {
          name: 'mean − 2 sd',
          x: GRID,
          y: r.post.mean.map((m, i) => m - 2 * r.sd[i]),
          colour: t.tab0,
          dash: 'dashed',
        },
        { name: 'posterior mean', x: GRID, y: r.post.mean, colour: t.tab0 },
      )
      return cartesian(
        [
          lines(curves),
          points([{ name: 'training data', x: data.map((p) => p[0]), y: data.map((p) => p[1]), colour: t.tab1 }]),
        ],
        { figure: fig, x: { label: '$x$', limits: X_RANGE }, y: { label: '$f(x)$', limits: Y_RANGE } },
      )
    },
    [draws, many, r, data, t],
  )

  return (
    <FigureFrame
      width="fill"
      height="auto"
      title="Gaussian process regression"
      caption="Drag the training points. The solid line is the posterior mean, the dashed lines are two posterior standard deviations of $f$ either side of it, and the light curves are functions drawn from the posterior; the draws field sets how many. Near the data the band narrows to about the noise level; far from it the band returns to the prior's $\pm 2\sigma_f$ and the mean returns to zero. A short length-scale lets the function turn quickly and forget the data within a short distance. Matérn 1/2 gives rough, continuous but nowhere-differentiable samples; the periodic kernel (period 3) repeats the data."
      controls={
        <>
          <Select label="kernel" value={state.name} options={KERNEL_OPTIONS} onChange={(name) => set({ name })} />
          <NumberField
            label="signal sd $\sigma_f$"
            value={state.sf}
            onChange={(sf) => set({ sf })}
            min={0.2}
            max={2}
            step={0.05}
          />
          <NumberField
            label="noise sd $\sigma_n$"
            value={state.sn}
            onChange={(sn) => set({ sn })}
            min={0.01}
            max={1}
            step={0.01}
          />
          <Toggle
            label="posterior samples"
            value={state.showSamples}
            onChange={(showSamples) => set({ showSamples })}
          />
          <NumberField
            label="training points N"
            value={state.n}
            onChange={(n) => set({ n })}
            min={1}
            max={INITIAL.length}
            step={1}
            integer
          />
          <NumberField
            label="length-scale $\ell$"
            value={state.ell}
            onChange={(v) => set({ ell: v })}
            min={0.06}
            max={10}
            log
            ladder={[0.1, 0.3, 1, 3, 10]}
          />
          {state.showSamples && (
            <NumberField
              label="draws"
              value={state.count}
              onChange={(count) => set({ count })}
              min={1}
              max={MAX_SAMPLES}
              step={1}
              integer
              ladder={[1, 5, 10, MAX_SAMPLES]}
            />
          )}
          <Button variant="outline" size="sm" onClick={() => setPoints(INITIAL)}>
            Reset points
          </Button>
        </>
      }
      readouts={[
        { label: 'mean posterior sd over the plot', value: formatNumber(r.meanSd) },
        { label: 'prior sd $\\sigma_f$', value: formatNumber(state.sf) },
      ]}
    >
      <ResponsiveChart
        aspect={720 / 380}
        narrowAspect={1.3}
        build={build}
        overlay={
          <DraggablePoints
            points={data}
            constrain={inBox([-4.9, 4.9], [-2.9, 2.9])}
            onChange={(next) =>
              setPoints((prev) =>
                prev.map((q, j): [number, number] => (j < next.length ? [next[j][0], next[j][1]] : q)),
              )
            }
            colour={t.tab1}
            labels={data.map((_, i) => `point ${i + 1}`)}
          />
        }
      />
    </FigureFrame>
  )
}
