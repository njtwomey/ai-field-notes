import { useCallback, useMemo, useState, type ReactNode } from 'react'
import { cartesian, heatmap, lines, points, type Curve, type Layer, type PointSet } from 'omai-render/charts'
import type { Figure } from 'omai-render/figure'
import {
  DraggablePoints,
  FigureFrame,
  inBox,
  NumberField,
  ResponsiveChart,
  useParams,
  useTokens,
} from 'omai-render/react'
import { formatNumber } from 'omai-render/theme'
import palette from '@design/palette.json'
import { bayesianLinearFit, designOf, priorPosterior } from 'omai-engine/linear'
import { cholesky } from 'omai-engine/numerics/linalg'
import { Generator, keyFromPath } from 'omai-engine/random'
import { item, linspace, toArray, toFlat } from 'omai-engine/tensor'

/** Prior precision α and noise precision β, as in Bishop's straight-line example. */
const ALPHA = 2
const BETA = 25
const MAX_POINTS = 20
const GRID = toFlat(linspace(-1, 1, 41))
const LINE_X = [-1, 1]
const MAX_SAMPLES = 50

/**
 * Sequential Bayesian learning of a straight line y = w₀ + w₁x. The posterior over (w₀, w₁) after n points is the
 * prior for point n + 1; lines drawn from it close in on the data.
 */
/** One weight-space map: a relative density on the (w₀, w₁) grid, with an optional overlay of handles. */
function WeightMap({ z, overlay, layers }: { z: number[][]; overlay?: ReactNode; layers?: Layer[] }) {
  const surface = useMemo(
    () => heatmap(z, { x: GRID, y: GRID, ramp: palette.sequential, range: [0, 1], label: 'relative density' }),
    [z],
  )
  const build = useCallback(
    (fig: Figure) =>
      cartesian([surface, ...(layers ?? [])], {
        figure: fig,
        x: { label: '$w_0$ (intercept)', limits: [-1, 1] },
        y: { label: '$w_1$ (slope)', limits: [-1, 1] },
      }),
    [surface, layers],
  )
  return (
    <ResponsiveChart className="min-w-0" aspect={720 / 300} narrowAspect={350 / 300} build={build} overlay={overlay} />
  )
}

/**
 * Sequential Bayesian learning of a straight line y = w₀ + w₁x. The posterior over (w₀, w₁) after n points is the
 * prior for point n + 1; lines drawn from it close in on the data.
 */
export function SequentialLearning() {
  const t = useTokens()
  const { values: state, set } = useParams({ n: 0, count: 6, seed: 2 })
  // Seed 2 starts with typical points; seed 1 opens with a 3.4σ outlier, a misleading first step.
  const [truth, setTruth] = useState<[number, number]>([-0.3, 0.5])

  // Inputs and unit noise are fixed per seed, so dragging the true line moves the data without reshuffling it.
  const draws = useMemo(() => {
    const g = new Generator(keyFromPath(0, state.seed))
    return Array.from({ length: MAX_POINTS }, () => ({ x: 2 * item(g.uniform([])) - 1, e: item(g.normal([])) }))
  }, [state.seed])
  const data = useMemo(
    () => draws.slice(0, state.n).map((d) => ({ x: d.x, y: truth[0] + truth[1] * d.x + d.e / Math.sqrt(BETA) })),
    [draws, state.n, truth],
  )

  const r = useMemo(() => {
    const fit = (pts: typeof data) =>
      pts.length
        ? bayesianLinearFit(designOf({ x: pts.map((d) => [1, d.x]), y: pts.map((d) => d.y) }, 'SequentialLearning'), {
            alpha: ALPHA,
            beta: BETA,
          })
        : priorPosterior(2, { alpha: ALPHA, beta: BETA })
    // Unnormalised Gaussian density exp(−½ dᵀ A d) on the grid, which peaks at 1 at the mean.
    const density = (post: ReturnType<typeof fit>) => {
      const [[a, b], [, c]] = post.precision
      return GRID.map((w1) =>
        GRID.map((w0) => {
          const d0 = w0 - post.mean[0]
          const d1 = w1 - post.mean[1]
          return Math.exp(-0.5 * (a * d0 * d0 + 2 * b * d0 * d1 + c * d1 * d1))
        }),
      )
    }
    const post = fit(data)
    // The prior for the newest point is the posterior after all the earlier ones.
    const prior = fit(data.slice(0, -1))
    // Likelihood of the newest point as a function of the weights: exp(−β/2 (y − w₀ − w₁x)²), a ridge along the lines
    // through that point. Scaled to peak at 1 like the other panels.
    const last = data.at(-1)
    const likelihood = last
      ? GRID.map((w1) => GRID.map((w0) => Math.exp(-0.5 * BETA * (last.y - w0 - w1 * last.x) ** 2)))
      : undefined
    // The posterior covariance S = A⁻¹.
    const cov = post.covariance
    return { post, z: density(post), prior: density(prior), likelihood, cov, last }
  }, [data])

  // Sample k uses its own stream, so raising the count adds lines without moving the earlier ones. Samples are
  // m + L z with S = L Lᵀ.
  const sampled = useMemo(() => {
    const l = toArray(cholesky(r.cov)) as number[][]
    return Array.from({ length: state.count }, (_, k) => {
      const g = new Generator(keyFromPath(0, (1000 + state.seed) * 1000 + k))
      const [z0, z1] = [item(g.normal([])), item(g.normal([]))]
      return [r.post.mean[0] + l[0][0] * z0, r.post.mean[1] + l[1][0] * z0 + l[1][1] * z1]
    })
  }, [r, state.seed, state.count])
  const many = sampled.length > 1

  const buildLines = useCallback(
    (fig: Figure) => {
      // The samples as one NaN-broken curve, so the legend shows a single entry that toggles every sample.
      const samples: Curve = {
        name: 'samples from the posterior',
        x: sampled.flatMap(() => [...LINE_X, NaN]),
        y: sampled.flatMap((w) => [...LINE_X.map((x) => w[0] + w[1] * x), NaN]),
        colour: t.tab0,
        ...(many ? { width: 1, opacity: 0.45 } : {}),
      }
      const sets: PointSet[] = [
        { name: 'data', x: data.map((d) => d.x), y: data.map((d) => d.y), colour: t.tab1 },
        ...(r.last
          ? [{ name: 'newest point', x: [r.last.x], y: [r.last.y], colour: t.fg, symbol: 'diamond', size: 12 }]
          : []),
      ]
      return cartesian(
        [
          lines([
            samples,
            {
              name: 'true line',
              x: LINE_X,
              y: LINE_X.map((x) => truth[0] + truth[1] * x),
              colour: t.tab2,
              dash: 'dashed',
            },
          ]),
          points(sets),
        ],
        { figure: fig, x: { label: '$x$', limits: [-1, 1] }, y: { label: '$y$', limits: [-1.5, 1.5] } },
      )
    },
    [sampled, many, data, r.last, truth, t],
  )
  const truthLabel = useMemo(
    () => [
      points([
        {
          x: [truth[0]],
          y: [truth[1]],
          symbol: 'none',
          labels: ['true weights'],
          labelOffset: [8, -10],
          labelColour: t.fg,
        },
      ]),
    ],
    [truth, t],
  )

  const sd = [Math.sqrt(r.cov[0][0]), Math.sqrt(r.cov[1][1])]
  const panel = (title: string, body: ReactNode) => (
    <div className="min-w-0 space-y-1">
      <div className="text-center text-xs text-muted-foreground">{title}</div>
      {body}
    </div>
  )

  return (
    <FigureFrame
      width="fill"
      height="auto"
      title="Learning a line one point at a time"
      caption="Bayes' theorem one point at a time, over the intercept $w_0$ and slope $w_1$ (dark = probable), with prior $\mathcal{N}(\mathbf{0}, 0.5\,\mathbf{I})$ and noise precision $\beta = 25$. Top left: the prior, which is the posterior from the earlier points. Top right: the likelihood of the newest point, a band of lines passing near it. Bottom left: their product, the new posterior. Bottom right: lines drawn from the posterior (thin blue; the draws field sets how many), with the data (orange), the true line (dashed green) and the newest point (ink diamond). Step through the points with the points-observed field; each posterior becomes the next prior. Drag the true weights on the posterior to move the line that generates the data."
      controls={
        <>
          <NumberField
            label="points observed"
            integer
            value={state.n}
            onChange={(v) => set({ n: v })}
            min={0}
            max={MAX_POINTS}
            step={1}
          />
          <NumberField
            label="draws"
            integer
            value={state.count}
            onChange={(v) => set({ count: v })}
            min={1}
            max={MAX_SAMPLES}
            step={1}
          />
          <NumberField
            label="seed"
            integer
            value={state.seed}
            onChange={(v) => set({ seed: v })}
            min={1}
            max={20}
            step={1}
          />
        </>
      }
      readouts={[
        {
          label: 'posterior mean (w₀, w₁)',
          value: `(${formatNumber(r.post.mean[0])}, ${formatNumber(r.post.mean[1])})`,
        },
        { label: 'posterior sd', value: `(${formatNumber(sd[0])}, ${formatNumber(sd[1])})` },
        { label: 'correlation', value: formatNumber(r.cov[0][1] / (sd[0] * sd[1])) },
      ]}
    >
      <div className="grid gap-x-4 gap-y-6 md:grid-cols-2">
        {panel(
          state.n === 0 ? 'prior' : `prior: the posterior after ${state.n - 1} point${state.n === 2 ? '' : 's'}`,
          <WeightMap z={r.prior} />,
        )}
        {panel(
          'likelihood of the newest point',
          r.likelihood ? (
            <WeightMap z={r.likelihood} />
          ) : (
            <div className="flex h-[300px] items-center justify-center rounded-md border border-dashed text-sm text-muted-foreground">
              No points observed yet
            </div>
          ),
        )}
        {panel(
          `posterior after ${state.n} point${state.n === 1 ? '' : 's'} = prior × likelihood, normalised`,
          <WeightMap
            z={r.z}
            layers={truthLabel}
            overlay={
              <DraggablePoints
                points={[truth]}
                labels={['true weights']}
                colour={t.tab3}
                constrain={inBox([-1, 1], [-1, 1])}
                onChange={(p) => {
                  const q = p[0]
                  if (q) setTruth([Math.max(-1, Math.min(1, q[0])), Math.max(-1, Math.min(1, q[1]))])
                }}
              />
            }
          />,
        )}
        {panel(
          'lines drawn from the posterior',
          <ResponsiveChart className="min-w-0" aspect={720 / 300} narrowAspect={350 / 300} build={buildLines} />,
        )}
      </div>
    </FigureFrame>
  )
}
