import { useCallback, useMemo } from 'react'
import palette from '@design/palette.json'
import { cartesian, contours, heatmap, lines, points } from 'omai-render/charts'
import type { Figure } from 'omai-render/figure'
import {
  DraggablePoints,
  FigureFrame,
  inBox,
  NumberField,
  ResponsiveChart,
  useColourMode,
  useParams,
  useTokens,
} from 'omai-render/react'
import { formatNumber } from 'omai-render/theme'
import { makeBlobs } from 'omai-engine/datasets'
import { keyFromPath } from 'omai-engine/random'
import { linspace, toArray, toFlat } from 'omai-engine/tensor'
import { laplaceLogistic, latentMoments, posteriorDraws, predictive, type Rows } from '../_shared/bayesian-logistic'

const BOX = 5
const G = toFlat(linspace(-BOX, BOX, 51))
const GRID: Rows = G.flatMap((b) => G.map((a) => [a, b]))
const LEVELS = [0.1, 0.25, 0.5, 0.75, 0.9]
/** Draws behind the Monte Carlo readout at the query point. */
const READOUT_DRAWS = 4000
const clamp = (v: number) => Math.min(BOX - 0.3, Math.max(-BOX + 0.3, v))

/** The part of the line w0 + w1 x1 + w2 x2 = 0 inside the box, as two end points (none if it misses the box). */
function boundary([w0, w1, w2]: number[]): { x: number[]; y: number[] } {
  if (Math.abs(w2) >= Math.abs(w1)) {
    if (w2 === 0) return { x: [], y: [] }
    return { x: [-BOX, BOX], y: [-BOX, BOX].map((a) => -(w0 + w1 * a) / w2) }
  }
  return { x: [-BOX, BOX].map((b) => -(w0 + w2 * b) / w1), y: [-BOX, BOX] }
}

/** A flat field over GRID (x fastest) as rows, row 0 at the bottom. */
const asRows = (v: number[]) => G.map((_, r) => v.slice(r * G.length, (r + 1) * G.length))

/**
 * Bayesian logistic regression on two Gaussian classes by the Laplace approximation: the plug-in probability of the
 * posterior mode beside the predictive probability averaged over the posterior, with weight vectors drawn from the
 * posterior as thin boundary lines and a draggable query point.
 */
export function LaplacePredictive() {
  const t = useTokens()
  const mode = useColourMode()
  const { values, set } = useParams({ priorSd: 3, perClass: 10, draws: 20, seed: 1, qx: 3, qy: -3 })

  const data = useMemo(() => {
    const { data: d } = makeBlobs(keyFromPath(0, values.seed), {
      centers: [
        [-1, -1],
        [1, 1],
      ],
      counts: [values.perClass, values.perClass],
      sd: 1,
    })
    return { x: toArray(d.x) as Rows, y: toFlat(d.y) }
  }, [values.seed, values.perClass])

  const post = useMemo(() => laplaceLogistic(data.x, data.y, values.priorSd ** 2), [data, values.priorSd])

  const fields = useMemo(
    () => ({ plugin: predictive(post, GRID, 'plugin'), bayes: predictive(post, GRID, 'probit') }),
    [post],
  )

  const lineDraws = useMemo(
    () => posteriorDraws(post, keyFromPath(0, values.seed, 1), values.draws),
    [post, values.seed, values.draws],
  )

  const query = useMemo(() => {
    const q: Rows = [[values.qx, values.qy]]
    const m = latentMoments(post, q)
    return {
      mean: m.mean[0],
      sd: Math.sqrt(m.variance[0]),
      plugin: predictive(post, q, 'plugin')[0],
      moderated: predictive(post, q, 'probit')[0],
      monteCarlo: predictive(post, q, 'monteCarlo', { key: keyFromPath(0, values.seed, 2), count: READOUT_DRAWS })[0],
    }
  }, [post, values.seed, values.qx, values.qy])

  const ramp = useMemo(
    () => [...palette.diverging.negative, palette.diverging.midpoint[mode], ...palette.diverging.positive],
    [mode],
  )

  const panel = useCallback(
    (fig: Figure, field: number[], withDraws: boolean) => {
      const z = asRows(field.map((p) => p - 0.5))
      const pz = asRows(field)
      const cls = (k: number) => data.x.filter((_, i) => data.y[i] === k)
      return cartesian(
        [
          heatmap(z, { x: G, y: G, ramp, range: [-0.5, 0.5], centre: 0, colourBar: false, opacity: 0.45 }),
          // One layer per level, each label at its own place along the line: the plug-in contours are close
          // parallel lines, and labels at the middle of each printed over one another.
          ...LEVELS.map((level, k) =>
            contours(pz, {
              x: G,
              y: G,
              levels: [level],
              colour: t.fg,
              width: 1,
              labels: true,
              labelAt: 0.2 + (0.6 * k) / (LEVELS.length - 1),
            }),
          ),
          ...(withDraws && lineDraws.length > 0
            ? [
                lines(
                  lineDraws.map((w) => ({
                    name: 'posterior draws',
                    ...boundary(w),
                    colour: t.fg,
                    width: 0.75,
                    opacity: 0.3,
                  })),
                ),
              ]
            : []),
          points([
            { name: 'class 0', x: cls(0).map((p) => p[0]), y: cls(0).map((p) => p[1]), colour: t.tab0, size: 7 },
            { name: 'class 1', x: cls(1).map((p) => p[0]), y: cls(1).map((p) => p[1]), colour: t.tab1, size: 7 },
            { name: 'query point', x: [values.qx], y: [values.qy], colour: t.fg, symbol: 'diamond', size: 11 },
          ]),
        ],
        {
          figure: fig,
          aspect: 'equal',
          x: { label: '$x_1$', limits: [-BOX, BOX] },
          y: { label: '$x_2$', limits: [-BOX, BOX] },
        },
      )
    },
    [data, lineDraws, ramp, t, values.qx, values.qy],
  )

  const buildPlugin = useCallback((fig: Figure) => panel(fig, fields.plugin, true), [panel, fields])
  const buildBayes = useCallback((fig: Figure) => panel(fig, fields.bayes, false), [panel, fields])

  const handle = (
    <DraggablePoints
      points={[[values.qx, values.qy]]}
      constrain={inBox([-BOX + 0.3, BOX - 0.3], [-BOX + 0.3, BOX - 0.3])}
      onChange={(pts) => {
        const p = pts[0]
        if (p) set({ qx: clamp(Number(p[0].toFixed(2))), qy: clamp(Number(p[1].toFixed(2))) })
      }}
      colour={t.tab2}
      labels={['query point']}
    />
  )

  const [b, w1, w2] = post.mean
  return (
    <FigureFrame
      width="fill"
      height="auto"
      title="Plug-in against Bayesian predictive probabilities"
      caption={`Two Gaussian classes with centres (−1, −1) and (1, 1) and unit spread; the prior on the bias and both weights is $\\Gauss(0, \\sigma_0^2)$. Left: the plug-in probability $\\sigma(\\hat\\wvec^\\top \\tilde\\xvec)$ of the posterior mode $\\hat\\wvec$, with $\\tilde\\xvec = (1, x_1, x_2)$, with ${values.draws} weight vectors drawn from the Laplace posterior as thin boundary lines. Right: the predictive probability averaged over the posterior by MacKay's probit approximation, $\\sigma(\\kappa\\mu)$, where $\\mu$ and $s^2$ are the posterior mean and variance of the latent score $\\wvec^\\top \\tilde\\xvec$ and $\\kappa = (1 + \\pi s^2/8)^{-1/2}$. The 0.5 contours coincide; the other contours fan out on the right where the draws disagree, far from the data along the boundary. Drag the diamond to read the probabilities at a query point; the Monte Carlo value averages $\\sigma$ over ${READOUT_DRAWS} posterior draws. Fewer points or a wider prior widen the posterior.`}
      controls={
        <>
          <NumberField
            label="prior standard deviation $\sigma_0$"
            value={values.priorSd}
            onChange={(v) => set({ priorSd: v })}
            min={0.3}
            max={20}
            step={0.1}
            ladder={[0.5, 3, 20]}
          />
          <NumberField
            label="points per class"
            value={values.perClass}
            onChange={(v) => set({ perClass: v })}
            min={2}
            max={200}
            step={1}
            integer
            ladder={[3, 10, 100]}
          />
          <NumberField
            label="posterior draws shown"
            value={values.draws}
            onChange={(v) => set({ draws: v })}
            min={0}
            max={100}
            step={1}
            integer
            ladder={[0, 20, 100]}
          />
          <NumberField
            label="data seed"
            value={values.seed}
            onChange={(v) => set({ seed: v })}
            min={0}
            max={999}
            step={1}
            integer
          />
        </>
      }
      readouts={[
        {
          label: 'mode $\\hat\\wvec$ (bias, $w_1$, $w_2$)',
          value: `${formatNumber(b)}, ${formatNumber(w1)}, ${formatNumber(w2)}`,
        },
        {
          label: 'latent score $\\mu \\pm s$ at query',
          value: `${formatNumber(query.mean)} ± ${formatNumber(query.sd)}`,
        },
        { label: 'plug-in $\\sigma(\\mu)$', value: formatNumber(query.plugin) },
        { label: 'probit approximation $\\sigma(\\kappa\\mu)$', value: formatNumber(query.moderated) },
        { label: 'Monte Carlo average', value: formatNumber(query.monteCarlo) },
      ]}
    >
      <div className="grid grid-cols-1 gap-4 md:grid-cols-2">
        <ResponsiveChart square build={buildPlugin} overlay={handle} />
        <ResponsiveChart square build={buildBayes} overlay={handle} />
      </div>
    </FigureFrame>
  )
}
