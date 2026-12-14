import { useCallback, useMemo } from 'react'
import { cartesian, lines, points, vectorField } from 'omai-render/charts'
import type { Figure } from 'omai-render/figure'
import { DraggableLine, FigureFrame, NumberField, ResponsiveChart, useParams, useTokens } from 'omai-render/react'
import { formatNumber } from 'omai-render/theme'
import { pca } from 'omai-engine/decomposition'
import { canonicalCorrelations } from 'omai-engine/learn'
import {
  ccaFromCovariances,
  pairedViews,
  pairedViewsCovariances,
  regularisedCca,
  scoreCorrelation,
} from '../_shared/cca'

/** Items in the two-dimensional views, and the dimension and test size of the high-dimensional study. */
const N_2D = 200
const DIMS = { p: 20, q: 20 }
const N_TEST = 2000
const LOG_KAPPAS = Array.from({ length: 31 }, (_, i) => -4 + i * 0.2)
const LIMIT = 5
const ARROW = 3.5

type Vec2 = [number, number]
const scaled = (v: number[], length: number): Vec2 => {
  const r = Math.hypot(v[0], v[1])
  return [(length * v[0]) / r, (length * v[1]) / r]
}

export function CcaViews() {
  const { values: fig, set } = useParams({ logKappa: -3, n: 40, seed: 0 })
  const t = useTokens()
  const kappa = 10 ** fig.logKappa

  const views = useMemo(() => {
    const v = pairedViews(fig.seed, N_2D)
    const px = pca.with({ nComponents: 1 }).fit({ x: v.x }).params
    const py = pca.with({ nComponents: 1 }).fit({ x: v.y }).params
    const pcaCorrelation = Math.abs(scoreCorrelation(v.x, v.y, px.components[0], py.components[0], px.mean, py.mean))
    return {
      ...v,
      pcaX: px.components[0],
      pcaY: py.components[0],
      pcaCorrelation,
      plain: canonicalCorrelations(v.x, v.y)[0],
    }
  }, [fig.seed])
  const fit2d = useMemo(() => regularisedCca(views.x, views.y, kappa), [views, kappa])

  const study = useMemo(() => {
    const train = pairedViews(fig.seed + 1, fig.n, DIMS)
    const test = pairedViews(fig.seed + 1001, N_TEST, DIMS)
    const rows = LOG_KAPPAS.map((lk) => {
      const f = regularisedCca(train.x, train.y, 10 ** lk)
      return {
        train: f.correlations[0],
        test: scoreCorrelation(test.x, test.y, f.a[0], f.b[0], f.xMean, f.yMean),
      }
    })
    const pop = pairedViewsCovariances(DIMS)
    const population = ccaFromCovariances(pop.cxx, pop.cyy, pop.cxy).correlations[0]
    let best = 0
    rows.forEach((r, i) => {
      if (r.test > rows[best].test) best = i
    })
    return { rows, population, best }
  }, [fig.seed, fig.n])
  const at = Math.min(LOG_KAPPAS.length - 1, Math.max(0, Math.round((fig.logKappa + 4) / 0.2)))

  const view = useCallback(
    (which: 'x' | 'y') => (f: Figure) => {
      const pts = which === 'x' ? views.x : views.y
      const canonical = scaled(which === 'x' ? fit2d.a[0] : fit2d.b[0], ARROW)
      const principal = scaled(which === 'x' ? views.pcaX : views.pcaY, ARROW)
      return cartesian(
        [
          points([{ name: 'items', x: pts.map((p) => p[0]), y: pts.map((p) => p[1]), colour: t.muted, opacity: 0.7 }]),
          lines([
            {
              name: 'first principal axis',
              x: [-principal[0], principal[0]],
              y: [-principal[1], principal[1]],
              colour: t.tab1,
              dash: 'dashed',
              width: 2,
            },
          ]),
          vectorField([{ from: [0, 0], to: canonical, magnitude: 1 }], { colour: t.tab0, head: 10, width: 3 }),
          points([
            {
              x: [canonical[0]],
              y: [canonical[1]],
              labels: [which === 'x' ? 'a' : 'b'],
              symbol: 'none',
              labelOffset: [8, -10],
              labelColour: t.fg,
            },
          ]),
        ],
        {
          figure: f,
          title: which === 'x' ? 'view $x$' : 'view $y$',
          aspect: 'equal',
          x: { label: which === 'x' ? '$x_1$' : '$y_1$', limits: [-LIMIT, LIMIT] },
          y: { label: which === 'x' ? '$x_2$' : '$y_2$', limits: [-LIMIT, LIMIT] },
        },
      )
    },
    [views, fit2d, t],
  )
  const buildX = useMemo(() => view('x'), [view])
  const buildY = useMemo(() => view('y'), [view])

  const buildStudy = useCallback(
    (f: Figure) =>
      cartesian(
        [
          lines([
            { name: 'training items', x: LOG_KAPPAS, y: study.rows.map((r) => r.train), colour: t.tab0, width: 2 },
            { name: 'held-out items', x: LOG_KAPPAS, y: study.rows.map((r) => r.test), colour: t.tab2, width: 2 },
            {
              name: 'population value',
              x: [LOG_KAPPAS[0], LOG_KAPPAS[LOG_KAPPAS.length - 1]],
              y: [study.population, study.population],
              colour: t.muted,
              dash: 'dashed',
            },
          ]),
          points([
            {
              name: 'current $\\kappa$',
              x: [LOG_KAPPAS[at], LOG_KAPPAS[at]],
              y: [study.rows[at].train, study.rows[at].test],
              colour: t.fg,
              symbol: 'diamond',
              size: 14,
            },
          ]),
        ],
        {
          figure: f,
          title: `First canonical correlation, ${DIMS.p} + ${DIMS.q} features, ${fig.n} training items`,
          x: { label: '$\\log_{10} \\kappa$', limits: [-4, 2] },
          y: { label: 'correlation of the canonical variates', limits: [0, 1] },
        },
      ),
    [study, at, fig.n, t],
  )

  return (
    <FigureFrame
      width="fill"
      height="auto"
      title="Canonical directions of two views, and regularisation"
      controls={
        <>
          <NumberField
            label="$\log_{10} \kappa$ (ridge on both covariances)"
            value={fig.logKappa}
            onChange={(logKappa) => set({ logKappa })}
            min={-4}
            max={2}
            step={0.2}
            ladder={[-4, -2, -0.6, 0, 1]}
          />
          <NumberField
            label="training items $n$ (study)"
            value={fig.n}
            onChange={(n) => set({ n })}
            min={22}
            max={400}
            step={2}
            integer
            ladder={[30, 40, 100, 400]}
          />
          <NumberField
            label="seed"
            value={fig.seed}
            onChange={(seed) => set({ seed })}
            min={0}
            max={50}
            step={1}
            integer
          />
        </>
      }
      readouts={[
        { label: '$\\kappa$', value: formatNumber(kappa) },
        {
          label: 'two views: canonical correlation at $\\kappa$ (plain CCA, omai)',
          value: `${formatNumber(fit2d.correlations[0])} (${formatNumber(views.plain)})`,
        },
        { label: 'two views: correlation of the first principal scores', value: formatNumber(views.pcaCorrelation) },
        {
          label: 'study at $\\kappa$: training, held-out',
          value: `${formatNumber(study.rows[at].train)}, ${formatNumber(study.rows[at].test)}`,
        },
        { label: 'study: best held-out $\\kappa$', value: formatNumber(10 ** LOG_KAPPAS[study.best]) },
      ]}
      caption="Top: 200 items seen through two views. Each view has a shared signal $0.8z$ ($z$ the same for both views, at 60° in view $x$ and 150° in view $y$) and a louder nuisance factor of its own (horizontal in $x$, vertical in $y$, standard deviation 1.5). The orange dashed lines are each view's first principal axis, which follows the nuisance, so the principal scores of the two views are nearly uncorrelated. The blue arrows are the canonical directions $a$ and $b$: plain CCA turns $a$ almost perpendicular to the nuisance, which cancels it. Raising $\kappa$ turns the arrows toward the cross-covariance directions, the partial least squares solution. Bottom: the same model with 20 features per view; the first canonical correlation on the training items (blue) and on 2000 held-out items (green) against $\kappa$, with the population value as a grey dashed line and the current $\kappa$ marked by ink diamonds. With 40 training items, plain CCA finds a training correlation of 1.00 and a held-out correlation near 0; a ridge near $\kappa = 0.25$ brings the held-out value close to the population's 0.87. Drag the vertical line or type $\log_{10} \kappa$."
    >
      <div className="grid grid-cols-2 gap-2">
        <ResponsiveChart square build={buildX} />
        <ResponsiveChart square build={buildY} />
      </div>
      <ResponsiveChart
        aspect={720 / 280}
        narrowAspect={1.4}
        build={buildStudy}
        overlay={
          <DraggableLine
            colour={t.tab3}
            axis="x"
            value={fig.logKappa}
            onChange={(x) => set({ logKappa: Math.min(2, Math.max(-4, Math.round(x * 5) / 5)) })}
            min={-4}
            max={2}
            step={0.2}
            label="κ"
          />
        }
      />
    </FigureFrame>
  )
}
