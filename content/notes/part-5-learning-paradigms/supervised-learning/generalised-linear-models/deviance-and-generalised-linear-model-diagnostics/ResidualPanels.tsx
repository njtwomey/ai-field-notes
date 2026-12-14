import { useCallback, useMemo } from 'react'
import { cartesian, lines, points } from 'omai-render/charts'
import type { Figure } from 'omai-render/figure'
import {
  DraggablePoints,
  FigureFrame,
  NumberField,
  ResponsiveChart,
  inBox,
  useParams,
  useTokens,
  Choice,
  Select,
} from 'omai-render/react'
import { formatNumber } from 'omai-render/theme'
import {
  diagnosticsStudy,
  normalQuantiles,
  simulateDiagnostics,
  type DiagnosticFamily,
  type ResidualKind,
  type Truth,
} from '../_shared/diagnostics'

const FAMILIES = [
  { value: 'poisson' as DiagnosticFamily, label: 'Poisson, log link' },
  { value: 'binomial' as DiagnosticFamily, label: 'Bernoulli, logit link' },
  { value: 'gamma' as DiagnosticFamily, label: 'gamma, log link' },
]
const WRONG_LAW: Record<DiagnosticFamily, string> = {
  poisson: 'data negative binomial',
  binomial: 'data from a cloglog link',
  gamma: 'data inverse Gaussian',
}
const truthOptions = (f: DiagnosticFamily) => [
  { value: 'correct' as Truth, label: 'model correct' },
  { value: 'curvature' as Truth, label: 'mean curved in x' },
  { value: 'variance' as Truth, label: WRONG_LAW[f] },
]
const KINDS = [
  { value: 'pearson' as ResidualKind, label: 'Pearson' },
  { value: 'deviance' as ResidualKind, label: 'deviance' },
  { value: 'quantile' as ResidualKind, label: 'randomised quantile' },
]
const START_Y: Record<DiagnosticFamily, number> = { poisson: 0, binomial: 0, gamma: 0.3 }
const GRID = Array.from({ length: 81 }, (_, i) => -2.2 + (4.4 * i) / 80)

/** A GLM fit, its residuals against the linear predictor, their normal quantile plot, and leverage against Cook's distance. */
export function ResidualPanels() {
  const t = useTokens()
  const { values, set } = useParams({
    family: 'poisson' as DiagnosticFamily,
    truth: 'correct' as Truth,
    kind: 'quantile' as ResidualKind,
    n: 150,
    seed: 1,
    mx: 1.9,
    my: 0,
  })
  const data = useMemo(
    () => simulateDiagnostics({ family: values.family, truth: values.truth, n: values.n, seed: values.seed }),
    [values.family, values.truth, values.n, values.seed],
  )
  const r = useMemo(() => diagnosticsStudy(data, { ...values, moved: [values.mx, values.my] }), [data, values])
  const res = r.residuals[values.kind]
  const last = r.x.length - 1
  const yTop = values.family === 'binomial' ? 1.1 : Math.max(...data.y) * 1.1 + 0.5
  const yBottom = values.family === 'binomial' ? -0.1 : 0
  const qq = useMemo(() => normalQuantiles(res), [res])
  const rMax = Math.max(3, ...res.map(Math.abs)) * 1.05
  const fitted = useMemo(() => GRID.map((g) => Math.exp(r.coef[0] + r.coef[1] * g)), [r])

  const buildData = useCallback(
    (fig: Figure) =>
      cartesian(
        [
          points([{ name: 'data', x: data.x, y: data.y, colour: t.tab0, size: 5, opacity: 0.7 }]),
          lines([
            {
              name: 'fitted mean',
              x: GRID,
              y: values.family === 'binomial' ? fitted.map((e) => e / (1 + e)) : fitted.map((m) => Math.min(m, yTop)),
              colour: t.tab1,
              width: 2.5,
            },
          ]),
        ],
        { figure: fig, x: { label: 'x', limits: [-2.2, 2.2] }, y: { label: 'y', limits: [yBottom, yTop] } },
      ),
    [data, fitted, values.family, yTop, yBottom, t],
  )

  const buildResid = useCallback(
    (fig: Figure) =>
      cartesian(
        [
          lines([{ x: [Math.min(...r.eta), Math.max(...r.eta)], y: [0, 0], colour: t.muted }]),
          points([
            {
              name: `${values.kind} residuals`,
              x: r.eta.slice(0, last),
              y: res.slice(0, last),
              colour: t.tab0,
              size: 5,
              opacity: 0.7,
            },
            {
              name: 'dragged point',
              x: [r.eta[last] ?? 0],
              y: [res[last] ?? 0],
              colour: t.fg,
              symbol: 'diamond',
              size: 11,
            },
          ]),
        ],
        { figure: fig, x: { label: 'linear predictor η̂' }, y: { label: 'residual', limits: [-rMax, rMax] } },
      ),
    [r, res, last, rMax, values.kind, t],
  )

  const buildQq = useCallback(
    (fig: Figure) =>
      cartesian(
        [
          lines([{ name: 'y = x', x: [-3.5, 3.5], y: [-3.5, 3.5], colour: t.tab2, dash: 'dashed' }]),
          points([{ name: 'sorted residuals', x: qq.theoretical, y: qq.sample, colour: t.tab0, size: 5 }]),
        ],
        {
          figure: fig,
          x: { label: 'standard normal quantile', limits: [-3.5, 3.5] },
          y: { label: 'residual quantile', limits: [-rMax, rMax] },
        },
      ),
    [qq, rMax, t],
  )

  const buildInfluence = useCallback(
    (fig: Figure) => {
      const hMax = Math.max(...r.leverage) * 1.15
      const dMax = Math.max(4 / r.x.length, ...r.cooks) * 1.15
      return cartesian(
        [
          lines([
            { name: "Cook's 4/n", x: [0, hMax], y: [4 / r.x.length, 4 / r.x.length], colour: t.tab3, dash: 'dashed' },
          ]),
          points([
            {
              name: 'observations',
              x: r.leverage.slice(0, last),
              y: r.cooks.slice(0, last),
              colour: t.tab0,
              size: 5,
              opacity: 0.7,
            },
            {
              name: 'dragged point',
              x: [r.leverage[last] ?? 0],
              y: [r.cooks[last] ?? 0],
              colour: t.fg,
              symbol: 'diamond',
              size: 11,
            },
          ]),
        ],
        {
          figure: fig,
          x: { label: 'leverage h', limits: [0, hMax] },
          y: { label: "Cook's distance", limits: [0, dMax] },
        },
      )
    },
    [r, last, t],
  )

  return (
    <FigureFrame
      width="fill"
      height="auto"
      title="Residuals and influence of a GLM"
      caption={
        <>
          {values.n} simulated responses and one extra point (the pink handle in the top-left panel, which can be
          dragged, and the diamond in the residual and leverage panels), fitted by IRLS. Top right: the chosen residuals
          against the linear predictor; a trend means a wrong mean, a funnel a wrong variance function. Bottom left:
          their normal quantile plot. Bottom right: leverage of the IRLS weighted design against Cook&apos;s distance.
          Randomised quantile residuals are exactly standard normal under the right model for every family; Pearson and
          deviance residuals of counts and binary data form bands and skew.
        </>
      }
      controls={
        <>
          <Select
            label="family"
            value={values.family}
            options={FAMILIES}
            onChange={(v) => set({ family: v, my: START_Y[v] })}
          />
          <Select
            key={values.family}
            label="truth"
            value={values.truth}
            options={truthOptions(values.family)}
            onChange={(v) => set({ truth: v })}
          />
          <Choice
            label="residual"
            value={values.kind}
            options={KINDS}
            onChange={(v) => set({ kind: v })}
            width="auto"
          />
          <NumberField
            label="points"
            value={values.n}
            onChange={(v) => set({ n: v })}
            min={30}
            max={1000}
            integer
            ladder={[50, 150, 500]}
          />
          <NumberField label="seed" value={values.seed} onChange={(v) => set({ seed: v })} min={0} max={999} integer />
        </>
      }
      readouts={[
        { label: 'dispersion φ̂', value: formatNumber(r.phi, { digits: 3 }) },
        { label: 'deviance / (n − 2)', value: formatNumber(r.deviance / (r.x.length - 2), { digits: 3 }) },
        { label: 'Pearson X² / (n − 2)', value: formatNumber(r.pearson / (r.x.length - 2), { digits: 3 }) },
        {
          label: "dragged point: h, Cook's D",
          value: `${formatNumber(r.leverage[last] ?? 0, { digits: 3 })}, ${formatNumber(r.cooks[last] ?? 0, { digits: 3 })}`,
        },
      ]}
    >
      <div className="grid gap-4 md:grid-cols-2">
        <ResponsiveChart
          className="min-w-0"
          aspect={360 / 250}
          build={buildData}
          overlay={
            <DraggablePoints
              points={[[values.mx, values.my]]}
              constrain={inBox([-2.1, 2.1], [values.family === 'binomial' ? 0 : 0.05, yTop - 0.2])}
              onChange={(pts) => {
                const p = pts[0]
                if (!p) return
                const my =
                  values.family === 'binomial'
                    ? p[1] > 0.5
                      ? 1
                      : 0
                    : values.family === 'poisson'
                      ? Math.max(0, Math.round(p[1]))
                      : Math.max(0.05, Math.round(p[1] * 20) / 20)
                set({ mx: Math.round(p[0] * 20) / 20, my })
              }}
              colour={t.tab4}
              labels={['extra observation']}
            />
          }
        />
        <ResponsiveChart className="min-w-0" aspect={360 / 250} build={buildResid} />
        <ResponsiveChart className="min-w-0" aspect={360 / 250} build={buildQq} />
        <ResponsiveChart className="min-w-0" aspect={360 / 250} build={buildInfluence} />
      </div>
    </FigureFrame>
  )
}
