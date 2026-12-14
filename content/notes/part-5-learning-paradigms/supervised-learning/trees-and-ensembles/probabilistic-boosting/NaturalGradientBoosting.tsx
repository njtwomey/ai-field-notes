import { useCallback, useMemo, useState } from 'react'
import { band, cartesian, contours, lines, points } from 'omai-render/charts'
import type { Figure } from 'omai-render/figure'
import {
  DraggableLine,
  FigureFrame,
  NumberField,
  ResponsiveChart,
  Toggle,
  useJob,
  useParams,
  useTokens,
} from 'omai-render/react'
import { formatNumber } from 'omai-render/theme'
import { contentStage } from '@/workers/stage'
import {
  expectedNll,
  FUNNEL_RANGE,
  funnelMean,
  funnelSd,
  NGB_GRID,
  type ProbInput,
  type ProbResult,
  Z95,
} from '../_shared/ngboost'

const PATH_GRID = 41

/** The final mean and 90% interval μ ± 1.645σ of a fit on the grid. */
function finalBand(f: ProbResult['natural'] | undefined): { mu: number[]; lo: number[]; hi: number[] } {
  if (f === undefined) return { mu: [], lo: [], hi: [] }
  const m = f.mu[f.mu.length - 1]
  const s = f.s[f.s.length - 1]
  return {
    mu: m,
    lo: m.map((v, k) => v - Z95 * Math.exp(s[k])),
    hi: m.map((v, k) => v + Z95 * Math.exp(s[k])),
  }
}

/** The final mean and standard deviation of a fit at grid point j, for a readout. */
function finalAt(f: ProbResult['natural'] | undefined, j: number): string {
  return f
    ? `μ = ${formatNumber(f.mu[f.mu.length - 1][j])}, σ = ${formatNumber(Math.exp(f.s[f.s.length - 1][j]))}`
    : '…'
}

/** NGBoost of a normal distribution on funnel data, with natural and ordinary gradients, and one input's parameter path. */
export function NaturalGradientBoosting() {
  const t = useTokens()
  const { values, set } = useParams({
    n: 300,
    rounds: 80,
    eta: 0.05,
    minLeaf: 20,
    seed: 1,
    query: 4,
    showOrdinary: true as boolean,
    showQuantile: false as boolean,
  })
  const input = useMemo(
    (): ProbInput => ({
      n: values.n,
      rounds: values.rounds,
      eta: values.eta,
      minLeaf: values.minLeaf,
      seed: values.seed,
    }),
    [values.n, values.rounds, values.eta, values.minLeaf, values.seed],
  )
  const stages = useMemo(
    () => [
      contentStage<undefined, ProbResult>({
        name: 'natural gradient boosting',
        module: 'trees-and-ensembles/_shared/ngboost',
        fn: 'study',
        input: () => input,
      }),
    ],
    [input],
  )
  const job = useJob<ProbResult>({ stages, inputs: [input] })
  const [last, setLast] = useState<ProbResult | undefined>(undefined)
  const finished = job.phase === 'done' ? job.result : undefined
  if (finished !== undefined && finished !== last) setLast(finished)
  const run = finished ?? last

  const j = Math.max(0, Math.min(NGB_GRID.length - 1, Math.round((values.query / FUNNEL_RANGE[1]) * 100)))
  const x0 = NGB_GRID[j]
  const nat = useMemo(() => finalBand(run?.natural), [run])
  const ord = useMemo(() => finalBand(run?.ordinary), [run])

  const buildData = useCallback(
    (fig: Figure) => {
      const grid = run ? NGB_GRID : []
      return cartesian(
        [
          band([
            { name: 'natural: 90% interval', x: grid, lower: nat.lo, upper: nat.hi, colour: t.tab0, opacity: 0.2 },
          ]),
          points([
            {
              name: 'training rows',
              x: run?.train.x ?? [],
              y: run?.train.y ?? [],
              colour: t.muted,
              size: 3,
              opacity: 0.7,
            },
          ]),
          lines([
            { name: 'true mean', x: NGB_GRID, y: NGB_GRID.map(funnelMean), colour: t.fg, width: 1, dash: 'dashed' },
            {
              name: 'true 90% interval',
              x: NGB_GRID,
              y: NGB_GRID.map((v) => funnelMean(v) + Z95 * funnelSd(v)),
              colour: t.fg,
              width: 1,
              dash: 'dotted',
            },
            {
              name: 'true 90% interval (lower)',
              x: NGB_GRID,
              y: NGB_GRID.map((v) => funnelMean(v) - Z95 * funnelSd(v)),
              colour: t.fg,
              width: 1,
              dash: 'dotted',
            },
            { name: 'natural gradient: mean', x: grid, y: nat.mu, colour: t.tab0, width: 2.5 },
            ...(values.showOrdinary
              ? [
                  { name: 'ordinary gradient: mean', x: grid, y: ord.mu, colour: t.tab1, width: 2 },
                  {
                    name: 'ordinary: 90% interval',
                    x: grid,
                    y: ord.hi,
                    colour: t.tab1,
                    width: 1,
                    dash: 'dashed' as const,
                  },
                  {
                    name: 'ordinary: 90% interval (lower)',
                    x: grid,
                    y: ord.lo,
                    colour: t.tab1,
                    width: 1,
                    dash: 'dashed' as const,
                  },
                ]
              : []),
            ...(values.showQuantile && run
              ? [
                  {
                    name: 'quantile boosting: 95%',
                    x: NGB_GRID,
                    y: run.quantileUpper,
                    colour: t.tab2,
                    width: 1.5,
                  },
                  { name: 'quantile boosting: 5%', x: NGB_GRID, y: run.quantileLower, colour: t.tab2, width: 1.5 },
                ]
              : []),
          ]),
        ],
        {
          figure: fig,
          x: { label: '$x$', limits: FUNNEL_RANGE },
          y: { label: '$y$', limits: [-6, 6] },
        },
      )
    },
    [run, nat, ord, values.showOrdinary, values.showQuantile, t],
  )

  const path = useMemo(() => {
    if (run === undefined) return undefined
    const take = (f: ProbResult['natural']) => ({ mu: f.mu.map((r) => r[j]), s: f.s.map((r) => r[j]) })
    const a = take(run.natural)
    const b = take(run.ordinary)
    const mStar = funnelMean(x0)
    const sStar = Math.log(funnelSd(x0))
    const mus = [...a.mu, ...b.mu, mStar]
    const ss = [...a.s, ...b.s, sStar]
    const muLim: [number, number] = [Math.min(...mus) - 0.5, Math.max(...mus) + 0.5]
    const sLim: [number, number] = [Math.min(...ss) - 0.3, Math.max(...ss) + 0.3]
    const gm = Array.from({ length: PATH_GRID }, (_, k) => muLim[0] + ((muLim[1] - muLim[0]) * k) / (PATH_GRID - 1))
    const gs = Array.from({ length: PATH_GRID }, (_, k) => sLim[0] + ((sLim[1] - sLim[0]) * k) / (PATH_GRID - 1))
    const z = gs.map((s) => gm.map((m) => expectedNll(m, s, mStar, funnelSd(x0))))
    const floor = expectedNll(mStar, sStar, mStar, funnelSd(x0))
    return { a, b, mStar, sStar, muLim, sLim, gm, gs, z, levels: [0.02, 0.1, 0.3, 0.7, 1.5, 3].map((d) => floor + d) }
  }, [run, j, x0])

  const buildPath = useCallback(
    (fig: Figure) =>
      cartesian(
        path
          ? [
              contours(path.z, {
                x: path.gm,
                y: path.gs,
                levels: path.levels,
                colour: t.muted,
                labels: false,
                width: 1,
              }),
              lines([
                { name: 'natural gradient path', x: path.a.mu, y: path.a.s, colour: t.tab0, width: 2.5 },
                { name: 'ordinary gradient path', x: path.b.mu, y: path.b.s, colour: t.tab1, width: 2 },
              ]),
              points([
                { name: 'start (marginal fit)', x: [path.a.mu[0]], y: [path.a.s[0]], colour: t.muted, size: 8 },
                {
                  name: 'true $(\\mu, \\log\\sigma)$',
                  x: [path.mStar],
                  y: [path.sStar],
                  colour: t.fg,
                  symbol: 'diamond',
                  size: 11,
                },
              ]),
            ]
          : [lines([{ name: 'waiting', x: [], y: [], colour: t.muted }])],
        {
          figure: fig,
          x: { label: `mean $\\mu$ at $x = ${formatNumber(x0)}$`, limits: path?.muLim ?? [-3, 3] },
          y: { label: '$\\log\\sigma$', limits: path?.sLim ?? [-2, 2] },
        },
      ),
    [path, x0, t],
  )

  const buildNll = useCallback(
    (fig: Figure) => {
      const m = run ? run.natural.testNll.map((_, k) => k) : []
      const all = run ? [...run.natural.testNll, ...run.ordinary.testNll] : [1]
      return cartesian(
        [
          lines([
            { name: 'natural gradient', x: m, y: run?.natural.testNll ?? [], colour: t.tab0, width: 2.5 },
            { name: 'ordinary gradient', x: m, y: run?.ordinary.testNll ?? [], colour: t.tab1, width: 2 },
            {
              name: 'true distribution',
              x: run ? [0, values.rounds] : [],
              y: run ? [run.truthNll, run.truthNll] : [],
              colour: t.fg,
              width: 1,
              dash: 'dashed',
            },
          ]),
        ],
        {
          figure: fig,
          x: { label: 'round', limits: [0, values.rounds] },
          y: {
            label: 'test negative log-likelihood',
            limits: [Math.min(...all, run?.truthNll ?? 0) - 0.05, Math.max(...all) + 0.05],
          },
        },
      )
    },
    [run, values.rounds, t],
  )

  const status = job.phase === 'running' ? ` (boosting… ${Math.round(100 * job.progress)}%)` : ''
  return (
    <FigureFrame
      width="fill"
      height="auto"
      title="Natural gradient boosting of a normal distribution"
      caption={`${values.n} rows with $x$ uniform on $[0, 5]$ and $y = 2\\sin x + (0.15 + 0.35x)\\varepsilon$: the noise standard deviation grows from 0.15 to 1.9. NGBoost predicts a normal distribution $\\mathcal{N}(\\mu(x), \\sigma(x)^2)$ by boosting $\\mu$ and $\\log\\sigma$ together: each of ${values.rounds} rounds fits one depth-3 omai regression tree (at least ${values.minLeaf} rows per leaf) to each parameter's gradient of the negative log-likelihood, scales both by one line-searched $\\rho$ and by the learning rate $\\eta$. The natural gradient (blue) multiplies each row's gradient by the inverse Fisher information $\\operatorname{diag}(\\sigma^2, \\tfrac{1}{2})$, so a row's mean moves by its residual whatever its $\\sigma$; the ordinary gradient (orange) divides the residual by $\\sigma^2$, and the mean is learnt slowly where the noise is large. Top: the training rows (grey), the fitted means and 90% intervals $\\mu \\pm 1.645\\sigma$ (shaded blue for the natural gradient, dashed orange for the ordinary one) beside the true mean (dashed ink) and interval (dotted ink). Bottom left: the path of $(\\mu, \\log\\sigma)$ over the rounds at the dragged input, from the marginal fit (grey dot) towards the truth (ink diamond), over grey contours of the expected negative log-likelihood there. Bottom right: test negative log-likelihood on 2000 fresh rows against rounds, with that of the true distribution (dashed ink). Drag the vertical line to move the input; tick quantile boosting to compare omai's quantile-loss boosting at levels 0.05 and 0.95 (green).${status}`}
      controls={
        <>
          <NumberField
            label="training rows"
            value={values.n}
            onChange={(v) => set({ n: v })}
            min={50}
            max={1000}
            integer
            ladder={[100, 300, 1000]}
          />
          <NumberField
            label="rounds"
            value={values.rounds}
            onChange={(v) => set({ rounds: v })}
            min={10}
            max={400}
            integer
            ladder={[40, 80, 200]}
          />
          <NumberField
            label="learning rate $\eta$"
            value={values.eta}
            onChange={(v) => set({ eta: v })}
            min={0.005}
            max={0.5}
            step={0.005}
            ladder={[0.01, 0.05, 0.1]}
          />
          <NumberField
            label="minimum rows per leaf"
            value={values.minLeaf}
            onChange={(v) => set({ minLeaf: v })}
            min={1}
            max={60}
            integer
            ladder={[1, 10, 20, 40]}
          />
          <NumberField label="seed" value={values.seed} onChange={(v) => set({ seed: v })} min={1} max={50} integer />
          <Toggle label="ordinary gradient" value={values.showOrdinary} onChange={(v) => set({ showOrdinary: v })} />
          <Toggle label="quantile boosting" value={values.showQuantile} onChange={(v) => set({ showQuantile: v })} />
        </>
      }
      readouts={[
        {
          label: `truth at x = ${formatNumber(x0)}`,
          value: `μ = ${formatNumber(funnelMean(x0))}, σ = ${formatNumber(funnelSd(x0))}`,
        },
        { label: 'natural gradient', value: finalAt(run?.natural, j) },
        { label: 'ordinary gradient', value: finalAt(run?.ordinary, j) },
        {
          label: 'test NLL: natural, ordinary, truth',
          value: run
            ? `${formatNumber(run.natural.testNll[run.natural.testNll.length - 1])}, ${formatNumber(run.ordinary.testNll[run.ordinary.testNll.length - 1])}, ${formatNumber(run.truthNll)}`
            : '…',
        },
        {
          label: '90% coverage: natural, ordinary, quantile',
          value: run
            ? `${formatNumber(run.cover.natural)}, ${formatNumber(run.cover.ordinary)}, ${formatNumber(run.cover.quantile)}`
            : '…',
        },
      ]}
    >
      <ResponsiveChart
        aspect={720 / 300}
        narrowAspect={1.1}
        build={buildData}
        overlay={
          <DraggableLine
            colour={t.tab3}
            axis="x"
            value={values.query}
            onChange={(v) => set({ query: v })}
            min={FUNNEL_RANGE[0]}
            max={FUNNEL_RANGE[1]}
            step={0.05}
            label="input $x$"
          />
        }
      />
      <div className="mt-4 grid gap-4 md:grid-cols-2">
        <ResponsiveChart className="min-w-0" aspect={360 / 300} narrowAspect={1.2} build={buildPath} />
        <ResponsiveChart className="min-w-0" aspect={360 / 300} narrowAspect={1.2} build={buildNll} />
      </div>
    </FigureFrame>
  )
}
