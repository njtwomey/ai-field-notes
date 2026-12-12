import { useCallback, useMemo } from 'react'
import { band, cartesian, lines, points, rug } from 'omai-render/charts'
import type { Figure } from 'omai-render/figure'
import {
  Choice,
  DraggableLine,
  FigureFrame,
  NumberField,
  ResponsiveChart,
  Select,
  Toggle,
  useParams,
  useTokens,
} from 'omai-render/react'
import { formatNumber } from 'omai-render/theme'
import { linspace, toFlat } from 'omai-engine/tensor'
import { fitTermPlots, simulateTerms, termDifference, type Family } from '../_shared/term-plots'

type Scale = 'link' | 'response'

const N = 300
const K = 10
const GRID = toFlat(linspace(0, 1, 101))
const PD_GRID = toFlat(linspace(0.05, 0.95, 11))
const FAMILIES: { value: Family; label: string }[] = [
  { value: 'poisson', label: 'Poisson counts, log link' },
  { value: 'gaussian', label: 'Gaussian, identity link' },
]
const SCALES: { value: Scale; label: string }[] = [
  { value: 'link', label: 'link' },
  { value: 'response', label: 'response' },
]
const interval = (e: number, lo: number, hi: number) => `${formatNumber(e)} [${formatNumber(lo)}, ${formatNumber(hi)}]`

export function TermPlots() {
  const { values, set } = useParams({
    family: 'poisson' as Family,
    scale: 'link' as Scale,
    rho: 0,
    a: 0.25,
    b: 0.75,
    showPd: true as boolean,
    seed: 1,
  })
  const { family, scale, rho, a, b, showPd, seed } = values
  const tk = useTokens()

  const data = useMemo(() => simulateTerms(seed, rho, N, family), [seed, rho, family])
  const fit = useMemo(() => fitTermPlots(data, family, K, GRID, PD_GRID), [data, family])
  const diff = useMemo(() => termDifference(fit, 0, a, b), [fit, a, b])

  // On the response scale of the log link each smooth multiplies the mean by exp f̂_j; the identity link is unchanged.
  const multiplicative = family === 'poisson' && scale === 'response'
  const tr = useCallback((v: number) => (multiplicative ? Math.exp(v) : v), [multiplicative])
  const limits: [number, number] = multiplicative ? [0, 4] : [-2, 2]

  const panel = useCallback(
    (j: 0 | 1) => (fig: Figure) => {
      const sub = j === 0 ? '₁' : '₂'
      const xj = data.x.map((r) => r[j])
      const bnd = fit.bands[j]
      const marks =
        j === 0
          ? [
              points([
                {
                  name: 'f̂₁ at a and b',
                  x: [a, b],
                  y: [tr(diff.fa), tr(diff.fb)],
                  colour: tk.fg,
                  symbol: 'diamond',
                  size: 9,
                },
              ]),
              ...(showPd
                ? [
                    points([
                      {
                        name: 'partial dependence − α̂',
                        x: PD_GRID,
                        y: fit.pd.map(tr),
                        colour: tk.tab3,
                        size: 6,
                      },
                    ]),
                  ]
                : []),
            ]
          : []
      return cartesian(
        [
          band([
            {
              name: '95% credible band',
              x: GRID,
              lower: bnd.lower.map(tr),
              upper: bnd.upper.map(tr),
              colour: tk.tab0,
              opacity: 0.2,
            },
          ]),
          points([{ name: 'partial residuals', x: xj, y: fit.partial[j].map(tr), colour: tk.muted, size: 3 }]),
          lines([
            { name: 'true effect', x: GRID, y: fit.truth[j].map(tr), colour: tk.tab2, dash: 'dashed' },
            { name: `f̂${sub}`, x: GRID, y: bnd.fit.map(tr), colour: tk.tab0 },
          ]),
          rug(xj, { name: `observed x${sub}`, colour: tk.muted, length: 6 }),
          ...marks,
        ],
        {
          figure: fig,
          x: { label: `x${sub}`, limits: [0, 1] },
          y: { label: multiplicative ? `exp f${sub}(x${sub})` : `f${sub}(x${sub})`, limits },
        },
      )
    },
    [data, fit, diff, a, b, showPd, tr, multiplicative, limits, tk],
  )
  const build0 = useMemo(() => panel(0), [panel])
  const build1 = useMemo(() => panel(1), [panel])

  const conc = fit.concurvity
  return (
    <FigureFrame
      width="fill"
      height="auto"
      title="Reading the term plots of a GAM"
      caption={
        <>
          Three hundred observations with link-scale predictor 0.8 + 0.8 sin(2πx₁) + 1.2(2x₂ − 1)², fitted by REML with
          a cubic regression spline of dimension 10 per input. Each panel shows one centred smooth f̂ⱼ with its 95%
          credible band, the partial residuals f̂ⱼ(xᵢⱼ) plus the working residual, the true effect (dashed) and a rug of
          the observed inputs. Drag the lines a and b on the left panel: the readout gives f̂₁(b) − f̂₁(a) with its
          interval, and for the log link the rate ratio exp(f̂₁(b) − f̂₁(a)). The response scale draws exp f̂ⱼ, the factor
          by which the term multiplies the mean. The partial-dependence points of the fitted model, less the intercept,
          lie on f̂₁. Raise the input correlation ρ: concurvity rises, and the bands and the interval widen.
        </>
      }
      controls={
        <>
          <Select label="response" value={family} options={FAMILIES} onChange={(v) => set({ family: v })} />
          <Choice label="scale" value={scale} options={SCALES} onChange={(v) => set({ scale: v })} />
          <NumberField
            label="input correlation ρ"
            value={rho}
            onChange={(v) => set({ rho: v })}
            min={0}
            max={0.95}
            step={0.05}
          />
          <NumberField label="a" value={a} onChange={(v) => set({ a: v })} min={0} max={1} step={0.01} />
          <NumberField label="b" value={b} onChange={(v) => set({ b: v })} min={0} max={1} step={0.01} />
          <Toggle label="partial dependence" value={showPd} onChange={(v) => set({ showPd: v })} />
          <NumberField label="seed" value={seed} onChange={(v) => set({ seed: v })} min={0} integer />
        </>
      }
      readouts={[
        { label: 'edf f̂₁, f̂₂', value: `${formatNumber(fit.edf[0])}, ${formatNumber(fit.edf[1])}` },
        { label: 'f̂₁(b) − f̂₁(a) [95%]', value: interval(diff.estimate, diff.lower, diff.upper) },
        ...(family === 'poisson'
          ? [
              {
                label: 'rate ratio μ(b)/μ(a)',
                value: interval(Math.exp(diff.estimate), Math.exp(diff.lower), Math.exp(diff.upper)),
              },
            ]
          : []),
        { label: 'concurvity, worst', value: `${formatNumber(conc[0].worst)}, ${formatNumber(conc[1].worst)}` },
        {
          label: 'concurvity, observed',
          value: `${formatNumber(conc[0].observed)}, ${formatNumber(conc[1].observed)}`,
        },
        { label: 'max |PD₁ − α̂ − f̂₁|', value: fit.pdGap.toExponential(1) },
      ]}
    >
      <div className="grid gap-2 md:grid-cols-2">
        <ResponsiveChart
          className="min-w-0"
          aspect={360 / 280}
          build={build0}
          overlay={
            <>
              <DraggableLine axis="x" value={a} onChange={(v) => set({ a: v })} min={0} max={1} step={0.01} label="a" />
              <DraggableLine axis="x" value={b} onChange={(v) => set({ b: v })} min={0} max={1} step={0.01} label="b" />
            </>
          }
        />
        <ResponsiveChart className="min-w-0" aspect={360 / 280} build={build1} />
      </div>
    </FigureFrame>
  )
}
