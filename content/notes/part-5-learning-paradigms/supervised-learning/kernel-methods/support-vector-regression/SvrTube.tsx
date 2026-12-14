import { useCallback, useMemo } from 'react'
import { band, cartesian, lines, points } from 'omai-render/charts'
import type { Figure } from 'omai-render/figure'
import {
  DraggableLine,
  FigureFrame,
  NumberField,
  ResponsiveChart,
  Toggle,
  useParams,
  useTokens,
} from 'omai-render/react'
import { formatNumber } from 'omai-render/theme'
import { epsilonInsensitive, GRID, SINC_RANGE, svrStudy } from '../_shared/supportVectorRegression'

const RESIDUALS = Array.from({ length: 121 }, (_, i) => -0.6 + i / 100)
const EPSILON_MAX = 0.5

/**
 * Epsilon-SVR on a noisy sinc sample: the fit and its tube, the points inside, on and outside the tube, and kernel
 * ridge regression with the same kernel for comparison; below, the epsilon-insensitive loss with a draggable ε.
 */
export function SvrTube() {
  const t = useTokens()
  const { values, set } = useParams({
    epsilon: 0.1,
    C: 10,
    lengthScale: 0.6,
    n: 60,
    noise: 0.1,
    seed: 1,
    ridge: true as boolean,
  })
  const s = useMemo(
    () =>
      svrStudy({
        n: values.n,
        noise: values.noise,
        seed: values.seed,
        epsilon: values.epsilon,
        C: values.C,
        lengthScale: values.lengthScale,
      }),
    [values.n, values.noise, values.seed, values.epsilon, values.C, values.lengthScale],
  )

  const buildFit = useCallback(
    (fig: Figure) => {
      const pick = (p: string) => s.x.flatMap((_, i) => (s.position[i] === p ? [i] : []))
      const [inside, edge, outside] = [pick('inside'), pick('edge'), pick('outside')]
      const pointSet = (idx: number[], name: string, colour: string, symbol: string, size: number) =>
        idx.length === 0 ? [] : [{ name, x: idx.map((i) => s.x[i]), y: idx.map((i) => s.y[i]), colour, symbol, size }]
      return cartesian(
        [
          band([
            {
              name: 'ε-tube',
              x: GRID,
              lower: s.fit.map((v) => v - values.epsilon),
              upper: s.fit.map((v) => v + values.epsilon),
              colour: t.tab0,
              opacity: 0.18,
            },
          ]),
          lines([
            { name: 'true sinc', x: GRID, y: s.truth, colour: t.muted, dash: 'dashed' },
            ...(values.ridge ? [{ name: 'kernel ridge', x: GRID, y: s.ridge, colour: t.tab2 }] : []),
            { name: 'SVR fit', x: GRID, y: s.fit, colour: t.tab0, width: 2.5 },
          ]),
          points([
            ...pointSet(inside, 'inside (β = 0)', t.muted, 'circle', 7),
            ...pointSet(edge, 'on the edge (0 < |β| < C)', t.fg, 'diamond', 11),
            ...pointSet(outside, 'outside (|β| = C)', t.tab1, 'diamond', 11),
          ]),
        ],
        { figure: fig, x: { label: 'x', limits: SINC_RANGE }, y: { label: 'y', limits: [-0.6, 1.3] } },
      )
    },
    [s, values.epsilon, values.ridge, t],
  )

  const buildLoss = useCallback(
    (fig: Figure) =>
      cartesian(
        [
          lines([
            { name: 'squared loss r²', x: RESIDUALS, y: RESIDUALS.map((r) => r * r), colour: t.tab2 },
            {
              name: 'ε-insensitive loss',
              x: RESIDUALS,
              y: RESIDUALS.map((r) => epsilonInsensitive(r, values.epsilon)),
              colour: t.tab0,
              width: 2.5,
            },
          ]),
          points([
            {
              name: 'training residuals',
              x: s.residual,
              y: s.residual.map((r) => epsilonInsensitive(r, values.epsilon)),
              colour: t.fg,
              size: 6,
            },
          ]),
        ],
        {
          figure: fig,
          x: { label: 'residual r = y − f(x)', limits: [-0.6, 0.6] },
          y: { label: 'loss', limits: [0, 0.4] },
        },
      ),
    [s, values.epsilon, t],
  )

  return (
    <FigureFrame
      width="fill"
      height="auto"
      title="Support vector regression on a noisy sinc"
      caption="Top: the SVR fit (blue) with its tube of half-width $\varepsilon$, on 60 noisy draws of $\sin(\pi x)/(\pi x)$. Grey points lie inside the tube and have $\beta = 0$; ink diamonds sit on its edge with $0 < \abs{\beta} < C$; orange diamonds lie outside with $\abs{\beta} = C$. Only the diamonds enter the fit. Green is kernel ridge regression with the same kernel and penalty $1/(2C)$. Bottom: the $\varepsilon$-insensitive loss against the squared loss, with every training residual marked; drag the vertical line to change $\varepsilon$. At the defaults 22 of the 60 points are support vectors; widening the tube to $\varepsilon = 0.2$ leaves 7."
      controls={
        <>
          <NumberField
            label="tube half-width ε"
            value={values.epsilon}
            onChange={(v) => set({ epsilon: v })}
            min={0}
            max={EPSILON_MAX}
            step={0.01}
          />
          <NumberField
            label="C"
            value={values.C}
            onChange={(v) => set({ C: v })}
            min={0.1}
            max={1000}
            log
            ladder={[0.1, 1, 10, 100, 1000]}
          />
          <NumberField
            label="RBF length-scale ℓ"
            value={values.lengthScale}
            onChange={(v) => set({ lengthScale: v })}
            min={0.1}
            max={3}
            log
            ladder={[0.2, 0.6, 1, 2]}
          />
          <NumberField
            label="points n"
            value={values.n}
            onChange={(v) => set({ n: v })}
            min={10}
            max={300}
            step={10}
            integer
            ladder={[30, 60, 150, 300]}
          />
          <NumberField
            label="noise sd"
            value={values.noise}
            onChange={(v) => set({ noise: v })}
            min={0}
            max={0.5}
            step={0.01}
          />
          <NumberField
            label="data seed"
            value={values.seed}
            onChange={(v) => set({ seed: v })}
            min={1}
            max={100}
            step={1}
            integer
          />
          <Toggle label="kernel ridge" value={values.ridge} onChange={(v) => set({ ridge: v })} />
        </>
      }
      readouts={[
        { label: 'support vectors', value: `${s.support} of ${s.x.length} (${s.atBound} at |β| = C)` },
        { label: 'RMSE to sinc, SVR', value: formatNumber(s.rmse) },
        { label: 'RMSE to sinc, kernel ridge', value: formatNumber(s.ridgeRmse) },
      ]}
    >
      <div className="flex flex-col gap-2">
        <ResponsiveChart aspect={720 / 300} narrowAspect={1.3} build={buildFit} />
        <ResponsiveChart
          aspect={720 / 220}
          narrowAspect={1.6}
          build={buildLoss}
          overlay={
            <DraggableLine
              colour={t.tab3}
              axis="x"
              value={values.epsilon}
              onChange={(v) => set({ epsilon: Math.min(EPSILON_MAX, Math.max(0, Math.round(v * 100) / 100)) })}
              min={0}
              max={EPSILON_MAX}
              step={0.01}
              label="ε"
            />
          }
        />
      </div>
    </FigureFrame>
  )
}
