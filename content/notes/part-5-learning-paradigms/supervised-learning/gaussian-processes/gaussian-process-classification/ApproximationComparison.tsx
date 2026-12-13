import { useCallback, useMemo } from 'react'
import { cartesian, lines, points, type Curve } from 'omai-render/charts'
import type { Figure } from 'omai-render/figure'
import { FigureFrame, NumberField, ResponsiveChart, useParams, useTokens } from 'omai-render/react'
import { formatNumber } from 'omai-render/theme'
import { linspace, toFlat } from 'omai-engine/tensor'
import {
  classificationData,
  compareApproximations,
  trueProbability,
  type Approximation,
} from '../_shared/approximations'

const GRID = toFlat(linspace(-6, 6, 121))
const TRUE_P = GRID.map(trueProbability)
const X_RANGE: [number, number] = [-6, 6]
const P_RANGE: [number, number] = [-0.05, 1.05]
const F_RANGE: [number, number] = [-8, 8]
const ELL_RANGE: [number, number] = [-0.7, 0.8]
const METHODS: { key: Approximation; label: string }[] = [
  { key: 'laplace', label: 'Laplace' },
  { key: 'ep', label: 'EP' },
  { key: 'vi', label: 'variational' },
]

/** Laplace, EP and the variational Gaussian on the same probit GP classifier: latent posteriors and probabilities. */
export function ApproximationComparison() {
  const t = useTokens()
  const { values: state, set } = useParams({ n: 30, logEll: 0.1, sf: 2, seed: 3 })
  const ell = 10 ** state.logEll
  const colour = useMemo<Record<Approximation, string>>(() => ({ laplace: t.tab0, ep: t.tab1, vi: t.tab2 }), [t])

  const data = useMemo(() => classificationData(state.n, state.seed), [state.n, state.seed])
  const r = useMemo(() => compareApproximations(data.x, data.t, ell, state.sf, GRID), [data, ell, state.sf])

  const buildLatent = useCallback(
    (fig: Figure) => {
      const curves: Curve[] = []
      for (const { key, label } of METHODS) {
        const fit = r[key]
        // Both edges of the ±2 sd band as one curve, broken by a NaN, so the legend has one entry for them.
        curves.push(
          {
            name: `${label} $\\pm 2$ sd`,
            x: [...GRID, NaN, ...GRID],
            y: [...fit.mean.map((m, i) => m + 2 * fit.sd[i]), NaN, ...fit.mean.map((m, i) => m - 2 * fit.sd[i])],
            colour: colour[key],
            width: 1,
            dash: 'dashed',
          },
          { name: `${label} mean`, x: GRID, y: fit.mean, colour: colour[key] },
        )
      }
      return cartesian([lines(curves)], {
        figure: fig,
        x: { label: '$x$', limits: X_RANGE },
        y: { label: 'latent $f(x)$', limits: F_RANGE },
      })
    },
    [r, colour],
  )
  const buildProbability = useCallback(
    (fig: Figure) =>
      cartesian(
        [
          lines([
            { name: 'true $p(y = 1 \\mid x)$', x: GRID, y: TRUE_P, colour: t.muted, dash: 'dashed' },
            ...METHODS.map(({ key, label }) => ({ name: label, x: GRID, y: r[key].probability, colour: colour[key] })),
          ]),
          points([{ name: 'labels', x: data.x, y: data.t, colour: t.fg, size: 4 }]),
        ],
        { figure: fig, x: { label: '$x$', limits: X_RANGE }, y: { label: '$p(y = 1 \\mid x)$', limits: P_RANGE } },
      ),
    [r, data, colour, t],
  )

  return (
    <FigureFrame
      width="fill"
      height="auto"
      title="Laplace, expectation propagation and variational approximations"
      caption="One probit GP classifier, three Gaussian approximations to its latent posterior, with the kernel held fixed. Left: the approximate posterior mean of $f$ and $\pm 2$ sd for each. Right: the predicted probability $\Phi(\mu/\sqrt{1 + s^2})$ and the true class probability (dashed). EP and the variational Gaussian almost coincide. The Laplace mean is closer to zero and its band narrower, most visibly with a large signal sd $\sigma_f$, where the true posterior is most skewed. The readouts are the approximate log marginal likelihoods (Laplace, EP) and the evidence lower bound (variational)."
      controls={
        <>
          <NumberField
            label="training points $N$"
            value={state.n}
            onChange={(n) => set({ n })}
            min={12}
            max={80}
            step={1}
            integer
          />
          <NumberField
            label="length-scale $\ell$"
            value={ell}
            onChange={(v) =>
              set({ logEll: Math.min(ELL_RANGE[1], Math.max(ELL_RANGE[0], Math.round(Math.log10(v) * 100) / 100)) })
            }
            min={10 ** ELL_RANGE[0]}
            max={10 ** ELL_RANGE[1]}
            log
          />
          <NumberField
            label="signal sd $\sigma_f$"
            value={state.sf}
            onChange={(sf) => set({ sf })}
            min={0.3}
            max={6}
            step={0.1}
            ladder={[0.5, 1, 2, 4, 6]}
          />
          <NumberField
            label="data seed"
            value={state.seed}
            onChange={(seed) => set({ seed })}
            min={1}
            max={20}
            step={1}
            integer
          />
        </>
      }
      readouts={METHODS.map(({ key, label }) => ({
        label: key === 'vi' ? `${label} lower bound` : `${label} log evidence`,
        value: formatNumber(Number(r[key].evidence.toFixed(2))),
      }))}
    >
      <div className="grid gap-4 md:grid-cols-2">
        <ResponsiveChart className="min-w-0" aspect={360 / 320} build={buildLatent} />
        <ResponsiveChart className="min-w-0" aspect={360 / 320} build={buildProbability} />
      </div>
    </FigureFrame>
  )
}
