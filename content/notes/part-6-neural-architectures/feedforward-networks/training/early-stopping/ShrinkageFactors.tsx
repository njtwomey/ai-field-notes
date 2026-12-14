import { useCallback, useMemo } from 'react'
import { cartesian, lines } from 'omai-render/charts'
import type { Figure } from 'omai-render/figure'
import { DraggableLine, FigureFrame, NumberField, ResponsiveChart, useParams, useTokens } from 'omai-render/react'
import { formatNumber } from 'omai-render/theme'

const LAMBDA_RANGE: [number, number] = [1e-3, 1e2]
const LAMBDAS = Array.from({ length: 201 }, (_, i) => 10 ** (-3 + (5 * i) / 200))

/**
 * The fraction of each eigen-direction's optimum recovered by τ steps of gradient descent from zero, beside ridge
 * regression's fraction at the matching penalty α = 1/(τη).
 */
export function ShrinkageFactors() {
  const t = useTokens()
  const { values, set } = useParams({ steps: 100, eta: 0.01 })
  const { steps, eta } = values
  const alpha = 1 / (steps * eta)
  const stable = useMemo(() => LAMBDAS.filter((l) => l * eta < 2), [eta])

  const curves = useMemo(
    () => ({
      early: stable.map((l) => 1 - (1 - eta * l) ** steps),
      ridge: stable.map((l) => l / (l + alpha)),
    }),
    [stable, eta, steps, alpha],
  )

  const build = useCallback(
    (fig: Figure) =>
      cartesian(
        [
          lines([
            {
              name: `gradient descent, $\\tau$ = ${steps} steps`,
              x: stable,
              y: curves.early,
              colour: t.tab0,
              width: 2,
            },
            {
              name: `ridge, $\\alpha = 1/(\\tau\\eta)$ = ${formatNumber(alpha)}`,
              x: stable,
              y: curves.ridge,
              colour: t.tab1,
              width: 2,
            },
          ]),
        ],
        {
          figure: fig,
          x: { label: 'curvature $\\lambda_k$ (eigenvalue of the Hessian)', scale: 'log', limits: LAMBDA_RANGE },
          y: { label: 'fraction of $\\theta_k^*$ recovered', limits: [-0.05, 1.05] },
        },
      ),
    [stable, curves, steps, alpha, t],
  )

  return (
    <FigureFrame
      width="fill"
      height="auto"
      title="Early stopping and ridge shrink the same directions"
      caption={`For a quadratic loss with Hessian eigenvalues $\\lambda_k$, $\\tau$ steps of gradient descent of size $\\eta$ from zero recover the fraction $1 - (1 - \\eta\\lambda_k)^\\tau$ of the optimum in direction $k$ (blue). Ridge regression with penalty $\\alpha$ recovers $\\lambda_k/(\\lambda_k + \\alpha)$ (orange). With $\\alpha = 1/(\\tau\\eta)$ (the vertical line) the two agree where $\\lambda_k \\ll \\alpha$, and early stopping recovers the high-curvature directions almost fully where ridge still shrinks them. Drag the line to change $\\alpha$, which sets $\\tau = 1/(\\alpha\\eta)$. Directions with $\\eta\\lambda_k \\geq 2$ are omitted: gradient descent diverges there.`}
      controls={
        <>
          <NumberField
            label="steps $\tau$"
            value={steps}
            onChange={(v) => set({ steps: v })}
            min={1}
            max={100000}
            integer
            log
            ladder={[10, 100, 1000, 10000]}
          />
          <NumberField
            label="step size $\eta$"
            value={eta}
            onChange={(v) => set({ eta: v })}
            min={1e-4}
            max={0.1}
            log
            ladder={[0.001, 0.01, 0.1]}
          />
        </>
      }
      readouts={[
        { label: 'matching penalty $\\alpha = 1/(\\tau\\eta)$', value: formatNumber(alpha) },
        { label: 'gradient descent at $\\lambda = \\alpha$', value: formatNumber(1 - (1 - eta * alpha) ** steps) },
        { label: 'ridge at $\\lambda = \\alpha$', value: '0.5' },
      ]}
    >
      <ResponsiveChart
        aspect={720 / 320}
        build={build}
        overlay={
          <DraggableLine
            axis="x"
            value={alpha}
            onChange={(v) => {
              const a = Math.min(LAMBDA_RANGE[1], Math.max(LAMBDA_RANGE[0], v))
              set({ steps: Math.max(1, Math.round(1 / (a * eta))) })
            }}
            min={LAMBDA_RANGE[0]}
            max={LAMBDA_RANGE[1]}
            label="$\alpha$"
            colour={t.tab2}
          />
        }
      />
    </FigureFrame>
  )
}
