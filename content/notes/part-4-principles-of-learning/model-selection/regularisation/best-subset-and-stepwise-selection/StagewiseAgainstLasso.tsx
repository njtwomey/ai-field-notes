import { useCallback, useMemo } from 'react'
import { cartesian, lines } from 'omai-render/charts'
import type { Figure } from 'omai-render/figure'
import { FigureFrame, NumberField, ResponsiveChart, useParams, useTokens, useSettled } from 'omai-render/react'
import { formatNumber } from 'omai-render/theme'
import { diabetes } from 'omai-engine/datasets'
import { standardScaler } from 'omai-engine/learn/preprocessing'
import { larsPath } from 'omai-engine/linear'
import { mean, sub } from 'omai-engine/tensor'
import { forwardStagewise } from '../_shared/subsets'

const MAX_STEPS = 40000

/** The diabetes data: ten standardised features, centred target. */
function diabetesData() {
  const raw = diabetes()
  const x = standardScaler().fit({ x: raw.x }).transform(raw.x)
  return { x, y: sub(raw.y, mean(raw.y)) }
}

/**
 * Incremental forward stagewise regression with step ε against the exact lasso path from the LARS–lasso algorithm, on
 * the diabetes data, both plotted against the ℓ1 norm of the coefficients.
 */
export function StagewiseAgainstLasso() {
  const { values: state, set } = useParams({ epsilon: 0.2 })
  const data = useMemo(() => {
    const { x, y } = diabetesData()
    // The lasso path knot by knot; each knot's ℓ1 norm, and one row per feature.
    const knots = larsPath({ x, y }, { method: 'lasso' }).coefs
    const l1 = knots.map((w) => w.reduce((a, v) => a + Math.abs(v), 0))
    const coef = knots[0].map((_, j) => knots.map((w) => w[j]))
    return { x, y, lasso: { l1, coef } }
  }, [])
  // The stagewise path reruns once ε comes to rest.
  const epsilon = useSettled(state.epsilon)
  const s = useMemo(() => {
    const path = forwardStagewise(data.x, data.y, { epsilon, steps: MAX_STEPS })
    return { l1: path.l1, coef: path.coef, steps: path.features.length, converged: path.converged }
  }, [data, epsilon])
  const stale = epsilon !== state.epsilon

  const t = useTokens()
  const build = useCallback(
    (fig: Figure) =>
      cartesian(
        [
          lines(
            data.lasso.coef.map((row) => ({
              name: 'lasso path',
              x: data.lasso.l1,
              y: row,
              colour: t.fg,
              width: 1.5,
              dash: 'dashed' as const,
            })),
          ),
          lines(
            s.coef.map((row) => ({
              name: `forward stagewise, $\\varepsilon = ${epsilon}$`,
              x: s.l1,
              y: row,
              colour: t.tab0,
              width: 2,
              opacity: stale ? 0.4 : 1,
            })),
          ),
        ],
        { figure: fig, x: { label: '$\\norm{w}_1$' }, y: { label: 'coefficient' } },
      ),
    [data, s, epsilon, stale, t],
  )
  return (
    <FigureFrame
      width="fill"
      height="auto"
      title="Forward stagewise approaches the lasso path"
      caption="Coefficients of the ten standardised diabetes features against the $\ell_1$ norm of the coefficient vector. Ink, dashed: the exact lasso path, computed knot by knot by least-angle regression with the lasso modification. Blue: incremental forward stagewise regression, which moves the coefficient of the feature most correlated with the residual by $\varepsilon$ at each step. With a large $\varepsilon$ the stagewise path is jagged and overshoots; as $\varepsilon$ falls it settles onto the lasso path, which it follows wherever the lasso coefficients move monotonically. Stagewise stops when no step of size $\varepsilon$ lowers the residual sum of squares, short of the least-squares fit at the right-hand end of the lasso path; the smaller $\varepsilon$, the closer it gets."
      controls={
        <NumberField
          label="step $\varepsilon$"
          value={state.epsilon}
          onChange={(v) => set({ epsilon: v })}
          min={0.01}
          max={20}
          ladder={[0.05, 0.2, 1, 5]}
        />
      }
      readouts={[
        { label: 'stagewise steps', value: `${s.steps}${s.converged ? '' : ' (step limit reached)'}` },
        { label: 'final $\\norm{w}_1$', value: formatNumber(Number(s.l1[s.l1.length - 1].toPrecision(4))) },
      ]}
    >
      <ResponsiveChart aspect={720 / 280} narrowAspect={1.4} build={build} />
    </FigureFrame>
  )
}
