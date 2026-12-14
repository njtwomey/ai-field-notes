import { useCallback, useMemo } from 'react'
import { cartesian, lines } from 'omai-render/charts'
import type { Figure } from 'omai-render/figure'
import {
  DraggableLine,
  FigureFrame,
  NumberField,
  ResponsiveChart,
  useParams,
  Choice,
  useTokens,
} from 'omai-render/react'
import { formatNumber } from 'omai-render/theme'
import { MathText } from '@/components/content/MathText'
import { useClassColors } from '../_shared/classColor'
import { adjacentCategoryProbabilities } from '../_shared/adjacentCategory'
import { ordinalProbabilities } from 'omai-engine/linear'
import { linspace, toFlat } from 'omai-engine/tensor'

type Family = 'cumulative' | 'continuation' | 'adjacent'
const FAMILIES: { value: Family; label: string }[] = [
  { value: 'cumulative', label: 'cumulative' },
  { value: 'continuation', label: 'continuation ratio' },
  { value: 'adjacent', label: 'adjacent category' },
]
const ETA = toFlat(linspace(-6, 6, 241))
const THETA = [-2, 0, 1.5]

/** Class probabilities `[n, K]` (row-major) at linear predictors η: the engine's cumulative and sequential modes, and the adjacent-category stand-in. */
const probabilities = (family: Family, eta: number[]) =>
  family === 'adjacent'
    ? adjacentCategoryProbabilities(eta, THETA)
    : ordinalProbabilities(eta, THETA, 'logit', family === 'cumulative' ? 'cumulative' : 'sequential')

const probsOf = (family: Family, eta: number) => Array.from(probabilities(family, [eta]))

/** The binary logits each family sets equal to θ_k − η (or η − θ_k), evaluated at one η. */
function logits(family: Family, eta: number): { label: string; value: number }[] {
  const p = probsOf(family, eta)
  const logit = (q: number) => Math.log(q / (1 - q))
  return THETA.map((_, k) => {
    const upTo = p.slice(0, k + 1).reduce((a, b) => a + b, 0)
    if (family === 'cumulative') return { label: `logit P(y ≤ ${k + 1})`, value: logit(upTo) }
    if (family === 'continuation') {
      const atLeast = p.slice(k).reduce((a, b) => a + b, 0)
      return { label: `logit P(y = ${k + 1} | y ≥ ${k + 1})`, value: logit(p[k] / atLeast) }
    }
    return { label: `log P(y = ${k + 2})/P(y = ${k + 1})`, value: Math.log(p[k + 1] / p[k]) }
  })
}

/**
 * Class probabilities against the linear predictor for three ordinal families that share the same thresholds and
 * predictor. Each family is logistic regression on a different set of binary comparisons.
 */
export function LinkFamilies() {
  const { values: state, set } = useParams({ family: 'continuation' as Family, eta: 0 })
  const colors = useClassColors(4)
  const t = useTokens()

  const curves = useMemo(() => {
    const flat = probabilities(state.family, ETA)
    const K = THETA.length + 1
    return [0, 1, 2, 3].map((k) => ({
      name: `$P(y = ${k + 1})$`,
      x: ETA,
      y: ETA.map((_, i) => flat[i * K + k]),
      colour: colors[k],
    }))
  }, [state.family, colors])

  const here = logits(state.family, state.eta)
  const setEta = (v: number) =>
    set({ eta: Number((Math.round(Math.min(6, Math.max(-6, v)) / 0.05) * 0.05).toFixed(2)) })

  const build = useCallback(
    (fig: Figure) =>
      cartesian([lines(curves)], {
        figure: fig,
        x: { label: 'linear predictor $\\eta$', limits: [-6, 6] },
        y: { label: 'class probability', limits: [0, 1] },
      }),
    [curves],
  )

  return (
    <FigureFrame
      width="fill"
      height="auto"
      title="Three ways to split an ordered outcome into binary comparisons"
      caption={
        <MathText text="Four classes, thresholds $\theta = (-2, 0, 1.5)$ and one linear predictor $\eta$. The cumulative family compares $y \le k$ with $y > k$; the continuation ratio compares $y = k$ with $y > k$ among outcomes that reached $k$; the adjacent-category family compares $y = k + 1$ with $y = k$. The readouts show each family's three binary logits at the cursor: each is $\pm(\eta - \theta_k)$ by construction. Drag the cursor along $\eta$." />
      }
      controls={
        <>
          <Choice label="family" value={state.family} options={FAMILIES} onChange={(v) => set({ family: v })} />
          <NumberField
            label="linear predictor $\eta$"
            value={state.eta}
            onChange={(v) => set({ eta: v })}
            min={-6}
            max={6}
            step={0.05}
          />
        </>
      }
      readouts={here.map((l) => ({ label: l.label, value: formatNumber(l.value) }))}
    >
      <div role="img" aria-label="Class probability curves for the chosen ordinal family">
        <ResponsiveChart
          aspect={720 / 300}
          narrowAspect={1.4}
          build={build}
          overlay={
            <DraggableLine
              colour={t.tab4}
              axis="x"
              value={state.eta}
              onChange={setEta}
              min={-6}
              max={6}
              step={0.05}
              label="η"
            />
          }
        />
      </div>
    </FigureFrame>
  )
}
