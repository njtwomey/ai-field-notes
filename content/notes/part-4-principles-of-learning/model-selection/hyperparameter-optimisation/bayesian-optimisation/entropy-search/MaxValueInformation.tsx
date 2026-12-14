import { useCallback, useMemo } from 'react'
import { band, cartesian, lines, points } from 'omai-render/charts'
import type { Figure } from 'omai-render/figure'
import {
  DraggableLine,
  FigureFrame,
  NumberField,
  ResponsiveChart,
  useParams,
  useTokens,
  useHeldRange,
} from 'omai-render/react'
import { formatNumber } from 'omai-render/theme'
import { fitRange } from 'omai-render/figure'
import { normal, truncatedNormal } from 'omai-engine/dists'
import { item, linspace, toFlat } from 'omai-engine/tensor'
import { maxValueEntropySearch } from 'omai-engine/tune'

const F_AXIS = toFlat(linspace(-3, 3, 481))
const GAMMA_AXIS = toFlat(linspace(-3, 4, 141))
/** MES for one sample of the minimum, as a function of γ = (μ − f*)/σ: μ = γ, σ = 1, f* = 0. */
const MES_CURVE = toFlat(
  maxValueEntropySearch(
    GAMMA_AXIS,
    GAMMA_AXIS.map(() => 1),
    { samples: [0] },
  ),
)
const snap = (v: number) => Math.min(2, Math.max(-3, Number((Math.round(v / 0.05) * 0.05).toFixed(2))))

/**
 * What one sample f* of the minimum value tells about a candidate's value: conditioning on f(λ) ≥ f* truncates its
 * Gaussian posterior, and the drop in entropy is the max-value entropy search acquisition for that sample.
 */
export function MaxValueInformation() {
  const t = useTokens()
  const { values, set } = useParams({ mu: 0, sigma: 0.5, ystar: -0.5 })
  const { mu, sigma, ystar } = values

  const result = useMemo(() => {
    const before = normal(mu, sigma)
    const after = truncatedNormal(mu, sigma, ystar, Infinity)
    return {
      p: toFlat(before.prob(F_AXIS)),
      q: toFlat(after.prob(F_AXIS)),
      hBefore: item(before.entropy()),
      hAfter: item(after.entropy()),
      mes: item(maxValueEntropySearch([mu], [sigma], { samples: [ystar] })),
    }
  }, [mu, sigma, ystar])

  const gamma = (mu - ystar) / sigma
  const dRange = useHeldRange(fitRange([0, ...result.p, ...result.q], [0, 1], 0.05), 'density')
  const buildDensity = useCallback(
    (fig: Figure) =>
      cartesian(
        [
          band([
            {
              name: 'posterior p(f)',
              x: F_AXIS,
              lower: F_AXIS.map(() => 0),
              upper: result.p,
              colour: t.tab0,
              opacity: 0.15,
            },
          ]),
          lines([
            { x: F_AXIS, y: result.p, colour: t.tab0, width: 2 },
            { name: 'given f ≥ f*', x: F_AXIS, y: result.q, colour: t.tab1, width: 2 },
          ]),
        ],
        {
          figure: fig,
          title: 'one candidate',
          x: { label: 'value of f(λ)', limits: [-3, 3] },
          y: { label: 'density', limits: dRange },
        },
      ),
    [result, dRange, t],
  )
  const buildScore = useCallback(
    (fig: Figure) =>
      cartesian(
        [
          lines([{ name: 'γφ(γ)/2Φ(γ) − log Φ(γ)', x: GAMMA_AXIS, y: MES_CURVE, colour: t.tab1, width: 2 }]),
          points([{ name: 'this candidate', x: [gamma], y: [result.mes], colour: t.fg, size: 9 }]),
        ],
        {
          figure: fig,
          title: 'score against γ',
          x: { label: 'γ = (μ − f*)/σ', limits: [-3, 4] },
          y: { label: 'information about min f (nats)', limits: [0, 2] },
        },
      ),
    [gamma, result, t],
  )

  return (
    <FigureFrame
      width="fill"
      height="auto"
      title="What one sample of the minimum teaches about a candidate"
      caption="Left: the posterior density of a candidate's value $f(\lambda) \sim \mathcal{N}(\mu, \sigma^2)$ (blue, shaded), and the same density conditioned on $f(\lambda) \ge f^*$ (orange), where $f^*$ is one sample of the minimum value of $f$. Drag the vertical line $f^*$. The drop in entropy between the two is the max-value entropy search score for that sample. Right: that score (orange) as a function of $\gamma = (\mu - f^*)/\sigma$ alone, with the candidate as an ink dot. It falls steadily with $\gamma$, so with a single sample, maximising it is the same as maximising the probability $\Phi(-\gamma)$ that the candidate's value falls below $f^*$."
      controls={
        <>
          <NumberField
            label="posterior mean μ"
            value={mu}
            onChange={(v) => set({ mu: v })}
            min={-2}
            max={2}
            step={0.05}
          />
          <NumberField
            label="posterior sd σ"
            value={sigma}
            onChange={(v) => set({ sigma: v })}
            min={0.1}
            max={1.5}
            step={0.05}
          />
        </>
      }
      readouts={[
        { label: 'γ', value: formatNumber(gamma) },
        { label: 'entropy before (nats)', value: formatNumber(result.hBefore) },
        { label: 'entropy after', value: formatNumber(result.hAfter) },
        { label: 'drop', value: formatNumber(result.hBefore - result.hAfter) },
        { label: 'MES score', value: formatNumber(result.mes) },
      ]}
    >
      <div className="grid gap-4 md:grid-cols-2">
        <ResponsiveChart
          className="min-w-0"
          aspect={360 / 280}
          narrowAspect={1.2}
          build={buildDensity}
          overlay={
            <DraggableLine
              colour={t.tab2}
              axis="x"
              value={ystar}
              onChange={(v) => set({ ystar: snap(v) })}
              min={-3}
              max={2}
              step={0.05}
              label="f*"
            />
          }
        />
        <ResponsiveChart className="min-w-0" aspect={360 / 280} narrowAspect={1.2} build={buildScore} />
      </div>
    </FigureFrame>
  )
}
