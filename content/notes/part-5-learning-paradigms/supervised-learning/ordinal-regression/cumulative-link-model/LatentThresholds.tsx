import { useCallback, useMemo, useState } from 'react'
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
import { classAxis, classBars, useClassColors } from '../_shared/classColor'
import { expit, ndtr, normalPdf } from 'omai-engine/numerics/special'
import { item, linspace, toFlat } from 'omai-engine/tensor'

type Link = 'logit' | 'probit'
const LINKS: { value: Link; label: string }[] = [
  { value: 'logit', label: 'logit (logistic noise)' },
  { value: 'probit', label: 'probit (Gaussian noise)' },
]
const Z = toFlat(linspace(-7, 7, 281))
const GAP = 0.2

const logisticPdf = (z: number) => item(expit(z)) * (1 - item(expit(z)))

/**
 * The latent-variable view of a cumulative link model with four classes: y* = η + ε, and the class is the interval of
 * the real line into which y* falls. The thresholds are draggable; the class probabilities are the areas between them.
 */
export function LatentThresholds() {
  const { values: state, set } = useParams({ eta: 0.5, link: 'logit' as Link })
  const [theta, setTheta] = useState([-2, 0, 1.5])

  // Keep the thresholds ordered, at least GAP apart, and inside the plotted range.
  const setThreshold = (j: number) => (v: number) =>
    setTheta((th) => {
      const lo = j > 0 ? th[j - 1] + GAP : -6
      const hi = j < th.length - 1 ? th[j + 1] - GAP : 6
      const next = th.slice()
      next[j] = Math.round(Math.min(hi, Math.max(lo, v)) * 100) / 100
      return next
    })

  const colors = useClassColors(4)
  const tk = useTokens()
  const [t0, t1, t2] = theta
  const { pieces, probs } = useMemo(() => {
    const th = [t0, t1, t2]
    const pdf = state.link === 'logit' ? logisticPdf : (v: number) => item(normalPdf(v))
    const cdf = state.link === 'logit' ? (v: number) => item(expit(v)) : (v: number) => item(ndtr(v))
    const edges = [-Infinity, ...th, Infinity]
    // One filled piece of the density per class, so each area reads as that class's probability.
    const pieces = edges.slice(0, -1).map((lo, k) => {
      const hi = edges[k + 1]
      const zs = [Math.max(lo, -7), ...Z.filter((z) => z > lo && z < hi), Math.min(hi, 7)]
      return { name: `class ${k + 1}`, x: zs, y: zs.map((z) => pdf(z - state.eta)), area: true, colour: colors[k] }
    })
    const cum = [0, ...th.map((t) => cdf(t - state.eta)), 1]
    return { pieces, probs: cum.slice(1).map((c, k) => c - cum[k]) }
  }, [t0, t1, t2, state.eta, state.link, colors])

  const top = state.link === 'logit' ? 0.27 : 0.42
  const buildDensity = useCallback(
    (fig: Figure) =>
      cartesian([lines(pieces)], {
        figure: fig,
        x: { label: 'latent score $y^*$', limits: [-7, 7] },
        y: { label: 'density', limits: [0, top] },
      }),
    [pieces, top],
  )
  const buildBars = useCallback(
    (fig: Figure) =>
      cartesian([classBars(probs, colors, '$P(y = k)$')], {
        figure: fig,
        legend: false,
        x: classAxis('class $k$', 4),
        y: { label: 'probability', limits: [0, 1] },
      }),
    [probs, colors],
  )

  return (
    <FigureFrame
      width="fill"
      height="auto"
      title="Thresholds cut the latent density into classes"
      caption={
        <MathText text="The latent score $y^* = \eta + \epsilon$ has its noise density centred on the linear predictor $\eta$. The thresholds $\theta_1 < \theta_2 < \theta_3$ cut the real line into four intervals, and each class probability is the area of the density over its interval. Drag the thresholds (or use their sliders); move $\eta$ to shift the whole density. Moving $\eta$ right moves mass towards the higher classes, which is the only way the inputs act." />
      }
      controls={
        <>
          <NumberField
            label="linear predictor $\eta$"
            value={state.eta}
            onChange={(v) => set({ eta: v })}
            min={-5}
            max={5}
            step={0.1}
          />
          <Choice label="link" value={state.link} options={LINKS} onChange={(v) => set({ link: v })} />
          {theta.map((t, j) => (
            <NumberField
              key={j}
              label={`threshold $\\theta_${j + 1}$`}
              value={t}
              onChange={setThreshold(j)}
              min={-6}
              max={6}
              step={0.05}
            />
          ))}
        </>
      }
      readouts={probs.map((p, k) => ({ label: `P(y = ${k + 1})`, value: formatNumber(p) }))}
    >
      <div className="grid grid-cols-1 gap-4 lg:grid-cols-[3fr_2fr]">
        <div role="img" aria-label="Latent noise density split into class regions by thresholds">
          <ResponsiveChart
            className="min-w-0"
            aspect={720 / 280}
            narrowAspect={430 / 280}
            build={buildDensity}
            overlay={
              <>
                {theta.map((t, j) => (
                  <DraggableLine
                    colour={tk.tab4}
                    key={j}
                    axis="x"
                    value={t}
                    onChange={setThreshold(j)}
                    min={-6}
                    max={6}
                    label={`θ${j + 1}`}
                  />
                ))}
              </>
            }
          />
        </div>
        <div role="img" aria-label="Class probabilities">
          <ResponsiveChart className="min-w-0" aspect={720 / 280} narrowAspect={290 / 280} build={buildBars} />
        </div>
      </div>
    </FigureFrame>
  )
}
