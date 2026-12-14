import { useCallback, useMemo, useState } from 'react'
import { cartesian, lines } from 'omai-render/charts'
import type { Figure } from 'omai-render/figure'
import {
  DraggableLine,
  FigureFrame,
  NumberField,
  ResponsiveChart,
  useParams,
  useTokens,
  Choice,
} from 'omai-render/react'
import { formatNumber } from 'omai-render/theme'
import { laplace, normal } from 'omai-engine/dists'
import { ndtr } from 'omai-engine/numerics/special'
import { item, linspace, toFlat } from 'omai-engine/tensor'

type Mechanism = 'laplace' | 'gaussian'

const MECHANISMS: { value: Mechanism; label: string }[] = [
  { value: 'laplace', label: 'Laplace' },
  { value: 'gaussian', label: 'Gaussian' },
]
const COUNT = 10
const XS = toFlat(linspace(-10, 30, 801))
const snap = (v: number) => Number((Math.round(Math.min(30, Math.max(-10, v)) / 0.1) * 0.1).toFixed(1))

/** The largest peak seen so far: the density axis only grows. */
function useHeldTop(peak: number) {
  const [held, setHeld] = useState(peak)
  if (peak > held) setHeld(peak)
  return Math.max(held, peak)
}

/**
 * The output densities of a noisy count on two neighbouring data sets whose true counts differ by the sensitivity Δ.
 * Laplace noise of scale Δ/ε keeps the density ratio within e^ε everywhere. Gaussian noise with the same standard
 * deviation has a ratio that grows without bound in the tails, so it needs the extra slack δ.
 */
export function NeighbouringOutputs() {
  const t = useTokens()
  const { values, set } = useParams({ mech: 'laplace' as Mechanism, eps: 0.5, delta: 1, z: 13 })
  const { mech, eps, delta, z } = values

  const b = delta / eps
  const sd = Math.SQRT2 * b
  const a = COUNT
  const a2 = COUNT + delta
  const curves = useMemo(() => {
    const law = (m: number) => (mech === 'laplace' ? laplace(m, b) : normal(m, sd))
    return { d: toFlat(law(a).prob(XS)), d2: toFlat(law(a2).prob(XS)) }
  }, [mech, b, sd, a, a2])
  const top = useHeldTop(Math.max(...curves.d))

  // Privacy loss at the output z: log of the ratio of the two densities.
  const loss =
    mech === 'laplace' ? (Math.abs(z - a2) - Math.abs(z - a)) / b : ((z - a2) ** 2 - (z - a) ** 2) / (2 * sd * sd)
  // Probability that the privacy loss exceeds ε when the output is drawn on D. Zero for Laplace; for Gaussian the loss
  // is normal with mean Δ²/(2s²) and standard deviation Δ/s.
  const tail = mech === 'laplace' ? 0 : 1 - item(ndtr((eps - delta ** 2 / (2 * sd * sd)) / (delta / sd)))

  const build = useCallback(
    (fig: Figure) =>
      cartesian(
        [
          lines([
            { name: `output on $D$ (count ${a})`, x: XS, y: curves.d, colour: t.tab0, area: true },
            { name: `output on $D'$ (count ${a2})`, x: XS, y: curves.d2, colour: t.tab1, area: true },
          ]),
        ],
        {
          figure: fig,
          x: { label: 'released count', limits: [-10, 30] },
          y: { label: 'density', limits: [0, top * 1.05] },
        },
      ),
    [curves, a, a2, top, t],
  )

  return (
    <FigureFrame
      width="fill"
      height="auto"
      title="Noisy counts on neighbouring data sets"
      purpose="Compare the output distributions of a noisy count on two neighbouring data sets and read the privacy loss at a dragged output z."
      caption="Two data sets differ in one person, which changes a count by at most the sensitivity $\Delta$. Each curve is the distribution of the released count. Drag the output $z$: the privacy loss is the log ratio of the two densities at $z$. With Laplace noise of scale $\Delta/\varepsilon$ it never exceeds $\varepsilon$, so no output betrays whether the person is in the data by more than a factor $e^\varepsilon$. Switch to Gaussian noise of the same standard deviation: the loss is small near the centre but grows without bound in the tails, and the probability of exceeding $\varepsilon$ becomes the $\delta$ of $(\varepsilon, \delta)$-privacy."
      controls={
        <>
          <Choice label="noise" value={mech} options={MECHANISMS} onChange={(v) => set({ mech: v })} />
          <NumberField
            label="privacy budget $\varepsilon$"
            value={eps}
            onChange={(v) => set({ eps: v })}
            min={0.1}
            max={2}
            step={0.05}
          />
          <NumberField
            label="sensitivity $\Delta$"
            value={delta}
            onChange={(v) => set({ delta: v })}
            min={1}
            max={3}
            step={1}
            integer
          />
        </>
      }
      readouts={[
        { label: 'noise standard deviation', value: formatNumber(sd) },
        { label: 'privacy loss at $z$', value: formatNumber(Math.abs(loss)) },
        { label: 'bound $\\varepsilon$', value: formatNumber(eps) },
        { label: '$P$(loss $> \\varepsilon$) on $D$', value: tail === 0 ? '0' : tail.toExponential(2) },
      ]}
    >
      <ResponsiveChart
        aspect={720 / 280}
        build={build}
        overlay={
          <DraggableLine
            colour={t.tab2}
            axis="x"
            value={z}
            onChange={(v) => set({ z: snap(v) })}
            min={-10}
            max={30}
            step={0.1}
            label="output $z$"
          />
        }
      />
    </FigureFrame>
  )
}
