import { useCallback, useMemo } from 'react'
import { cartesian, histogram, lines, points } from 'omai-render/charts'
import type { Figure } from 'omai-render/figure'
import { DraggableLine, FigureFrame, NumberField, ResponsiveChart, useParams, useTokens } from 'omai-render/react'
import { formatNumber } from 'omai-render/theme'
import { crossEntropy as crossEntropyOf, entropy } from 'omai-engine/information'
import { item, softmax, toFlat } from 'omai-engine/tensor'

/** The true distribution: four outcomes with probabilities 1/2, 1/4, 1/8, 1/8, so H(p) = 1.75 bits. */
const P = [0.5, 0.25, 0.125, 0.125]
const OUTCOMES = [1, 2, 3, 4]
const H_P = item(entropy(P, { base: 2 }))

/** Model q = p tempered by T: q ∝ p^(1/T). T = 1 is exact, large T flattens towards uniform, small T sharpens. */
const model = (t: number): number[] => toFlat(softmax(P.map((p) => Math.log(p) / t)))
const crossEntropy = (q: number[]) => item(crossEntropyOf(P, q, { base: 2, normalise: false }))

const T_GRID = Array.from({ length: 121 }, (_, i) => 0.25 * Math.pow(16, i / 120))
const CURVE = T_GRID.map((t) => crossEntropy(model(t)))

/** Cross-entropy of a tempered model against the true distribution, split into entropy plus KL divergence. */
export function CrossEntropyGap() {
  const { values, set } = useParams({ temperature: 2 })
  const tokens = useTokens()
  const { temperature } = values
  const setT = (v: number) => set({ temperature: v })
  const q = useMemo(() => model(temperature), [temperature])
  const hpq = crossEntropy(q)

  const buildBars = useCallback(
    (fig: Figure) =>
      cartesian(
        [
          histogram(OUTCOMES, {
            bins: OUTCOMES.flatMap((o) => [o - 0.4, o + 0.4]),
            weights: q,
            name: 'model $q$',
            colour: tokens.tab0,
            opacity: 1,
          }),
          points([{ name: 'true $p$', x: OUTCOMES, y: P, colour: tokens.fg, symbol: 'diamond', size: 12 }]),
        ],
        {
          figure: fig,
          x: { label: 'outcome', limits: [0.5, 4.5], ticks: { interval: 1 } },
          y: { label: 'probability', limits: [0, 1] },
        },
      ),
    [q, tokens],
  )
  // The temperature is the horizontal position on the curve, so dragging along the axis sets it.
  const buildCurve = useCallback(
    (fig: Figure) =>
      cartesian(
        [
          lines([
            { name: 'cross-entropy $H(p, q)$', x: T_GRID, y: CURVE, colour: tokens.tab0 },
            { name: 'entropy $H(p)$', x: [0.25, 4], y: [H_P, H_P], colour: tokens.tab1, dash: 'dashed' },
          ]),
          points([{ name: 'current model', x: [temperature], y: [hpq], colour: tokens.fg }]),
        ],
        { figure: fig, x: { label: 'temperature $T$', limits: [0.25, 4] }, y: { label: 'bits', limits: [1.5, 3.2] } },
      ),
    [temperature, hpq, tokens],
  )

  return (
    <FigureFrame
      width="fill"
      height="auto"
      title="Cross-entropy is entropy plus KL divergence"
      caption="The true distribution $p$ has probabilities 1/2, 1/4, 1/8, 1/8, so its entropy is 1.75 bits. The model $q$ is $p$ tempered by $T$, $q \propto p^{1/T}$: $T = 1$ is exact, larger $T$ flattens $q$ towards uniform and smaller $T$ sharpens it. Left: $p$ (diamonds) against $q$ (bars). Right: the cross-entropy $H(p, q)$ against $T$. It never falls below $H(p)$, and the gap is $\mathrm{KL}(p \,\|\, q)$. Drag $T$ or use the slider."
      controls={
        <NumberField label="temperature $T$" value={temperature} onChange={setT} min={0.25} max={4} step={0.05} />
      }
      readouts={[
        { label: '$H(p)$', value: `${formatNumber(H_P)} bits` },
        { label: '$\\mathrm{KL}(p \\,\\|\\, q)$', value: `${formatNumber(hpq - H_P)} bits` },
        { label: '$H(p, q)$', value: `${formatNumber(hpq)} bits` },
        { label: 'perplexity of $q$', value: formatNumber(2 ** hpq) },
        { label: 'perplexity of $p$', value: formatNumber(2 ** H_P) },
      ]}
    >
      <div className="grid gap-4 md:grid-cols-2">
        <ResponsiveChart aspect={1.2} narrowAspect={1.5} build={buildBars} />
        <ResponsiveChart
          aspect={1.2}
          narrowAspect={1.5}
          build={buildCurve}
          overlay={
            <DraggableLine
              colour={tokens.tab2}
              axis="x"
              value={temperature}
              onChange={setT}
              min={0.25}
              max={4}
              step={0.05}
              label="$T$"
            />
          }
        />
      </div>
    </FigureFrame>
  )
}
