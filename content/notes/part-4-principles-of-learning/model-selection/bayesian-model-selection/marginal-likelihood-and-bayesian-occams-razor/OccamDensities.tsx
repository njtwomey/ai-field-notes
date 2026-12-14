import { useCallback, useMemo, useState } from 'react'
import { cartesian, lines } from 'omai-render/charts'
import type { Figure } from 'omai-render/figure'
import { DraggableLine, FigureFrame, NumberField, ResponsiveChart, useTokens } from 'omai-render/react'
import { formatNumber } from 'omai-render/theme'
import { normal } from 'omai-engine/dists'
import { item, linspace, softmax, toFlat } from 'omai-engine/tensor'

/** The candidate models: the prior sd τ of the mean (0 fixes μ = 0), with their palette slots. */
const MODELS = [
  { tau: 0, name: 'M₀: μ = 0', slot: 0 },
  { tau: 0.5, name: 'τ = 0.5', slot: 1 },
  { tau: 2, name: 'τ = 2', slot: 2 },
  { tau: 20, name: 'τ = 20', slot: 3 },
] as const
const RANGE: [number, number] = [-3, 3]
const GRID = linspace(RANGE[0], RANGE[1], 241)
const GRID_X = Array.from(toFlat(GRID))
const fmt = (v: number) => formatNumber(Number(v.toPrecision(3)))
const snap = (x: number) => Math.max(RANGE[0], Math.min(RANGE[1], Math.round(x * 20) / 20))

/** A top that only grows while `key` stays the same. */
function useHeldTop(peak: number, key: string): number {
  const [held, setHeld] = useState({ key, top: peak })
  const top = held.key === key ? Math.max(held.top, peak) : peak
  if (held.key !== key || top !== held.top) setHeld({ key, top })
  return top
}

/**
 * The evidence of four models of a normal mean as densities over the sufficient statistic ȳ, with the observed ȳ
 * draggable: each model's evidence is its density at the observed value.
 */
export function OccamDensities() {
  const tk = useTokens()
  const [n, setN] = useState(16)
  const [ybar, setYbar] = useState(0.5)
  const curves = useMemo(
    () =>
      MODELS.map((m) => {
        const d = normal(0, Math.sqrt(m.tau * m.tau + 1 / n))
        return { ...m, d, y: Array.from(toFlat(d.prob(GRID))) }
      }),
    [n],
  )
  const logEv = curves.map((c) => item(c.d.logProb(ybar)))
  const post = toFlat(softmax(logEv))
  const best = logEv.indexOf(Math.max(...logEv))
  const top = useHeldTop(Math.max(...curves.flatMap((c) => c.y)), `${n}`)
  const build = useCallback(
    (fig: Figure) => {
      const slots = [tk.tab0, tk.tab1, tk.tab2, tk.tab3]
      return cartesian([lines(curves.map((c) => ({ name: c.name, x: GRID_X, y: c.y, colour: slots[c.slot] })))], {
        figure: fig,
        x: { label: 'sample mean ȳ', limits: RANGE },
        y: { label: 'density p(ȳ | M)', limits: [0, top * 1.05] },
      })
    },
    [curves, top, tk],
  )
  return (
    <FigureFrame
      width="fill"
      height="auto"
      title="Evidence as a density over data sets"
      caption="Four models of the mean $\mu$ of $n$ observations from $\mathcal{N}(\mu, 1)$: $M_0$ (blue) fixes $\mu = 0$, and the others give $\mu$ a $\mathcal{N}(0, \tau^2)$ prior ($\tau = 0.5$ orange, $\tau = 2$ green, $\tau = 20$ yellow). Each curve is the model's prior predictive density of the sample mean, $\mathcal{N}(0, \tau^2 + 1/n)$. It integrates to one over all possible data, so a wide prior ($\tau = 20$) spreads its probability thinly and a narrow one piles it near zero. The evidence of each model is the height of its curve at the observed $\bar{y}$. Drag the vertical line to move the observed mean. Near zero the narrow models win; far from zero only the wider models predicted it, and the $\tau = 20$ model never wins against $\tau = 2$ inside this range, because it wastes probability on means that are never observed."
      controls={
        <>
          <NumberField
            label="observations n"
            value={n}
            onChange={setN}
            min={2}
            max={200}
            integer
            ladder={[4, 16, 64]}
          />
          <NumberField
            label="observed mean ȳ"
            value={ybar}
            onChange={setYbar}
            min={RANGE[0]}
            max={RANGE[1]}
            step={0.05}
          />
        </>
      }
      readouts={[
        ...curves.map((c, i) => ({ label: `P(${c.name} | data)`, value: fmt(post[i]) })),
        { label: 'largest evidence', value: curves[best].name },
      ]}
    >
      <ResponsiveChart
        aspect={720 / 280}
        narrowAspect={1.3}
        build={build}
        overlay={
          <DraggableLine
            colour={tk.tab4}
            axis="x"
            value={ybar}
            onChange={(x) => setYbar(snap(x))}
            min={RANGE[0]}
            max={RANGE[1]}
            step={0.05}
            label="observed ȳ"
          />
        }
      />
    </FigureFrame>
  )
}
