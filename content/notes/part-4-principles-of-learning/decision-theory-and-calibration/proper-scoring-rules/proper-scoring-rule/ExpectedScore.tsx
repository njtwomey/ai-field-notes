import { useCallback, useMemo } from 'react'
import { cartesian, lines } from 'omai-render/charts'
import type { Figure } from 'omai-render/figure'
import { FigureFrame, NumberField, ResponsiveChart, useParams, useTokens } from 'omai-render/react'
import { formatNumber } from 'omai-render/theme'
import { linspace, toFlat } from 'omai-engine/tensor'

const Q = toFlat(linspace(0.005, 0.995, 199))

/**
 * Excess expected loss S(q, p) − S(p, p) of reporting probability q for a binary event whose true probability is p,
 * for the log, Brier and spherical losses (proper: minimised at q = p) and the linear loss 1 − q_y (improper).
 */
export function ExpectedScore() {
  const { values, set } = useParams({ p: 0.7 })

  const r = useMemo(() => {
    const P = values.p
    const log = (q: number) => -(P * Math.log(q) + (1 - P) * Math.log(1 - q))
    const brier = (q: number) => 2 * (P * (1 - q) ** 2 + (1 - P) * q ** 2)
    const sph = (q: number) => 1 - (P * q + (1 - P) * (1 - q)) / Math.hypot(q, 1 - q)
    const lin = (q: number) => 1 - (P * q + (1 - P) * (1 - q))
    const excess = (f: (q: number) => number) => Q.map((q) => f(q) - f(P))
    return {
      log: excess(log),
      brier: excess(brier),
      sph: excess(sph),
      lin: excess(lin),
      linAt1: lin(P > 0.5 ? 0.995 : 0.005) - lin(P),
    }
  }, [values.p])

  const t = useTokens()
  const build = useCallback(
    (fig: Figure) =>
      cartesian(
        [
          lines([
            { name: 'log loss', x: Q, y: r.log, colour: t.tab0, width: 2 },
            { name: 'Brier score', x: Q, y: r.brier, colour: t.tab1, width: 2 },
            { name: 'spherical loss', x: Q, y: r.sph, colour: t.tab2, width: 2 },
            { name: 'linear loss (improper)', x: Q, y: r.lin, colour: t.tab3, width: 2, dash: 'dashed' },
            {
              name: '$q = p$',
              x: [values.p, values.p],
              y: [-0.5, 1],
              colour: t.muted,
              width: 1,
              opacity: 0.7,
              dash: 'dashed',
            },
          ]),
        ],
        {
          figure: fig,
          x: { label: 'reported probability $q$', limits: [0, 1] },
          y: { label: 'excess expected loss', limits: [-0.5, 1] },
        },
      ),
    [r, values.p, t],
  )

  return (
    <FigureFrame
      width="fill"
      height="auto"
      title="Expected loss of each possible report"
      caption="The event happens with probability $p$. Each curve is the expected loss of reporting $q$ minus the expected loss of reporting $p$ honestly. The log, Brier and spherical losses are proper: every curve is non-negative with its minimum at $q = p$. The linear loss $1 - q_y$ is improper: its curve dips below zero, rewarding a report of 0 or 1 whichever outcome is more likely."
      controls={
        <NumberField
          label="true probability $p$"
          value={values.p}
          onChange={(v) => set({ p: v })}
          min={0.02}
          max={0.98}
          step={0.01}
        />
      }
      readouts={[{ label: 'gain from exaggerating, linear loss', value: formatNumber(-r.linAt1) }]}
    >
      <ResponsiveChart aspect={720 / 320} narrowAspect={1.4} build={build} />
    </FigureFrame>
  )
}
