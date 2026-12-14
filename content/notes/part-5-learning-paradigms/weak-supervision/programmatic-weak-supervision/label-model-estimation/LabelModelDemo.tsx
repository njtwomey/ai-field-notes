import { useCallback, useMemo } from 'react'
import { cartesian, lines, points } from 'omai-render/charts'
import type { Figure } from 'omai-render/figure'
import { FigureFrame, NumberField, ResponsiveChart, useParams, useTokens } from 'omai-render/react'
import { formatNumber } from 'omai-render/theme'
import { labelModelStudy } from '../_shared/lf-simulation'

export function LabelModelDemo() {
  const t = useTokens()
  const { values, set } = useParams({ lfs: 5, best: 0.9, coverage: 0.5, rho: 0, seed: 1 })
  const { lfs: m, best, coverage, rho, seed } = values

  const r = useMemo(() => labelModelStudy(m, best, coverage, rho, seed), [m, best, coverage, rho, seed])

  const build = useCallback(
    (fig: Figure) => {
      const index = Array.from({ length: m }, (_, i) => i + 1)
      return cartesian(
        [
          lines([
            {
              x: index.flatMap((x) => [x, x, Number.NaN]),
              y: index.flatMap((_, i) => [r.acc[i], r.est[i], Number.NaN]),
              colour: t.muted,
              width: 1,
              opacity: 0.6,
            },
          ]),
          points([
            { name: 'true accuracy', x: index, y: r.acc, colour: t.tab0, size: 8 },
            { name: 'estimated (triplet method)', x: index, y: r.est, colour: t.tab1, size: 8 },
          ]),
        ],
        {
          figure: fig,
          x: { label: 'labelling function', limits: [0.5, m + 0.5], ticks: { interval: 1 } },
          y: { label: 'accuracy when voting', limits: [0.45, 1] },
        },
      )
    },
    [t, r, m],
  )

  return (
    <FigureFrame
      width="fill"
      height="auto"
      title="Estimating labelling-function accuracies without labels"
      controls={
        <>
          <NumberField
            label="labelling functions $m$"
            value={m}
            onChange={(v) => set({ lfs: v })}
            min={3}
            max={8}
            step={1}
            integer
          />
          <NumberField
            label="best LF accuracy"
            value={best}
            onChange={(v) => set({ best: v })}
            min={0.6}
            max={0.95}
            step={0.05}
          />
          <NumberField
            label="coverage"
            value={coverage}
            onChange={(v) => set({ coverage: v })}
            min={0.1}
            max={1}
            step={0.05}
          />
          <NumberField
            label="correlation $\rho$ of LF 1 and LF 2"
            value={rho}
            onChange={(v) => set({ rho: v })}
            min={0}
            max={1}
            step={0.05}
          />
          <NumberField label="seed" value={seed} onChange={(v) => set({ seed: v })} min={1} max={20} step={1} integer />
        </>
      }
      caption="Three thousand balanced binary points and $m$ labelling functions (LFs). Each LF votes on a point with the chosen coverage and, when it votes, is right with its accuracy; accuracies run evenly from the best LF down to 0.55. The triplet method estimates every accuracy from agreement rates alone (orange, joined to the true accuracy in blue). The label model then weights each vote by the log-odds of its estimated accuracy, while majority vote weights all votes equally. With independent LFs the estimates sit on the true values and the label model beats majority vote. Raise the correlation $\rho$, the probability that LF 2 copies LF 1: the two now agree more than independence allows, their estimated accuracies inflate, and the label model counts one opinion twice."
      readouts={[
        { label: 'majority vote', value: formatNumber(r.mv) },
        { label: 'label model', value: formatNumber(r.lm) },
        { label: 'label model with true accuracies', value: formatNumber(r.oracle) },
        { label: 'mean |estimated − true|', value: formatNumber(r.err) },
      ]}
    >
      <ResponsiveChart aspect={720 / 280} build={build} />
    </FigureFrame>
  )
}
