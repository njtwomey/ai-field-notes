import { useCallback, useMemo } from 'react'
import { cartesian, lines, points, type PointSet } from 'omai-render/charts'
import type { Figure } from 'omai-render/figure'
import { DraggableLine, FigureFrame, NumberField, ResponsiveChart, useParams, useTokens } from 'omai-render/react'
import { agreement, gammaSweep, kPrototypesFit, mixedTable } from '../_shared/categorical'

/** The γ grid of the sweep, and the starts of every fit. */
const GAMMAS = Array.from({ length: 33 }, (_, i) => i * 0.25)
const RESTARTS = 5
const LEVEL_SYMBOLS = ['circle', 'rect', 'triangle'] as const
const LEVEL_NAMES = ['level a', 'level b', 'level c']

/**
 * k-prototypes with k = 2 on a mixed table whose numeric and categorical attributes carry two different groupings. The
 * weight γ of a categorical mismatch decides which grouping the clusters follow.
 */
export function MixedWeight() {
  const t = useTokens()
  const { values, set } = useParams({ gamma: 2, seed: 0 })
  const table = useMemo(() => mixedTable(80, values.seed), [values.seed])
  const sweep = useMemo(() => gammaSweep(table, GAMMAS, RESTARTS, values.seed), [table, values.seed])
  const fit = useMemo(() => kPrototypesFit(table.rows, 2, values.gamma, RESTARTS, values.seed), [table, values])
  const agree = agreement(fit.labels, table.numericTruth, table.categoricalTruth)

  const buildScatter = useCallback(
    (fig: Figure) => {
      const sets: PointSet[] = []
      for (let c = 0; c < 2; c++)
        for (let lv = 0; lv < 3; lv++) {
          const idx = fit.labels.flatMap((l, i) => (l === c && table.rows.categorical[i][0] === lv ? [i] : []))
          if (idx.length)
            sets.push({
              name: `cluster ${c + 1}, ${LEVEL_NAMES[lv]}`,
              x: idx.map((i) => table.rows.numeric[i][0]),
              y: idx.map((i) => table.rows.numeric[i][1]),
              colour: [t.tab0, t.tab1][c],
              symbol: LEVEL_SYMBOLS[lv],
              size: 7,
            })
        }
      return cartesian(sets.length ? [points(sets)] : [], {
        figure: fig,
        aspect: 'equal',
        legend: false,
        title: 'clusters at the chosen $\\gamma$',
        x: { label: '$x_1$', limits: [-5, 5] },
        y: { label: '$x_2$', limits: [-3.5, 3.5] },
      })
    },
    [fit, table, t],
  )

  const buildSweep = useCallback(
    (fig: Figure) =>
      cartesian(
        [
          lines([
            { name: 'agreement with the numeric grouping', x: GAMMAS, y: sweep.numeric, colour: t.tab2, width: 2 },
            {
              name: 'agreement with the categorical grouping',
              x: GAMMAS,
              y: sweep.categorical,
              colour: t.tab4,
              width: 2,
            },
          ]),
        ],
        {
          figure: fig,
          legend: true,
          title: 'adjusted Rand index',
          x: { label: '$\\gamma$', limits: [0, 8] },
          y: { label: 'ARI', limits: [-0.05, 1] },
        },
      ),
    [sweep, t],
  )

  return (
    <FigureFrame
      width="fill"
      height="auto"
      title="The weight of the categorical attributes decides the clusters"
      caption="160 records with two numeric attributes and two categorical ones of three levels each. The numeric attributes come from two round Gaussian blobs side by side; the categorical attributes come from an independent split of the records, one group mostly at level a, the other mostly at level c. k-prototypes with $k = 2$ (five random starts, the lowest cost kept) follows the blobs when $\gamma$ is small and the categorical split when $\gamma$ is large. Left: the clusters (blue and orange) at the chosen $\gamma$; the marker shape is the first categorical attribute. Right: the adjusted Rand index of the clustering with the numeric grouping (green) and with the categorical grouping (pink), 1 for perfect agreement and 0 for chance. Drag the amber vertical line or type $\gamma$."
      controls={
        <>
          <NumberField
            label="$\gamma$, weight of a mismatch"
            value={values.gamma}
            onChange={(v) => set({ gamma: v })}
            min={0}
            max={8}
            step={0.05}
            ladder={[0.5, 1, 2, 4, 6]}
          />
          <NumberField
            label="data seed"
            value={values.seed}
            onChange={(v) => set({ seed: v })}
            min={0}
            max={99}
            integer
          />
        </>
      }
      readouts={[
        { label: 'ARI with the numeric grouping', value: agree.numeric.toFixed(2) },
        { label: 'ARI with the categorical grouping', value: agree.categorical.toFixed(2) },
        { label: 'cost', value: fit.cost.toFixed(1) },
      ]}
    >
      <div className="grid grid-cols-1 gap-2 sm:grid-cols-2">
        <ResponsiveChart className="min-w-0" square build={buildScatter} />
        <ResponsiveChart
          className="min-w-0"
          square
          build={buildSweep}
          overlay={
            <DraggableLine
              colour={t.tab3}
              axis="x"
              value={values.gamma}
              onChange={(x) => set({ gamma: Math.min(8, Math.max(0, Math.round(x * 20) / 20)) })}
              min={0}
              max={8}
              step={0.05}
              label="$\gamma$"
            />
          }
        />
      </div>
    </FigureFrame>
  )
}
