import { useCallback, useMemo } from 'react'
import { polyfit } from 'omai-engine/numerics/polynomial'
import { pearson } from 'omai-engine/stats'
import { Generator, keyFromPath } from 'omai-engine/random'
import { toFlat } from 'omai-engine/tensor'
import { cartesian, lines, points } from 'omai-render/charts'
import type { Figure } from 'omai-render/figure'
import { FigureFrame, NumberField, ResponsiveChart, useParams, useTokens, Select } from 'omai-render/react'

type ViewMode = 'collider_sample' | 'full_population'

const VIEW_MODE_OPTIONS: { value: ViewMode; label: string }[] = [
  { value: 'collider_sample', label: 'Selected Cohort (Collider conditioning: $x_1 + x_2 \\ge \\tau$)' },
  { value: 'full_population', label: 'Full Population Data-Generating Process' },
]

const POPULATION = 200
const LIMIT = 3.4

export function DataGeneratingProcessVisualizer() {
  const { values, set } = useParams({ viewMode: 'collider_sample' as ViewMode, threshold: 0.8 })

  const results = useMemo(() => {
    // A population of N units with independent standard-normal attributes x1 and x2 (seeded)
    const allX1 = Array.from(toFlat(new Generator(keyFromPath(0, 1)).normal([POPULATION])))
    const allX2 = Array.from(toFlat(new Generator(keyFromPath(0, 2)).normal([POPULATION])))

    const tau = values.threshold
    const selectedX1: number[] = []
    const selectedX2: number[] = []
    const rejectedX1: number[] = []
    const rejectedX2: number[] = []

    allX1.forEach((x1, idx) => {
      const x2 = allX2[idx]
      if (x1 + x2 >= tau) {
        selectedX1.push(x1)
        selectedX2.push(x2)
      } else {
        rejectedX1.push(x1)
        rejectedX2.push(x2)
      }
    })

    const nSelected = selectedX1.length
    const acceptanceRate = (nSelected / allX1.length) * 100.0

    // Sample correlation and least-squares line of the selected subset (one point or none: no correlation, a flat line)
    const corrSelected = nSelected >= 2 ? pearson(selectedX1, selectedX2).statistic : 0.0
    const [intercept, slope] = nSelected >= 2 ? toFlat(polyfit(selectedX1, selectedX2, 1)) : [selectedX2[0] ?? 0, 0]

    const corrPopulation = pearson(allX1, allX2).statistic
    const [popIntercept, popSlope] = toFlat(polyfit(allX1, allX2, 1))

    const xGrid = [-LIMIT, LIMIT]
    const fittedY = xGrid.map((x) => intercept + slope * x)
    const popFitY = xGrid.map((x) => popIntercept + popSlope * x)
    // Selection boundary x1 + x2 = tau
    const boundaryY = xGrid.map((x) => tau - x)

    return {
      allX1,
      allX2,
      selectedX1,
      selectedX2,
      rejectedX1,
      rejectedX2,
      acceptanceRate,
      corrSelected,
      corrPopulation,
      nSelected,
      xGrid,
      fittedY,
      popFitY,
      boundaryY,
    }
  }, [values.threshold])

  const t = useTokens()
  const build = useCallback(
    (fig: Figure) =>
      cartesian(
        [
          ...(values.viewMode === 'full_population'
            ? [
                points([
                  {
                    name: 'Unselected Population Units',
                    x: results.rejectedX1,
                    y: results.rejectedX2,
                    colour: t.tab1,
                    size: 6,
                  },
                ]),
                points([
                  {
                    name: 'Selected Units ($S = 1$)',
                    x: results.selectedX1,
                    y: results.selectedX2,
                    colour: t.tab0,
                    size: 7,
                  },
                ]),
                lines([
                  {
                    name: 'Population Least-Squares Line',
                    x: results.xGrid,
                    y: results.popFitY,
                    colour: t.tab0,
                    width: 1.8,
                    dash: 'dashed',
                  },
                ]),
              ]
            : [
                points([
                  {
                    name: 'Selected Sample Observations',
                    x: results.selectedX1,
                    y: results.selectedX2,
                    colour: t.tab0,
                    size: 8,
                  },
                ]),
                lines([
                  {
                    name: 'Spurious Sample Fit Line',
                    x: results.xGrid,
                    y: results.fittedY,
                    colour: t.tab2,
                    width: 2.5,
                  },
                ]),
              ]),
          lines([
            {
              name: 'Selection Boundary $x_1 + x_2 = \\tau$',
              x: results.xGrid,
              y: results.boundaryY,
              colour: t.muted,
              width: 1.2,
              dash: 'dotted',
            },
          ]),
        ],
        {
          figure: fig,
          title: 'True Independence vs Conditioning on a Collider',
          aspect: 'equal',
          x: { label: 'Attribute 1 ($x_1$) [e.g., Coding Competence]', limits: [-LIMIT, LIMIT] },
          y: { label: 'Attribute 2 ($x_2$) [e.g., Social Charm]', limits: [-LIMIT, LIMIT] },
        },
      ),
    [results, values, t],
  )

  return (
    <FigureFrame
      width="fill"
      height="auto"
      title="Data-Generating Process and Collider Selection Bias (Berkson's Fallacy)"
      caption="Two hundred units whose attributes $x_1$ and $x_2$ are independent standard-normal draws, so their population correlation is zero. A unit is selected when $x_1 + x_2 \ge \tau$ (grey dotted boundary). The full-population view shows the selected units (blue), the unselected ones (orange) and the population least-squares line (blue, dashed); the selected-cohort view shows only the selected units with their least-squares line (green). Selection keeps the units above the boundary, among which a high $x_1$ lets a unit in with a low $x_2$, so the selected cohort is negatively correlated; the readouts give both correlations for the chosen $\tau$."
      controls={
        <>
          <Select
            label="sampling lens"
            value={values.viewMode}
            options={VIEW_MODE_OPTIONS}
            onChange={(v) => set({ viewMode: v })}
          />
          <NumberField
            label="selection hurdle threshold $\tau$ (admission / recording cutoff)"
            value={values.threshold}
            onChange={(v) => set({ threshold: v })}
            min={-0.5}
            max={1.8}
            step={0.1}
          />
        </>
      }
      readouts={[
        { label: 'Population Sample Correlation', value: `r = ${results.corrPopulation.toFixed(2)} (true rho = 0)` },
        {
          label: 'Selected Cohort Correlation',
          value: `r = ${results.corrSelected.toFixed(2)} over ${results.nSelected} units`,
        },
        { label: 'Inclusion / Selection Rate', value: `${results.acceptanceRate.toFixed(1)}%` },
        { label: 'Bias Mechanism', value: "Berkson's Collider Bias: S = 1 opens spurious path" },
      ]}
    >
      <ResponsiveChart square build={build} />
    </FigureFrame>
  )
}
