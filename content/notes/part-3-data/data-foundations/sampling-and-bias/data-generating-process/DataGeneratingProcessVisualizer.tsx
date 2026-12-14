import { useCallback, useMemo } from 'react'
import { polyfit } from 'omai-engine/numerics/polynomial'
import { pearson } from 'omai-engine/stats'
import { toFlat } from 'omai-engine/tensor'
import { cartesian, lines, points } from 'omai-render/charts'
import type { Figure } from 'omai-render/figure'
import { FigureFrame, NumberField, ResponsiveChart, useParams, useTokens, Select } from 'omai-render/react'

type ViewMode = 'collider_sample' | 'full_population'

const VIEW_MODE_OPTIONS: { value: ViewMode; label: string }[] = [
  { value: 'collider_sample', label: 'Selected Cohort (Collider conditioning: $x_1 + x_2 \\ge \\tau$)' },
  { value: 'full_population', label: 'Full Population Data-Generating Process' },
]

export function DataGeneratingProcessVisualizer() {
  const { values, set } = useParams({ viewMode: 'collider_sample' as ViewMode, threshold: 0.8 })

  const results = useMemo(() => {
    // Generate 60 deterministic synthetic candidate points (X1, X2)
    // with zero true correlation in the unselected population
    const allX1: number[] = []
    const allX2: number[] = []

    const seed = 42
    for (let i = 0; i < 60; i += 1) {
      // Deterministic quasi-normal spread
      const u1 = (Math.sin(i * 12.9898 + seed) * 43758.5453) % 1
      const u2 = (Math.cos(i * 78.233 + seed) * 43758.5453) % 1
      const x1 = Math.sin(i * 0.45) * 1.5 + (u1 - 0.5) * 0.8
      const x2 = Math.cos(i * 0.45) * 1.5 + (u2 - 0.5) * 0.8
      allX1.push(x1)
      allX2.push(x2)
    }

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

    const xGrid = [-2.0, -1.0, 0.0, 1.0, 2.0]
    const fittedY = xGrid.map((x) => intercept + slope * x)
    const popZeroY = xGrid.map(() => 0.0)

    return {
      allX1,
      allX2,
      selectedX1,
      selectedX2,
      rejectedX1,
      rejectedX2,
      acceptanceRate,
      corrSelected,
      xGrid,
      fittedY,
      popZeroY,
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
                    name: 'Population Flat Trend ($r = 0$)',
                    x: results.xGrid,
                    y: results.popZeroY,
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
        ],
        {
          figure: fig,
          title: 'True Independence vs Conditioning on a Collider',
          x: { label: 'Attribute 1 ($x_1$) [e.g., Coding Competence]', limits: [-2.5, 2.5] },
          y: { label: 'Attribute 2 ($x_2$) [e.g., Social Charm]', limits: [-2.5, 2.5] },
        },
      ),
    [results, values, t],
  )

  return (
    <FigureFrame
      width="fill"
      height="auto"
      title="Data-Generating Process and Collider Selection Bias (Berkson's Fallacy)"
      caption="Sixty units whose attributes $x_1$ and $x_2$ lie on a noisy ring of radius 1.5 around the origin, nearly uncorrelated over the whole population. A unit is selected when $x_1 + x_2 \ge \tau$. The full-population view shows the selected units (blue), the unselected ones (orange) and a flat reference line (blue, dashed); the selected-cohort view shows only the selected units with their least-squares line (green). Selection keeps one arc of the ring, along which high $x_1$ goes with low $x_2$: at the default $\tau = 0.8$ the 9 selected units have correlation $-0.59$, against $-0.13$ in the whole population."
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
        { label: 'Population DGP Correlation', value: 'rho = 0.00 (Independent)' },
        { label: 'Observed Sample Correlation', value: `r = ${results.corrSelected.toFixed(2)} (Spurious Negative)` },
        { label: 'Inclusion / Selection Rate', value: `${results.acceptanceRate.toFixed(1)}%` },
        { label: 'Bias Mechanism', value: "Berkson's Collider Bias: S = 1 opens spurious path" },
      ]}
    >
      <ResponsiveChart aspect={2} narrowAspect={1.4} build={build} />
    </FigureFrame>
  )
}
