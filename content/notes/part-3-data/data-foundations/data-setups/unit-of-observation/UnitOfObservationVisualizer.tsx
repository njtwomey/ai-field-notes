import { useCallback, useMemo } from 'react'
import { cartesian, lines, points } from 'omai-render/charts'
import type { Figure } from 'omai-render/figure'
import { FigureFrame, NumberField, ResponsiveChart, useParams, useTokens, Select } from 'omai-render/react'

type PlotView = 'effective_n' | 'design_effect'

const PLOT_VIEW_OPTIONS: { value: PlotView; label: string }[] = [
  { value: 'effective_n', label: 'Effective Sample Size ($N_{\\mathrm{eff}}$) vs Correlation' },
  { value: 'design_effect', label: 'Kish Design Effect ($\\mathrm{Deff} = 1 + (m - 1)\\rho$)' },
]

export function UnitOfObservationVisualizer() {
  const { values, set } = useParams({ plotView: 'effective_n' as PlotView, clusterSize: 10, icc: 0.15 })

  const results = useMemo(() => {
    const nominalN = 10000
    const m = values.clusterSize
    const rho = values.icc
    const numEntities = Math.round(nominalN / m)

    // Current point
    const currentDeff = 1.0 + (m - 1) * rho
    const currentNeff = nominalN / currentDeff
    const sampleLossPct = ((nominalN - currentNeff) / nominalN) * 100.0

    // Sweep across rho [0 .. 0.5]
    const rhoGrid: number[] = []
    const neffCurve: number[] = []

    for (let r = 0; r <= 0.5; r += 0.02) {
      rhoGrid.push(r)
      const deff = 1.0 + (m - 1) * r
      neffCurve.push(nominalN / deff)
    }

    // Sweep across m [1 .. 50] for design effect
    const mGrid: number[] = []
    const deffCurve: number[] = []
    for (let cm = 1; cm <= 50; cm += 1) {
      mGrid.push(cm)
      deffCurve.push(1.0 + (cm - 1) * rho)
    }

    return {
      nominalN,
      numEntities,
      currentDeff,
      currentNeff: Math.round(currentNeff),
      sampleLossPct,
      rhoGrid,
      neffCurve,
      mGrid,
      deffCurve,
    }
  }, [values.clusterSize, values.icc])

  const t = useTokens()
  const build = useCallback(
    (fig: Figure) =>
      cartesian(
        [
          ...(values.plotView === 'effective_n'
            ? [
                lines([
                  {
                    name: 'Effective Sample Size $N_{\\mathrm{eff}}$',
                    x: results.rhoGrid,
                    y: results.neffCurve,
                    colour: t.tab0,
                    width: 2.5,
                  },
                ]),
                points([
                  {
                    name: 'Current Operating Point',
                    x: [values.icc],
                    y: [results.currentNeff],
                    colour: t.tab1,
                    size: 8,
                  },
                ]),
              ]
            : [
                lines([
                  {
                    name: 'Kish Design Effect Deff',
                    x: results.mGrid,
                    y: results.deffCurve,
                    colour: t.tab2,
                    width: 2.5,
                  },
                ]),
                points([
                  {
                    name: 'Current Operating Point',
                    x: [values.clusterSize],
                    y: [results.currentDeff],
                    colour: t.tab1,
                    size: 8,
                  },
                ]),
              ]),
        ],
        {
          figure: fig,
          title: 'Clustered Dependence vs Statistical Information Content',
          x: {
            label:
              values.plotView === 'effective_n'
                ? 'Intra-Class Correlation ($\\rho$)'
                : 'Cluster Size $m$ (Rows per Entity)',
            limits: values.plotView === 'effective_n' ? [0, 0.52] : [1, 51],
          },
          y: {
            label:
              values.plotView === 'effective_n'
                ? 'Effective Sample Size ($N_{\\mathrm{eff}}$)'
                : 'Design Effect (Deff)',
            limits: values.plotView === 'effective_n' ? [0, 10500] : [1, 15],
          },
        },
      ),
    [results, values, t],
  )

  return (
    <FigureFrame
      width="fill"
      height="auto"
      title="Row Grain and Effective Sample Size Under Clustered Dependence"
      caption="When rows represent repeated measurements of the same underlying entity (user, patient, vehicle), within-cluster correlation deflates statistical degrees of freedom. A dataset with 10,000 nominal rows provides far less statistical precision than 10,000 independent samples."
      controls={
        <>
          <Select
            label="statistical view"
            value={values.plotView}
            options={PLOT_VIEW_OPTIONS}
            onChange={(v) => set({ plotView: v })}
          />
          <NumberField
            label="cluster size $m$ (average rows recorded per independent entity)"
            value={values.clusterSize}
            onChange={(v) => set({ clusterSize: v })}
            min={1}
            max={50}
            step={1}
            integer
          />
          <NumberField
            label="intra-class correlation $\rho$ (within-cluster dependence)"
            value={values.icc}
            onChange={(v) => set({ icc: v })}
            min={0.0}
            max={0.5}
            step={0.01}
          />
        </>
      }
      readouts={[
        { label: 'Nominal Row Count ($N$)', value: '10,000 rows' },
        { label: 'Unique Entities (K)', value: `${results.numEntities} entities` },
        {
          label: 'Effective Sample Size',
          value: `${results.currentNeff.toLocaleString()} rows (-${results.sampleLossPct.toFixed(1)}%)`,
        },
        { label: 'Design Effect (Deff)', value: `${results.currentDeff.toFixed(2)}x` },
      ]}
    >
      <ResponsiveChart aspect={2} narrowAspect={1.4} build={build} />
    </FigureFrame>
  )
}
