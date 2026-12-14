import { useCallback, useMemo } from 'react'
import { cartesian, lines, points } from 'omai-render/charts'
import type { Figure } from 'omai-render/figure'
import { FigureFrame, NumberField, ResponsiveChart, useParams, useTokens, Select } from 'omai-render/react'

type HygieneProtocolOption = 'unhygienic_full_eda' | 'hygienic_vaulted'

const HYGIENE_PROTOCOL_OPTIONS: { value: HygieneProtocolOption; label: string }[] = [
  { value: 'unhygienic_full_eda', label: 'Unhygienic EDA (Explored full data before split: Snooping leakage)' },
  { value: 'hygienic_vaulted', label: 'Hygienic Protocol (Test set vaulted in cold storage before EDA)' },
]

export function ExplorationHygieneVisualizer() {
  const { values, set } = useParams({
    hygieneProtocol: 'unhygienic_full_eda' as HygieneProtocolOption,
    forkingPaths: 8,
  })

  const results = useMemo(() => {
    const kChoices = values.forkingPaths
    const alpha = 0.05 // nominal per-comparison significance level

    // Cumulative false positive discovery probability under null: 1 - (1 - alpha)^K
    const pFalseDiscovery = 1.0 - Math.pow(1.0 - alpha, kChoices)

    // Sweep K across 1..20
    const kGrid: number[] = []
    const unhygienicCurve: number[] = []
    const hygienicCurve: number[] = []

    for (let k = 1; k <= 20; k += 1) {
      kGrid.push(k)
      // Unhygienic snooping probability grows exponentially
      unhygienicCurve.push((1.0 - Math.pow(1.0 - alpha, k)) * 100.0)
      // Hygienic maintains strict nominal control because test set is unobserved
      hygienicCurve.push(alpha * 100.0)
    }

    const currentY = values.hygieneProtocol === 'unhygienic_full_eda' ? pFalseDiscovery * 100.0 : alpha * 100.0

    const reportedAccuracy = values.hygieneProtocol === 'unhygienic_full_eda' ? 50.0 + 35.0 * pFalseDiscovery : 50.0 // under true null

    const trueAccuracy = 50.0 // random chance under null

    return {
      kChoices,
      pFalseDiscovery: pFalseDiscovery * 100.0,
      kGrid,
      unhygienicCurve,
      hygienicCurve,
      currentY,
      reportedAccuracy,
      trueAccuracy,
      optimismInflation: reportedAccuracy - trueAccuracy,
    }
  }, [values.forkingPaths, values.hygieneProtocol])

  const t = useTokens()
  const build = useCallback(
    (fig: Figure) =>
      cartesian(
        [
          lines([
            {
              name: 'Unhygienic Snooping Discovery Risk',
              x: results.kGrid,
              y: results.unhygienicCurve,
              colour: t.tab2,
              width: 2.5,
            },
          ]),
          lines([
            {
              name: 'Hygienic Cold-Storage Benchmark ($\\alpha$ = 5%)',
              x: results.kGrid,
              y: results.hygienicCurve,
              colour: t.tab0,
              width: 2,
              dash: 'dashed',
            },
          ]),
          points([
            {
              name: 'Current Protocol Operating Point',
              x: [results.kChoices],
              y: [results.currentY],
              colour: values.hygieneProtocol === 'unhygienic_full_eda' ? t.tab2 : t.tab0,
              size: 8,
            },
          ]),
        ],
        {
          figure: fig,
          title: 'Exploratory Flexibility vs Spurious Discovery Rate',
          x: { label: 'Number of Exploratory Forking Decisions Tested (K)', limits: [0.8, 20.2] as [number, number] },
          y: { label: 'False Discovery Probability (%)', limits: [0, 75] as [number, number] },
        },
      ),
    [results, values, t],
  )

  return (
    <FigureFrame
      width="fill"
      height="auto"
      title="Exploration Hygiene: The Garden of Forking Paths and Data Snooping"
      caption="When an analyst inspects the full dataset before splitting, decisions regarding outlier clipping, binning, and feature selection are unconsciously optimized to fit test rows. As the number of exploratory forks $K$ increases, finding spurious patterns becomes almost certain."
      controls={
        <>
          <Select
            label="protocol discipline"
            value={values.hygieneProtocol}
            options={HYGIENE_PROTOCOL_OPTIONS}
            onChange={(v) => set({ hygieneProtocol: v })}
          />
          <NumberField
            label="exploratory decisions / feature transformations tested ($K$)"
            value={values.forkingPaths}
            onChange={(v) => set({ forkingPaths: v })}
            min={1}
            max={20}
            step={1}
            integer
          />
        </>
      }
      readouts={[
        { label: 'Exploratory Paths (K)', value: `${results.kChoices} transformations` },
        { label: 'Spurious Pattern Risk', value: `${results.currentY.toFixed(1)}% probability` },
        {
          label: 'Reported vs True Test Accuracy',
          value: `${results.reportedAccuracy.toFixed(1)}% vs ${results.trueAccuracy.toFixed(1)}%`,
        },
        { label: 'Optimism Leakage Gap', value: `+${results.optimismInflation.toFixed(1)}% illusory gain` },
      ]}
    >
      <ResponsiveChart aspect={2} narrowAspect={1.4} build={build} />
    </FigureFrame>
  )
}
