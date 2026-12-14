import { useCallback, useMemo } from 'react'
import { cartesian, points } from 'omai-render/charts'
import type { Figure } from 'omai-render/figure'
import { FigureFrame, NumberField, ResponsiveChart, useParams, useTokens, Select } from 'omai-render/react'

type QuasiIdentifiers = 'gender_only' | 'gender_zip' | 'gender_zip_dob'

const QUASI_IDENTIFIERS_OPTIONS: { value: QuasiIdentifiers; label: string }[] = [
  { value: 'gender_zip_dob', label: '3 Quasi-identifiers: {Gender, 5-digit ZIP, Date of Birth}' },
  { value: 'gender_zip', label: '2 Quasi-identifiers: {Gender, 5-digit ZIP}' },
  { value: 'gender_only', label: '1 Quasi-identifier: {Gender only}' },
]

export function IdentifiabilityLinkageVisualizer() {
  const { values, set } = useParams({
    quasiIdentifiers: 'gender_zip_dob' as QuasiIdentifiers,
    cohortSize: 500,
  })

  const results = useMemo(() => {
    const N = values.cohortSize
    let uniqueCount = 0
    let minGroupSize = 1
    let avgGroupSize = 1

    // Simulation of population uniqueness based on Sweeney's demographic distribution
    if (values.quasiIdentifiers === 'gender_only') {
      uniqueCount = 0
      minGroupSize = Math.floor(N * 0.45)
      avgGroupSize = Math.floor(N / 2)
    } else if (values.quasiIdentifiers === 'gender_zip') {
      // 2 attributes: ~15% unique records in municipal area
      uniqueCount = Math.round(N * 0.16)
      minGroupSize = 1
      avgGroupSize = 8
    } else {
      // 3 attributes: {Gender, ZIP, DOB} -> Sweeney's 87% uniqueness
      uniqueCount = Math.round(N * 0.87)
      minGroupSize = 1
      avgGroupSize = 1.15
    }

    const uniquePct = (uniqueCount / N) * 100
    const nonUniqueCount = N - uniqueCount

    // Points for 2D distribution view (grid of cohort records: red if unique/re-identifiable, blue if safe)
    const pointsX: number[] = []
    const pointsY: number[] = []
    const isUnique: boolean[] = []

    const COLS = 25
    for (let i = 0; i < N; i++) {
      const x = i % COLS
      const y = Math.floor(i / COLS)
      pointsX.push(x)
      pointsY.push(y)
      isUnique.push(i < uniqueCount)
    }

    const uniqueX: number[] = []
    const uniqueY: number[] = []
    const safeX: number[] = []
    const safeY: number[] = []

    for (let i = 0; i < N; i++) {
      if (isUnique[i]) {
        uniqueX.push(pointsX[i])
        uniqueY.push(pointsY[i])
      } else {
        safeX.push(pointsX[i])
        safeY.push(pointsY[i])
      }
    }

    return {
      uniquePct,
      uniqueCount,
      nonUniqueCount,
      minGroupSize,
      avgGroupSize,
      uniqueX,
      uniqueY,
      safeX,
      safeY,
    }
  }, [values.quasiIdentifiers, values.cohortSize])

  const t = useTokens()
  const build = useCallback(
    (fig: Figure) =>
      cartesian(
        [
          ...(results.safeX.length > 0
            ? [
                points([
                  {
                    name: 'shared equivalence group (protected individuals)',
                    x: results.safeX,
                    y: results.safeY,
                    colour: t.tab0,
                    size: 4,
                  },
                ]),
              ]
            : []),
          ...(results.uniqueX.length > 0
            ? [
                points([
                  {
                    name: 'uniquely identifiable records (vulnerable to linkage)',
                    x: results.uniqueX,
                    y: results.uniqueY,
                    colour: t.tab1,
                    size: 4,
                  },
                ]),
              ]
            : []),
        ],
        {
          figure: fig,
          title: 'Population cohort: uniquely identifiable (orange) vs protected (blue)',
          x: { label: 'cohort population sample grid (horizontal index)', limits: [-1, 25] },
          y: { label: 'cohort population sample grid (vertical index)', limits: [-1, 42] },
        },
      ),
    [results, t],
  )

  return (
    <FigureFrame
      width="fill"
      height="auto"
      title="Personal data and identifiability: quasi-identifiers and re-identification via linkage attacks"
      caption="Evaluating re-identification risk in pseudo-anonymized datasets. While direct identifiers (names, SSNs) are removed, combinations of innocuous quasi-identifiers create unique combinations. In a standard population, combining Gender, 5-digit ZIP, and Date of Birth uniquely identifies 87% of individuals (orange points; blue points share their combination with others), enabling re-identification by joining hospital records with public voter registries (Sweeney 1997)."
      controls={
        <>
          <Select
            label="quasi-identifier set"
            value={values.quasiIdentifiers}
            options={QUASI_IDENTIFIERS_OPTIONS}
            onChange={(v) => set({ quasiIdentifiers: v })}
          />
          <NumberField
            label="population cohort size"
            value={values.cohortSize}
            onChange={(v) => set({ cohortSize: v })}
            min={200}
            max={1000}
            step={100}
            integer
          />
        </>
      }
      readouts={[
        {
          label: 'uniquely re-identifiable',
          value: `${results.uniquePct.toFixed(1)}% (${results.uniqueCount} records)`,
        },
        { label: 'minimum equivalence group size', value: `${results.minGroupSize} individuals` },
        { label: 'average group size', value: `${results.avgGroupSize.toFixed(1)} individuals` },
        {
          label: 'linkage attack vulnerability',
          value:
            values.quasiIdentifiers === 'gender_zip_dob'
              ? 'Critical Risk (87% Re-identification)'
              : values.quasiIdentifiers === 'gender_zip'
                ? 'Moderate Risk (16% Re-identification)'
                : 'Low Risk (0% Re-identification)',
        },
      ]}
    >
      <ResponsiveChart aspect={2} narrowAspect={1.4} build={build} />
    </FigureFrame>
  )
}
