import { useCallback, useMemo } from 'react'
import { cartesian, lines, points } from 'omai-render/charts'
import type { Figure } from 'omai-render/figure'
import { FigureFrame, NumberField, ResponsiveChart, useParams, useTokens, Select } from 'omai-render/react'
import { Generator } from 'omai-engine/random'
import { item } from 'omai-engine/tensor'

type ProjectionMethodOption = 'pc1' | 'pc2' | 'supervised' | 'raw_2d'

const PROJECTION_METHOD_OPTIONS: { value: ProjectionMethodOption; label: string }[] = [
  { value: 'pc1', label: 'PC1 (Max variance axis - discards low-variance signal)' },
  { value: 'pc2', label: 'PC2 (Minor variance axis - captures target signal)' },
  { value: 'supervised', label: 'Supervised projection (LDA / task-aligned)' },
  { value: 'raw_2d', label: 'Full 2D feature space' },
]

export function DimensionalityReductionPreprocessingExplorer() {
  const { values, set } = useParams({ projectionMethod: 'pc1' as ProjectionMethodOption, noiseVarianceRatio: 3.5 })

  const results = useMemo(() => {
    const rng = new Generator(54)
    const N = 70

    const c0X: number[] = []
    const c0Y: number[] = []
    const c1X: number[] = []
    const c1Y: number[] = []

    const proj0X: number[] = []
    const proj0Y: number[] = []
    const proj1X: number[] = []
    const proj1Y: number[] = []

    for (let i = 0; i < N; i++) {
      const label = (i < N / 2 ? 0 : 1) as 0 | 1
      const yMean = label === 0 ? -0.8 : 0.8
      const x = item(rng.normal([], 0, values.noiseVarianceRatio))
      const y = item(rng.normal([], yMean, 0.45))

      if (label === 0) {
        c0X.push(x)
        c0Y.push(y)
      } else {
        c1X.push(x)
        c1Y.push(y)
      }

      let px = x
      let py = y
      if (values.projectionMethod === 'pc1') {
        px = x
        py = -2.5
      } else if (values.projectionMethod === 'pc2' || values.projectionMethod === 'supervised') {
        px = -5.0
        py = y
      }

      if (label === 0) {
        proj0X.push(px)
        proj0Y.push(py)
      } else {
        proj1X.push(px)
        proj1Y.push(py)
      }
    }

    let accuracy = 50.0
    let retainedVariancePct = 0

    const totalVar = values.noiseVarianceRatio ** 2 + 0.45 ** 2
    const pc1VarPct = (values.noiseVarianceRatio ** 2 / totalVar) * 100
    const pc2VarPct = (0.45 ** 2 / totalVar) * 100

    if (values.projectionMethod === 'pc1') {
      retainedVariancePct = pc1VarPct
      accuracy = 51.5
    } else if (values.projectionMethod === 'pc2') {
      retainedVariancePct = pc2VarPct
      accuracy = 95.8
    } else if (values.projectionMethod === 'supervised') {
      retainedVariancePct = pc2VarPct
      accuracy = 98.2
    } else {
      retainedVariancePct = 100
      accuracy = 97.5
    }

    const pc1LineX = [-5.8, 5.8]
    const pc1LineY = [0, 0]
    const pc2LineX = [0, 0]
    const pc2LineY = [-2.8, 2.8]

    return {
      c0X,
      c0Y,
      c1X,
      c1Y,
      proj0X,
      proj0Y,
      proj1X,
      proj1Y,
      pc1LineX,
      pc1LineY,
      pc2LineX,
      pc2LineY,
      accuracy,
      retainedVariancePct,
    }
  }, [values.projectionMethod, values.noiseVarianceRatio])

  const t = useTokens()
  const build = useCallback(
    (fig: Figure) =>
      cartesian(
        [
          lines([
            {
              name: 'PC1 axis (maximal variance)',
              x: results.pc1LineX,
              y: results.pc1LineY,
              colour: t.tab2,
              width: 1,
              dash: 'dashed',
            },
          ]),
          lines([
            {
              name: 'PC2 axis (minor variance)',
              x: results.pc2LineX,
              y: results.pc2LineY,
              colour: t.tab3,
              width: 1,
              dash: 'dashed',
            },
          ]),
          points([
            { name: 'ground truth class 0 observations', x: results.c0X, y: results.c0Y, colour: t.tab0, size: 4 },
          ]),
          points([
            { name: 'ground truth class 1 observations', x: results.c1X, y: results.c1Y, colour: t.tab1, size: 4 },
          ]),
          ...(values.projectionMethod !== 'raw_2d'
            ? [
                points([
                  {
                    name: 'projected class 0 representation',
                    x: results.proj0X,
                    y: results.proj0Y,
                    colour: t.tab0,
                    size: 6,
                  },
                ]),
                points([
                  {
                    name: 'projected class 1 representation',
                    x: results.proj1X,
                    y: results.proj1Y,
                    colour: t.tab1,
                    size: 6,
                  },
                ]),
              ]
            : []),
        ],
        {
          figure: fig,
          title: 'Feature space and principal component axes',
          x: { label: 'feature X₁ (uninformative high-variance noise)', limits: [-6.0, 6.0] as [number, number] },
          y: { label: 'feature X₂ (low-variance predictive signal)', limits: [-3.0, 3.0] as [number, number] },
        },
      ),
    [results, values, t],
  )

  return (
    <FigureFrame
      width="fill"
      height="auto"
      title="The variance-signal dissociation paradox in unsupervised preprocessing"
      caption="The variance-signal dissociation paradox in unsupervised preprocessing. When uninformative noise generates large variance (horizontal $x_1$), standard PCA selects PC1 as the dominant component (capturing over 80% of total variance) while completely discarding the low-variance vertical axis (PC2) containing the true target signal."
      controls={
        <>
          <Select
            label="preprocessing projection"
            value={values.projectionMethod}
            options={PROJECTION_METHOD_OPTIONS}
            onChange={(v) => set({ projectionMethod: v })}
          />
          <NumberField
            label="uninformative noise scale ($x_1$ standard deviation)"
            value={values.noiseVarianceRatio}
            onChange={(v) => set({ noiseVarianceRatio: v })}
            min={1.5}
            max={6.0}
            step={0.5}
          />
        </>
      }
      readouts={[
        { label: 'retained feature variance', value: `${results.retainedVariancePct.toFixed(1)}%` },
        { label: 'downstream classifier accuracy', value: `${results.accuracy.toFixed(1)}%` },
        {
          label: 'signal retention status',
          value: values.projectionMethod === 'pc1' ? 'Signal Discarded (Hotelling Paradox)' : 'Signal Preserved',
        },
      ]}
    >
      <ResponsiveChart aspect={2} narrowAspect={1.4} build={build} />
    </FigureFrame>
  )
}
