import { useCallback, useMemo } from 'react'
import { cartesian, lines, points } from 'omai-render/charts'
import type { Figure } from 'omai-render/figure'
import { FigureFrame, NumberField, ResponsiveChart, useParams, useTokens, Select } from 'omai-render/react'
import { formatNumber } from 'omai-render/theme'
import { asGenerated, withMissing, xy } from 'omai-engine/data'
import { simpleImputer } from 'omai-engine/learn/preprocessing'
import { linearModel } from 'omai-engine/linear'
import { rootMeanSquaredError } from 'omai-engine/metrics'
import { Generator, keyFromPath } from 'omai-engine/random'
import { add, reshape, toFlat } from 'omai-engine/tensor'

const NOISE = 0.3

/** y = x + noise with standard normal x, with x removed at random (MCAR) or more often when it is large (MNAR). */
function draw(name: string, n: number, rate: number, mechanism: 'mcar' | 'mnar') {
  const g = new Generator(keyFromPath(0, `missing-indicator/${name}`))
  const x = g.normal([n, 1])
  const y = add(reshape(x, [n]), g.normal([n], 0, NOISE))
  return withMissing(asGenerated(xy(x, y)), {
    rate,
    mechanism: mechanism === 'mnar' ? 'MNAR' : 'MCAR',
    key: keyFromPath(0, `missing-indicator/${name}/missing`),
  }).data
}

type Mechanism = 'mcar' | 'mnar'

const MECHANISMS: { value: Mechanism; label: string }[] = [
  { value: 'mcar', label: 'completely at random (MCAR)' },
  { value: 'mnar', label: 'large values go missing (MNAR)' },
]

/** Mean imputation alone, and mean imputation with a missing-value indicator column, under two mechanisms. */
export function MissingIndicatorFit() {
  const { values, set } = useParams({ mechanism: 'mnar' as Mechanism, rate: 0.3 })
  const { mechanism, rate } = values
  const view = useMemo(() => {
    const train = draw('train', 300, rate, mechanism)
    const test = draw('test', 2000, rate, mechanism)
    // Mean imputation, and mean imputation with an indicator column (1 where x was missing) appended.
    const imputer = simpleImputer().fit({ x: train.x })
    const withIndicator = simpleImputer({ addIndicator: true }).fit({ x: train.x })
    const plain = linearModel({ alpha: 0 }).fit({ x: imputer.transform(train.x), y: train.y })
    const indicated = linearModel({ alpha: 0 }).fit({ x: withIndicator.transform(train.x), y: train.y })
    const fill = imputer.params.statistics[0] ?? NaN
    const gone = toFlat(train.x).map((v) => Number.isNaN(v))
    const x = toFlat(imputer.transform(train.x))
    const y = toFlat(train.y)
    const [slope, shift] = indicated.params.coef
    // Both models' predictions along the observed range, and the indicator model's prediction for a missing row.
    const line = [[-3], [3]]
    return {
      observed: { x: x.filter((_, i) => !gone[i]), y: y.filter((_, i) => !gone[i]) },
      imputed: { x: x.filter((_, i) => gone[i]), y: y.filter((_, i) => gone[i]) },
      plainLine: toFlat(plain.predict(line)),
      indicatedLine: toFlat(indicated.predict(withIndicator.transform(line))),
      missingPrediction: toFlat(indicated.predict(withIndicator.transform([[NaN]])))[0],
      plainAtFill: toFlat(plain.predict([[fill]]))[0],
      fill,
      slope,
      shift,
      plainRmse: rootMeanSquaredError(test.y, plain.predict(imputer.transform(test.x))).estimate.value,
      indicatedRmse: rootMeanSquaredError(test.y, indicated.predict(withIndicator.transform(test.x))).estimate.value,
    }
  }, [rate, mechanism])
  const t = useTokens()
  const build = useCallback(
    (fig: Figure) =>
      cartesian(
        [
          points([{ name: 'observed rows', x: view.observed.x, y: view.observed.y, colour: t.muted, opacity: 0.7 }]),
          ...(view.imputed.x.length > 0
            ? [
                points([
                  {
                    name: 'rows with x filled in',
                    x: view.imputed.x,
                    y: view.imputed.y,
                    colour: t.tab1,
                    opacity: 0.45,
                  },
                ]),
              ]
            : []),
          lines([
            { name: 'imputation only', x: [-3, 3], y: view.plainLine, colour: t.tab2, dash: 'dashed', width: 2 },
            { name: 'with indicator: observed rows', x: [-3, 3], y: view.indicatedLine, colour: t.tab0, width: 2 },
          ]),
          points([
            {
              name: 'with indicator: a filled row',
              x: [view.fill],
              y: [view.missingPrediction],
              colour: t.tab0,
              symbol: 'diamond',
              size: 12,
            },
          ]),
        ],
        {
          figure: fig,
          x: { label: '$x$ (missing values filled with the mean)', limits: [-3, 3] },
          y: { label: '$y$', limits: [-4, 4] },
        },
      ),
    [view, t],
  )
  return (
    <FigureFrame
      width="fill"
      height="auto"
      title="A missing-value indicator"
      caption={`300 rows of $y = x$ plus noise of standard deviation ${NOISE} (grey). Some $x$ values are removed, either completely at random or, under MNAR, more often when $x$ is large, and are then filled with the mean of the observed $x$ (the orange column of points at $x = ${formatNumber(view.fill)}$). Mean imputation alone fits one line through all the rows (green, dashed). Adding an indicator column, 1 where $x$ was missing, lets the model shift its prediction for the filled rows by a learned amount: the blue line is its prediction for observed rows and the blue diamond its prediction for a filled row. Under MNAR the filled rows have large $y$, and the shift recovers most of it. Under MCAR the filled rows look like any other rows and the indicator adds nothing. Test errors use 2000 fresh rows with the same missingness.`}
      controls={
        <>
          <Select label="missingness" value={mechanism} options={MECHANISMS} onChange={(v) => set({ mechanism: v })} />
          <NumberField
            label="share missing"
            value={rate}
            onChange={(v) => set({ rate: v })}
            min={0.05}
            max={0.6}
            step={0.05}
          />
        </>
      }
      readouts={[
        { label: 'test RMSE, imputation only', value: formatNumber(view.plainRmse) },
        { label: 'test RMSE, with indicator', value: formatNumber(view.indicatedRmse) },
        { label: 'indicator weight', value: formatNumber(view.shift) },
      ]}
    >
      <ResponsiveChart aspect={2} narrowAspect={1.4} build={build} />
    </FigureFrame>
  )
}
