import { useCallback, useMemo } from 'react'
import { cartesian, histogram, lines, points } from 'omai-render/charts'
import type { Figure } from 'omai-render/figure'
import { DraggableLine, FigureFrame, NumberField, ResponsiveChart, useParams, useTokens } from 'omai-render/react'
import { formatNumber } from 'omai-render/theme'
import { RIDGE_LAMBDAS, ridgeSelection } from '../_shared/ridgeSelection'
import { nearest } from '../_shared/features'

const LOGS = RIDGE_LAMBDAS.map(Math.log10)
const LAST = RIDGE_LAMBDAS.length - 1
const DIRECTIONS = Array.from({ length: 10 }, (_, j) => j + 1)

/**
 * Choosing the ridge penalty on a collinear problem: GCV and leave-one-out error from one SVD against the error on
 * fresh data, with the shrinkage factor of each principal direction at the selected penalty.
 */
export function RidgeSelection() {
  const t = useTokens()
  const { values, set } = useParams({ n: 20, noise: 1, index: 51 })
  const study = useMemo(() => ridgeSelection(values.n, values.noise, 0), [values.n, values.noise])
  const i = values.index
  const lambda = RIDGE_LAMBDAS[i]
  const factors = useMemo(() => study.singular.map((d) => (d * d) / (d * d + lambda)), [study, lambda])

  const buildErrors = useCallback(
    (fig: Figure) =>
      cartesian(
        [
          lines([
            { name: 'error on fresh data', x: LOGS, y: study.test, colour: t.tab2 },
            { name: 'GCV', x: LOGS, y: study.gcv, colour: t.tab0 },
            { name: 'leave-one-out', x: LOGS, y: study.loo, colour: t.tab1, dash: 'dashed' },
          ]),
          points([
            {
              name: 'GCV choice',
              x: [LOGS[study.bestGcv]],
              y: [study.gcv[study.bestGcv]],
              colour: t.fg,
              symbol: 'diamond',
              size: 10,
            },
          ]),
        ],
        {
          figure: fig,
          x: { label: '$\\log_{10} \\lambda$', limits: [LOGS[LAST], LOGS[0]] },
          y: { label: 'mean squared error', scale: 'log' },
        },
      ),
    [study, t],
  )

  const buildFactors = useCallback(
    (fig: Figure) =>
      cartesian(
        [
          histogram(DIRECTIONS, {
            bins: DIRECTIONS.flatMap((k) => [k - 0.4, k + 0.4]),
            weights: factors,
            name: '$d^2/(d^2 + \\lambda)$',
            colour: t.tab0,
          }),
        ],
        {
          figure: fig,
          x: { label: 'principal direction $j$', limits: [0.4, 10.6] },
          y: { label: 'shrinkage factor', limits: [0, 1] },
        },
      ),
    [factors, t],
  )

  return (
    <FigureFrame
      width="fill"
      height="auto"
      title="Choosing λ by generalised cross-validation"
      caption="Ten collinear features whose variances halve from one principal direction to the next, with signal of the same size along every direction. Left: GCV (blue) and leave-one-out error (dashed orange), both computed for every $\lambda$ from one SVD of the training inputs, against the error of the same fits on 2,000 fresh rows (green). The ink diamond marks the $\lambda$ that minimises GCV. Right: the factor $d^2/(d^2 + \lambda)$ by which ridge shrinks the coefficient along each principal direction; the factors sum to the degrees of freedom. Drag the vertical line to move $\lambda$. With 20 rows, GCV picks $\lambda \approx 2.8$ and cuts the fresh-data error from 2.5 (least squares) to 1.9; with 200 rows ridge and least squares reach almost the same error (1.03 against 1.04)."
      controls={
        <>
          <NumberField
            label="training rows $n$"
            integer
            value={values.n}
            onChange={(v) => set({ n: v })}
            min={13}
            max={400}
            step={1}
            ladder={[15, 20, 40, 100, 200, 400]}
          />
          <NumberField
            label="noise $\sigma$"
            value={values.noise}
            onChange={(v) => set({ noise: v })}
            min={0.1}
            max={5}
            step={0.1}
          />
          <NumberField
            label="penalty $\lambda$"
            integer
            value={i}
            onChange={(v) => set({ index: v })}
            min={0}
            max={LAST}
            step={1}
            format={(k) => formatNumber(RIDGE_LAMBDAS[k])}
            draftText={(k) => String(RIDGE_LAMBDAS[k])}
            parse={(s) => {
              const v = Number(s)
              return s.trim() === '' || !(v > 0) ? null : nearest(LOGS, Math.log10(v))
            }}
          />
        </>
      }
      readouts={[
        { label: 'degrees of freedom (with intercept)', value: formatNumber(study.df[i]) },
        { label: 'GCV', value: formatNumber(study.gcv[i]) },
        { label: 'leave-one-out', value: formatNumber(study.loo[i]) },
        { label: 'fresh-data error', value: formatNumber(study.test[i]) },
        { label: 'λ chosen by GCV', value: formatNumber(RIDGE_LAMBDAS[study.bestGcv]) },
        { label: 'λ best on fresh data', value: formatNumber(RIDGE_LAMBDAS[study.bestTest]) },
      ]}
    >
      <div className="grid gap-4 lg:grid-cols-[minmax(0,2fr)_minmax(0,1fr)]">
        <ResponsiveChart
          className="min-w-0"
          aspect={480 / 300}
          build={buildErrors}
          overlay={
            <DraggableLine
              colour={t.tab3}
              axis="x"
              value={LOGS[i]}
              onChange={(x) => set({ index: nearest(LOGS, x) })}
              min={LOGS[LAST]}
              max={LOGS[0]}
              label="λ"
            />
          }
        />
        <ResponsiveChart className="min-w-0" aspect={240 / 300} build={buildFactors} />
      </div>
    </FigureFrame>
  )
}
