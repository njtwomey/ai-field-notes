import { useCallback, useMemo } from 'react'
import { cartesian, lines, points } from 'omai-render/charts'
import type { Figure } from 'omai-render/figure'
import { DraggableLine, FigureFrame, NumberField, ResponsiveChart, useParams, useTokens } from 'omai-render/react'
import { formatNumber } from 'omai-render/theme'
import { bruteForce, CHECKS, GRID, LOG_LAMBDA, looAt, looSweep, RANGE } from '../_shared/kernelRidgeLoo'

const LAMBDA_BOX: [number, number] = [LOG_LAMBDA[0], LOG_LAMBDA[LOG_LAMBDA.length - 1]]

/**
 * Leave-one-out cross-validation of kernel ridge regression from one matrix inverse: the fit and its leave-one-out
 * predictions at the chosen penalty, and the leave-one-out error over all penalties, checked against n refits.
 */
export function LooShortcut() {
  const t = useTokens()
  const { values, set } = useParams({ logLambda: -1, lengthScale: 0.6, n: 30, noise: 0.15, seed: 1 })
  const lambda = 10 ** values.logLambda
  const sweep = useMemo(
    () => looSweep({ n: values.n, noise: values.noise, seed: values.seed, lengthScale: values.lengthScale }),
    [values.n, values.noise, values.seed, values.lengthScale],
  )
  const brute = useMemo(() => bruteForce(sweep), [sweep])
  const at = useMemo(() => looAt(sweep, lambda), [sweep, lambda])

  const buildFit = useCallback(
    (fig: Figure) =>
      cartesian(
        [
          lines([
            ...sweep.x.map((xi, i) => ({
              name: 'leave-one-out residual',
              x: [xi, xi],
              y: [sweep.y[i], at.loo[i]],
              colour: t.tab1,
              width: 1,
            })),
            { name: 'kernel ridge fit', x: GRID, y: at.curve, colour: t.tab0, width: 2.5 },
          ]),
          points([
            { name: 'data', x: sweep.x, y: sweep.y, colour: t.fg, size: 6 },
            {
              name: 'prediction without the point',
              x: sweep.x,
              y: at.loo,
              colour: t.tab1,
              symbol: 'diamond',
              size: 8,
            },
          ]),
        ],
        { figure: fig, legend: false, x: { label: 'x', limits: RANGE }, y: { label: 'y', limits: [-0.8, 1.4] } },
      ),
    [sweep, at, t],
  )

  const buildCurve = useCallback(
    (fig: Figure) =>
      cartesian(
        [
          lines([
            { name: 'leave-one-out MSE (shortcut)', x: LOG_LAMBDA, y: sweep.loo, colour: t.tab1, width: 2.5 },
            { name: 'training MSE', x: LOG_LAMBDA, y: sweep.train, colour: t.tab0 },
          ]),
          points([
            {
              name: 'leave-one-out MSE (n refits)',
              x: CHECKS,
              y: brute,
              colour: t.fg,
              symbol: 'diamond',
              size: 11,
            },
          ]),
        ],
        {
          figure: fig,
          x: { label: 'log₁₀ λ', limits: LAMBDA_BOX },
          y: { label: 'mean squared error', scale: 'log', limits: [1e-3, 0.3] },
        },
      ),
    [sweep, brute, t],
  )

  return (
    <FigureFrame
      width="fill"
      height="auto"
      title="Leave-one-out cross-validation from one inverse"
      caption="Top: kernel ridge regression on 30 noisy draws of $\sin(\pi x)/(\pi x)$ (blue), and for every point the prediction of the model refitted without it (orange diamonds), read off one inverse as $y_i - [\Pmat \yvec]_i / P_{ii}$. Bottom: the leave-one-out error from that formula over 51 penalties, the training error, and ink diamonds for the leave-one-out error computed the slow way, by 30 refits at each of six penalties; the diamonds sit on the curve. Drag the vertical line to change $\lambda$. The training error keeps falling as $\lambda$ shrinks while the leave-one-out error turns up below $\lambda \approx 0.04$."
      controls={
        <>
          <NumberField
            label="log₁₀ λ"
            value={values.logLambda}
            onChange={(v) => set({ logLambda: v })}
            min={LAMBDA_BOX[0]}
            max={LAMBDA_BOX[1]}
            step={0.1}
          />
          <NumberField
            label="RBF length-scale ℓ"
            value={values.lengthScale}
            onChange={(v) => set({ lengthScale: v })}
            min={0.1}
            max={3}
            log
            ladder={[0.2, 0.6, 1, 2]}
          />
          <NumberField
            label="points n"
            value={values.n}
            onChange={(v) => set({ n: v })}
            min={5}
            max={100}
            step={5}
            integer
            ladder={[10, 30, 60, 100]}
          />
          <NumberField
            label="noise sd"
            value={values.noise}
            onChange={(v) => set({ noise: v })}
            min={0}
            max={0.5}
            step={0.01}
          />
          <NumberField
            label="data seed"
            value={values.seed}
            onChange={(v) => set({ seed: v })}
            min={1}
            max={100}
            step={1}
            integer
          />
        </>
      }
      readouts={[
        { label: 'λ', value: formatNumber(lambda) },
        { label: 'leave-one-out MSE', value: formatNumber(at.looMse) },
        { label: 'effective degrees of freedom', value: formatNumber(at.df) },
        { label: 'best λ', value: formatNumber(10 ** sweep.best) },
      ]}
    >
      <div className="flex flex-col gap-2">
        <ResponsiveChart aspect={720 / 280} narrowAspect={1.3} build={buildFit} />
        <ResponsiveChart
          aspect={720 / 240}
          narrowAspect={1.5}
          build={buildCurve}
          overlay={
            <DraggableLine
              colour={t.tab2}
              axis="x"
              value={values.logLambda}
              onChange={(v) =>
                set({ logLambda: Math.min(LAMBDA_BOX[1], Math.max(LAMBDA_BOX[0], Math.round(v * 10) / 10)) })
              }
              min={LAMBDA_BOX[0]}
              max={LAMBDA_BOX[1]}
              step={0.1}
              label="log₁₀ λ"
            />
          }
        />
      </div>
    </FigureFrame>
  )
}
