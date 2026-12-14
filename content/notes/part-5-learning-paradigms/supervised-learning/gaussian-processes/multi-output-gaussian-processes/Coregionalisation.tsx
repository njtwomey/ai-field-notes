import { useCallback, useMemo } from 'react'
import { band, cartesian, lines, points } from 'omai-render/charts'
import type { Figure } from 'omai-render/figure'
import { DraggableLine, FigureFrame, NumberField, ResponsiveChart, useParams, useTokens } from 'omai-render/react'
import { formatNumber } from 'omai-render/theme'
import { linspace, toFlat } from 'omai-engine/tensor'
import { GAP, logMarginalCurve, MO_GRID, multiOutputData, multiOutputFit, outputTruth } from '../_shared/multi-output'

const X_RANGE: [number, number] = [0, 10]
const Y_RANGE: [number, number] = [-2.2, 2.2]
const RHO_RANGE: [number, number] = [-0.95, 0.99]
const RHOS = toFlat(linspace(RHO_RANGE[0], RHO_RANGE[1], 60))
const TRUTH = [MO_GRID.map(outputTruth[0]), MO_GRID.map(outputTruth[1])]
const IN_GAP = MO_GRID.map((x, i) => [x, i])
  .filter(([x]) => x > GAP[0] && x < GAP[1])
  .map(([, i]) => i)

/** Two outputs under the intrinsic coregionalisation model, output 2 with a gap, and the evidence for ρ. */
export function Coregionalisation() {
  const t = useTokens()
  const { values: state, set } = useParams({ rho: 0.8, seed: 1 })
  const rho = state.rho

  const data = useMemo(() => multiOutputData(state.seed), [state.seed])
  const curve = useMemo(() => logMarginalCurve(data, RHOS), [data])
  const independent = useMemo(() => multiOutputFit(data, 0), [data])
  const fit = useMemo(() => multiOutputFit(data, rho), [data, rho])
  const best = RHOS[curve.indexOf(Math.max(...curve))]
  const gapError = (mean: number[]) =>
    Math.sqrt(IN_GAP.reduce((s, i) => s + (mean[i] - TRUTH[1][i]) ** 2, 0) / IN_GAP.length)

  const buildOutput = useCallback(
    (o: 0 | 1) => (fig: Figure) => {
      const obs = data.x.map((row, i) => [row, data.y[i]] as const).filter(([row]) => row[1] === o)
      return cartesian(
        [
          ...(o === 1
            ? [
                band([
                  { name: 'gap in output 2', x: GAP, lower: [-5, -5], upper: [5, 5], colour: t.muted, opacity: 0.1 },
                ]),
              ]
            : []),
          band([
            {
              name: 'ICM ± 2 sd',
              x: MO_GRID,
              lower: fit.mean[o].map((m, i) => m - 2 * fit.sd[o][i]),
              upper: fit.mean[o].map((m, i) => m + 2 * fit.sd[o][i]),
              colour: t.tab0,
              opacity: 0.18,
            },
          ]),
          lines([
            { name: 'truth', x: MO_GRID, y: TRUTH[o], colour: t.muted, dash: 'dashed' },
            ...(o === 1
              ? [
                  {
                    name: 'independent GP (ρ = 0)',
                    x: MO_GRID,
                    y: independent.mean[1],
                    colour: t.tab1,
                    dash: 'dotted' as const,
                  },
                ]
              : []),
            { name: 'ICM mean', x: MO_GRID, y: fit.mean[o], colour: t.tab0 },
          ]),
          points([
            { name: 'observations', x: obs.map(([row]) => row[0]), y: obs.map(([, y]) => y), colour: t.fg, size: 5 },
          ]),
        ],
        { figure: fig, x: { label: 'x', limits: X_RANGE }, y: { label: `output ${o + 1}`, limits: Y_RANGE } },
      )
    },
    [data, fit, independent, t],
  )
  const buildFirst = useMemo(() => buildOutput(0), [buildOutput])
  const buildSecond = useMemo(() => buildOutput(1), [buildOutput])
  const buildEvidence = useCallback(
    (fig: Figure) =>
      cartesian(
        [
          lines([{ name: 'log marginal likelihood', x: RHOS, y: curve, colour: t.tab2 }]),
          points([{ name: 'current ρ', x: [rho], y: [fit.logMarginal], colour: t.fg, symbol: 'diamond', size: 9 }]),
        ],
        {
          figure: fig,
          x: { label: 'output correlation ρ', limits: RHO_RANGE },
          y: {
            label: 'ln p(y | ρ)',
            limits: [Math.max(Math.min(...curve), Math.max(...curve) - 25), Math.max(...curve) + 2],
          },
        },
      ),
    [curve, rho, fit, t],
  )

  return (
    <FigureFrame
      width="fill"
      height="auto"
      title="Coregionalisation fills a gap in one output from another"
      caption="Two outputs, $\sin(x)$ and $\sin(x - 0.5)$, each observed at about 20 noisy points; output 2 has no observations between 3.5 and 7 (shaded). Both share one squared exponential kernel ($\ell = 1$) and the output covariance $\Bmat = \begin{pmatrix} 1 & \rho \\ \rho & 1 \end{pmatrix}$. With $\rho = 0$ the outputs are independent and output 2 reverts to its prior mean in the gap (dotted). As $\rho$ grows, output 2 borrows the shape of output 1 and its band narrows inside the gap. Bottom: the log marginal likelihood against $\rho$; drag the vertical line, or type $\rho$. It peaks below 1, because the outputs are shifted copies and not identical, and it falls steeply near $\rho = 1$ and for negative $\rho$."
      controls={
        <>
          <NumberField
            label="output correlation ρ"
            value={rho}
            onChange={(v) => set({ rho: Math.min(RHO_RANGE[1], Math.max(RHO_RANGE[0], v)) })}
            min={RHO_RANGE[0]}
            max={RHO_RANGE[1]}
            step={0.01}
            ladder={[-0.5, 0, 0.5, 0.8, 0.95]}
          />
          <NumberField
            label="data seed"
            value={state.seed}
            onChange={(seed) => set({ seed })}
            min={1}
            max={20}
            step={1}
            integer
          />
        </>
      }
      readouts={[
        { label: 'ln p(y | ρ)', value: formatNumber(Number(fit.logMarginal.toFixed(2))) },
        { label: 'ρ with the highest evidence', value: formatNumber(Number(best.toFixed(2))) },
        { label: 'output 2 RMSE in the gap, ICM', value: formatNumber(Number(gapError(fit.mean[1]).toFixed(3))) },
        {
          label: 'output 2 RMSE in the gap, ρ = 0',
          value: formatNumber(Number(gapError(independent.mean[1]).toFixed(3))),
        },
      ]}
    >
      <div className="grid gap-4 md:grid-cols-2">
        <ResponsiveChart className="min-w-0" aspect={360 / 260} build={buildFirst} />
        <ResponsiveChart className="min-w-0" aspect={360 / 260} build={buildSecond} />
      </div>
      <ResponsiveChart
        aspect={720 / 200}
        narrowAspect={1.6}
        build={buildEvidence}
        overlay={
          <DraggableLine
            colour={t.tab3}
            axis="x"
            value={rho}
            onChange={(v) => set({ rho: Math.min(RHO_RANGE[1], Math.max(RHO_RANGE[0], Math.round(v * 100) / 100)) })}
            min={RHO_RANGE[0]}
            max={RHO_RANGE[1]}
            step={0.01}
            label="ρ"
          />
        }
      />
    </FigureFrame>
  )
}
