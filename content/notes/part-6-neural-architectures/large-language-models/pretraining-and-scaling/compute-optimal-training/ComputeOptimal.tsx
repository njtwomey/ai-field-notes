import { useCallback, useMemo } from 'react'
import { cartesian, lines, points } from 'omai-render/charts'
import type { Figure } from 'omai-render/figure'
import { DraggableLine, FigureFrame, NumberField, ResponsiveChart, useParams, useTokens } from 'omai-render/react'
import { formatNumber } from 'omai-render/theme'
import { computeOptimal, scalingLawLoss, tokensForLoss } from 'omai-engine/stats'
import { CHINCHILLA_REFIT, isoFlop, powerOfTen } from '../_shared/scaling-laws'

const LAW = CHINCHILLA_REFIT
const LOG_N = Array.from({ length: 161 }, (_, i) => 7 + i / 32)
const BUDGETS = [19, 20, 21, 22, 23, 24, 25]
/** The compute-optimal frontier, traced over budgets from 10¹⁸ to 10²⁶ FLOPs. */
const FRONTIER = Array.from({ length: 81 }, (_, i) => computeOptimal(LAW, 10 ** (18 + i / 10)))

/** IsoFLOP curves of the refitted Chinchilla law: predicted loss against model size at fixed training compute. */
export function ComputeOptimal() {
  const t = useTokens()
  const { values, set } = useParams({ logC: 23, logN: 9.87 })
  const c = 10 ** values.logC

  // All budgets as one muted curve broken by NaN, so the legend lists them once.
  const background = useMemo(
    () => ({
      x: BUDGETS.flatMap(() => [...LOG_N.map((l) => 10 ** l), Number.NaN]),
      y: BUDGETS.flatMap((b) => [...isoFlop(LAW, 10 ** b, LOG_N), Number.NaN]),
    }),
    [],
  )
  const current = useMemo(() => isoFlop(LAW, c, LOG_N), [c])
  const best = computeOptimal(LAW, c)
  const n = 10 ** values.logN
  const d = c / (6 * n)
  const loss = scalingLawLoss(LAW, n, d)
  // The compute the chosen size needs to reach the optimum's loss, as a multiple of the budget.
  const needed = (6 * n * tokensForLoss(LAW, n, best.loss)) / c

  const build = useCallback(
    (fig: Figure) =>
      cartesian(
        [
          lines([
            {
              name: 'budgets $10^{19}$ to $10^{25}$ FLOPs',
              x: background.x,
              y: background.y,
              colour: t.muted,
              width: 1.5,
            },
            {
              name: 'compute-optimal frontier',
              x: FRONTIER.map((p) => p.n),
              y: FRONTIER.map((p) => p.loss),
              colour: t.fg,
              width: 1.5,
              dash: 'dashed',
            },
            { name: 'chosen budget', x: LOG_N.map((l) => 10 ** l), y: current, colour: t.tab0, width: 2 },
          ]),
          points([
            {
              name: 'compute-optimal size',
              x: [best.n],
              y: [best.loss],
              colour: t.fg,
              symbol: 'diamond',
              size: 11,
            },
            { name: 'chosen size', x: [n], y: [loss], colour: t.tab1, size: 9 },
          ]),
        ],
        {
          figure: fig,
          x: { label: 'parameters N (log scale)', scale: 'log', limits: [1e7, 1e12] },
          y: { label: 'predicted loss (nats per token)', limits: [1.8, 4] },
        },
      ),
    [background, current, best, n, loss, t],
  )

  return (
    <FigureFrame
      width="fill"
      height="auto"
      title="Compute-optimal model size"
      caption={`Each curve holds the training compute $C = 6ND$ fixed and trades parameters $N$ against tokens $D$, using the Chinchilla loss law as refitted by Besiroglu et al. A small model sees many tokens but cannot use them; a large model sees too few. The ink diamond is the minimum, and the dashed line joins the minima of all budgets. Drag the vertical line to choose a model size: the readouts give its loss and the compute it would need to match the minimum. The defaults are the worked example: $10^{23}$ FLOPs and a model four times smaller than optimal.`}
      controls={
        <>
          <NumberField
            label="$\log_{10}$ compute $C$ (FLOPs)"
            value={values.logC}
            onChange={(logC) => set({ logC: Math.min(25, Math.max(19, logC)) })}
            min={19}
            max={25}
            step={0.1}
          />
          <NumberField
            label="$\log_{10}$ parameters $N$"
            value={values.logN}
            onChange={(logN) => set({ logN: Math.min(12, Math.max(7, logN)) })}
            min={7}
            max={12}
            step={0.01}
          />
        </>
      }
      readouts={[
        { label: 'optimal N / D', value: `${powerOfTen(best.n)} / ${powerOfTen(best.d)}` },
        { label: 'tokens per parameter at the optimum', value: formatNumber(best.d / best.n) },
        { label: 'loss at the optimum / at the chosen N', value: `${formatNumber(best.loss)} / ${formatNumber(loss)}` },
        { label: 'chosen N: tokens per parameter', value: formatNumber(d / n) },
        {
          label: 'compute the chosen N needs to match',
          value: Number.isFinite(needed) ? `${formatNumber(needed)} × C` : 'never',
        },
      ]}
    >
      <ResponsiveChart
        aspect={720 / 320}
        narrowAspect={1.3}
        build={build}
        overlay={
          <DraggableLine
            colour={t.tab2}
            axis="x"
            value={n}
            onChange={(v) => set({ logN: Number(Math.log10(v).toFixed(2)) })}
            min={1e7}
            max={1e12}
            label="$N$"
          />
        }
      />
    </FigureFrame>
  )
}
