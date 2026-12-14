import { useCallback, useMemo } from 'react'
import { cartesian, lines, points } from 'omai-render/charts'
import type { Figure } from 'omai-render/figure'
import { DraggableLine, FigureFrame, NumberField, ResponsiveChart, useParams, useTokens } from 'omai-render/react'
import { formatNumber } from 'omai-render/theme'
import { computeOptimal, inferenceOptimal } from 'omai-engine/stats'
import { CHINCHILLA_REFIT, lifetimeFlops, powerOfTen } from '../_shared/scaling-laws'

const LAW = CHINCHILLA_REFIT
const LOG_N = Array.from({ length: 161 }, (_, i) => 8 + i / 40)

/** Lifetime FLOPs (training plus inference) of every model size that reaches one target loss. */
export function InferenceAware() {
  const t = useTokens()
  const { values, set } = useParams({ logC: 23, logInference: 13, logN: 10.06 })
  const target = useMemo(() => computeOptimal(LAW, 10 ** values.logC), [values.logC])
  const inferenceTokens = 10 ** values.logInference

  const curves = useMemo(() => {
    const ns = LOG_N.map((l) => 10 ** l)
    const costs = ns.map((n) => lifetimeFlops(LAW, n, target.loss, inferenceTokens))
    // Sizes too small to reach the target loss on any number of tokens have no curve.
    const ok = (v: number) => (Number.isFinite(v) ? v : Number.NaN)
    return {
      ns,
      training: costs.map((c) => ok(c.training)),
      inference: costs.map((c) => (Number.isFinite(c.d) ? c.inference : Number.NaN)),
      total: costs.map((c) => ok(c.total)),
    }
  }, [target, inferenceTokens])

  const best = useMemo(() => inferenceOptimal(LAW, target.loss, inferenceTokens), [target, inferenceTokens])
  const chinchilla = lifetimeFlops(LAW, target.n, target.loss, inferenceTokens)
  const n = 10 ** values.logN
  const chosen = lifetimeFlops(LAW, n, target.loss, inferenceTokens)

  const build = useCallback(
    (fig: Figure) =>
      cartesian(
        [
          lines([
            { name: 'training $6ND$', x: curves.ns, y: curves.training, colour: t.tab0, width: 1.5, dash: 'dashed' },
            {
              name: 'inference $2N$ × tokens served',
              x: curves.ns,
              y: curves.inference,
              colour: t.tab2,
              width: 1.5,
              dash: 'dashed',
            },
            { name: 'lifetime total', x: curves.ns, y: curves.total, colour: t.tab1, width: 2 },
          ]),
          points([
            {
              name: 'compute-optimal size (training only)',
              x: [target.n],
              y: [chinchilla.total],
              colour: t.tab0,
              size: 9,
            },
            {
              name: 'lifetime-optimal size',
              x: [best.n],
              y: [best.total],
              colour: t.fg,
              symbol: 'diamond',
              size: 11,
            },
          ]),
        ],
        {
          figure: fig,
          x: { label: 'parameters N (log scale)', scale: 'log', limits: [1e8, 1e12] },
          y: { label: 'FLOPs (log scale)', scale: 'log' },
        },
      ),
    [curves, target, chinchilla, best, t],
  )

  return (
    <FigureFrame
      width="fill"
      height="auto"
      title="Training for a lifetime of inference"
      caption={`Every model size on the curve reaches the same loss: that of the compute-optimal model for a training budget $C$. A smaller model needs more training tokens to get there, so its training cost (blue dashed, $6ND$) rises; every token it serves costs $2N$ FLOPs, so its inference cost (green dashed) falls. The ink diamond minimises the total (orange). With no inference it is the compute-optimal size; the more tokens the model will serve, the smaller and longer-trained it should be. Drag the vertical line to read the cost of any size.`}
      controls={
        <>
          <NumberField
            label="$\log_{10}$ budget that sets the target loss (FLOPs)"
            value={values.logC}
            onChange={(logC) => set({ logC: Math.min(25, Math.max(20, logC)) })}
            min={20}
            max={25}
            step={0.1}
          />
          <NumberField
            label="$\log_{10}$ tokens served over the model's life"
            value={values.logInference}
            onChange={(logInference) => set({ logInference: Math.min(15, Math.max(9, logInference)) })}
            min={9}
            max={15}
            step={0.1}
          />
        </>
      }
      readouts={[
        { label: 'target loss', value: formatNumber(target.loss) },
        {
          label: 'compute-optimal: N, tokens per parameter',
          value: `${powerOfTen(target.n)}, ${formatNumber(target.d / target.n)}`,
        },
        {
          label: 'lifetime-optimal: N, tokens per parameter',
          value: `${powerOfTen(best.n)}, ${formatNumber(best.d / best.n)}`,
        },
        {
          label: 'lifetime FLOPs saved',
          value: `${formatNumber(100 * (1 - best.total / chinchilla.total))}%`,
        },
        {
          label: 'dragged N: lifetime FLOPs',
          value: Number.isFinite(chosen.total) ? powerOfTen(chosen.total) : 'target out of reach',
        },
      ]}
    >
      <ResponsiveChart
        aspect={720 / 320}
        narrowAspect={1.3}
        build={build}
        overlay={
          <DraggableLine
            colour={t.tab3}
            axis="x"
            value={n}
            onChange={(v) => set({ logN: Number(Math.log10(v).toFixed(2)) })}
            min={1e8}
            max={1e12}
            label="$N$"
          />
        }
      />
    </FigureFrame>
  )
}
