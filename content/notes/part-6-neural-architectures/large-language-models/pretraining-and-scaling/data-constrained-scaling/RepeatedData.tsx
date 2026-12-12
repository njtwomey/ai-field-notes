import { useCallback, useMemo } from 'react'
import { cartesian, lines, points, referenceLines } from 'omai-render/charts'
import type { Figure } from 'omai-render/figure'
import { DraggableLine, FigureFrame, NumberField, ResponsiveChart, useParams, useTokens } from 'omai-render/react'
import { formatNumber } from 'omai-render/theme'
import { dataConstrainedLoss, effectiveTokens, scalingLawLoss } from 'omai-engine/stats'
import { MUENNIGHOFF_C4, R_STAR_DATA, powerOfTen } from '../_shared/scaling-laws'

const LAW = MUENNIGHOFF_C4
/** Epochs from 1 to 100, evenly spaced on a log scale. */
const EPOCHS = Array.from({ length: 81 }, (_, i) => 10 ** (i / 40))
const LOG_N = Array.from({ length: 121 }, (_, i) => 8 + i / 30)

/** The worth of repeated tokens, and the compute-optimal model size when unique tokens are limited. */
export function RepeatedData() {
  const t = useTokens()
  const { values, set } = useParams({ epochs: 4, logUnique: 11, logC: 23 })
  const unique = 10 ** values.logUnique
  const c = 10 ** values.logC

  const worth = useMemo(() => EPOCHS.map((e) => effectiveTokens(1, e)), [])
  const effective = effectiveTokens(unique, values.epochs * unique)

  const iso = useMemo(() => {
    const ns = LOG_N.map((l) => 10 ** l)
    const fresh = ns.map((n) => scalingLawLoss(LAW, n, c / (6 * n)))
    const constrained = ns.map((n) => dataConstrainedLoss(LAW, n, c / (6 * n), unique))
    const argmin = (ys: number[]) => ys.reduce((best, y, i) => (y < ys[best] ? i : best), 0)
    const i = argmin(fresh)
    const j = argmin(constrained)
    return {
      ns,
      fresh,
      constrained,
      freshBest: ns[i],
      constrainedBest: ns[j],
      freshLoss: fresh[i],
      constrainedLoss: constrained[j],
    }
  }, [c, unique])
  const epochsAt = (n: number) => c / (6 * n) / unique

  const buildWorth = useCallback(
    (fig: Figure) =>
      cartesian(
        [
          lines([
            { name: 'fresh tokens', x: EPOCHS, y: EPOCHS, colour: t.muted, width: 1.5, dash: 'dashed' },
            { name: 'effective tokens', x: EPOCHS, y: worth, colour: t.tab0, width: 2 },
          ]),
          referenceLines(
            { y: [{ value: 1 + R_STAR_DATA, label: 'limit 1 + R*' }] },
            { colour: t.tab0, dash: 'dotted' },
          ),
          points([
            {
              name: 'chosen epochs',
              x: [values.epochs],
              y: [effective / unique],
              colour: t.fg,
              symbol: 'diamond',
              size: 10,
            },
          ]),
        ],
        {
          figure: fig,
          x: { label: 'epochs over the unique tokens (log scale)', scale: 'log', limits: [1, 100] },
          y: { label: 'tokens, in units of the unique tokens', scale: 'log', limits: [1, 100] },
        },
      ),
    [worth, effective, unique, values.epochs, t],
  )

  const buildIso = useCallback(
    (fig: Figure) =>
      cartesian(
        [
          lines([
            { name: 'repeats counted as fresh', x: iso.ns, y: iso.fresh, colour: t.tab0, width: 2, dash: 'dashed' },
            { name: 'data-constrained law', x: iso.ns, y: iso.constrained, colour: t.tab1, width: 2 },
          ]),
          points([
            { name: 'optimum if repeats were fresh', x: [iso.freshBest], y: [iso.freshLoss], colour: t.tab0, size: 9 },
            {
              name: 'data-constrained optimum',
              x: [iso.constrainedBest],
              y: [iso.constrainedLoss],
              colour: t.fg,
              symbol: 'diamond',
              size: 11,
            },
          ]),
        ],
        {
          figure: fig,
          x: { label: 'parameters N (log scale)', scale: 'log', limits: [1e8, 1e12] },
          y: { label: 'predicted loss (nats per token)' },
        },
      ),
    [iso, t],
  )

  return (
    <FigureFrame
      width="fill"
      height="auto"
      title="Repeated tokens and the data-constrained optimum"
      caption={`Left: D tokens drawn from U unique ones are worth U + U·R*·(1 − exp(−(D/U − 1)/R*)) fresh tokens, with R* = 15.4 (Muennighoff et al.). Four epochs are worth 3.7 fresh ones; the worth never exceeds 16.4 epochs of fresh data. Drag the vertical line to choose the number of epochs. Right: loss against model size for a fixed budget C and U unique tokens, under Muennighoff et al.'s law (repeated tokens and parameters beyond the optimal size for U are both discounted) and under the same law with every token counted as fresh. The data-constrained optimum is a smaller model trained for more epochs.`}
      controls={
        <>
          <NumberField
            label="epochs"
            value={values.epochs}
            onChange={(epochs) => set({ epochs: Math.min(100, Math.max(1, epochs)) })}
            min={1}
            max={100}
            step={0.5}
            ladder={[1, 4, 16, 64]}
            slider={false}
          />
          <NumberField
            label="log₁₀ unique tokens U"
            value={values.logUnique}
            onChange={(logUnique) => set({ logUnique: Math.min(13, Math.max(9, logUnique)) })}
            min={9}
            max={13}
            step={0.1}
            slider={false}
          />
          <NumberField
            label="log₁₀ compute C (FLOPs)"
            value={values.logC}
            onChange={(logC) => set({ logC: Math.min(25, Math.max(19, logC)) })}
            min={19}
            max={25}
            step={0.1}
            slider={false}
          />
        </>
      }
      readouts={[
        {
          label: 'effective / nominal tokens',
          value: `${powerOfTen(effective)} / ${powerOfTen(values.epochs * unique)}`,
        },
        {
          label: 'worth of the repeated data',
          value: `${formatNumber((100 * effective) / (values.epochs * unique))}%`,
        },
        {
          label: 'optimum, repeats as fresh: N, epochs',
          value: `${powerOfTen(iso.freshBest)}, ${formatNumber(epochsAt(iso.freshBest))}`,
        },
        {
          label: 'data-constrained optimum: N, epochs',
          value: `${powerOfTen(iso.constrainedBest)}, ${formatNumber(epochsAt(iso.constrainedBest))}`,
        },
      ]}
    >
      <div className="grid grid-cols-1 gap-4 md:grid-cols-2">
        <ResponsiveChart
          aspect={1.25}
          build={buildWorth}
          overlay={
            <DraggableLine
              axis="x"
              value={values.epochs}
              onChange={(v) => set({ epochs: Number(v.toFixed(1)) })}
              min={1}
              max={100}
              label="epochs"
            />
          }
        />
        <ResponsiveChart aspect={1.25} build={buildIso} />
      </div>
    </FigureFrame>
  )
}
