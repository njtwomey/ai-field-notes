import { useCallback, useMemo } from 'react'
import { cartesian, lines, points } from 'omai-render/charts'
import type { Figure } from 'omai-render/figure'
import { FigureFrame, NumberField, ResponsiveChart, useParams, useTokens } from 'omai-render/react'
import { formatNumber } from 'omai-render/theme'
import { crowdStudy } from '../_shared/crowd'

const RANGE: [number, number] = [0.4, 1]

/**
 * Crowd of annotators, some reliable and some spammers who answer at random. Majority vote treats them equally;
 * Dawid–Skene estimates each annotator's confusion matrix and weights their votes accordingly.
 */
export function DawidSkeneEm() {
  const t = useTokens()
  const { values, set } = useParams({ annotators: 7, spam: 0.4, seed: 4 })
  const { annotators: m, spam: q, seed: s } = values

  const r = useMemo(() => crowdStudy(m, q, s), [m, q, s])

  const build = useCallback(
    (fig: Figure) => {
      const group = (spammer: boolean) => {
        const idx = r.acc.flatMap((_, k) => (k < r.spammers === spammer ? [k] : []))
        return {
          name: spammer ? 'spammer' : 'reliable',
          x: idx.map((k) => r.acc[k]),
          y: idx.map((k) => r.est[k]),
          colour: spammer ? t.tab0 : t.tab1,
          symbol: spammer ? 'circle' : 'rect',
          size: 8,
        }
      }
      return cartesian(
        [
          lines([{ name: 'equal', x: RANGE, y: RANGE, colour: t.muted, dash: 'dashed' }]),
          points([group(true), group(false)]),
        ],
        {
          figure: fig,
          aspect: 'equal',
          x: { label: 'true annotator accuracy', limits: RANGE },
          y: { label: 'estimated accuracy', limits: RANGE },
        },
      )
    },
    [t, r],
  )

  return (
    <FigureFrame
      width="fill"
      height="auto"
      title="Dawid–Skene against majority vote"
      controls={
        <>
          <NumberField
            label="annotators"
            value={m}
            onChange={(v) => set({ annotators: v })}
            min={3}
            max={15}
            step={1}
            integer
          />
          <NumberField
            label="share of spammers"
            value={q}
            onChange={(v) => set({ spam: v })}
            min={0}
            max={0.8}
            step={0.1}
          />
          <NumberField label="seed" value={s} onChange={(v) => set({ seed: v })} min={1} max={20} step={1} integer />
        </>
      }
      caption="Three hundred binary items, each labelled by every annotator, from the engine's crowdLabels generator. A share of the annotators are spammers who answer at random; each confusion row of the others is drawn from a Dirichlet with weight 4 on the right answer and 1 on the wrong one, so they are right with probability 0.8 on average. Dawid–Skene EM estimates each annotator's confusion matrix without any gold labels (the chart compares each annotator's estimated accuracy with the true one: spammers are blue circles, the others orange squares, and the dashed line marks equality) and weights votes by the log-odds of those estimates. Majority vote gives every annotator the same weight, so spammers dilute it. The gap is largest when spammers are numerous and the crowd is small."
      readouts={[
        { label: 'majority-vote accuracy', value: formatNumber(r.mv) },
        { label: 'Dawid–Skene accuracy', value: formatNumber(r.ds) },
        { label: 'spammers', value: `${r.spammers} of ${m}` },
      ]}
    >
      <div className="mx-auto w-full max-w-md">
        <ResponsiveChart square build={build} />
      </div>
    </FigureFrame>
  )
}
