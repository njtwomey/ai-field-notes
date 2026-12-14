import { useCallback, useMemo } from 'react'
import { cartesian, lines, matrix } from 'omai-render/charts'
import type { Figure } from 'omai-render/figure'
import { FigureFrame, NumberField, ResponsiveChart, Toggle, useParams, useTokens } from 'omai-render/react'
import { formatNumber } from 'omai-render/theme'
import palette from '@design/palette.json'
import { headReadouts } from 'omai-engine/explain'
import { toArray } from 'omai-engine/tensor'
import { knockOut, nextTokenLosses, plantedInduction, repeatedSequence, TOKEN_NAMES, TOKENS } from '../_shared/circuits'

const CHANCE = Math.log(TOKENS)

/**
 * The planted two-layer induction circuit on a repeated sequence: the previous-token head of layer 0, the induction
 * head of layer 1 and the loss of each next-token prediction, with a switch that knocks the previous-token head out.
 */
export function InductionCircuit() {
  const t = useTokens()
  const { values, set } = useParams({ seed: 3, half: 6, knockOut: false as boolean })
  const { seed, half, knockOut: ablate } = values

  const { tokens, weights, losses, intact } = useMemo(() => {
    const { model } = plantedInduction()
    const tokens = repeatedSequence(seed, half)
    const hook = ablate ? knockOut(0, 0) : undefined
    return {
      tokens,
      weights: toArray(headReadouts(model, tokens, hook ? { hook } : {}).weights) as number[][][][],
      losses: nextTokenLosses(model, tokens, hook),
      intact: nextTokenLosses(model, tokens),
    }
  }, [seed, half, ablate])

  const labels = useMemo(() => tokens.map((tok, i) => `${i} ${TOKEN_NAMES[tok] ?? '?'}`), [tokens])

  const pattern = useCallback(
    (layer: number, title: string) => (fig: Figure) =>
      cartesian(
        [
          matrix(weights[layer]?.[0] ?? [], {
            rowLabels: labels,
            colLabels: labels,
            ramp: palette.sequential,
            range: [0, 1],
            annotate: false,
            label: 'attention weight',
          }),
        ],
        { figure: fig, title, x: { label: 'key position' }, y: { label: 'query position' } },
      ),
    [weights, labels],
  )
  const buildPrevious = useMemo(() => pattern(0, 'layer 0, head 0: previous-token head'), [pattern])
  const buildInduction = useMemo(() => pattern(1, 'layer 1, head 0: induction head'), [pattern])

  const buildLoss = useCallback(
    (fig: Figure) => {
      const xs = losses.map((_, p) => p + 1)
      const end = tokens.length
      return cartesian(
        [
          lines([
            {
              name: 'uniform guess, $\\ln 8$',
              x: [0.5, end - 0.5],
              y: [CHANCE, CHANCE],
              colour: t.muted,
              dash: 'dashed',
            },
            { name: 'start of the repeat', x: [half + 1, half + 1], y: [0, 2.6], colour: t.muted, dash: 'dotted' },
            ...(ablate
              ? [{ name: 'intact model', x: xs, y: intact, colour: t.tab0, width: 1.5, dash: 'dashed' as const }]
              : []),
            {
              name: ablate ? 'previous-token head knocked out' : 'intact model',
              x: xs,
              y: losses,
              colour: ablate ? t.tab1 : t.tab0,
              width: 2,
              markers: true,
            },
          ]),
        ],
        {
          figure: fig,
          title: 'loss of each next-token prediction',
          x: { label: 'position of the predicted token', limits: [0.5, end - 0.5], ticks: { interval: 1 } },
          y: { label: 'cross-entropy (nats)', limits: [0, 2.6] },
        },
      )
    },
    [losses, intact, tokens, half, ablate, t],
  )

  const firstHalf = losses.slice(1, half)
  const secondHalf = losses.slice(half + 1)
  const mean = (a: number[]) => (a.length === 0 ? Number.NaN : a.reduce((s, v) => s + v, 0) / a.length)

  return (
    <FigureFrame
      width="fill"
      height="auto"
      title="An induction circuit on a repeated sequence"
      caption={`A two-layer transformer whose weights are set by hand (see the worked example) reads a beginning-of-sequence token, ${half} distinct tokens in random order and the same tokens again; rows and columns are labelled by position and token. Left: the layer-0 head attends from each position to the one before it, using only the rotary positions, and writes that token's identity into the stream. Right: the layer-1 head reads the current token in its query and the written previous token in its keys, so in the second copy it attends to the position just after the earlier copy of the current token, one step ahead of the diagonal; with no earlier copy it rests on the beginning-of-sequence token, whose value is zero. Below: the loss of predicting each token. The first copy is unpredictable and costs $\\ln 8$ = 2.08 nats per token; the second costs almost nothing. Knocking out the previous-token head (replacing its output by zeros) leaves the induction head's query nothing to match, so it rests on the beginning-of-sequence token and the second copy costs as much as the first: the two heads form one circuit by K-composition.`}
      controls={
        <>
          <NumberField
            label="sequence seed"
            value={seed}
            onChange={(v) => set({ seed: Math.max(0, Math.round(v)) })}
            min={0}
            max={999}
            step={1}
            integer
          />
          <NumberField
            label="tokens per copy"
            value={half}
            onChange={(v) => set({ half: Math.min(TOKENS, Math.max(2, Math.round(v))) })}
            min={2}
            max={TOKENS}
            step={1}
            integer
          />
          <Toggle label="knock out the previous-token head" value={ablate} onChange={(v) => set({ knockOut: v })} />
        </>
      }
      readouts={[
        { label: 'mean loss, first copy (nats)', value: formatNumber(mean(firstHalf), { digits: 3 }) },
        { label: 'mean loss, second copy (nats)', value: formatNumber(mean(secondHalf), { digits: 3 }) },
        { label: 'sequence', value: tokens.map((tok) => TOKEN_NAMES[tok]).join(' ') },
      ]}
    >
      <div className="grid grid-cols-1 gap-4 md:grid-cols-2">
        <ResponsiveChart className="min-w-0" aspect={1} build={buildPrevious} />
        <ResponsiveChart className="min-w-0" aspect={1} build={buildInduction} />
      </div>
      <ResponsiveChart className="mt-4 min-w-0" aspect={720 / 260} build={buildLoss} />
    </FigureFrame>
  )
}
