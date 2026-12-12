import { useCallback, useMemo } from 'react'
import { cartesian, histogram, lines, points, referenceLines, type Layer } from 'omai-render/charts'
import type { Figure } from 'omai-render/figure'
import { DraggableLine, FigureFrame, NumberField, ResponsiveChart, useParams, useTokens } from 'omai-render/react'
import { formatNumber } from 'omai-render/theme'
import { barBins } from '../../../_shared/axis-helpers'
import { multiTokenStudy } from '../_shared/multi-token-heads'

const MAX_K = 8

/** Per-head loss against offset, and the tokens per forward pass of greedy self-speculative decoding. */
export function MultiTokenHeads() {
  const t = useTokens()
  const { values, set } = useParams({ context: 4, heads: 4 })
  const { context, heads } = values
  const study = useMemo(() => multiTokenStudy(context, MAX_K), [context])
  const on = study.offsets.filter((k) => k <= heads)
  const off = study.offsets.filter((k) => k > heads)

  const buildLoss = useCallback(
    (fig: Figure) => {
      const layers: Layer[] = [
        histogram(on, {
          ...barBins(
            on,
            on.map((k) => study.loss[k - 1] ?? 0),
            0.35,
          ),
          name: 'heads in use',
          colour: t.tab0,
          opacity: 1,
        }),
      ]
      if (off.length)
        layers.push(
          histogram(off, {
            ...barBins(
              off,
              off.map((k) => study.loss[k - 1] ?? 0),
              0.35,
            ),
            name: 'further offsets',
            colour: t.muted,
            opacity: 1,
          }),
        )
      layers.push(
        referenceLines({ y: [{ value: study.unigram, label: 'no context' }] }, { colour: t.fg, dash: 'dashed' }),
      )
      return cartesian(layers, {
        figure: fig,
        x: { label: 'offset k of the predicted character', limits: [0.4, MAX_K + 0.6], ticks: { interval: 1 } },
        y: { label: 'held-out loss (bits per character)', limits: [0, Math.max(5, 1.1 * Math.max(...study.loss))] },
      })
    },
    [on, off, study, t],
  )

  const buildPass = useCallback(
    (fig: Figure) =>
      cartesian(
        [
          lines([
            { name: 'every draft accepted', x: [1, MAX_K], y: [1, MAX_K], colour: t.muted, dash: 'dashed' },
            { name: 'tokens per pass', x: study.offsets, y: study.tokensPerPass, colour: t.tab0, width: 2 },
          ]),
          points([
            { name: 'tokens per pass', x: study.offsets, y: study.tokensPerPass, colour: t.tab0, size: 5 },
            {
              name: 'chosen number of heads',
              x: [heads],
              y: [study.tokensPerPass[heads - 1] ?? 1],
              colour: t.fg,
              symbol: 'diamond',
              size: 10,
            },
          ]),
        ],
        {
          figure: fig,
          x: { label: 'number of heads K', limits: [0.6, MAX_K + 0.4], ticks: { interval: 1 } },
          y: { label: 'tokens per forward pass', limits: [0, MAX_K + 0.5] },
        },
      ),
    [study, heads, t],
  )

  return (
    <FigureFrame
      width="fill"
      height="auto"
      title="Heads that look further ahead, and the drafts they make"
      caption="The text is a stream of nursery-rhyme words drawn at random with their frequencies. Head k predicts the character k places ahead from the last c characters, estimated by counting on 4000 training words; losses are measured on 600 held-out words. Top: the loss grows with the offset, because the further character depends on more unseen choices, and beyond a word or so it is no better than ignoring the context (dashed line; far heads overshoot it slightly because their counts are sparse). Drag the vertical line to choose how many heads K the model has. Bottom: greedy self-speculative decoding with K heads. Each forward pass emits the main head's token plus the other heads' drafts up to the first one that disagrees with the main head's own greedy continuation. Tokens per pass grow quickly for the first few heads and then flatten, because a draft is only useful if every draft before it was accepted."
      controls={
        <>
          <NumberField
            label="characters of context c"
            value={context}
            onChange={(v) => set({ context: v })}
            min={1}
            max={8}
            step={1}
            integer
            ladder={[2, 4, 6]}
            slider={false}
          />
          <NumberField
            label="number of heads K"
            value={heads}
            onChange={(v) => set({ heads: v })}
            min={1}
            max={MAX_K}
            step={1}
            integer
            ladder={[1, 2, 4, 8]}
            slider={false}
          />
        </>
      }
      readouts={[
        { label: 'loss of the next-character head', value: `${formatNumber(study.loss[0] ?? 0)} bits` },
        { label: `loss of head ${heads}`, value: `${formatNumber(study.loss[heads - 1] ?? 0)} bits` },
        { label: 'drafts of head 2 accepted', value: formatNumber(study.acceptance[1] ?? 0) },
        { label: `tokens per pass with ${heads} heads`, value: formatNumber(study.tokensPerPass[heads - 1] ?? 1) },
      ]}
    >
      <ResponsiveChart
        aspect={720 / 260}
        narrowAspect={1.3}
        build={buildLoss}
        overlay={
          <DraggableLine
            axis="x"
            value={heads}
            onChange={(v) => set({ heads: Math.max(1, Math.min(MAX_K, Math.round(v))) })}
            min={1}
            max={MAX_K}
            step={1}
            label="number of heads"
          />
        }
      />
      <ResponsiveChart aspect={720 / 240} narrowAspect={1.3} build={buildPass} />
    </FigureFrame>
  )
}
