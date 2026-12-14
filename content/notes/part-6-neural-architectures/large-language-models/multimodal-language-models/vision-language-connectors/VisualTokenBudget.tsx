import { useCallback, useMemo } from 'react'
import { cartesian, lines, points } from 'omai-render/charts'
import type { Figure } from 'omai-render/figure'
import { DraggableLine, FigureFrame, NumberField, ResponsiveChart, useParams, useTokens } from 'omai-render/react'
import { formatNumber } from 'omai-render/theme'
import { visualTokens } from '../_shared/multimodal-tokens'

const SIDES = Array.from({ length: 324 }, (_, i) => 56 + 4 * i)
/** Key and value cache of a 7-billion-parameter decoder (32 layers of width 4096, 16-bit numbers), in MiB per token. */
const KV_MIB_PER_TOKEN = (2 * 32 * 4096 * 2) / 2 ** 20

/**
 * Visual tokens per square image against its side, for an MLP projector that keeps every patch, a projector after
 * merging blocks of neighbouring patches, and a resampler with a fixed number of learned queries.
 */
export function VisualTokenBudget() {
  const t = useTokens()
  const { values, set } = useParams({ side: 336, patch: 14, merge: 2, queries: 64 })
  const curves = useMemo(() => {
    const at = (connector: 'projector' | 'merge' | 'resampler') =>
      SIDES.map(
        (s) =>
          visualTokens({
            width: s,
            height: s,
            patch: values.patch,
            connector,
            merge: values.merge,
            queries: values.queries,
          }).tokens,
      )
    return { projector: at('projector'), merge: at('merge'), resampler: at('resampler') }
  }, [values.patch, values.merge, values.queries])
  const now = useMemo(() => {
    const base = {
      width: values.side,
      height: values.side,
      patch: values.patch,
      merge: values.merge,
      queries: values.queries,
    }
    return {
      projector: visualTokens({ ...base, connector: 'projector' }),
      merge: visualTokens({ ...base, connector: 'merge' }),
      resampler: visualTokens({ ...base, connector: 'resampler' }),
    }
  }, [values.side, values.patch, values.merge, values.queries])

  const build = useCallback(
    (fig: Figure) =>
      cartesian(
        [
          lines([
            { name: 'MLP projector, every patch', x: SIDES, y: curves.projector, colour: t.tab0, step: 'end' },
            {
              name: `projector after ${values.merge} × ${values.merge} merging`,
              x: SIDES,
              y: curves.merge,
              colour: t.tab1,
              step: 'end',
            },
            { name: 'resampler or Q-Former', x: SIDES, y: curves.resampler, colour: t.tab2 },
          ]),
          points([
            {
              name: 'this image',
              x: [values.side, values.side, values.side],
              y: [now.projector.tokens, now.merge.tokens, now.resampler.tokens],
              colour: t.fg,
              symbol: 'diamond',
              size: 8,
            },
          ]),
        ],
        {
          figure: fig,
          x: { label: 'image side (pixels)', limits: [56, 1344] },
          y: { label: 'visual tokens per image', scale: 'log', limits: [1, 100000] },
        },
      ),
    [curves, now, values.side, values.merge, t],
  )

  return (
    <FigureFrame
      width="fill"
      height="auto"
      title="What one image costs the language model"
      caption="A square image of side $s$ cut into $p \times p$ patches gives $\lfloor s/p \rfloor^2$ patch vectors. An MLP projector turns each into one token, so the count grows with the square of the side. Merging each block of $m \times m$ neighbouring patches into one vector before the projector divides the count by $m^2$. A resampler or Q-Former emits one token per learned query whatever the image size. The defaults are the worked example in the text: a 336 × 336 image, 14-pixel patches, 2 × 2 merging and 64 queries. Drag the vertical line to change the image side; the key-value cache readout is for a 7-billion-parameter decoder with 32 layers of width 4096 in 16-bit precision, 0.5 MiB per token."
      controls={
        <>
          <NumberField
            label="image side $s$ (pixels)"
            value={values.side}
            onChange={(v) => set({ side: v })}
            min={56}
            max={1344}
            step={4}
            integer
          />
          <NumberField
            label="patch side $p$ (pixels)"
            value={values.patch}
            onChange={(v) => set({ patch: v })}
            min={8}
            max={32}
            step={1}
            integer
          />
          <NumberField
            label="merge block $m$"
            value={values.merge}
            onChange={(v) => set({ merge: v })}
            min={1}
            max={4}
            step={1}
            integer
          />
          <NumberField
            label="learned queries $M$"
            value={values.queries}
            onChange={(v) => set({ queries: v })}
            min={8}
            max={256}
            step={8}
            integer
          />
        </>
      }
      readouts={[
        { label: 'patch grid', value: `${now.projector.cols} × ${now.projector.rows} = ${now.projector.patches}` },
        {
          label: 'tokens: projector / merged / resampler',
          value: `${now.projector.tokens} / ${now.merge.tokens} / ${now.resampler.tokens}`,
        },
        { label: 'cache, projector (MiB)', value: formatNumber(Math.round(now.projector.tokens * KV_MIB_PER_TOKEN)) },
        { label: 'cache, resampler (MiB)', value: formatNumber(Math.round(now.resampler.tokens * KV_MIB_PER_TOKEN)) },
      ]}
    >
      <ResponsiveChart
        aspect={720 / 280}
        narrowAspect={1.3}
        build={build}
        overlay={
          <DraggableLine
            colour={t.tab3}
            axis="x"
            value={values.side}
            onChange={(v) => set({ side: Math.max(56, Math.min(1344, Math.round(v / 4) * 4)) })}
            min={56}
            max={1344}
            step={4}
            label="image side"
          />
        }
      />
    </FigureFrame>
  )
}
