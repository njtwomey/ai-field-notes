import { useCallback, useMemo } from 'react'
import { cartesian, heatmap, lines } from 'omai-render/charts'
import type { Figure } from 'omai-render/figure'
import { FigureFrame, NumberField, ResponsiveChart, useParams, useTokens, Choice } from 'omai-render/react'
import palette from '@design/palette.json'
import { generate, withCutmix, withMixup } from 'omai-engine/data'
import { digitGlyphs } from 'omai-engine/datasets'
import { keyFromPath } from 'omai-engine/random'
import { toFlat, type Value } from 'omai-engine/tensor'

type Rule = 'mixup' | 'cutmix'
const flat = (v: unknown): number[] => (v ? Array.from(toFlat(v as Value), Number) : [])
const COUNT = 6
const SIZE = 16

type Panel = { image: number[][]; lambda: number; own: number; other: number; box?: [number, number, number, number] }

/** One mixed glyph: the image (rows flipped so row 0 is drawn at the top) and, for CutMix, the pasted box. */
function GlyphPanel({ panel, rule }: { panel: Panel; rule: Rule }) {
  const t = useTokens()
  const build = useCallback(
    (fig: Figure) => {
      const [x0, y0, x1, y1] = panel.box ?? [0, 0, 0, 0]
      // Image row r is drawn at height SIZE − 1 − r; the box spans rows y0 … y1 − 1 and columns x0 … x1 − 1.
      const top = SIZE - 0.5 - y0
      const bottom = SIZE - 0.5 - y1
      const left = x0 - 0.5
      const right = x1 - 0.5
      return cartesian(
        [
          heatmap([...panel.image].reverse(), {
            x: Array.from({ length: SIZE }, (_, j) => j),
            y: Array.from({ length: SIZE }, (_, i) => i),
            ramp: palette.sequential,
            range: [0, 1],
            colourBar: false,
          }),
          ...(rule === 'cutmix' && x1 > x0 && y1 > y0
            ? [
                lines([
                  {
                    name: 'pasted box',
                    x: [left, right, right, left, left],
                    y: [top, top, bottom, bottom, top],
                    colour: t.tab1,
                    width: 2,
                  },
                ]),
              ]
            : []),
        ],
        {
          figure: fig,
          aspect: 'equal',
          x: { limits: [-0.5, SIZE - 0.5], show: false },
          y: { limits: [-0.5, SIZE - 0.5], show: false },
        },
      )
    },
    [panel, rule, t],
  )
  return (
    <div className="min-w-0">
      <ResponsiveChart square build={build} />
      <p className="text-center text-xs text-muted-foreground">
        {panel.lambda.toFixed(2)} × &lsquo;{panel.own}&rsquo; + {(1 - panel.lambda).toFixed(2)} × &lsquo;{panel.other}
        &rsquo;
      </p>
    </div>
  )
}

/** Mixup and CutMix on bitmap digits, with the mixed targets. */
export function MixedGlyphs() {
  const { values, set } = useParams({ rule: 'cutmix' as Rule, alpha: 1, seed: 1 })
  const { rule, alpha, seed } = values

  const panels = useMemo<Panel[]>(() => {
    const glyphs = generate(digitGlyphs, { knobs: { n: COUNT }, key: keyFromPath(0, 4300, seed) })
    const mix = rule === 'cutmix' ? withCutmix : withMixup
    const mixed = mix(glyphs, { alpha, key: keyFromPath(0, 4300, seed, 1) })
    const pixels = toFlat(mixed.data.images)
    const latents = mixed.truth.latents ?? {}
    const lambda = flat(latents['lambda'])
    const partner = flat(latents['partner'])
    const boxes = flat(latents['cutBoxes'])
    const labels = flat(glyphs.data.labels)
    return Array.from({ length: COUNT }, (_, i) => {
      const image = Array.from({ length: SIZE }, (_, r) =>
        Array.from({ length: SIZE }, (_, c) => Number(pixels[i * SIZE * SIZE + r * SIZE + c])),
      )
      const p = Number(partner[i] ?? i)
      return {
        image,
        lambda: Number(lambda[i] ?? 1),
        own: Number(labels[i]),
        other: Number(labels[p]),
        ...(rule === 'cutmix'
          ? {
              box: [0, 1, 2, 3].map((k) => Number(boxes[i * 4 + k] ?? 0)) as [number, number, number, number],
            }
          : {}),
      }
    })
  }, [rule, alpha, seed])

  return (
    <FigureFrame
      width="fill"
      height="auto"
      title="Mixup and CutMix on bitmap digits"
      caption="Six $16 \times 16$ digits, each mixed with a partner drawn by a random permutation of the batch, using the engine's image mixers. Below each panel is its training target: weight $\lambda$ on the digit's own label and $1 - \lambda$ on the partner's. Mixup averages every pixel with weight $\lambda \sim \mathrm{Beta}(\alpha, \alpha)$. CutMix pastes a box of the partner (orange outline) whose sides are $\sqrt{1 - \lambda}$ times the image's and whose centre is uniform, then resets $\lambda$ to the share of pixels the image keeps, so a box clipped at the border gives a larger $\lambda$. A digit paired with itself keeps its own label."
      controls={
        <>
          <Choice
            label="mixing"
            value={rule}
            options={[
              { value: 'mixup', label: 'mixup' },
              { value: 'cutmix', label: 'CutMix' },
            ]}
            onChange={(v) => set({ rule: v as Rule })}
          />
          <NumberField
            label="$\alpha$"
            value={alpha}
            onChange={(v) => set({ alpha: v })}
            min={0.05}
            max={10}
            log
            ladder={[0.2, 0.4, 1, 2]}
          />
          <NumberField label="seed" value={seed} onChange={(v) => set({ seed: v })} min={0} max={999} integer />
        </>
      }
    >
      <div className="grid grid-cols-3 gap-3 md:grid-cols-6">
        {panels.map((panel, i) => (
          <GlyphPanel key={i} panel={panel} rule={rule} />
        ))}
      </div>
    </FigureFrame>
  )
}
