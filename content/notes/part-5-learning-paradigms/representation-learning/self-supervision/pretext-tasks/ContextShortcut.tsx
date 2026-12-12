import palette from '@design/palette.json'
import { useCallback, useMemo } from 'react'
import { cartesian, heatmap, lines } from 'omai-render/charts'
import type { Figure } from 'omai-render/figure'
import { DraggableLine, FigureFrame, NumberField, ResponsiveChart, useParams, useTokens } from 'omai-render/react'
import { formatNumber } from 'omai-render/theme'
import { layout, shortcutStudy, TEXTURE } from '../_shared/context-shortcut'

const MAX_GAP = 24
const TRIALS = 600
const CENTRES = Array.from({ length: TEXTURE }, (_, i) => i + 0.5)

/** The outline of a patch with top-left pixel (x, row) and side p, in chart coordinates (y up, row 0 at the top). */
function outline(x: number, row: number, p: number): { x: number[]; y: number[] } {
  const top = TEXTURE - row
  const bottom = top - p
  return { x: [x, x + p, x + p, x, x], y: [bottom, bottom, top, top, bottom] }
}

/**
 * Context prediction on a smooth texture with no objects: how often a rule that compares only the facing borders of
 * two patches names the neighbour's position, against the gap between the patches.
 */
export function ContextShortcut() {
  const t = useTokens()
  const { values, set } = useParams({ sigma: 3, patch: 12, jitter: 0, gap: 0, seed: 1 })
  const { sigma, patch, jitter, gap, seed } = values
  const study = useMemo(
    () => shortcutStudy({ sigma, patch, jitter, maxGap: MAX_GAP, trials: TRIALS, seed }),
    [sigma, patch, jitter, seed],
  )
  const g = Math.min(MAX_GAP, Math.max(0, Math.round(gap)))
  const picture = useMemo(() => study.texture.slice().reverse(), [study])
  const patches = useMemo(() => layout(patch, g, jitter, seed), [patch, g, jitter, seed])
  const correlation = useMemo(
    () => study.gaps.map((d) => Math.exp(-((d + 1) ** 2) / (4 * sigma * sigma))),
    [study, sigma],
  )

  const buildTexture = useCallback(
    (fig: Figure) =>
      cartesian(
        [
          heatmap(picture, {
            x: CENTRES,
            y: CENTRES,
            ramp: palette.sequential,
            smooth: 'cells',
            colourBar: false,
            label: 'texture',
          }),
          lines(
            patches.map((q, i) => ({
              name: i === 0 ? 'centre patch' : 'neighbour',
              ...outline(q.x, q.y, patch),
              colour: i === 0 ? t.fg : t.tab0,
              width: 2,
            })),
          ),
        ],
        {
          figure: fig,
          aspect: 'equal',
          legend: false,
          title: `patches ${g} px apart`,
          x: { limits: [0, TEXTURE], show: false, splitLine: false },
          y: { limits: [0, TEXTURE], show: false, splitLine: false },
        },
      ),
    [picture, patches, patch, g, t],
  )

  const buildAccuracy = useCallback(
    (fig: Figure) =>
      cartesian(
        [
          lines([
            {
              name: jitter > 0 ? `border rule, jitter ${jitter} px` : 'border rule',
              x: study.gaps,
              y: study.accuracy,
              colour: t.tab0,
              width: 2,
            },
            ...(jitter > 0
              ? [
                  {
                    name: 'border rule, no jitter',
                    x: study.gaps,
                    y: study.unjittered,
                    colour: t.tab0,
                    width: 1,
                    dash: 'dashed' as const,
                  },
                ]
              : []),
            { name: 'correlation of facing pixels', x: study.gaps, y: correlation, colour: t.tab2, width: 1.5 },
            { name: 'chance, 1/4', x: [0, MAX_GAP], y: [0.25, 0.25], colour: t.muted, dash: 'dotted', width: 1 },
          ]),
        ],
        {
          figure: fig,
          title: 'the shortcut against the gap',
          x: { label: 'gap between patches (pixels)', limits: [0, MAX_GAP] },
          y: { label: 'accuracy or correlation', limits: [0, 1] },
        },
      ),
    [study, correlation, jitter, t],
  )

  return (
    <FigureFrame
      width="fill"
      height="auto"
      title="Context prediction is solvable from the borders alone"
      caption={`The texture is white noise smoothed by a Gaussian filter of width σ pixels, so it contains no objects and nothing to learn but how fast neighbouring pixels decorrelate. A trial cuts a centre patch and one of its four side neighbours and asks where the neighbour sits. The rule never looks inside the patches: for each candidate position it compares the facing border rows or columns of the two patches and picks the closest match. Left: the centre patch (ink outline) and its four neighbours (coloured outlines) at the chosen gap and jitter. Right: the rule's accuracy over ${TRIALS} trials per gap, the dashed line without jitter, against the correlation exp(−(gap + 1)²/4σ²) of two pixels that face each other across the gap. Drag the vertical line on the right to change the gap. With no gap the rule is almost always right; it falls to chance, 1/4, once the gap is a few σ wide. Jitter weakens the rule at small gaps because the facing borders no longer line up.`}
      controls={
        <>
          <NumberField
            label="texture scale σ (pixels)"
            value={sigma}
            onChange={(v) => set({ sigma: v })}
            min={0.5}
            max={8}
            ladder={[1, 2, 3, 4, 6]}
            slider={false}
          />
          <NumberField
            label="patch side (pixels)"
            value={patch}
            onChange={(v) => set({ patch: v })}
            min={4}
            max={24}
            integer
            ladder={[8, 12, 16]}
            slider={false}
          />
          <NumberField
            label="jitter (pixels)"
            value={jitter}
            onChange={(v) => set({ jitter: v })}
            min={0}
            max={8}
            integer
            ladder={[0, 2, 4, 7]}
            slider={false}
          />
          <NumberField
            label="seed"
            value={seed}
            onChange={(v) => set({ seed: v })}
            min={1}
            max={999}
            integer
            ladder={[1, 2, 3]}
            slider={false}
          />
        </>
      }
      readouts={[
        { label: 'gap', value: `${g} px` },
        { label: 'accuracy of the border rule', value: formatNumber(study.accuracy[g] ?? 0) },
        { label: 'correlation of facing pixels', value: formatNumber(correlation[g] ?? 0) },
      ]}
    >
      <div className="grid gap-3 md:grid-cols-2">
        <ResponsiveChart className="min-w-0" square build={buildTexture} />
        <ResponsiveChart
          className="min-w-0"
          aspect={1}
          build={buildAccuracy}
          overlay={
            <DraggableLine
              axis="x"
              value={g}
              min={0}
              max={MAX_GAP}
              step={1}
              label="gap between patches"
              colour={t.fg}
              onChange={(v) => set({ gap: Math.round(v) })}
            />
          }
        />
      </div>
    </FigureFrame>
  )
}
