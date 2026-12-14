import { useCallback, useMemo } from 'react'
import { cartesian, lines } from 'omai-render/charts'
import type { Figure } from 'omai-render/figure'
import { DraggableLine, FigureFrame, NumberField, ResponsiveChart, useParams, useTokens } from 'omai-render/react'
import { formatNumber } from 'omai-render/theme'

const N_MAX = 60
const NS = Array.from({ length: N_MAX + 1 }, (_, n) => n)
const D = 16 // latent dimension
const TAU2 = 1 // prior variance of an item's latent coordinates (per dimension, scaled)

/**
 * Expected squared error of a new rating prediction for an item after n observed ratings, in a linear-Gaussian model:
 * r = w·v + ε with E[ww^T] = I/d, ε ~ N(0, σ²). A prior N(m, s²I) on v and n ratings from random users give posterior
 * variance 1/(1/s² + n/(dσ²)) per dimension, which is also the expected squared error of w·v̂ for a fresh user.
 */
const posterior = (prior: number, n: number, sigma2: number) => 1 / (1 / prior + n / (D * sigma2))

/** ID-only, content-only and hybrid item embeddings as ratings accumulate for a new item. */
export function WarmUp() {
  const t = useTokens()
  const { values, set } = useParams({ quality: 0.6, noise: 0.5, count: 5 })
  const { quality, noise, count: n } = values
  const s2 = (1 - quality) * TAU2
  const sigma2 = noise ** 2

  const curves = useMemo(
    () => ({
      id: NS.map((k) => Math.sqrt(posterior(TAU2, k, sigma2))),
      content: NS.map(() => Math.sqrt(s2)),
      hybrid: NS.map((k) => Math.sqrt(posterior(s2, k, sigma2))),
    }),
    [s2, sigma2],
  )

  const build = useCallback(
    (fig: Figure) =>
      cartesian(
        [
          lines([
            { name: 'ID embedding only (collaborative)', x: NS, y: curves.id, colour: t.tab0, width: 2 },
            { name: 'content features only', x: NS, y: curves.content, colour: t.tab1, width: 2 },
            { name: 'hybrid: content prior + ID updates', x: NS, y: curves.hybrid, colour: t.tab2, width: 2 },
          ]),
        ],
        {
          figure: fig,
          x: { label: 'ratings observed for the new item', limits: [0, N_MAX] },
          y: { label: 'expected prediction error (RMS)', limits: [0, 1.05] },
        },
      ),
    [curves, t],
  )

  return (
    <FigureFrame
      width="fill"
      height="auto"
      title="Warming up a new item"
      caption="An idealised linear-Gaussian model of a new item's latent vector. A collaborative ID embedding starts at the prior (it knows nothing) and improves as ratings arrive. A pure content embedding is available at once but never improves, because it does not use the item's ratings; its error is the part of the item's taste profile the features cannot explain. A hybrid starts from the content estimate and refines it with the ratings, so it is best at every count. Raise the feature quality to shrink the content error; drag the line labelled $n$, or use its slider, to set the number of ratings."
      controls={
        <>
          <NumberField
            label="variance explained by item features"
            value={quality}
            onChange={(v) => set({ quality: v })}
            min={0}
            max={0.95}
            step={0.05}
          />
          <NumberField
            label="rating noise $\sigma$"
            value={noise}
            onChange={(v) => set({ noise: v })}
            min={0.1}
            max={1.5}
            step={0.05}
          />
          <NumberField
            label="ratings observed for the item"
            value={n}
            onChange={(v) => set({ count: v })}
            min={0}
            max={N_MAX}
            step={1}
            integer
            format={(v) => String(v)}
          />
        </>
      }
      readouts={[
        { label: 'ID-only error', value: formatNumber(curves.id[n]) },
        { label: 'content-only error', value: formatNumber(curves.content[n]) },
        { label: 'hybrid error', value: formatNumber(curves.hybrid[n]) },
      ]}
    >
      <ResponsiveChart
        aspect={720 / 280}
        narrowAspect={1.4}
        build={build}
        overlay={
          <DraggableLine
            colour={t.tab3}
            axis="x"
            value={n}
            onChange={(x) => set({ count: Math.min(N_MAX, Math.max(0, Math.round(x))) })}
            min={0}
            max={N_MAX}
            step={1}
            label="$n$"
          />
        }
      />
    </FigureFrame>
  )
}
