import { useCallback, useMemo, useState } from 'react'
import { pearson as pearsonTest, spearman as spearmanTest } from 'omai-engine/stats'
import { cartesian, lines, points, vectorField } from 'omai-render/charts'
import { type Figure, niceRange } from 'omai-render/figure'
import { DraggablePoints, FigureFrame, NumberField, ResponsiveChart, useParams, useTokens } from 'omai-render/react'
import { formatNumber } from 'omai-render/theme'
import { Generator, keyFromPath } from 'omai-engine/random'
import { item as tensorItem } from 'omai-engine/tensor'

const RANGE: [number, number] = [-3.5, 3.5]
const UNIT: [number, number] = [0, 1]
const SYMBOLS = ['circle', 'rect', 'triangle', 'diamond']

type Vec2 = [number, number]
// The swept "models": every combination of a rotation and a noise level between the two languages' embeddings.
const SWEEP_ANGLES = [0, 5, 10, 15, 20, 30, 45, 60, 90]
const SWEEP_NOISE = [0, 0.15, 0.3, 0.6]

type World = {
  /** Latent meanings of the source-language items and of the (different) target-language items. */
  zS: Vec2[]
  zT: Vec2[]
  /** Standard-normal draws, scaled by the noise sliders, so that every setting reuses the same randomness. */
  eTarget: Vec2[]
  eTranslation: Vec2[]
  eImageS: Vec2[]
  eImageT: Vec2[]
}

type Embedded = {
  textS: Vec2[]
  textT: Vec2[]
  /** Language-B translations of the source texts: the parallel data that backretrieval does not need. */
  translation: Vec2[]
  imageS: Vec2[]
  imageT: Vec2[]
}

const d2 = (u: Vec2, v: Vec2) => (u[0] - v[0]) ** 2 + (u[1] - v[1]) ** 2

function makeWorld(n: number, seed: number): World {
  const r = new Generator(keyFromPath(0, seed))
  const draw = (): Vec2[] => Array.from({ length: n }, () => [tensorItem(r.normal([])), tensorItem(r.normal([]))])
  return { zS: draw(), zT: draw(), eTarget: draw(), eTranslation: draw(), eImageS: draw(), eImageT: draw() }
}

function embed(w: World, angleDeg: number, textNoise: number, imageNoise: number): Embedded {
  const t = (angleDeg * Math.PI) / 180
  const [c, s] = [Math.cos(t), Math.sin(t)]
  const lang = (z: Vec2, e: Vec2): Vec2 => [
    c * z[0] - s * z[1] + textNoise * e[0],
    s * z[0] + c * z[1] + textNoise * e[1],
  ]
  const view = (z: Vec2, e: Vec2): Vec2 => [z[0] + imageNoise * e[0], z[1] + imageNoise * e[1]]
  return {
    textS: w.zS,
    textT: w.zT.map((z, j) => lang(z, w.eTarget[j])),
    translation: w.zS.map((z, i) => lang(z, w.eTranslation[i])),
    imageS: w.zS.map((z, i) => view(z, w.eImageS[i])),
    imageT: w.zT.map((z, j) => view(z, w.eImageT[j])),
  }
}

/** Rank (1 = most similar) of `pool[target]` among `pool` by closeness to `from`. */
function rankOf(from: Vec2, pool: Vec2[], target: number): number {
  const d = d2(from, pool[target])
  let rank = 1
  for (const p of pool) if (d2(from, p) < d) rank++
  return rank
}

function nearest(from: Vec2, pool: Vec2[]): number {
  let best = 0
  for (let j = 1; j < pool.length; j++) if (d2(from, pool[j]) < d2(from, pool[best])) best = j
  return best
}

/** Ground-truth Recall@K with the true translations, and Backretrieval@K through the images. */
function metrics(e: Embedded, k: number) {
  let xlr = 0
  let bkr = 0
  e.textS.forEach((q, i) => {
    if (rankOf(q, e.translation, i) <= k) xlr++
    if (rankOf(e.imageT[nearest(q, e.textT)], e.imageS, i) <= k) bkr++
  })
  const n = e.textS.length
  return { xlr: xlr / n, bkr: bkr / n }
}

/** Pearson's and Spearman's (average ranks for ties) coefficients from omai-engine; NaN for a constant input. */
const pearson = (x: number[], y: number[]) => pearsonTest(x, y).statistic
const spearman = (x: number[], y: number[]) => spearmanTest(x, y).statistic

/**
 * A toy world of image–text pairs in two languages. Each item has a latent meaning in the plane. Source texts sit at
 * their meanings; target-language texts are the meanings rotated and perturbed (the misalignment of the embedding model
 * under evaluation); images are the meanings perturbed by image-feature noise. The source and target collections
 * describe different items, as in a non-parallel corpus.
 */
export function BackretrievalToy() {
  const tk = useTokens()
  const { values: state, set } = useParams({ angle: 10, textNoise: 0.2, imageNoise: 0.3, n: 120, k: 5, seed: 1 })
  const [query, setQuery] = useState(0)

  const world = useMemo(() => makeWorld(state.n, state.seed), [state.n, state.seed])
  const e = useMemo(
    () => embed(world, state.angle, state.textNoise, state.imageNoise),
    [world, state.angle, state.textNoise, state.imageNoise],
  )
  const current = useMemo(() => metrics(e, state.k), [e, state.k])

  // The sweep does not depend on the misalignment sliders, so dragging them only moves the marked point.
  const sweep = useMemo(() => {
    const points = SWEEP_NOISE.flatMap((noise, g) =>
      SWEEP_ANGLES.map((a) => ({ ...metrics(embed(world, a, noise, state.imageNoise), state.k), g })),
    )
    const x = points.map((p) => p.xlr)
    const y = points.map((p) => p.bkr)
    return { points, pearson: pearson(x, y), spearman: spearman(x, y) }
  }, [world, state.imageNoise, state.k])

  const q = Math.min(query, state.n - 1)
  const path = useMemo(() => {
    const retrieved = nearest(e.textS[q], e.textT)
    const from = e.imageT[retrieved]
    const byImage = e.imageS.map((p, i) => [d2(from, p), i] as const).sort((a, b) => a[0] - b[0])
    const topK = byImage.slice(0, state.k).map(([, i]) => i)
    return { retrieved, from, topK, rank: rankOf(from, e.imageS, q) }
  }, [e, q, state.k])

  const buildText = useCallback(
    (fig: Figure) => {
      const to = e.textT[path.retrieved]
      return cartesian(
        [
          points([
            {
              name: 'source texts (language A)',
              x: e.textS.map((p) => p[0]),
              y: e.textS.map((p) => p[1]),
              colour: tk.tab0,
            },
            {
              name: 'target texts (language B)',
              x: e.textT.map((p) => p[0]),
              y: e.textT.map((p) => p[1]),
              colour: tk.tab1,
            },
            {
              name: 'true translation of the query (unused)',
              x: [e.translation[q][0]],
              y: [e.translation[q][1]],
              colour: tk.tab2,
            },
            { name: 'query', x: [e.textS[q][0]], y: [e.textS[q][1]], colour: tk.fg, symbol: 'diamond', size: 16 },
          ]),
          vectorField([{ from: e.textS[q], to, magnitude: 1 }], { colour: tk.fg, head: 8, width: 1.5 }),
        ],
        { figure: fig, aspect: 'equal', x: { limits: RANGE }, y: { limits: RANGE } },
      )
    },
    [e, q, path, tk],
  )

  const buildImage = useCallback(
    (fig: Figure) =>
      cartesian(
        [
          lines([
            {
              x: path.topK.flatMap((i) => [path.from[0], e.imageS[i][0], NaN]),
              y: path.topK.flatMap((i) => [path.from[1], e.imageS[i][1], NaN]),
              colour: tk.muted,
              width: 1,
              opacity: 0.7,
            },
          ]),
          points([
            { name: 'source images', x: e.imageS.map((p) => p[0]), y: e.imageS.map((p) => p[1]), colour: tk.tab0 },
            { name: 'target images', x: e.imageT.map((p) => p[0]), y: e.imageT.map((p) => p[1]), colour: tk.tab1 },
            {
              name: "query's image",
              x: [e.imageS[q][0]],
              y: [e.imageS[q][1]],
              colour: tk.fg,
              symbol: 'diamond',
              size: 16,
            },
          ]),
          vectorField([{ from: path.from, to: e.imageS[q], magnitude: 1 }], { colour: tk.fg, head: 8, width: 1.5 }),
        ],
        { figure: fig, aspect: 'equal', x: { limits: RANGE }, y: { limits: RANGE } },
      ),
    [e, q, path, tk],
  )

  const buildSweep = useCallback(
    (fig: Figure) => {
      const chance = state.k / state.n
      const top = niceRange([0, Math.max(chance, current.bkr, ...sweep.points.map((p) => p.bkr)) * 1.04])[1]
      return cartesian(
        [
          lines([
            {
              name: 'random embedding: $K/N$',
              x: [0, 1],
              y: [chance, chance],
              colour: tk.muted,
              width: 1,
              opacity: 0.7,
              dash: 'dashed',
            },
          ]),
          points([
            ...SWEEP_NOISE.map((noise, g) => {
              const group = sweep.points.filter((p) => p.g === g)
              return {
                name: `noise ${noise}`,
                x: group.map((p) => p.xlr),
                y: group.map((p) => p.bkr),
                colour: tk.tab0,
                symbol: SYMBOLS[g],
              }
            }),
            { name: 'current setting', x: [current.xlr], y: [current.bkr], colour: tk.fg, symbol: 'diamond', size: 16 },
          ]),
        ],
        {
          figure: fig,
          x: { label: 'ground truth Recall@K (true translations)', limits: UNIT },
          y: { label: 'Backretrieval@K', limits: [0, top] },
        },
      )
    },
    [sweep, current, state.k, state.n, tk],
  )
  return (
    <FigureFrame
      width="fill"
      height="auto"
      title="Backretrieval in a toy world of captioned images"
      caption="Each item has a latent meaning in the plane. Source texts (language A) sit at their meanings. Target texts (language B) describe different items, and the embedding model under test rotates and perturbs them. Images are the meanings plus image-feature noise; similarity is negative squared distance. Drag the query (or press anywhere in the left panel) to pick the nearest source text. Left: the arrow goes from the query to its nearest target text. Right: from that text's image, thin lines reach the $K$ most similar source images, and the arrow reaches the query's own image; the query scores a hit when its image is among those $K$. Bottom: each point is one model from a grid of rotations and noise levels, with the current setting in ink. Backretrieval never sees the true translation, yet it ranks the models almost as the ground truth does."
      controls={
        <>
          <NumberField
            label="rotation between languages (°)"
            value={state.angle}
            onChange={(v) => set({ angle: v })}
            min={0}
            max={90}
            step={1}
          />
          <NumberField
            label="cross-lingual noise"
            value={state.textNoise}
            onChange={(v) => set({ textNoise: v })}
            min={0}
            max={1}
            step={0.05}
          />
          <NumberField
            label="image-feature noise"
            value={state.imageNoise}
            onChange={(v) => set({ imageNoise: v })}
            min={0}
            max={1.2}
            step={0.05}
          />
          <NumberField
            label="items per language $N$"
            value={state.n}
            onChange={(v) => set({ n: v })}
            min={20}
            max={200}
            step={10}
            integer
          />
          <NumberField
            label="cut-off $K$"
            value={state.k}
            onChange={(v) => set({ k: v })}
            min={1}
            max={20}
            step={1}
            integer
          />
          <NumberField
            label="seed"
            value={state.seed}
            onChange={(v) => set({ seed: v })}
            min={1}
            max={30}
            step={1}
            integer
          />
        </>
      }
      readouts={[
        { label: 'ground truth Recall@K', value: formatNumber(current.xlr) },
        { label: 'Backretrieval@K', value: formatNumber(current.bkr) },
        { label: 'random K / N', value: formatNumber(state.k / state.n) },
        { label: 'query image rank', value: path.rank },
        { label: 'Pearson over models', value: formatNumber(sweep.pearson) },
        { label: 'Spearman over models', value: formatNumber(sweep.spearman) },
      ]}
    >
      <div className="flex flex-col gap-4">
        <div className="grid gap-4 md:grid-cols-2">
          <div
            className="min-w-0"
            role="group"
            aria-label="Source and target text embeddings with the query and its retrieved target text"
          >
            <div className="text-xs text-muted-foreground">Text embeddings f (steps 1–2)</div>
            <ResponsiveChart
              aspect={1}
              build={buildText}
              overlay={
                <DraggablePoints
                  points={[e.textS[q]]}
                  labels={['query']}
                  colour={tk.tab3}
                  place
                  onChange={(pts) => {
                    const p = pts[0]
                    if (p) setQuery(nearest([p[0], p[1]], e.textS))
                  }}
                />
              }
            />
          </div>
          <div
            className="min-w-0"
            role="group"
            aria-label="Image features, the K source images nearest the retrieved image, and the query's image"
          >
            <div className="text-xs text-muted-foreground">Image features g (steps 3–4)</div>
            <ResponsiveChart aspect={1} build={buildImage} />
          </div>
        </div>
        <div role="group" aria-label="Backretrieval against ground-truth recall for a grid of models">
          <ResponsiveChart aspect={720 / 300} narrowAspect={1.2} build={buildSweep} />
        </div>
      </div>
    </FigureFrame>
  )
}
