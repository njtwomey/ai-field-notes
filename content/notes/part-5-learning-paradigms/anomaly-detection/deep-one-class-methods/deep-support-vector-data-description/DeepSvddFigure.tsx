import { useCallback, useEffect, useMemo } from 'react'
import palette from '@design/palette.json'
import { cartesian, heatmap, lines, points } from 'omai-render/charts'
import type { Figure } from 'omai-render/figure'
import {
  FigureFrame,
  NumberField,
  Player,
  ResponsiveChart,
  useParams,
  usePlayback,
  useTokens,
  Choice,
  Select,
} from 'omai-render/react'
import { formatNumber } from 'omai-render/theme'
import { Generator, keyFromPath } from 'omai-engine/random'
import { mean } from 'omai-engine/stats'
import { item, linspace, toFlat } from 'omai-engine/tensor'
import {
  auc,
  embed,
  initNet,
  initialCentre,
  normalData,
  scoreGrid,
  scores,
  train,
  uniformAnomalies,
  type Shape,
} from '../_shared/deepOneClass'

/** Uniform and normal draws from one seeded omai Generator, in the shape the shared helpers take. */
const rand = (seed: number) => {
  const s = new Generator(keyFromPath(0, seed))
  return { uniform: () => item(s.uniform([])), normal: () => item(s.normal([])) }
}

const LIM = 4
const AXIS = toFlat(linspace(-LIM, LIM, 41))
const EPOCHS = 400
const EVERY = 20
const SIZES = [2, 16, 16, 2]
/** Player frames between snapshots; maps, embeddings and centre are interpolated in between. */
const PER = 10
const FRAMES = (EPOCHS / EVERY) * PER + 1
// Colour range of log₁₀ s(x). Fixed, so that a collapsing network visibly fades to a flat map.
const LOG_RANGE: [number, number] = [-5, 1]

type Variant = 'fixed' | 'bias' | 'centre'
const VARIANTS: { value: Variant; label: string }[] = [
  { value: 'fixed', label: 'no bias, fixed c' },
  { value: 'bias', label: 'bias terms' },
  { value: 'centre', label: 'learned c' },
]
const SHAPES: { value: Shape; label: string }[] = [
  { value: 'ring', label: 'ring' },
  { value: 'blobs', label: 'two blobs' },
]
type Kind = 'one-class' | 'soft-boundary'
const KINDS: { value: Kind; label: string }[] = [
  { value: 'one-class', label: 'one-class' },
  { value: 'soft-boundary', label: 'soft-boundary' },
]

const log10 = (v: number) => Math.log10(Math.max(v, 1e-12))

const CIRCLE = toFlat(linspace(0, 2 * Math.PI, 97))

/** Deep SVDD trained in the browser on 2-D data, with the two routes to hypersphere collapse. */
export function DeepSvddFigure() {
  const tk = useTokens()
  const { values: state, set } = useParams({
    shape: 'ring' as Shape,
    variant: 'fixed' as Variant,
    kind: 'one-class' as Kind,
    nu: 0.1,
  })

  const data = useMemo(() => {
    const r = rand(11)
    const x = normalData(state.shape, 150, r)
    const testNormal = normalData(state.shape, 100, r)
    const testAnomalies = uniformAnomalies(100, LIM, x, 0.5, r)
    return { x, testNormal, testAnomalies }
  }, [state.shape])

  const run = useMemo(() => {
    const net = initNet(SIZES, state.variant === 'bias', 7)
    const c = initialCentre(net, data.x)
    const snaps = train(net, data.x, c, {
      objective: state.kind === 'one-class' ? { kind: state.kind } : { kind: state.kind, nu: state.nu },
      learnCentre: state.variant === 'centre',
      epochs: EPOCHS,
      lr: 0.01,
      weightDecay: 0.03,
      every: EVERY,
    })
    // Fix the embedding panel's window from the initial embeddings, so shrinking is visible.
    const e0 = embed(net, data.x)
    const span = Math.max(...e0.map((e) => Math.max(Math.abs(e[0] - c[0]), Math.abs(e[1] - c[1])))) * 1.1
    return { snaps, span }
  }, [data, state.variant, state.kind, state.nu])

  // Every snapshot's maps and embeddings once per run; the player only blends neighbouring snapshots.
  const views = useMemo(
    () =>
      run.snaps.map((snap) => {
        const { net, c, R } = snap
        const z = scoreGrid(net, c, AXIS).map((row) => row.map(log10))
        const sn = scores(net, c, data.testNormal)
        const sa = scores(net, c, data.testAnomalies)
        const trainScores = scores(net, c, data.x)
        const eN = embed(net, data.x)
        const eA = embed(net, data.testAnomalies)
        return {
          z,
          eN,
          eA,
          auc: auc(sn, sa),
          meanN: mean(sn),
          meanA: mean(sa),
          outside: trainScores.filter((s) => s > R * R).length / trainScores.length,
        }
      }),
    [run, data],
  )

  const playback = usePlayback(FRAMES, { fps: 60 })
  const { pause, seek } = playback
  useEffect(() => {
    pause()
    seek(0)
  }, [run, pause, seek])
  const u = Math.min(playback.frame / PER, run.snaps.length - 1)
  const k = Math.floor(u)
  const w = u - k
  const k1 = Math.min(k + 1, run.snaps.length - 1)
  const nearest = Math.round(u)
  const snap = run.snaps[nearest]
  const mix = (a: number, b: number) => a + w * (b - a)
  const mixPoints = (a: number[][], b: number[][]) => a.map((p, i) => [mix(p[0], b[i][0]), mix(p[1], b[i][1])])
  const [va, vb] = [views[k], views[k1]]
  const view = {
    ...views[nearest],
    z: va.z.map((row, i) => row.map((v, j) => mix(v, vb.z[i][j]))),
    eN: mixPoints(va.eN, vb.eN),
    eA: mixPoints(va.eA, vb.eA),
  }
  const centre = [mix(run.snaps[k].c[0], run.snaps[k1].c[0]), mix(run.snaps[k].c[1], run.snaps[k1].c[1])]
  const radius = mix(run.snaps[k].R, run.snaps[k1].R)

  const c0 = run.snaps[0].c
  // Round the window to half units so the axis ends read cleanly.
  const half = Math.ceil((run.span + 0.25) * 2) / 2
  const [cx, cy] = [Math.round(c0[0] * 2) / 2, Math.round(c0[1] * 2) / 2]
  const xRange: [number, number] = [cx - half, cx + half]
  const yRange: [number, number] = [cy - half, cy + half]

  const surface = useMemo(
    () => heatmap(view.z, { x: AXIS, y: AXIS, ramp: palette.sequential, range: LOG_RANGE, label: 'log₁₀ s(x)' }),
    [view.z],
  )

  const buildInput = useCallback(
    (fig: Figure) =>
      cartesian(
        [
          surface,
          points([
            {
              name: 'normal training data',
              x: data.x.map((p) => p[0]),
              y: data.x.map((p) => p[1]),
              colour: tk.tab1,
            },
            {
              name: 'test anomalies',
              x: data.testAnomalies.map((p) => p[0]),
              y: data.testAnomalies.map((p) => p[1]),
              colour: tk.tab2,
            },
          ]),
        ],
        { figure: fig, x: { label: 'x₁', limits: [-LIM, LIM] }, y: { label: 'x₂', limits: [-LIM, LIM] } },
      ),
    [surface, data, tk],
  )

  const buildEmbedding = useCallback(
    (fig: Figure) => {
      const [c, R] = [centre, radius]
      return cartesian(
        [
          points([
            {
              name: 'normal training data',
              x: view.eN.map((e) => e[0]),
              y: view.eN.map((e) => e[1]),
              colour: tk.tab1,
            },
            { name: 'test anomalies', x: view.eA.map((e) => e[0]), y: view.eA.map((e) => e[1]), colour: tk.tab2 },
            { name: 'centre c', x: [c[0]], y: [c[1]], colour: tk.fg, symbol: 'diamond', size: 14 },
          ]),
          ...(state.kind === 'soft-boundary' && R > 0
            ? [
                lines([
                  {
                    name: 'sphere of radius R',
                    x: CIRCLE.map((a) => c[0] + R * Math.cos(a)),
                    y: CIRCLE.map((a) => c[1] + R * Math.sin(a)),
                    colour: tk.tab3,
                    dash: 'dashed',
                  },
                ]),
              ]
            : []),
        ],
        {
          figure: fig,
          aspect: 'equal',
          x: { label: 'φ₁(x)', limits: xRange },
          y: { label: 'φ₂(x)', limits: yRange },
        },
      )
    },
    [centre, radius, view, state.kind, xRange, yRange, tk],
  )

  return (
    <FigureFrame
      width="fill"
      height="auto"
      title="Deep SVDD in two dimensions, and hypersphere collapse"
      playback={playback}
      caption={`A ReLU network 2 → 16 → 16 → 2 (omai mlp, He initialisation) is trained full-batch by Adam, with weight decay 0.03, to pull the embeddings of 150 normal points towards a centre $c$ fixed at the mean of their initial embeddings. Left: the anomaly score $\\log_{10} \\lVert \\phi(x) - c \\rVert^2$ over input space on a fixed colour scale, with the training data (orange) and 100 held-out uniform anomalies (green). Right: the embeddings, with $c$ as an ink diamond. Play to watch training, snapshot by snapshot every ${EVERY} epochs. With bias terms, or with $c$ learned alongside the weights, the network drifts towards a constant map: every embedding moves onto the centre, the scores fall one to three orders of magnitude below those of the bias-free network with a fixed centre, and the map fades to one colour. On the ring with bias terms the test AUC falls as well, from 1.000 to about 0.88. The soft-boundary objective adds a radius $R$ (amber dashed circle), the $(1 - \\nu)$ quantile of the training distances.`}
      controls={
        <>
          <Choice label="data" value={state.shape} options={SHAPES} onChange={(v) => set({ shape: v })} />
          <Select label="network" value={state.variant} options={VARIANTS} onChange={(v) => set({ variant: v })} />
          <Choice label="objective" value={state.kind} options={KINDS} onChange={(v) => set({ kind: v })} />
          {state.kind === 'soft-boundary' && (
            <NumberField
              label="ν"
              value={state.nu}
              onChange={(v) => set({ nu: v })}
              min={0.02}
              max={0.5}
              step={0.01}
              format={(v) => v.toFixed(2)}
            />
          )}
          <div className="w-full">
            <Player
              controller={playback}
              stamp={(f) => `epoch ${Math.round(Math.min(f / PER, EPOCHS / EVERY)) * EVERY}`}
            />
          </div>
        </>
      }
      readouts={[
        { label: 'loss', value: formatNumber(snap.loss) },
        { label: 'mean score, normal / anomalies', value: `${formatNumber(view.meanN)} / ${formatNumber(view.meanA)}` },
        { label: 'test AUC', value: view.auc.toFixed(3) },
        ...(state.kind === 'soft-boundary'
          ? [{ label: 'R, training fraction outside', value: `${formatNumber(snap.R)}, ${view.outside.toFixed(2)}` }]
          : []),
      ]}
    >
      <div className="grid gap-4 md:grid-cols-2">
        <ResponsiveChart className="min-w-0" aspect={360 / 380} build={buildInput} />
        <ResponsiveChart className="min-w-0" aspect={360 / 380} build={buildEmbedding} />
      </div>
    </FigureFrame>
  )
}
