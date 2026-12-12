/**
 * "Two-view geometry and RANSAC": synthetic correspondences between two cameras (a small simulator here, its true
 * homography or fundamental matrix fitted by omai-engine on the noise-free matches) with a chosen share of outliers;
 * omai-engine's `ransacAlgorithm` fits a homography (plane scene) or a fundamental matrix (scene in depth) from minimal
 * samples, and the player walks through the samples it draws.
 */
import { useCallback, useEffect, useMemo } from 'react'
import { applyHomography, fundamentalMatrix, homography } from 'omai-engine/numerics/geometry'
import { keyFromPath, normal, permutation, uniform } from 'omai-engine/random'
import { ransacAlgorithm, type RansacModel } from 'omai-engine/stats'
import { toArray, toFlat } from 'omai-engine/tensor'
import { iterate } from 'omai-engine/trace'
import { computeCorrespondEpilines, sampsonDistance } from 'omai-engine/vision'
import { cartesian, lines, points } from 'omai-render/charts'
import type { Figure } from 'omai-render/figure'
import {
  ControlPanel,
  DraggablePoints,
  FigureFrame,
  inBox,
  NumberField,
  Player,
  ResponsiveChart,
  Select,
  useParams,
  usePlayback,
  useTokens,
} from 'omai-render/react'
import { formatNumber } from 'omai-render/theme'
import { useHeldRange } from '@lab/kit/plot/data'

const fmt = (v: number) => formatNumber(v)
const MAX_SAMPLES = 400

type Matrix = number[][]
type Model = 'homography' | 'fundamental'
const MODELS: { value: Model; label: string }[] = [
  { value: 'homography', label: 'plane: homography (4-point samples)' },
  { value: 'fundamental', label: 'depth: fundamental matrix (8-point samples)' },
]

// ── The scene ───────────────────────────────────────────────────────────────────────────────────────────────────────

/** A synthetic two-view scene: correspondences between two pinhole cameras, some replaced by outliers. */
type TwoViewScene = {
  x1: [number, number][]
  x2: [number, number][]
  /** 1 for an injected outlier, 0 for a true correspondence. */
  outlier: number[]
  /** The true homography (plane scene) or fundamental matrix (scene in depth), fitted to the noise-free matches. */
  H: Matrix | null
  F: Matrix | null
  size: number
}

const SIZE = 400
const FOCAL = 400

/** Rotation about x by a, then about y by b (radians). */
function rotation(a: number, b: number): Matrix {
  const [ca, sa, cb, sb] = [Math.cos(a), Math.sin(a), Math.cos(b), Math.sin(b)]
  return [
    [cb, sa * sb, ca * sb],
    [0, ca, -sa],
    [-sb, sa * cb, ca * cb],
  ]
}

/** Camera 2 sees the world rotated by R2 and shifted by T2; both have focal length FOCAL and centre SIZE / 2. */
const R2 = rotation(0.05, -0.14)
const T2 = [-1, 0.1, 0.2]

function project(p: readonly number[], second: boolean): [number, number] {
  const q = second ? [0, 1, 2].map((i) => (R2[i] ?? []).reduce((s, r, j) => s + r * (p[j] ?? 0), 0) + (T2[i] ?? 0)) : p
  const z = q[2] ?? 1
  return [(FOCAL * (q[0] ?? 0)) / z + SIZE / 2, (FOCAL * (q[1] ?? 0)) / z + SIZE / 2]
}

const inside = (p: readonly [number, number]) => p[0] >= 0 && p[0] <= SIZE && p[1] >= 0 && p[1] <= SIZE

function twoViewScene(
  seed: number,
  options: { kind: 'plane' | 'depth'; outlierFraction: number; noise: number; count: number },
): TwoViewScene {
  const { kind, outlierFraction, noise, count } = options
  const n = 4 * count
  const u = toFlat(uniform(keyFromPath(seed, 'two-view', 'points'), [n, 3]))
  const clean1: [number, number][] = []
  const clean2: [number, number][] = []
  for (let i = 0; i < n && clean1.length < count; i++) {
    const X = 5 * ((u[3 * i] ?? 0) - 0.5)
    const Y = 5 * ((u[3 * i + 1] ?? 0) - 0.5)
    // A tilted plane in front of camera 1, or depths spread from 4 to 8.
    const Z = kind === 'plane' ? 5 + 0.3 * X - 0.2 * Y : 4 + 4 * (u[3 * i + 2] ?? 0)
    const a = project([X, Y, Z], false)
    const b = project([X, Y, Z], true)
    if (!inside(a) || !inside(b)) continue
    clean1.push(a)
    clean2.push(b)
  }
  const m = clean1.length
  const H = kind === 'plane' ? (toArray(homography(clean1, clean2)) as Matrix) : null
  const F = kind === 'depth' ? (toArray(fundamentalMatrix(clean1, clean2)) as Matrix) : null
  const e = toFlat(normal(keyFromPath(seed, 'two-view', 'noise'), [m, 4]))
  const order = toFlat(permutation(keyFromPath(seed, 'two-view', 'outliers'), m))
  const outlier = new Array<number>(m).fill(0)
  for (let k = 0; k < Math.floor(outlierFraction * m); k++) outlier[order[k] ?? 0] = 1
  const w = toFlat(uniform(keyFromPath(seed, 'two-view', 'wrong'), [m, 2]))
  const x1 = clean1.map((p, i): [number, number] => [
    p[0] + noise * (e[4 * i] ?? 0),
    p[1] + noise * (e[4 * i + 1] ?? 0),
  ])
  const x2 = clean2.map((p, i): [number, number] =>
    outlier[i] === 1
      ? [SIZE * (w[2 * i] ?? 0), SIZE * (w[2 * i + 1] ?? 0)]
      : [p[0] + noise * (e[4 * i + 2] ?? 0), p[1] + noise * (e[4 * i + 3] ?? 0)],
  )
  return { x1, x2, outlier, H, F, size: SIZE }
}

/** Fit a homography or fundamental matrix to the correspondences idx (null for a degenerate sample). */
function fitModel(isH: boolean, scene: TwoViewScene, idx: readonly number[]): Matrix | null {
  const a = idx.map((k) => scene.x1[k] ?? [0, 0])
  const b = idx.map((k) => scene.x2[k] ?? [0, 0])
  try {
    if (idx.length < (isH ? 4 : 8)) return null
    const M = toArray(isH ? homography(a, b) : fundamentalMatrix(a, b)) as Matrix
    return M.every((r) => r.every(Number.isFinite)) ? M : null
  } catch {
    return null
  }
}

/** The residual of correspondence k: the transfer error |H x₁ − x₂| (px), or the square root of the Sampson distance. */
function residual(isH: boolean, scene: TwoViewScene, M: Matrix | null, k: number): number {
  const a = scene.x1[k] ?? [0, 0]
  const b = scene.x2[k] ?? [0, 0]
  if (M === null) return Infinity
  if (!isH) return Math.sqrt(sampsonDistance(a, b, M))
  const q = toFlat(applyHomography(M, [a]))
  return Math.hypot((q[0] ?? NaN) - b[0], (q[1] ?? NaN) - b[1])
}

/** One RANSAC sample: the minimal sample drawn, its candidate's inlier count, and the best consensus so far. */
type Sample = { sample: number[]; candidate: number; inliers: boolean[]; best: number; required: number; done: boolean }

/** The part of the line ax + by + c = 0 inside [0, size]², in plot coordinates (x, −y). */
function clipLine([a = 0, b = 0, c = 0]: readonly number[], size: number) {
  const pts: [number, number][] = []
  if (Math.abs(b) > Math.abs(a)) for (const x of [0, size]) pts.push([x, -(a * x + c) / b])
  else for (const y of [0, size]) pts.push([-(b * y + c) / a, y])
  return { x: pts.map((p) => p[0]), y: pts.map((p) => -p[1]) }
}

export function TwoViewRansacSpecimen() {
  const tk = useTokens()
  const { values, set } = useParams({
    model: 'homography' as Model,
    outliers: 0.4,
    noise: 0.5,
    seed: 0,
    threshold: 3,
    confidence: 0.99,
    px: 120,
    py: 150,
  })
  const { model, outliers, noise, seed, threshold, confidence } = values
  const isH = model === 'homography'
  const scene = useMemo(
    () =>
      twoViewScene(seed, { kind: isH ? 'plane' : 'depth', outlierFraction: outliers, noise, count: isH ? 80 : 120 }),
    [isH, outliers, noise, seed],
  )
  // RANSAC on the correspondence indices. The algorithm keeps only the best model; its fit is called once per step
  // with the minimal sample, so the sample and the candidate are logged there.
  const run = useMemo(() => {
    const drawn: { sample: number[]; model: Matrix | null }[] = []
    const ransacModel: RansacModel<number, Matrix | null> = {
      fit: (idx) => {
        const M = fitModel(isH, scene, idx)
        drawn.push({ sample: [...idx], model: M })
        return M
      },
      residual: (M, k) => residual(isH, scene, M, k),
    }
    const algorithm = ransacAlgorithm(
      scene.x1.map((_, k) => k),
      ransacModel,
      { minSamples: isH ? 4 : 8, residualThreshold: threshold, maxTrials: MAX_SAMPLES, stopProbability: confidence },
    )
    const out: Sample[] = []
    for (const { t, state } of iterate(algorithm, {
      maxSteps: MAX_SAMPLES,
      key: keyFromPath(seed, 'two-view-ransac'),
    })) {
      if (t === 0) continue
      const d = drawn[t - 1]
      const best = new Set(state.bestInliers)
      out.push({
        sample: d?.sample ?? [],
        candidate: scene.x1.filter((_, k) => residual(isH, scene, d?.model ?? null, k) <= threshold).length,
        inliers: scene.x1.map((_, k) => best.has(k)),
        best: state.bestInliers.length,
        required: state.required,
        done: state.trials >= Math.min(MAX_SAMPLES, state.required),
      })
    }
    return out
  }, [scene, isH, threshold, confidence, seed])
  const playback = usePlayback(Math.max(1, run.length), { fps: 60 })
  const { seek } = playback
  useEffect(() => seek(0), [run, seek])
  const i = Math.min(playback.frame, run.length - 1)
  const s = run[i]
  const truthIn = scene.outlier.map((o) => 1 - o)
  // Refit on the consensus set at this step, as RANSAC's final refit would.
  const refit = useMemo(
    () =>
      s
        ? fitModel(
            isH,
            scene,
            s.inliers.flatMap((v, k) => (v ? [k] : [])),
          )
        : null,
    [s, isH, scene],
  )
  const refitInliers = useMemo(
    () => (refit ? scene.x1.filter((_, k) => residual(isH, scene, refit, k) <= threshold).length : NaN),
    [refit, isH, scene, threshold],
  )
  const tp = s ? s.inliers.filter((v, k) => v && truthIn[k]).length : 0
  const fp = s ? s.inliers.filter((v, k) => v && !truthIn[k]).length : 0
  const nIn = truthIn.filter(Boolean).length
  const probe = useMemo((): [number, number] => [values.px, values.py], [values.px, values.py])
  const probeOut = useMemo(() => {
    const p: [number, number][] = [probe]
    if (isH) {
      const mapped = (H: Matrix | null) => (H ? toFlat(applyHomography(H, p)) : null)
      return { est: mapped(refit), truth: mapped(scene.H), lines: null }
    }
    const line = (F: Matrix | null) => {
      const l = F ? computeCorrespondEpilines(p, 1, F)[0] : undefined
      return l ? clipLine(l, scene.size) : null
    }
    return { est: null, truth: null, lines: { est: line(refit), truth: line(scene.F) } }
  }, [probe, isH, refit, scene])
  const x1 = scene.x1
  const x2 = scene.x2
  const split = (rows: readonly [number, number][], keep: (k: number) => boolean) => ({
    x: rows.flatMap((r, k) => (keep(k) ? [r[0]] : [])),
    y: rows.flatMap((r, k) => (keep(k) ? [-r[1]] : [])),
  })
  const steps = run.map((_, k) => k + 1)
  // The adaptive count at the end of the run, where it stopped (fixed while the player moves, so the axis holds).
  const needed = run[run.length - 1]?.required ?? Infinity
  const key = `${model}${seed}`
  const inlierRange = useHeldRange([0, Math.max(1, ...run.map((r) => Math.max(r.candidate, r.best)))], key)
  const yTicks = { label: 'y (px)', limits: [-scene.size, 0] as [number, number], format: (v: number) => fmt(-v + 0) }

  const buildImage1 = useCallback(
    (fig: Figure) => {
      const t1 = split(x1, (k) => truthIn[k] === 1)
      const o1 = split(x1, (k) => truthIn[k] === 0)
      const sample = s ? split(x1, (k) => s.sample.includes(k)) : { x: [], y: [] }
      return cartesian(
        [
          points([
            { name: 'true inliers', x: t1.x, y: t1.y, colour: tk.tab0, size: 5 },
            { name: 'outliers', x: o1.x, y: o1.y, colour: tk.tab1, size: 5 },
          ]),
          ...(sample.x.length > 0
            ? [points([{ name: 'sample', x: sample.x, y: sample.y, colour: tk.fg, symbol: 'emptyCircle', size: 11 }])]
            : []),
          points([{ name: 'probe', x: [probe[0]], y: [-probe[1]], colour: tk.tab3, size: 9 }]),
        ],
        { figure: fig, title: 'image 1', aspect: 'equal', x: { label: 'x (px)', limits: [0, scene.size] }, y: yTicks },
      )
    },
    // eslint-disable-next-line react-hooks/exhaustive-deps
    [x1, truthIn.join(''), s, probe, scene.size, tk],
  )
  const buildImage2 = useCallback(
    (fig: Figure) => {
      const in2 = s ? split(x2, (k) => s.inliers[k] === true) : { x: [], y: [] }
      const out2 = s ? split(x2, (k) => s.inliers[k] !== true) : split(x2, () => true)
      const sample = s ? split(x2, (k) => s.sample.includes(k)) : { x: [], y: [] }
      return cartesian(
        [
          points([
            ...(in2.x.length > 0 ? [{ name: 'consensus', x: in2.x, y: in2.y, colour: tk.tab0, size: 5 }] : []),
            { name: 'rejected', x: out2.x, y: out2.y, colour: tk.muted, size: 5 },
          ]),
          ...(sample.x.length > 0
            ? [points([{ name: 'sample', x: sample.x, y: sample.y, colour: tk.fg, symbol: 'emptyCircle', size: 11 }])]
            : []),
          ...(probeOut.est
            ? [
                points([
                  {
                    name: 'probe, estimated H',
                    x: [probeOut.est[0] ?? NaN],
                    y: [-(probeOut.est[1] ?? NaN)],
                    colour: tk.tab3,
                    size: 9,
                  },
                ]),
              ]
            : []),
          ...(probeOut.truth
            ? [
                points([
                  {
                    name: 'probe, true H',
                    x: [probeOut.truth[0] ?? NaN],
                    y: [-(probeOut.truth[1] ?? NaN)],
                    colour: tk.fg,
                    symbol: 'emptyCircle',
                    size: 13,
                  },
                ]),
              ]
            : []),
          ...(probeOut.lines?.est
            ? [lines([{ name: 'epipolar line (estimated F)', ...probeOut.lines.est, colour: tk.tab3 }])]
            : []),
          ...(probeOut.lines?.truth
            ? [lines([{ name: 'epipolar line (true F)', ...probeOut.lines.truth, colour: tk.fg, dash: 'dashed' }])]
            : []),
        ],
        { figure: fig, title: 'image 2', aspect: 'equal', x: { label: 'x (px)', limits: [0, scene.size] }, y: yTicks },
      )
    },
    // eslint-disable-next-line react-hooks/exhaustive-deps
    [x2, s, probeOut, scene.size, tk],
  )
  const buildConsensus = useCallback(
    (fig: Figure) =>
      cartesian(
        [
          points([{ name: 'candidate', x: steps, y: run.map((r) => r.candidate), colour: tk.tab2, size: 4 }]),
          lines([{ name: 'best so far', x: steps, y: run.map((r) => r.best), colour: tk.tab0 }]),
          ...(Number.isFinite(needed) && needed <= MAX_SAMPLES
            ? [
                lines([{ x: [needed, needed], y: inlierRange, colour: tk.fg, dash: 'dashed', width: 1 }]),
                points([
                  {
                    x: [needed],
                    y: [inlierRange[1]],
                    symbol: 'none',
                    labels: ['stop'],
                    labelPosition: 'left',
                    labelColour: tk.fg,
                  },
                ]),
              ]
            : []),
          points([{ name: 'now', x: [i + 1], y: [s?.best ?? NaN], colour: tk.fg, size: 9 }]),
        ],
        {
          figure: fig,
          title: 'consensus',
          x: {
            label: 'sample',
            limits: [1, Math.max(2, run.length, Number.isFinite(needed) ? Math.min(needed, MAX_SAMPLES) : 0)],
          },
          y: { label: 'inliers', limits: inlierRange },
        },
      ),
    // eslint-disable-next-line react-hooks/exhaustive-deps
    [run, needed, inlierRange, i, s, tk],
  )
  return (
    <FigureFrame
      width="fill"
      height="auto"
      title="Two-view geometry and RANSAC"
      purpose="RANSAC fits a model to minimal random samples and keeps the one most data agree with; it stops once an all-inlier sample has been drawn with the chosen confidence, which takes more samples the more outliers there are and the bigger the sample."
      playback={playback}
      controls={
        <div className="flex w-full flex-col gap-3">
          <ControlPanel title="1 · scene" columns={4}>
            <Select label="model" value={model} options={MODELS} onChange={(v) => set({ model: v })} />
            <NumberField
              label="outlier fraction"
              value={outliers}
              onChange={(v) => set({ outliers: v })}
              min={0}
              max={0.7}
              step={0.01}
            />
            <NumberField
              label="pixel noise σ"
              value={noise}
              onChange={(v) => set({ noise: v })}
              min={0}
              max={3}
              step={0.05}
            />
            <NumberField label="seed" value={seed} onChange={(v) => set({ seed: v })} min={0} max={9999} integer />
          </ControlPanel>
          <ControlPanel title="2 · RANSAC" columns={2}>
            <NumberField
              label="inlier threshold (px)"
              value={threshold}
              onChange={(v) => set({ threshold: v })}
              min={0.5}
              max={10}
              step={0.1}
            />
            <NumberField
              label="confidence p"
              value={confidence}
              onChange={(v) => set({ confidence: v })}
              min={0.5}
              max={0.999}
              step={0.001}
            />
          </ControlPanel>
          <div className="w-full">
            <Player controller={playback} stamp={(k) => `sample ${k + 1}`} />
          </div>
        </div>
      }
      readouts={[
        { label: 'candidate inliers', value: String(s?.candidate ?? '—') },
        { label: 'best inliers', value: String(s?.best ?? '—') },
        { label: 'inliers after refitting on them', value: Number.isFinite(refitInliers) ? String(refitInliers) : '—' },
        { label: 'true / false inliers found', value: `${tp} of ${nIn} / ${fp}` },
        { label: 'samples needed (adaptive)', value: s && Number.isFinite(s.required) ? String(s.required) : '∞' },
        { label: 'stopped', value: s?.done ? 'yes' : 'no' },
      ]}
      caption={`Left: image 1, true inliers (first colour) and the injected outliers (second), with the current minimal sample ringed in ink. Middle: image 2, coloured by the best consensus set so far (first colour: inliers within ${fmt(threshold)} px, grey: rejected). Drag the probe on image 1: ${isH ? 'its image under the homography refitted on the consensus set (first colour) and under the true one (ink) appear on image 2' : 'its epipolar line under the fundamental matrix refitted on the consensus set (solid) and the true one (dashed) appear on image 2'}. Right: the candidate's inlier count at each sample (dots), the best so far (line) and, dashed, the adaptive number of samples needed at the end of the run (where it stopped). Raise the outlier fraction and watch the required count grow, faster for eight-point samples than four-point ones. The player starts at the first sample.`}
    >
      <div className="grid w-full grid-cols-1 gap-3 md:grid-cols-[1fr_1fr_1.1fr]">
        <ResponsiveChart
          square
          build={buildImage1}
          overlay={
            <DraggablePoints
              points={[[probe[0], -probe[1]]]}
              labels={['probe']}
              colour={tk.tab3}
              constrain={inBox([0, scene.size], [-scene.size, 0])}
              onChange={(pts) => {
                const q = pts[0]
                if (q !== undefined) set({ px: q[0], py: -q[1] })
              }}
            />
          }
        />
        <ResponsiveChart square build={buildImage2} />
        <ResponsiveChart aspect={1} build={buildConsensus} />
      </div>
    </FigureFrame>
  )
}
