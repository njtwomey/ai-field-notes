import { useCallback, useEffect, useMemo } from 'react'
import { cartesian, lines, points, vectorField } from 'omai-render/charts'
import type { Figure } from 'omai-render/figure'
import {
  DraggablePoints,
  FigureFrame,
  inBox,
  NumberField,
  Player,
  ResponsiveChart,
  Toggle,
  useParams,
  usePlayback,
  useTokens,
  Select,
} from 'omai-render/react'
import { formatNumber } from 'omai-render/theme'
import { toFlat, linspace } from 'omai-engine/tensor'
import { CLASS_MEANS, CLASS_NAMES, mixtureData } from '../_shared/guided-sampling'
import {
  ancestralSamples,
  cloudToClasses,
  sdsField,
  sdsTrace,
  type Prompt,
  type Renderer,
} from '../_shared/score-distillation'

type PromptName = 'left' | 'right' | 'top' | 'none'
const PROMPTS: { value: PromptName; label: string }[] = [
  ...CLASS_NAMES.map((name) => ({ value: name as PromptName, label: `class ${name}` })),
  { value: 'none', label: 'none (unconditional)' },
]
const promptIndex = (name: PromptName): Prompt =>
  name === 'none' ? -1 : ((CLASS_NAMES as readonly string[]).indexOf(name) as Prompt)
const RENDERERS: { value: Renderer; label: string }[] = [
  { value: 'bounded', label: 'bounded: $x = \\tanh(\\theta)$' },
  { value: 'identity', label: 'identity: $x = \\theta$' },
]

const LIMIT = 1.6
const BOX = { x: [-1, 1, 1, -1, -1], y: [-1, -1, 1, 1, -1] }
const DATA = mixtureData(450, 0)
const SPREAD = 0.4
const SEED = 0
const T_MIN = 0.02
const T_MAX = 0.98
const ARROW_AXIS = toFlat(linspace(-1.4, 1.4, 9))
const ARROW_SPACING = (ARROW_AXIS[1] ?? 0) - (ARROW_AXIS[0] ?? 0)
const ARROW_POINTS = ARROW_AXIS.flatMap((y) => ARROW_AXIS.map((x) => [x, y] as [number, number]))
const f2 = (v: number) => (Number.isFinite(v) ? formatNumber(Number(v.toFixed(2))) : '—')
const snap = (v: number) => Number((Math.round(v / 0.05) * 0.05).toFixed(2))

/** The running mean of the last `width` values at each index, skipping non-finite ones. */
function runningMean(values: readonly number[], width: number): number[] {
  return values.map((_, i) => {
    const recent = values.slice(Math.max(0, i - width + 1), i + 1).filter(Number.isFinite)
    return recent.length > 0 ? recent.reduce((a, b) => a + b, 0) / recent.length : Number.NaN
  })
}

/**
 * Score distillation on the three-class mixture of the guidance figures. Particles θᵢ are rendered to two-pixel
 * images, and each step moves them along the SDS gradient of the exact (guided) noise predictor. The ancestral
 * samples of the same guided model show the distribution the frozen model would draw.
 */
export function ScoreDistillation() {
  const t = useTokens()
  const { values, set } = useParams({
    prompt: 'top' as PromptName,
    guidance: 0,
    renderer: 'bounded' as Renderer,
    baseline: true as boolean,
    steps: 300,
    rate: 0.5,
    particles: 32,
    startX: 0.6,
    startY: -0.7,
    field: false as boolean,
    reference: true as boolean,
  })
  const prompt = promptIndex(values.prompt)

  const trace = useMemo(
    () =>
      sdsTrace({
        prompt,
        guidance: values.guidance,
        baseline: values.baseline,
        renderer: values.renderer,
        steps: values.steps,
        rate: values.rate,
        particles: values.particles,
        start: [values.startX, values.startY],
        spread: SPREAD,
        tMin: T_MIN,
        tMax: T_MAX,
        seed: SEED,
      }),
    [
      prompt,
      values.guidance,
      values.baseline,
      values.renderer,
      values.steps,
      values.rate,
      values.particles,
      values.startX,
      values.startY,
    ],
  )
  const reference = useMemo(
    () => ancestralSamples(prompt, values.guidance, values.particles, SEED),
    [prompt, values.guidance, values.particles],
  )
  const arrows = useMemo(() => {
    if (!values.field) return []
    const g = sdsField(prompt, values.guidance, ARROW_POINTS, {
      tMin: T_MIN,
      tMax: T_MAX,
      levels: 16,
      draws: 8,
      seed: SEED,
    })
    const largest = Math.max(...g.map((v) => Math.hypot(v[0] ?? 0, v[1] ?? 0)), 1e-12)
    const k = (0.8 * ARROW_SPACING) / largest
    return ARROW_POINTS.map((p, i) => ({
      from: p,
      to: [p[0] + k * (g[i]?.[0] ?? 0), p[1] + k * (g[i]?.[1] ?? 0)] as [number, number],
      magnitude: 1,
    }))
  }, [values.field, prompt, values.guidance])

  const n = trace.clouds.length
  const playback = usePlayback(n, { fps: 60 })
  const { pause, seek } = playback
  useEffect(() => {
    pause()
    seek(0)
  }, [trace, pause, seek])
  const k = Math.min(playback.frame, n - 1)

  const curves = useMemo(() => {
    const distance = trace.clouds.map((c) => cloudToClasses(c, prompt).rms)
    const gradient = runningMean(trace.gradientRms, 20)
    const largest = Math.max(...distance, ...gradient.filter(Number.isFinite))
    return { distance, gradient, top: Math.max(1, Math.min(6, 1.05 * largest)) }
  }, [trace, prompt])
  const referenceDistance = useMemo(() => cloudToClasses(reference.flat(), prompt).rms, [reference, prompt])

  const cloud = trace.clouds[k] ?? []
  const now = { x: cloud.filter((_, j) => j % 2 === 0), y: cloud.filter((_, j) => j % 2 === 1) }
  const meanImage = [now.x, now.y].map((v) => v.reduce((a, b) => a + b, 0) / Math.max(v.length, 1))
  const paths = useMemo(() => {
    const x: number[] = []
    const y: number[] = []
    const shown = Math.min(12, values.particles)
    for (let p = 0; p < shown; p++) {
      for (let s = 0; s <= k; s += 2) {
        x.push(trace.clouds[s]?.[2 * p] ?? Number.NaN)
        y.push(trace.clouds[s]?.[2 * p + 1] ?? Number.NaN)
      }
      x.push(Number.NaN)
      y.push(Number.NaN)
    }
    return { x, y }
  }, [trace, k, values.particles])

  const build = useCallback(
    (fig: Figure) =>
      cartesian(
        [
          points([
            {
              name: 'data, all classes',
              x: DATA.x.map((p) => p[0] ?? 0),
              y: DATA.x.map((p) => p[1] ?? 0),
              colour: t.muted,
              size: 3,
              opacity: 0.5,
            },
          ]),
          lines([{ name: 'pixel range', x: BOX.x, y: BOX.y, colour: t.fg, dash: 'dashed', width: 1 }]),
          ...(arrows.length > 0 ? [vectorField(arrows, { colour: t.muted, head: 5, width: 1 })] : []),
          ...(values.reference && reference.length > 0
            ? [
                points([
                  {
                    name: 'ancestral samples',
                    x: reference.map((p) => p[0] ?? 0),
                    y: reference.map((p) => p[1] ?? 0),
                    colour: t.tab1,
                    size: 4,
                  },
                ]),
              ]
            : []),
          lines([{ name: 'paths', ...paths, colour: t.tab0, width: 0.8, opacity: 0.5 }]),
          points([
            { name: 'SDS particles', ...now, colour: t.tab0, size: 5 },
            {
              name: 'class means',
              x: CLASS_MEANS.map((m) => m[0]),
              y: CLASS_MEANS.map((m) => m[1]),
              colour: t.fg,
              symbol: 'diamond',
              size: 9,
            },
          ]),
        ],
        {
          figure: fig,
          aspect: 'equal',
          x: { label: 'pixel 1', limits: [-LIMIT, LIMIT] },
          y: { label: 'pixel 2', limits: [-LIMIT, LIMIT] },
        },
      ),
    [arrows, values.reference, reference, paths, now, t],
  )

  const steps = useMemo(() => Array.from({ length: n }, (_, i) => i), [n])
  const buildCurves = useCallback(
    (fig: Figure) =>
      cartesian(
        [
          lines([
            { name: 'SDS: rms distance to the class mean', x: steps, y: curves.distance, colour: t.tab0 },
            {
              name: 'ancestral samples: rms distance',
              x: [0, n - 1],
              y: [referenceDistance, referenceDistance],
              colour: t.tab1,
              dash: 'dashed',
            },
            { name: 'gradient rms (mean of 20 steps)', x: steps, y: curves.gradient, colour: t.fg, width: 1 },
          ]),
          points([
            {
              name: 'played step',
              x: [k],
              y: [curves.distance[k] ?? 0],
              colour: t.fg,
              symbol: 'diamond',
              size: 9,
            },
          ]),
        ],
        {
          figure: fig,
          x: { label: 'SDS step', limits: [0, Math.max(1, n - 1)] },
          y: { label: 'distance / gradient size', limits: [0, curves.top] },
        },
      ),
    [steps, curves, referenceDistance, n, k, t],
  )

  return (
    <FigureFrame
      width="fill"
      height="auto"
      title="Score distillation pulls every particle to one point; ancestral sampling keeps the spread"
      purpose="SDS optimises parameters until their renderings sit where a frozen diffusion model is most confident, which collapses diversity and, with large guidance, drives pixels to the edge of their range."
      playback={playback}
      controls={
        <div className="flex w-full flex-col gap-3">
          <div className="flex flex-wrap gap-3">
            <Select label="prompt" value={values.prompt} options={PROMPTS} onChange={(v) => set({ prompt: v })} />
            <NumberField
              label="guidance weight $\omega$"
              value={values.guidance}
              onChange={(v) => set({ guidance: v })}
              min={0}
              max={200}
              step={0.5}
              ladder={[0, 7.5, 30, 100]}
            />
            <Select
              label="renderer"
              value={values.renderer}
              options={RENDERERS}
              onChange={(v) => set({ renderer: v })}
            />
            <Toggle label="subtract $\varepsilon$" value={values.baseline} onChange={(v) => set({ baseline: v })} />
          </div>
          <div className="flex flex-wrap gap-3">
            <NumberField
              label="SDS steps"
              value={values.steps}
              onChange={(v) => set({ steps: v })}
              min={10}
              max={1000}
              step={10}
              integer
              ladder={[100, 300, 1000]}
            />
            <NumberField
              label="learning rate"
              value={values.rate}
              onChange={(v) => set({ rate: v })}
              min={0.01}
              max={5}
              step={0.05}
              ladder={[0.1, 0.5, 2]}
            />
            <NumberField
              label="particles"
              value={values.particles}
              onChange={(v) => set({ particles: v })}
              min={1}
              max={128}
              step={1}
              integer
              ladder={[8, 32, 128]}
            />
            <Toggle label="ancestral samples" value={values.reference} onChange={(v) => set({ reference: v })} />
            <Toggle label="expected SDS update" value={values.field} onChange={(v) => set({ field: v })} />
          </div>
          <Player controller={playback} stamp={(f) => `step ${f} of ${n - 1}`} />
        </div>
      }
      readouts={[
        { label: 'noise level t drawn at this step', value: k > 0 ? f2(trace.times[k] ?? Number.NaN) : '—' },
        {
          label: 'rms distance to the class mean: SDS → ancestral',
          value: `${f2(curves.distance[k] ?? Number.NaN)} → ${f2(referenceDistance)}`,
        },
        { label: 'mean image', value: `(${f2(meanImage[0] ?? 0)}, ${f2(meanImage[1] ?? 0)})` },
        { label: 'gradient rms (mean of 20 steps)', value: f2(curves.gradient[k] ?? Number.NaN) },
      ]}
      caption={`The frozen model is the exact noise predictor of three equally likely classes $\\mathcal{N}(\\mu_k, 0.3^2 I)$ (grey: data; diamonds: class means), guided towards the prompt's class with classifier-free guidance weight $\\omega$. The particles $\\theta_i$ start in a cloud of standard deviation ${SPREAD} (in parameter space) whose rendering is centred on the green handle, which can be dragged. Every step draws one noise level $t \\sim U(${T_MIN}, ${T_MAX})$ and fresh noise $\\varepsilon$ for each particle, renders $x_i = g(\\theta_i)$, and moves $\\theta_i$ by plain gradient descent along $\\sigma_t^2 (\\hat{\\varepsilon}(\\alpha_t x_i + \\sigma_t \\varepsilon, t) - \\varepsilon)$ pulled back through the renderer; play the steps from step 0. Blue: the rendered particles and the paths of twelve of them; orange: ancestral (DDPM, 100 steps) samples of the same guided model, with $\\hat{x}_0$ clipped to the pixel range $[-1, 1]^2$ (dashed). With $\\omega = 0$ every particle converges to the class mean: SDS finds the mode, and the rms distance falls far below the ancestral samples' $0.3 \\sqrt{2} \\approx 0.42$. With no prompt the three classes blur into one mode near the origin and every particle goes there. Raising $\\omega$ pushes the mode away from the other classes; the bounded renderer then pins the pixels to the edge of the range, the two-pixel picture of oversaturation, and the identity renderer lets them leave the chart. Turning off "subtract $\\varepsilon$" leaves the expected update unchanged but keeps the gradient noise high, so the particles never settle. The arrows (toggle 'expected SDS update') show the expected image-space update, averaged over 16 noise levels and 8 draws each. Right: the rms distance of the particles to the class mean (the nearest class mean with no prompt) at each step (blue), the same distance for the ancestral samples (orange, dashed), and the root mean square of the parameter gradients averaged over 20 steps (ink); the diamond marks the played step.`}
    >
      <div className="grid grid-cols-1 gap-4 md:grid-cols-2">
        <ResponsiveChart
          className="min-w-0"
          square
          build={build}
          overlay={
            <DraggablePoints
              points={[[values.startX, values.startY]]}
              constrain={
                values.renderer === 'bounded' ? inBox([-0.95, 0.95], [-0.95, 0.95]) : inBox([-1.4, 1.4], [-1.4, 1.4])
              }
              onChange={(pts) => {
                const p = pts[0]
                if (p) set({ startX: snap(p[0]), startY: snap(p[1]) })
              }}
              colour={t.tab2}
              labels={['centre of the initial particles']}
            />
          }
        />
        <ResponsiveChart className="min-w-0" aspect={1} build={buildCurves} />
      </div>
    </FigureFrame>
  )
}
