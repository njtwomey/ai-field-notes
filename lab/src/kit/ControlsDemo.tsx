import { type ReactNode, useState } from 'react'
import { Code2, ListFilter, Palette, PlayCircle, Sliders, Sparkles, ToggleLeft } from 'lucide-react'
import { live, tex } from 'omai-render/maths'
import {
  Choice,
  ControlPanel,
  Equation,
  NumberField,
  Player,
  Readouts,
  SeedInput,
  Select,
  Tex,
  Toggle,
  useColourMode,
  usePlayback,
  useTokens,
} from 'omai-render/react'
import { divergingRamp, sequentialRamp, type Tokens } from 'omai-render/theme'

const KERNELS = [
  { value: 'rbf', label: 'squared exponential' },
  { value: 'matern32', label: 'Matérn 3/2' },
  { value: 'matern52', label: 'Matérn 5/2' },
  { value: 'periodic', label: 'periodic' },
] as const
type Kernel = (typeof KERNELS)[number]['value']

const METRICS = ['accuracy', 'cross-entropy loss', 'f1 score', 'auc-roc', 'brier score', 'log-likelihood'] as const
type Metric = (typeof METRICS)[number]

const DISTRIBUTIONS = [
  'normal',
  'log-normal',
  'student-t',
  'cauchy',
  'laplace',
  'logistic',
  'gumbel',
  'exponential',
  'gamma',
  'inverse-gamma',
  'beta',
  'kumaraswamy',
  'chi-square',
  'f',
  'weibull',
  'pareto',
  'rayleigh',
  'rice',
  'nakagami',
  'von-mises',
  'uniform',
  'triangular',
  'arcsine',
  'wald',
  'levy',
  'skew-normal',
  'bernoulli',
  'binomial',
  'poisson',
  'geometric',
  'negative-binomial',
  'hypergeometric',
  'beta-binomial',
  'categorical',
  'multinomial',
  'dirichlet',
  'wishart',
  'inverse-wishart',
  'zipf',
  'skellam',
] as const
type DistributionName = (typeof DISTRIBUTIONS)[number]

const SAMPLE_CODE = `// Sample a mixture of Gaussians
function sampleMixture(n = 100, k = 3) {
  const centers = math.range(k).map(i => i * 2.5)
  return array.from({ length: n }, () => {
    const c = random.choice(centers)
    return c + random.normal(0, 0.5)
  })
}`

const slots = (t: Tokens) => [t.tab0, t.tab1, t.tab2, t.tab3, t.tab4, t.tab5, t.tab6, t.tab7, t.tab8, t.tab9]

const BUTTON = 'rounded-md border px-2.5 py-1 text-xs hover:bg-muted disabled:opacity-50'

/** A titled group of controls: omai-render's ControlPanel with an icon, a badge and a one-line description. */
function Group(props: {
  title: string
  badge: string
  description: string
  icon: typeof Palette
  children: ReactNode
}) {
  const Icon = props.icon
  return (
    <section className="flex flex-col gap-2 rounded-xl border bg-card p-4">
      <p className="text-xs text-muted-foreground">{props.description}</p>
      <ControlPanel
        title={
          <span className="flex items-center gap-2">
            <Icon className="size-4" />
            {props.title}
            <span className="rounded-full border px-2 py-0.5 text-[10px] text-muted-foreground">{props.badge}</span>
          </span>
        }
        columns={3}
      >
        {props.children}
      </ControlPanel>
    </section>
  )
}

function Ramp({ label, colours }: { label: string; colours: readonly string[] }) {
  return (
    <div className="flex flex-col gap-1.5">
      <span className="text-xs text-muted-foreground">{label}</span>
      <div
        className="h-6 w-full rounded-md ring-1 ring-foreground/10"
        style={{ background: `linear-gradient(to right, ${colours.join(', ')})` }}
      />
    </div>
  )
}

/**
 * Structured showcase of the omai-render controls the lab uses, grouped into:
 * 1. Visual and colour controls (colour mode, palette slots, stroke, opacity, radius, reveals)
 * 2. Colour ramps (sequential, diverging)
 * 3. Numeric parameters (typed number fields with sliders, ladders, log scales)
 * 4. Categorical and selection controls (select, menu select, choice, multi-select chips)
 * 5. State toggles and actions
 * 6. Playback and stepping (player, step buttons)
 * 7. Code and live formula (a text area, a live KaTeX equation)
 */
export function ControlsDemo() {
  const mode = useColourMode()
  const t = useTokens()

  // Visual and colour state
  const [colourSlot, setColourSlot] = useState(0)
  const [opacity, setOpacity] = useState(0.85)
  const [lineWidth, setLineWidth] = useState(2.5)
  const [pointRadius, setPointRadius] = useState(6)
  const [revealGrid, setRevealGrid] = useState(true)
  const [revealVectors, setRevealVectors] = useState(false)
  const [revealContours, setRevealContours] = useState(true)

  // Numeric state
  const [rate, setRate] = useState(0.35)
  const [k, setK] = useState(4)
  const [temperature, setTemperature] = useState(1)
  const [noise, setNoise] = useState(0.2)
  const [seed, setSeed] = useState(7)
  const [tolerance, setTolerance] = useState(1e-6)

  // Categorical state
  const [kernel, setKernel] = useState<Kernel>('rbf')
  const [distribution, setDistribution] = useState<DistributionName>('gamma')
  const [shortChoice, setShortChoice] = useState<'mean' | 'median' | 'mode'>('median')
  const [selectedMetrics, setSelectedMetrics] = useState<Metric[]>(['accuracy', 'f1 score'])

  // Toggles and actions
  const [log, setLog] = useState(false)
  const [normalize, setNormalize] = useState(true)
  const [presses, setPresses] = useState(0)

  // Stepping and playback
  const pb = usePlayback(120, { fps: 60, loop: true })
  const [iteration, setIteration] = useState(0)

  // Code
  const [code, setCode] = useState(SAMPLE_CODE)

  const activeColour = slots(t)[colourSlot] ?? t.fg

  return (
    <div className="flex flex-col gap-6">
      {/* 1. Visual and colour controls */}
      <Group
        title="Visual & Colour Controls"
        description="The colour mode, categorical colour slots, styling of marks, and reveal toggles."
        badge="Styling & Display"
        icon={Palette}
      >
        <div className="flex flex-col gap-1.5">
          <span className="text-xs text-muted-foreground">colour mode (useColourMode)</span>
          <span className="font-mono text-xs">active: {mode}; the shell's theme switch sets it</span>
        </div>
        <div className="col-span-2 flex flex-col gap-1.5">
          <span className="text-xs text-muted-foreground">categorical colour slot ({colourSlot})</span>
          <div className="flex flex-wrap gap-1" role="radiogroup" aria-label="categorical colour slot">
            {slots(t).map((c, i) => (
              <button
                key={i}
                type="button"
                role="radio"
                aria-checked={i === colourSlot}
                aria-label={`slot ${i}`}
                className={`size-6 rounded-md ring-offset-1 ${i === colourSlot ? 'ring-2 ring-foreground' : 'ring-1 ring-foreground/10'}`}
                style={{ background: c }}
                onClick={() => setColourSlot(i)}
              />
            ))}
          </div>
        </div>

        <NumberField label="point radius (px)" value={pointRadius} onChange={setPointRadius} integer min={2} max={16} />
        <NumberField label="stroke width (px)" value={lineWidth} onChange={setLineWidth} min={1} max={8} step={0.5} />
        <NumberField
          label="opacity"
          value={opacity}
          onChange={setOpacity}
          min={0.1}
          max={1}
          step={0.05}
          format={(v) => `${Math.round(v * 100)}%`}
        />

        <Toggle label="grid lines" value={revealGrid} onChange={setRevealGrid} />
        <Toggle label="vector field" value={revealVectors} onChange={setRevealVectors} />
        <Toggle label="contours" value={revealContours} onChange={setRevealContours} />

        {/* Live SVG mark preview */}
        <div className="col-span-full mt-2 flex items-center justify-between gap-4 rounded-lg border bg-muted/20 p-3">
          <div className="text-xs text-muted-foreground">
            <span className="font-medium text-foreground">Live mark preview:</span> circle drawn with slot{' '}
            <code className="font-mono text-xs text-foreground">{colourSlot}</code>, opacity{' '}
            <code className="font-mono text-xs text-foreground">{Math.round(opacity * 100)}%</code>, radius{' '}
            <code className="font-mono text-xs text-foreground">{pointRadius}px</code>.
          </div>
          <div className="flex size-14 shrink-0 items-center justify-center rounded-md border bg-card">
            <svg width="48" height="48" viewBox="0 0 48 48">
              {revealGrid && (
                <path
                  d="M 0 24 H 48 M 24 0 V 48"
                  stroke="currentColor"
                  strokeWidth="0.5"
                  strokeDasharray="2,2"
                  opacity={0.3}
                />
              )}
              <circle
                cx="24"
                cy="24"
                r={pointRadius * 1.5}
                fill={activeColour}
                fillOpacity={opacity}
                stroke={activeColour}
                strokeWidth={lineWidth}
              />
            </svg>
          </div>
        </div>
      </Group>

      {/* 2. Colour ramps */}
      <Group
        title="Data Palettes & Ramps"
        description="Sequential ramps for magnitude and diverging ramps for signed values."
        badge="Continuous & Diverging"
        icon={Sparkles}
      >
        <Ramp label={`Sequential ramp: magnitude 0 → 1 (blues, ${mode})`} colours={sequentialRamp('blues', mode)} />
        <Ramp label="Sequential ramp: viridis" colours={sequentialRamp('viridis', mode)} />
        <Ramp label="Diverging ramp: signed deviation −1 … 0 … +1 (rdbu)" colours={divergingRamp('rdbu')} />
      </Group>

      {/* 3. Numeric parameters */}
      <Group
        title="Numeric & Continuous Controls"
        description="Typed number fields: a slider along the bottom edge when both bounds are finite, steps, ladders of suggested values, log scales and TeX labels."
        badge="NumberFields"
        icon={Sliders}
      >
        <NumberField label="rate (0 to 1)" value={rate} onChange={setRate} min={0} max={1} />
        <NumberField label="clusters k (integer)" value={k} onChange={setK} integer min={1} max={20} />
        <NumberField
          label={<Tex>{String.raw`\text{temperature } T`}</Tex>}
          value={temperature}
          onChange={setTemperature}
          min={0.05}
          max={5}
          step={0.05}
        />
        <NumberField label="noise (0 to 2)" value={noise} onChange={setNoise} min={0} max={2} />
        <NumberField label="disabled parameter" value={0.5} onChange={() => {}} min={0} max={1} disabled />
        <SeedInput label="seed" value={seed} onChange={setSeed} />
        <NumberField label="tolerance (log scale)" value={tolerance} onChange={setTolerance} min={1e-12} max={1} log />
      </Group>

      {/* 4. Categorical and selection controls */}
      <Group
        title="Categorical & Selection Controls"
        description="A native select, a searchable menu select for long lists, a segmented choice, and multi-select chips."
        badge="Select & Choice"
        icon={ListFilter}
      >
        <Select label="kernel (Select, 4 items)" value={kernel} onChange={setKernel} options={KERNELS} />
        <Choice
          label="summary statistic (Choice)"
          value={shortChoice}
          onChange={setShortChoice}
          options={['mean', 'median', 'mode'] as const}
        />
        <Select
          label="distribution (menu Select, 40 items)"
          appearance="menu"
          value={distribution}
          onChange={setDistribution}
          options={DISTRIBUTIONS}
        />
        <div className="col-span-full flex flex-col gap-1.5">
          <span className="text-xs text-muted-foreground">metrics (multi-select chips)</span>
          <div className="flex flex-wrap gap-1.5">
            {METRICS.map((m) => {
              const on = selectedMetrics.includes(m)
              return (
                <button
                  key={m}
                  type="button"
                  aria-pressed={on}
                  className={`${BUTTON} ${on ? 'bg-muted font-medium' : 'text-muted-foreground'}`}
                  onClick={() => setSelectedMetrics((s) => (on ? s.filter((x) => x !== m) : [...s, m]))}
                >
                  {m}
                </button>
              )
            })}
          </div>
        </div>
      </Group>

      {/* 5. State toggles and actions */}
      <Group
        title="State & Visibility Flags"
        description="Boolean switches and a group of action buttons."
        badge="Toggles & Actions"
        icon={ToggleLeft}
      >
        <Toggle label="logarithmic scale" value={log} onChange={setLog} />
        <Toggle label="normalize features" value={normalize} onChange={setNormalize} />
        <div className="flex flex-col gap-1.5">
          <span className="text-xs text-muted-foreground">action buttons</span>
          <div className="flex gap-1" role="group" aria-label="Step counter">
            <button type="button" className={BUTTON} onClick={() => setPresses((p) => p - 1)}>
              −1
            </button>
            <button type="button" className={BUTTON} onClick={() => setPresses(0)}>
              reset
            </button>
            <button type="button" className={BUTTON} onClick={() => setPresses((p) => p + 1)}>
              +1
            </button>
          </div>
        </div>
      </Group>

      {/* 6. Stepping and playback */}
      <Group
        title="Timeline & Algorithm Stepping"
        description="A player over 120 frames with a scrubber and speed, and step buttons for an iterative algorithm."
        badge="Player & Steps"
        icon={PlayCircle}
      >
        <div className="col-span-full flex flex-wrap items-end gap-6">
          <Player className="min-w-80 flex-1" controller={pb} stamp={(f) => `frame ${f}`} />
          <div className="flex gap-1" role="group" aria-label="Algorithm steps">
            <button
              type="button"
              className={BUTTON}
              disabled={iteration >= 25}
              onClick={() => setIteration((i) => i + 1)}
            >
              step
            </button>
            <button type="button" className={BUTTON} disabled={iteration >= 25} onClick={() => setIteration(25)}>
              run
            </button>
            <button type="button" className={BUTTON} onClick={() => setIteration(0)}>
              reset
            </button>
          </div>
        </div>
      </Group>

      {/* 7. Code and live formula */}
      <Group
        title="Code & Live Formula"
        description="An editable code block, and a KaTeX equation with live parameter values."
        badge="Text & KaTeX"
        icon={Code2}
      >
        <div className="col-span-full flex flex-col gap-1.5">
          <span className="text-xs text-muted-foreground">editable code</span>
          <textarea
            className="min-h-40 w-full rounded-lg border bg-background p-3 font-mono text-xs"
            spellCheck={false}
            value={code}
            onChange={(e) => setCode(e.target.value)}
          />
        </div>
        <div className="col-span-full mt-2 flex flex-col gap-1.5">
          <span className="text-xs text-muted-foreground">live equation binding</span>
          <div className="overflow-x-auto rounded-lg bg-muted/40 p-4">
            <Equation>
              {tex`p(x \mid T=${live(temperature.toFixed(2))}, k=${live(k)}) \propto \exp\left(-\frac{\|x - \mu\|^2}{2 \cdot ${live(temperature.toFixed(2))}}\right)`}
            </Equation>
          </div>
        </div>
      </Group>

      {/* Live readouts summary */}
      <div className="space-y-3 rounded-xl border bg-card p-4">
        <h4 className="text-xs font-semibold tracking-wider text-muted-foreground uppercase">Current State Readouts</h4>
        <Readouts
          items={[
            { label: 'colour slot', value: colourSlot },
            { label: 'hex', value: activeColour },
            { label: 'opacity', value: `${Math.round(opacity * 100)}%` },
            { label: 'radius', value: `${pointRadius}px` },
            { label: 'rate', value: rate },
            { label: 'k', value: k },
            { label: 'T', value: temperature },
            { label: 'noise', value: noise.toFixed(3) },
            { label: 'seed', value: seed },
            { label: 'tolerance', value: tolerance.toExponential(1) },
            { label: 'kernel', value: kernel },
            { label: 'dist', value: distribution },
            { label: 'summary', value: shortChoice },
            { label: 'metrics', value: selectedMetrics.join(', ') },
            { label: 'log', value: String(log) },
            { label: 'normalize', value: String(normalize) },
            { label: 'vectors', value: String(revealVectors) },
            { label: 'contours', value: String(revealContours) },
            { label: 'frame', value: pb.frame },
            { label: 'step', value: iteration },
            { label: 'presses', value: presses },
          ]}
        />
        <p className="text-xs text-muted-foreground">
          Every control binds to plain React state or one useParams record, with keyboard stepping, validation against
          bounds, and the colour mode of omai-render's ThemeProvider.
        </p>
      </div>
    </div>
  )
}
