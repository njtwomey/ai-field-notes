import { useCallback, useEffect, useMemo, useState } from 'react'
import { Button } from '@/components/ui/button'
import { band, cartesian, lines, points } from 'omai-render/charts'
import type { Figure } from 'omai-render/figure'
import {
  DraggablePoints,
  FigureFrame,
  NumberField,
  onGraph,
  ResponsiveChart,
  Toggle,
  useParams,
  useTokens,
  Select,
} from 'omai-render/react'
import { type Design, fitEmulator, initialDesign, OMEGA_RANGE, oscillatorAmplitude } from '../_shared/emulator'

const GRID = Array.from({ length: 121 }, (_, i) => OMEGA_RANGE[0] + ((OMEGA_RANGE[1] - OMEGA_RANGE[0]) * i) / 120)
const DESIGNS = [
  { value: 'latin' as const, label: 'Latin hypercube' },
  { value: 'random' as const, label: 'uniform random' },
]
const MAX_RUNS = 30

/** A GP emulator of a resonance curve, with runs added where its posterior standard deviation is largest. */
export function ActiveEmulator() {
  const t = useTokens()
  const { values: p, set } = useParams({
    zeta: 0.2,
    n0: 5,
    design: 'random' as Design,
    seed: 0,
    showTruth: true as boolean,
  })
  const [runs, setRuns] = useState<number[]>(() => initialDesign(5, 'random', 0))
  useEffect(() => {
    setRuns(initialDesign(p.n0, p.design, p.seed))
  }, [p.n0, p.design, p.seed])

  const sim = useCallback((w: number) => oscillatorAmplitude(w, p.zeta), [p.zeta])
  const truth = useMemo(() => GRID.map(sim), [sim])
  const ys = useMemo(() => runs.map(sim), [runs, sim])
  const fit = useMemo(() => fitEmulator(runs, ys, GRID), [runs, ys])

  const largestSd = Math.max(...fit.sd)
  const largestError = Math.max(...GRID.map((_, i) => Math.abs((fit.mean[i] ?? 0) - (truth[i] ?? 0))))
  const nextX = GRID[fit.next] ?? 0
  const top = Math.max(3, 1.15 * Math.max(...truth) + 0.3)

  const build = useCallback(
    (fig: Figure) =>
      cartesian(
        [
          band([
            {
              name: 'mean $\\pm$ 2 sd',
              x: GRID,
              lower: fit.mean.map((m, i) => m - 2 * (fit.sd[i] ?? 0)),
              upper: fit.mean.map((m, i) => m + 2 * (fit.sd[i] ?? 0)),
              colour: t.tab0,
              opacity: 0.18,
            },
          ]),
          lines([
            ...(p.showTruth
              ? [{ name: 'simulator', x: GRID, y: truth, colour: t.fg, dash: 'dashed' as const, width: 2 }]
              : []),
            { name: 'emulator mean', x: GRID, y: fit.mean, colour: t.tab0 },
          ]),
          points([
            { name: 'simulator runs', x: runs, y: ys, colour: t.tab1 },
            {
              name: 'next run (largest sd)',
              x: [nextX],
              y: [fit.mean[fit.next] ?? 0],
              colour: t.fg,
              symbol: 'diamond',
              size: 11,
            },
          ]),
        ],
        {
          figure: fig,
          x: { label: 'driving frequency $\\omega / \\omega_0$', limits: OMEGA_RANGE },
          y: { label: 'amplitude $A(\\omega)$', limits: [-0.6, top] },
        },
      ),
    [fit, truth, runs, ys, nextX, p.showTruth, t],
  )

  return (
    <FigureFrame
      width="fill"
      height="auto"
      title="Emulating a simulator, one run at a time"
      caption="The simulator returns the steady-state amplitude $A(\omega) = 1/\sqrt{(1 - \omega^2)^2 + (2\zeta\omega)^2}$ of a damped oscillator driven at frequency $\omega$ (dashed). The emulator is a Gaussian process with a squared-exponential kernel whose length-scale and variance maximise the marginal likelihood; the band is its mean $\pm 2$ posterior standard deviations. The initial runs come from the chosen design. The button runs the simulator at the diamond, where the posterior standard deviation is largest (uncertainty sampling). Drag the orange runs along the curve. With few runs the band can be narrow where the emulator is wrong: compare the largest posterior sd with the largest actual error, which only the hidden simulator reveals."
      controls={
        <>
          <NumberField
            label="damping ratio $\zeta$"
            value={p.zeta}
            onChange={(zeta) => set({ zeta })}
            min={0.1}
            max={1}
            step={0.01}
            ladder={[0.1, 0.2, 0.5, 1]}
          />
          <NumberField
            label="initial runs"
            value={p.n0}
            onChange={(n0) => set({ n0 })}
            min={3}
            max={15}
            step={1}
            integer
            ladder={[3, 5, 10]}
          />
          <Select label="design" value={p.design} options={DESIGNS} onChange={(design) => set({ design })} />
          <NumberField
            label="seed"
            value={p.seed}
            onChange={(seed) => set({ seed })}
            min={0}
            max={99}
            step={1}
            integer
          />
          <Toggle label="show simulator" value={p.showTruth} onChange={(showTruth) => set({ showTruth })} />
          <Button
            variant="outline"
            size="sm"
            disabled={runs.length >= MAX_RUNS}
            onClick={() => setRuns((r) => [...r, nextX])}
          >
            Run at largest sd
          </Button>
          <Button variant="outline" size="sm" onClick={() => setRuns(initialDesign(p.n0, p.design, p.seed))}>
            Reset runs
          </Button>
        </>
      }
      readouts={[
        { label: 'simulator runs', value: String(runs.length) },
        { label: 'fitted length-scale', value: fit.lengthScale.toFixed(3) },
        { label: 'largest posterior sd', value: largestSd.toFixed(3) },
        { label: 'largest actual error', value: largestError.toFixed(3) },
      ]}
    >
      <ResponsiveChart
        aspect={720 / 300}
        narrowAspect={1.3}
        build={build}
        overlay={
          <DraggablePoints
            points={runs.map((w, i): [number, number] => [w, ys[i] ?? 0])}
            constrain={onGraph(sim, OMEGA_RANGE)}
            colour={t.tab1}
            labels={runs.map((_, i) => `run ${i + 1}`)}
            onChange={(next) => setRuns((prev) => prev.map((w, j) => next[j]?.[0] ?? w))}
          />
        }
      />
    </FigureFrame>
  )
}
