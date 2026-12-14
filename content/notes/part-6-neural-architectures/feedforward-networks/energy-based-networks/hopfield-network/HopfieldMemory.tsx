import { FastForward } from 'lucide-react'
import { useCallback, useEffect, useMemo, useState } from 'react'
import { cartesian, lines, points, columns } from 'omai-render/charts'
import type { Figure } from 'omai-render/figure'
import {
  DraggableLine,
  FigureFrame,
  NumberField,
  Player,
  ResponsiveChart,
  Toggle,
  usePlayback,
  useParams,
  useTokens,
  useHeldRange,
  Select,
} from 'omai-render/react'
import { formatNumber } from 'omai-render/theme'
import { fitRange } from 'omai-render/figure'
import { Generator, keyFromPath } from 'omai-engine/random'
import { item } from 'omai-engine/tensor'
import { Button } from '@/components/ui/button'
import { GLYPH_SIZE, glyph } from '../_shared/glyphs'
import { PixelImage } from '../_shared/PixelImage'
import { corrupt, hebbian, mosaic, overlap, pixelBox, runAsync, stateAt } from '../_shared/spins'

const N = GLYPH_SIZE * GLYPH_SIZE
/** Stored in this order: the first P letters of the word. */
const WORD = 'HOPFIELD'
const NO_EDITS: number[] = []

/** Seeded uniform draws. */
function draws(seed: number) {
  const g = new Generator(keyFromPath(0, seed))
  return () => item(g.uniform([]))
}

type Scenario = 'clean' | 'noisy' | 'overload' | 'reversed' | 'mixture'
const SCENARIOS: { value: Scenario; label: string; P: number; noise: number; reversed: boolean; cue: string }[] = [
  { value: 'clean', label: 'clean recall', P: 3, noise: 0.1, reversed: false, cue: 'H' },
  { value: 'noisy', label: 'noisy recall', P: 3, noise: 0.35, reversed: false, cue: 'O' },
  { value: 'overload', label: 'too many memories', P: 8, noise: 0.1, reversed: false, cue: 'H' },
  { value: 'reversed', label: 'reversed pattern', P: 3, noise: 0.1, reversed: true, cue: 'P' },
  { value: 'mixture', label: 'mixture state', P: 3, noise: 0.1, reversed: false, cue: 'mix' },
]

/** The start state: a stored letter or the mixture sgn(H + O + P), optionally reversed, corrupted, then edited. */
function startState(cue: string, reversed: boolean, noise: number, seed: number, editKey: string): Int8Array {
  const base =
    cue === 'mix'
      ? Int8Array.from({ length: N }, (_, i) => Math.sign(glyph('H')[i] + glyph('O')[i] + glyph('P')[i]))
      : glyph(cue)
  const signed = reversed ? base.map((v) => -v) : base
  const s = corrupt(signed, noise, draws(seed))
  for (const i of editKey ? editKey.split(',').map(Number) : []) s[i] = -s[i]
  return s
}

const CUES = [...WORD.split('').map((l) => ({ value: l, label: l })), { value: 'mix', label: 'H+O+P (needs P ≥ 3)' }]

/**
 * Letters stored in a 100-neuron Hopfield network with Hebbian weights. A corrupted letter is the start state; each
 * step updates one neuron to the sign of its local field, and the energy never rises.
 */
export function HopfieldMemory() {
  const tk = useTokens()
  const { values: p, set } = useParams({
    scenario: 'clean' as Scenario,
    P: 3,
    noise: 0.1,
    cue: 'H',
    reversed: false as boolean,
    seed: 1,
  })
  const { scenario, P, noise, cue, reversed, seed } = p

  const letters = useMemo(() => WORD.slice(0, P).split(''), [P])
  const patterns = useMemo(() => letters.map(glyph), [letters])
  const W = useMemo(() => hebbian(patterns, N), [patterns])

  const cueLetter = (cue === 'mix' && P >= 3) || WORD.slice(0, P).includes(cue) ? cue : WORD[0]
  // Clicked pixels belong to their cue; another cue, scenario or noise sample starts unedited.
  const editFor = `${scenario}:${cueLetter}:${seed}`
  const [edited, setEdited] = useState({ editFor, edits: NO_EDITS })
  const edits = edited.editFor === editFor ? edited.edits : NO_EDITS
  const editKey = edits.join(',')
  const start = useMemo(
    () => startState(cueLetter, reversed, noise, seed, editKey),
    [cueLetter, reversed, noise, seed, editKey],
  )

  const traj = useMemo(() => runAsync(W, start, draws(seed + 1000)), [W, start, seed])
  const total = traj.sites.length
  // The walk through the updates restarts at 0 for a new run.
  const pb = usePlayback(total + 1, { fps: 60 })
  const { pause, seek } = pb
  useEffect(() => {
    pause()
    seek(0)
  }, [traj, pause, seek])
  const shown = Math.min(pb.frame, total)
  const go = (v: number) => seek(Math.max(0, Math.min(total, Math.round(v))))
  const spins = useMemo(() => stateAt(traj, shown), [traj, shown])
  const overlaps = useMemo(() => patterns.map((q) => overlap(q, spins)), [patterns, spins])

  const lastSite = shown > 0 ? traj.sites[shown - 1] : -1
  const paths = useMemo(
    () =>
      lastSite < 0 ? [] : [{ ...pixelBox(lastSite % GLYPH_SIZE, Math.floor(lastSite / GLYPH_SIZE)), colour: tk.tab3 }],
    [lastSite, tk.tab3],
  )
  const stored = useMemo(() => mosaic(patterns, GLYPH_SIZE, GLYPH_SIZE, 4, 1, 0), [patterns])

  const onCell = (c: number, r: number) => {
    const i = r * GLYPH_SIZE + c
    setEdited({
      editFor,
      edits: edits.includes(i) ? edits.filter((k) => k !== i) : [...edits, i].sort((a, b) => a - b),
    })
  }

  const updates = useMemo(() => Array.from({ length: total + 1 }, (_, i) => i), [total])
  const positions = useMemo(() => letters.map((_, k) => k), [letters])

  const best = overlaps.reduce((b, m, k) => (Math.abs(m) > Math.abs(overlaps[b]) ? k : b), 0)
  const verdict =
    Math.abs(overlaps[best]) === 1
      ? `${overlaps[best] > 0 ? '' : 'reversed '}${letters[best]} exactly`
      : `nearest ${letters[best]} (${formatNumber(overlaps[best])}), not a stored letter`

  // The energy axes only grow while the stored letters stay the same.
  const xRange = useHeldRange([0, Math.max(1, total)], letters.join(''))
  const yRange = useHeldRange(fitRange(traj.energy), letters.join(''))

  const buildOverlaps = useCallback(
    (fig: Figure) =>
      cartesian(
        [columns([{ x: positions, height: overlaps, width: 0.8, name: 'overlap', colour: tk.tab0, opacity: 1 }])],
        {
          figure: fig,
          legend: false,
          x: {
            label: 'stored letter',
            limits: [-0.5, letters.length - 0.5],
            ticks: { interval: 1 },
            format: (v) => (Number.isInteger(v) ? (letters[v] ?? '') : ''),
          },
          y: { label: '$m$', limits: [-1, 1] },
        },
      ),
    [positions, overlaps, letters, tk],
  )
  const buildEnergy = useCallback(
    (fig: Figure) =>
      cartesian(
        [
          lines([{ name: 'energy', x: updates, y: traj.energy, colour: tk.tab3 }]),
          points([{ name: 'now', x: [shown], y: [traj.energy[shown]], colour: tk.fg, size: 9 }]),
        ],
        {
          figure: fig,
          legend: false,
          x: { label: 'update', limits: xRange },
          y: { label: 'energy $E$', limits: yRange },
        },
      ),
    [updates, traj, shown, xRange, yRange, tk],
  )

  const chooseScenario = (v: Scenario) => {
    const sc = SCENARIOS.find((s) => s.value === v) ?? SCENARIOS[0]
    set({ scenario: v, P: sc.P, noise: sc.noise, cue: sc.cue, reversed: sc.reversed })
  }

  return (
    <FigureFrame
      width="fill"
      height="auto"
      title="Hopfield memory: recall one neuron at a time"
      playback={pb}
      caption={
        <>
          The first P letters of HOPFIELD are stored in a network of 100 neurons (10 × 10, red +1, blue −1) with Hebbian
          weights. The start state is a letter with a fraction of its pixels flipped. Each update sets one neuron,
          outlined, to the sign of its local field; neurons are visited in a random order each sweep, and the run stops
          after a sweep with no change. The energy (right) never rises. Click pixels to flip them in the start state;
          drag the update line on the energy trace. The bars are the overlaps m with each stored letter, in the order of
          the stored letters, read row by row.
        </>
      }
      controls={
        <>
          <Select label="scenario" value={scenario} options={SCENARIOS} onChange={chooseScenario} />
          <NumberField
            label="stored letters $P$"
            value={P}
            onChange={(v) => set({ P: v })}
            min={1}
            max={WORD.length}
            step={1}
            integer
            format={(v) => `${v} (${WORD.slice(0, v)})`}
          />
          <NumberField
            label="fraction of pixels flipped"
            value={noise}
            onChange={(v) => set({ noise: v })}
            min={0}
            max={0.5}
            step={0.01}
          />
          <Select label="cue" value={cue} options={CUES} onChange={(v) => set({ cue: v })} />
          <Toggle label="reverse the cue" value={reversed} onChange={(v) => set({ reversed: v })} />
          <NumberField
            label="noise seed"
            value={seed}
            onChange={(v) => set({ seed: v })}
            min={0}
            step={1}
            integer
            slider={false}
          />
          <div className="flex w-full flex-wrap items-center gap-2">
            <div className="min-w-0 flex-1">
              <Player controller={pb} stamp={(k) => `update ${k}`} />
            </div>
            <Button
              variant="outline"
              size="sm"
              disabled={shown >= total}
              onClick={() => go(Math.min(total, (Math.floor(shown / N) + 1) * N))}
            >
              <FastForward /> Sweep
            </Button>
          </div>
        </>
      }
      readouts={[
        { label: 'update', value: `${shown} of ${total} (sweep ${Math.ceil(shown / N)})` },
        { label: 'energy', value: formatNumber(traj.energy[shown]) },
        { label: 'state', value: shown >= total && traj.converged ? `stable: ${verdict}` : verdict },
        {
          label: 'overlaps',
          value: letters
            .map((l, k) => `${l} ${overlaps[k] >= 0 ? '+' : '−'}${Math.abs(overlaps[k]).toFixed(2)}`)
            .join('  '),
        },
      ]}
    >
      <div className="grid gap-4 md:grid-cols-[1fr_1.4fr_1.6fr]">
        <div className="flex min-w-0 flex-col gap-1">
          <span className="text-xs text-muted-foreground">network state</span>
          <PixelImage
            width={GLYPH_SIZE}
            height={GLYPH_SIZE}
            values={spins}
            paths={paths}
            onCell={onCell}
            ariaLabel="Current state of the 100 neurons"
            className="mx-auto w-full max-w-[220px]"
          />
        </div>
        <div className="flex min-w-0 flex-col gap-1">
          <span className="text-xs text-muted-foreground">stored letters and overlaps m</span>
          <PixelImage
            width={stored.width}
            height={stored.height}
            values={stored.values}
            ariaLabel="The stored letters"
            className="mx-auto w-full max-w-[260px]"
          />
          <div role="img" aria-label="Overlap of the state with each stored letter">
            <ResponsiveChart className="min-w-0" aspect={1.8} build={buildOverlaps} />
          </div>
        </div>
        <div role="img" aria-label="Energy after each update" className="min-w-0">
          <ResponsiveChart
            className="min-w-0"
            aspect={1.3}
            build={buildEnergy}
            overlay={
              <DraggableLine
                colour={tk.tab1}
                axis="x"
                value={shown}
                onChange={go}
                min={0}
                max={total}
                step={1}
                label="update"
              />
            }
          />
        </div>
      </div>
    </FigureFrame>
  )
}
