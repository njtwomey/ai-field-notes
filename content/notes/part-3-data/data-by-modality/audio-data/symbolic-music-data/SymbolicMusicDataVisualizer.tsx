import { useCallback, useMemo } from 'react'
import { cartesian, lines, points } from 'omai-render/charts'
import type { Figure } from 'omai-render/figure'
import { FigureFrame, NumberField, ResponsiveChart, useParams, useTokens, Select } from 'omai-render/react'

type VisualizerMode = 'piano_roll_grid' | 'tokenization_density' | 'dtw_tempo_alignment'

const VISUALIZER_MODE_OPTIONS: { value: VisualizerMode; label: string }[] = [
  { value: 'piano_roll_grid', label: 'Piano Roll Discretization: Grid Resolution vs Matrix Sparsity (Müller 2015)' },
  { value: 'tokenization_density', label: 'Sequence Tokenization: Dense Piano Roll vs Sparse Event Tokens' },
  {
    value: 'dtw_tempo_alignment',
    label: 'Audio-to-Score Alignment: Rubato Performance vs Metronomic Grid (Hawthorne 2018)',
  },
]

export function SymbolicMusicDataVisualizer() {
  const tokens = useTokens()
  const { values, set } = useParams({
    visualizerMode: 'piano_roll_grid' as VisualizerMode,
    gridStepMs: 25,
    polyphonicNotes: 4,
  })

  const { visualizerMode, gridStepMs, polyphonicNotes } = values

  const results = useMemo(() => {
    if (visualizerMode === 'piano_roll_grid') {
      // Step resolutions from 10 ms to 100 ms
      const steps = [10, 20, 25, 30, 40, 50, 60, 80, 100]
      // 128 MIDI pitches. In any time-step, polyphonicNotes pitches are active.
      // Sparsity = 1 - (polyphonicNotes / 128)
      // Jitter error (ms) = step / 2
      const jitterError = steps.map((s) => s / 2)
      const sparsityPercent = steps.map(() => (1 - polyphonicNotes / 128) * 100)

      const currJitter = gridStepMs / 2
      const currSparsity = (1 - polyphonicNotes / 128) * 100

      return {
        x: steps,
        y: jitterError,
        baseline: sparsityPercent,
        stat1: `Resolution: ${gridStepMs} ms / frame`,
        stat2: `Timing jitter: ±${currJitter.toFixed(1)} ms`,
        stat3: `Matrix sparsity: ${currSparsity.toFixed(1)}%`,
        warning:
          gridStepMs >= 50
            ? 'Coarse quantization: Time steps >= 50 ms erase human expressive microtiming, swing, and ornaments'
            : 'Fine temporal grid: Captures expressive performance nuance, but 2D piano roll matrix exceeds 96% sparsity',
        axisXLabel: 'Piano Roll Time-Step Quantization Grid (ms)',
        axisYLabel: 'Max Timing Discretization Jitter Error (ms)',
        xRange: [5, 105] as [number, number],
        yRange: [0, 55] as [number, number],
      }
    } else if (visualizerMode === 'tokenization_density') {
      // Piece length in seconds: 10, 20, 30, 60, 90, 120
      const lengths = [10, 20, 30, 45, 60, 90, 120]
      // Dense 2D piano roll frames: length / (gridStepMs / 1000)
      const frames = lengths.map((l) => Math.round(l / (gridStepMs / 1000)))
      // Event tokens (REMI / MIDI-like): ~4 events per note (Pitch, Velocity, Duration, TimeShift)
      // Note rate ~ 4 notes per second * polyphony
      const noteRate = 4 * polyphonicNotes
      const eventTokens = lengths.map((l) => Math.round(l * noteRate * 3.5))

      const currFrames = Math.round(60 / (gridStepMs / 1000))
      const currTokens = Math.round(60 * noteRate * 3.5)

      return {
        x: lengths,
        y: eventTokens,
        baseline: frames,
        stat1: `Active voice count: ${polyphonicNotes}`,
        stat2: `60s event tokens: ${currTokens.toLocaleString()}`,
        stat3: `60s piano roll frames: ${currFrames.toLocaleString()}`,
        warning:
          currTokens < currFrames
            ? 'Event tokenization achieves superior compression: Serializing discrete note events avoids storing empty piano roll silence'
            : 'High polyphony: Complex orchestral scores with dense chord voicings increase token sequence length',
        axisXLabel: 'Musical Excerpt Duration (Seconds)',
        axisYLabel: 'Sequence Length / Element Count',
        xRange: [5, 125] as [number, number],
        yRange: [0, Math.max(...eventTokens, ...frames) * 1.1] as [number, number],
      }
    } else {
      // Audio to score DTW alignment across 10 musical bars
      const bars = [1, 2, 3, 4, 5, 6, 7, 8, 9, 10]
      // Strict metronomic score tempo (constant 2.0 seconds per bar = cumulative 2 * bar)
      const scoreTime = bars.map((b) => b * 2.0)
      // Expressive human performance with rubato (accel and ritardando)
      const performanceTime = bars.map((b) => b * 2.0 + Math.sin(b * 0.7) * 1.2)

      const maxDrift = 1.2

      return {
        x: bars,
        y: performanceTime,
        baseline: scoreTime,
        stat1: 'Alignment: Chroma-based DTW',
        stat2: `Max rubato tempo drift: ±${maxDrift.toFixed(1)} s`,
        stat3: 'Dynamic Time Warping Converged',
        warning:
          'Human performances deviate significantly from strict score grids (rubato); DTW aligns acoustic chroma features to symbolic pitches',
        axisXLabel: 'Musical Measure Index (Bars)',
        axisYLabel: 'Cumulative Performance Elapsed Time (Seconds)',
        xRange: [0.5, 10.5] as [number, number],
        yRange: [0, 24] as [number, number],
      }
    }
  }, [visualizerMode, gridStepMs, polyphonicNotes])

  const build = useCallback(
    (fig: Figure) =>
      cartesian(
        [
          lines([
            {
              name:
                visualizerMode === 'piano_roll_grid'
                  ? 'Matrix Sparsity Reference Threshold (%)'
                  : visualizerMode === 'tokenization_density'
                    ? 'Dense Piano Roll Frame Count'
                    : 'Strict Metronomic Score Reference (Constant Tempo)',
              x: results.x,
              y: results.baseline,
              colour: tokens.tab2,
              width: 1.8,
              dash: 'dashed',
            },
            {
              name:
                visualizerMode === 'piano_roll_grid'
                  ? 'Discretization Timing Jitter (ms)'
                  : visualizerMode === 'tokenization_density'
                    ? 'Sparse Event Token Count (REMI Format)'
                    : 'Observed Human Performance Timeline (Rubato)',
              x: results.x,
              y: results.y,
              colour: tokens.tab0,
              width: 2.5,
            },
          ]),
          points([{ name: 'Configuration Anchors', x: results.x, y: results.y, colour: tokens.tab0, size: 7 }]),
        ],
        {
          figure: fig,
          title: 'Symbolic Music Representation Profile',
          x: {
            label: results.axisXLabel,
            limits: results.xRange,
          },
          y: {
            label: results.axisYLabel,
            limits: results.yRange,
          },
        },
      ),
    [results, visualizerMode, tokens],
  )

  return (
    <FigureFrame
      width="fill"
      height="auto"
      title="Symbolic Music Data: Piano Roll Grids, Event Tokenization, and Score-Audio Alignment"
      caption="Representing symbolic musical compositions: Trade-offs between continuous time-step quantization and matrix sparsity, discrete event tokenization compression, and acoustic DTW alignment under expressive rubato."
      controls={
        <>
          <Select
            width="fill"
            label="symbolic representation perspective"
            value={values.visualizerMode}
            onChange={(v) => set({ visualizerMode: v })}
            options={VISUALIZER_MODE_OPTIONS}
          />
          <NumberField
            label="piano roll time-step resolution (ms)"
            value={values.gridStepMs}
            onChange={(v) => set({ gridStepMs: v })}
            min={10}
            max={100}
            step={5}
          />
          <NumberField
            label="average active notes / polyphony voice count"
            value={values.polyphonicNotes}
            onChange={(v) => set({ polyphonicNotes: v })}
            min={1}
            max={8}
            step={1}
          />
        </>
      }
      readouts={[
        { label: 'Symbolic Setup', value: results.stat1 },
        { label: 'Precision Metric', value: results.stat2 },
        {
          label: (
            <>
              <span
                aria-hidden
                className="mr-1.5 inline-block size-2 rounded-full"
                style={{ background: visualizerMode === 'piano_roll_grid' ? tokens.tab3 : tokens.tab0 }}
              />
              {visualizerMode === 'piano_roll_grid'
                ? 'Matrix Sparsity'
                : visualizerMode === 'tokenization_density'
                  ? 'Sequence Scale'
                  : 'Alignment Status'}
            </>
          ),
          value: results.stat3,
        },
        {
          label: (
            <>
              <span
                aria-hidden
                className="mr-1.5 inline-block size-2 rounded-full"
                style={{ background: tokens.tab7 }}
              />
              {'Representation Directive'}
            </>
          ),
          value: results.warning,
        },
      ]}
    >
      <ResponsiveChart aspect={2} narrowAspect={1.4} build={build} />
    </FigureFrame>
  )
}
