/**
 * Shared by the explanation pages: the Train / Stop row of the small MLP (`MlpTrainRow`: trained in the page's worker
 * by `useTrainedMlp`, with a player over its checkpoints) under a step label, as the pages number their control rows.
 */
import type { ReactNode } from 'react'
import type { TrainedMlp } from './mlp'
import { MlpTrainRow } from './mlp-controls'

/** The Train / Stop row with progress, status and (optionally) the checkpoint player, under its label. */
export function TrainRow({
  label = 'train',
  trained,
  stale,
  mlp,
  onTrain,
  note,
  player = true,
  extra,
}: {
  label?: string
  trained: boolean
  stale: boolean
  mlp: TrainedMlp
  onTrain: () => void
  note?: string
  player?: boolean
  extra?: ReactNode
}) {
  return (
    <div className="flex w-full flex-col gap-1.5">
      <span className="text-xs font-medium text-muted-foreground">{label}</span>
      <MlpTrainRow
        trained={trained}
        stale={stale}
        mlp={mlp}
        onTrain={onTrain}
        note={note}
        player={player}
        extra={extra}
      />
    </div>
  )
}
