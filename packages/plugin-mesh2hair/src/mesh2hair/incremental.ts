/**
 * Cooperative execution helpers for long CPU stages (strand tracing and interior cleanup).
 *
 * A steps generator does its work between checkpoints, yields its progress (`0..1`) at each
 * checkpoint, and returns its result. Draining it in one call gives the synchronous result;
 * advancing it a few milliseconds at a time keeps the browser responsive. Checkpoints sit
 * between units of work and change nothing in the computation: both ways give identical output.
 */
export type ProgressSteps<T> = Generator<number, T, void>;

/** Runs a steps generator to its end in one call and returns its result. */
export function runStepsToCompletion<T>(steps: ProgressSteps<T>): T {
  for (;;) {
    const step = steps.next();
    if (step.done) return step.value;
  }
}

/**
 * Re-yields the progress of `steps` mapped into `[start, start + span]` of the caller's
 * progress, and returns its result. Closing the outer generator closes `steps` too.
 */
export function* scaleStepProgress<T>(
  steps: ProgressSteps<T>,
  start: number,
  span: number
): ProgressSteps<T> {
  try {
    for (;;) {
      const step = steps.next();
      if (step.done) return step.value;
      yield start + span * Math.min(1, Math.max(0, step.value));
    }
  } finally {
    steps.return(undefined as T);
  }
}
