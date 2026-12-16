# What the window cache reuses

The cache operates on the model's preprocessed patch rows. For a new image it groups changed rows by the encoder's window permutation, preserves the original patch projection batch shape, and repeats the local blocks on affected windows only up to the first full attention layer. It restores the complete hidden state before that layer. Every global block and every subsequent local block sees the complete updated state. An identical image can reuse the final visual embedding. Text and action outputs are never replayed.

Each instance keeps one snapshot for one frozen vision tower. Call `reset()` when weights or preprocessing semantics change. Processing a new layout or device invalidates the snapshot. Batches, video grids spanning multiple temporal patches, training, and autograd use the original forward function. The implementation targets Transformers 4.57.6. Numerical differences from kernel shapes are possible. Validate with tolerances on the intended precision.

`snapshot_bytes` counts logical tensor storage retained for the snapshot and layout. `compared_bytes` counts the size of a reference input compared with the new input. Neither measures physical bandwidth. Gathering windows, checking changes and copying state can cost more than dense execution, especially when a camera moves. Include those costs in latency measurements.
