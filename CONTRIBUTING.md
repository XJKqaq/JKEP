# Contributing

Use Python 3.12 and a CUDA-enabled PyTorch/Triton environment for GPU work.
Install this checkout with `python -m pip install --no-deps --no-build-isolation -e .`.

## Code Layout

- `jkep/`: reusable runtime; no imports from examples or tests.
- `examples/`: executable MoE, FP8, pipeline, and vLLM entry points.
- `tests/`: small launch, format, resource, and distributed dependency checks.
- `benchmarks/`: repeatable measurements; do not run as part of unit tests.
- `experiments/`: opt-in vLLM compile/Graph experiments.
- `docs/`: architecture, usage, and profiling documentation.

The pipeline implementation is `jkep/backends/pipeline.py`: two slots, one
EP NCCL communicator, and one additional communication scheduling stream.
Do not introduce alternative historical pipelines into its normal execution path.

## Local Checks

```bash
python tools/check_repository.py
CUDA_VISIBLE_DEVICES='' OMP_NUM_THREADS=1 python -m unittest discover -s tests -v
```

For changes to distributed code, use two idle GPUs and run the examples and
`tests/check_pipeline_return.py` as documented in [the pipeline guide](docs/guides/pipeline.md).
CPU checks do not validate NCCL behavior or GPU numerical accuracy. The standalone
PyTorch Reference suite is intentionally not included in this distribution.

Document tensor shapes, dtypes, layout changes, collective ordering, and buffer
lifetime. Report actual commands and distinguish skipped checks from passes.
Use CUDA Events at measurement boundaries; performance claims need repeatable
measurements, and overlap claims additionally need a GPU timeline.

Do not commit checkpoints, credentials, virtual environments, generated worker
copies, raw logits, profiler traces, or local machine configuration. Keep run
outputs under `results/`. Attribute imported code and preserve its license terms;
see [third-party provenance](docs/third_party/README.md).
