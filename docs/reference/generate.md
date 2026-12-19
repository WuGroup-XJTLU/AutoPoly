# generate

One-shot convenience function composing the three pipeline stages
(`GeometryBuilder` → `UnitTyper` → `BoxPacker`). Use the stage classes
directly when you need control between stages (e.g. typing one geometry
under multiple force fields); use `generate()` for single-force-field
one-shot runs.

Beyond the bulk-melt default, `generate()` also accepts:

- `substrate=SubstrateSpec(...)` — build a film on a physical substrate
  slab (auto-selects the `on_substrate` strategy);
- `subtract=[CutAbove(...) / Cylinder(...) / ...]` — whole-instance carve
  regions applied after placement;
- `box_dims=(lx, ly, lz)` — rectangular boxes (per-axis auto-sizing with
  `None`);
- `typer_options={...}` — force-field-specific typing options:
  `"charge_method"` for `"gaff"`, `"gaff2"`, `"dreiding"` and `"openff"`
  (`"gasteiger"`, `"am1bcc"`, `"nagl"`; DREIDING also `"none"`; see
  [Partial charges](../guides/force-fields.md#partial-charges)) with an
  optional `"nagl_model"`; `"typing_backend": "antechamber"` for GAFF/GAFF2;
  `"offxml"` for OpenFF.

See the [Substrates & Films guide](../guides/substrates.md) for the full
surface-simulation workflow.

::: AutoPoly.pipeline.workflow
