#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Workflow Convenience Function for AutoPoly Package

This module provides :func:`generate`, a thin one-shot convenience function
that composes the three pipeline stages:

    GeometryBuilder  (stage 1: FF-agnostic coordinates -> geometry/)
    UnitTyper        (stage 2: force-field typing      -> build/<ff>/)
    BoxPacker        (stage 3: box packing + moltemplate -> moltemplate/)

All stage logic lives in the stage modules (geometry.py, typing.py,
packer.py, packing/). Use the stage classes directly when you need control
between stages (e.g. typing one geometry under multiple force fields); use
generate() when a single force field one-shot run is all you need.

Created on 2026-01-06
@author: zwu
"""
import random
from dataclasses import replace
from typing import List, Optional

from ..core.system import logger
from ..core.exceptions import ValidationError, WorkflowError
from ..core.seeds import SeedPlan
from ..models.molecule import Molecule
from ..models.polymer import Polymer
from ..packing import AUTO_COUNT, PlacementResult, SubstrateSpec
from .geometry import (
    GeometryBuilder,
    GeometryConfig,
    is_inorganic_component,
    is_molecule_model,
)
from .typing import UnitTyper
from .packer import BoxPacker

__all__ = ["generate"]


def generate(
    system: object,
    name: str,
    models: List[object],
    force_field: str = "oplsaa",
    *,
    strategy: str = "mc_random",
    geometry_config: Optional[GeometryConfig] = None,
    box_size: Optional[float] = None,
    mc_max_attempts: Optional[int] = None,
    monomer_density: Optional[float] = None,
    rng_seed: Optional[int] = None,
    run_moltemplate: bool = True,
    substrate: Optional[SubstrateSpec] = None,
    subtract: Optional[list] = None,
    box_dims: Optional[tuple] = None,
    typer_options: Optional[dict] = None,
    packing: Optional[object] = None,
    inorganic_force_fields: Optional[dict] = None,
    allow_unqualified: bool = False,
    extra_parameters: Optional[list] = None,
) -> PlacementResult:
    """
    Generate a complete LAMMPS system in one call (three-stage pipeline).

    Runs GeometryBuilder -> UnitTyper -> BoxPacker, producing:

    - ``<out>/<name>/geometry/geometry.json``
    - ``<out>/<name>/build/<ff>/*.lt`` + ``units.json``
    - ``<out>/<name>/moltemplate/system.lt`` -> moltemplate -> ``system.data`` etc.

    Args:
        system: System object providing get_folder_path().
        name: Project name; outputs go to ``<out>/<name>/``.
        models: List of Polymer and/or Molecule objects (the "film" models
            when a substrate is used), optionally with Nanoparticle fillers
            (AutoPoly.nanoparticles).
        force_field: Force field name (see FORCE_FIELD_REGISTRY).
            Defaults to "oplsaa".
        strategy: Box packing strategy ("mc_random", "grid",
            "on_substrate", ...). Defaults to "mc_random": atom-level
            random placement in a periodic box, chains regrown in place
            when they do not fit (see docs/guides/mc-placement.md).
            When ``substrate`` is given and strategy is left at its
            default, "on_substrate" is selected automatically; with
            Nanoparticle fillers, "nanocomposite_mc" (the same engine as
            "mc_random").
        geometry_config: Optional GeometryConfig for stage 1 (MC chain
            growth parameters). Defaults to GeometryConfig().
        box_size: Optional explicit box edge length (Angstrom) for stage 3.
        mc_max_attempts: Maximum random placement attempts per instance
            (filler, molecule, ring; chains in "rigid" mode). Defaults to
            None: NanocompositePacking.max_attempts (4000) for "mc_random",
            10000 for "on_substrate".
        monomer_density: Monomer number density (monomers/A^3) for the
            auto-sized box. Defaults to None. "mc_random" sizes the box by
            mass density (NanocompositePacking.initial_density, 0.35
            g/cm^3) and uses a larger box where this density asks for
            one; "on_substrate" sizes the film at this density (0.085
            when None).
        rng_seed: Optional master seed for reproducible conformer
            embedding (stage 1), MC chain growth (stage 1), box packing
            (stage 3), and built-in substrate slab construction. Each
            stage derives its own stable sub-seed; explicit
            ``GeometryConfig.conformer_seed``, ``GeometryConfig.rng_seed``,
            and ``SubstrateSpec.slab_seed`` values take precedence over the
            derived ones. Atactic/isotactic tacticity is re-drawn from the
            seed on copies of the Polymer models (the caller's objects keep
            the choices drawn at construction).
        run_moltemplate: Run moltemplate at the end of stage 3.
            Defaults to True.
        substrate: Optional SubstrateSpec describing a physical substrate
            slab; film models are packed on top of it. Selects the
            "on_substrate" strategy automatically.
        subtract: Optional list of CarveRegion specs (CutAbove, Cylinder,
            ...) removing whole instances after placement. Supported by
            "mc_random" (without fillers) and "on_substrate".
        box_dims: Optional per-axis box sides (lx, ly, lz) in Angstrom;
            any element may be None (auto-sized). Overrides box_size per
            axis where given.
        typer_options: Optional force-field-specific typing options, forwarded
            to the stage-2 typer. For force_field="openff": OpenFFTyper
            kwargs (``offxml``, ``charge_method``
            ("nagl"/"am1bcc"/"gasteiger"), ``nagl_model``, ``neutralize``).
            For "gaff"/"gaff2": ``{"typing_backend": "antechamber"}`` takes
            the atom types from a user-installed AmberTools antechamber
            (optional ``antechamber`` path and ``timeout``).
        packing: Optional NanocompositePacking configuring the
            atom-level placement ("mc_random" / "nanocomposite_mc"):
            initial/target density, clearances, filler gap, attempts,
            seed.
        inorganic_force_fields: Optional {component id: inorganic force
            field} stage-2 overrides (e.g. {"substrate": "clayff"}).
        allow_unqualified: Type nanoparticle combinations that are not in
            the qualification matrix (recorded as user-qualified).
        extra_parameters: Optional list of moltemplate .lt files with
            bonded parameters the force field lacks, imported after the
            force field (see BoxPacker and "Missing bonded parameters" in
            docs/guides/force-fields.md).

    Returns:
        PlacementResult from the packing stage.

    Raises:
        WorkflowError: If any critical step fails or required files are missing
        ValidationError: On contradictory strategy/substrate/subtract
                         combinations or unresolvable substrate counts.

    Example:
        >>> from AutoPoly import System, Polymer, generate
        >>> system = System(out="pmma_out")
        >>> polymer = Polymer(chain_num=4, sequence=sequence,
        ...                   topology="linear", tacticity="atactic")
        >>> generate(system, "pmma", [polymer], force_field="oplsaa")

        >>> # Film on a substrate slab:
        >>> from AutoPoly.packing import SubstrateSpec
        >>> spec = SubstrateSpec(model=Molecule(Count=200, Smiles="O=[Si]=O",
        ...                                   Name="sio2"),
        ...                      thickness=15.0, packing="grid", gap=3.0)
        >>> generate(system, "pmma_on_sio2", [polymer],
        ...          substrate=spec, box_dims=(60.0, 60.0, None))
    """
    try:
        logger.info("Starting LAMMPS data file generation using Moltemplate")

        plan = SeedPlan(rng_seed)
        models = _resolve_tacticity(models, plan)
        geometry_config = _resolve_geometry_config(geometry_config, plan)
        substrate = _resolve_substrate_seed(substrate, plan)

        fillers = [m for m in models if is_inorganic_component(m)]
        strategy = _resolve_strategy(strategy, substrate, subtract, fillers)
        packing_seed = _resolve_packing_seed(strategy, packing, plan)
        _log_effective_seeds(geometry_config, substrate, packing_seed)
        substrate_models = _resolve_substrate_models(
            substrate, box_dims,
            tacticity_rng=_tacticity_rng(plan, len(models)),
        )
        inorganic = _resolve_inorganic_components(substrate, box_dims)

        # Stage 1: force-field-agnostic geometry (incl. inorganic
        # components: built-in substrate slabs, nanoparticles)
        build_kwargs = {"substrate_models": substrate_models}
        if inorganic:
            build_kwargs["inorganic"] = inorganic
        geometry_result = GeometryBuilder(
            system, name, config=geometry_config
        ).build(models, **build_kwargs)

        # Stage 2: force-field typing on the stored geometry
        typer_kwargs = {"typer_options": typer_options}
        if inorganic_force_fields:
            typer_kwargs["inorganic_force_fields"] = inorganic_force_fields
        if allow_unqualified:
            typer_kwargs["allow_unqualified"] = True
        units = UnitTyper(
            geometry_result.dir, force_field, **typer_kwargs
        ).type()

        # Stage 3: box packing + moltemplate
        result = BoxPacker(
            system,
            name,
            strategy=strategy,
            box_size=box_size,
            mc_max_attempts=mc_max_attempts,
            monomer_density=monomer_density,
            rng_seed=packing_seed,
            run_moltemplate=run_moltemplate,
            substrate=substrate,
            subtract=subtract,
            box_dims=box_dims,
            **({"packing": packing} if packing is not None else {}),
            **({"extra_parameters": extra_parameters}
               if extra_parameters else {}),
        ).pack(units)

        logger.info("Successfully completed polymer generation")
        return result

    except Exception as e:
        raise WorkflowError(
            f"Error in generate: {str(e)}"
        ) from e


def _tacticity_rng(plan: SeedPlan, index: int) -> Optional[random.Random]:
    """Tacticity generator of the index-th model (None without a master)."""
    seed = plan.seed_for("tacticity")
    if seed is None:
        return None
    # seed < 2**31, so distinct (seed, index) pairs give distinct states
    return random.Random(seed + index * 2**31)


def _resolve_tacticity(models: List[object], plan: SeedPlan) -> List[object]:
    """
    Re-draw random tacticity choices from the master seed.

    Polymer draws atactic (and the isotactic chirality) choices with the
    global ``random`` module when it is constructed, so the same master
    seed would otherwise build different chains in different processes.
    Seeded runs use re-drawn copies; the caller's models are not modified.
    """
    if plan.master_seed is None:
        return models
    resolved = []
    for index, model in enumerate(models):
        if (isinstance(model, Polymer)
                and model.tacticity in ("atactic", "isotactic")):
            redrawn = object.__new__(type(model))
            redrawn.__dict__.update(model.__dict__)
            redrawn.set_Sequence(rng=_tacticity_rng(plan, index))
            model = redrawn
        resolved.append(model)
    return resolved


def _resolve_geometry_config(
    config: Optional[GeometryConfig], plan: SeedPlan
) -> Optional[GeometryConfig]:
    """
    Fill unset stage-1 seeds from the master plan without mutating config.

    Explicit ``conformer_seed``/``rng_seed`` values win. Without a master
    seed the caller's config (including a mock) is forwarded unchanged.
    """
    if plan.master_seed is None:
        return config

    conformer_seed = plan.seed_for("conformer")
    geometry_seed = plan.seed_for("geometry")
    if config is None:
        return GeometryConfig(
            conformer_seed=conformer_seed, rng_seed=geometry_seed
        )
    if not isinstance(config, GeometryConfig):
        return config

    updates = {}
    if getattr(config, "conformer_seed", None) is None:
        updates["conformer_seed"] = conformer_seed
    if getattr(config, "rng_seed", None) is None:
        updates["rng_seed"] = geometry_seed
    return replace(config, **updates)


def _resolve_substrate_seed(
    substrate: Optional[SubstrateSpec], plan: SeedPlan
) -> Optional[SubstrateSpec]:
    """Fill a builder slab's unset seed from the master plan."""
    if substrate is None or plan.master_seed is None:
        return substrate
    if not substrate.is_builder or substrate.slab_seed is not None:
        return substrate
    return replace(substrate, slab_seed=plan.seed_for("slab"))


def _resolve_packing_seed(
    strategy: str, packing: Optional[object], plan: SeedPlan
) -> Optional[int]:
    """
    Effective packing seed: an explicit NanocompositePacking seed wins.

    Only the atom-level strategy ("mc_random" / "nanocomposite_mc") reads
    ``packing.seed``; other strategies keep the master-derived packing
    sub-seed.
    """
    if (strategy in ("mc_random", "nanocomposite_mc") and packing is not None
            and getattr(packing, "seed", None) is not None):
        return packing.seed
    return plan.seed_for("packing")


def _log_effective_seeds(
    config: Optional[GeometryConfig],
    substrate: Optional[SubstrateSpec],
    packing_seed: Optional[int],
) -> None:
    """Log the seeds actually handed to each stochastic stream."""
    if isinstance(config, GeometryConfig):
        conformer_seed = (config.conformer_seed
                          if config.conformer_seed is not None else 42)
        geometry_seed = config.rng_seed
    elif config is None:
        conformer_seed, geometry_seed = 42, None
    else:
        conformer_seed, geometry_seed = None, None

    slab_seed = None
    if substrate is not None and substrate.is_builder:
        slab_seed = substrate.effective_slab_seed

    logger.info(
        "Effective seeds: conformer=%s geometry=%s packing=%s slab=%s",
        conformer_seed, geometry_seed, packing_seed, slab_seed,
    )


def _resolve_strategy(
    strategy: str,
    substrate: Optional[SubstrateSpec],
    subtract: Optional[list],
    fillers: Optional[list] = None,
) -> str:
    """
    Pick the packing strategy from the substrate/subtract/filler arguments.

    A substrate auto-selects "on_substrate" when strategy is left at the
    "mc_random" default; combining a substrate with any other explicit
    strategy is contradictory and rejected. Subtract regions require a
    strategy that implements whole-instance removal.  Nanoparticle fillers
    auto-select "nanocomposite_mc"; fillers together with a substrate
    (filled film on a slab) are a later milestone and are rejected rather
    than silently ignoring the filler obstacles.
    """
    if fillers:
        if substrate is not None:
            raise ValidationError(
                "Nanoparticle fillers together with a substrate (filled film "
                "on a slab, 'nanocomposite_on_substrate') are not supported "
                "yet: the placement must respect both the slab region and "
                "the filler obstacles"
            )
        if strategy == "mc_random":
            # same engine; the name marks filler systems in the reports
            logger.info("Nanoparticle fillers given: selecting strategy "
                        "'nanocomposite_mc'")
            return "nanocomposite_mc"
        if strategy != "nanocomposite_mc":
            raise ValidationError(
                f"Nanoparticle fillers conflict with strategy '{strategy}' "
                "(it cannot place filler obstacles); use "
                "strategy='nanocomposite_mc'"
            )
        if subtract:
            raise ValidationError(
                "subtract=... is not supported with nanoparticle fillers"
            )
        return strategy
    if substrate is not None:
        if strategy == "mc_random":
            logger.info("Substrate given: selecting strategy 'on_substrate'")
            return "on_substrate"
        if strategy != "on_substrate":
            raise ValidationError(
                f"substrate=... conflicts with strategy='{strategy}'; "
                "use strategy='on_substrate' or leave the strategy default"
            )
    if subtract and strategy == "grid":
        raise ValidationError(
            "subtract=... is not supported by strategy 'grid'; "
            "use 'mc_random' or 'on_substrate'"
        )
    return strategy


def _resolve_inorganic_components(
    substrate: Optional[SubstrateSpec],
    box_dims: Optional[tuple],
) -> List[object]:
    """
    Stage-1 inorganic components implied by the arguments: a built-in
    substrate slab (SubstrateSpec(builder=...)) is built in stage 1 and
    typed in stage 2; stage 3 only places it.
    """
    if substrate is None or not substrate.is_builder:
        return []
    from ..surfaces.component import BuiltinSlabComponent
    return [BuiltinSlabComponent(substrate, box_dims)]


def _resolve_substrate_models(
    substrate: Optional[SubstrateSpec],
    box_dims: Optional[tuple],
    tacticity_rng: Optional[random.Random] = None,
) -> List[object]:
    """
    Resolve the substrate model list for the geometry stage.

    Handles count overrides: a positive int replaces the model's
    Count/chain_num; AUTO_COUNT derives the instance count from slab
    volume x density (Molecule substrates only, explicit lateral box_dims
    required). External .lt substrates contribute no models.
    """
    if substrate is None or substrate.is_external or substrate.is_builder:
        return []

    model = substrate.model
    count = substrate.count
    if count is None:
        return [model]

    if count == AUTO_COUNT:
        if not is_molecule_model(model):
            raise ValidationError(
                "SubstrateSpec count='auto' is only supported for Molecule "
                "substrates; give a Polymer substrate an explicit chain_num"
            )
        dims = box_dims or (None, None, None)
        lx, ly = dims[0], dims[1]
        if lx is None or ly is None:
            raise ValidationError(
                "SubstrateSpec count='auto' requires explicit lateral "
                "box_dims=(lx, ly, ...) so the slab area is known"
            )
        count = int(substrate.density * lx * ly * substrate.thickness)
        if count < 1:
            raise ValidationError(
                f"Auto substrate count resolved to {count} "
                f"(density={substrate.density}, area={lx}x{ly}, "
                f"thickness={substrate.thickness}); increase the slab "
                f"dimensions or density"
            )
        logger.info(f"Auto substrate count: {count} instances")

    if is_molecule_model(model):
        return [Molecule(Count=int(count), Smiles=model.Smiles,
                         Name=model.molecule_name)]

    # Polymer substrate: override chain_num, keep the chemistry
    overridden = object.__new__(type(model))
    overridden.__dict__.update(model.__dict__)
    overridden.chain_num = int(count)
    overridden.set_Sequence(rng=tacticity_rng)
    return [overridden]
