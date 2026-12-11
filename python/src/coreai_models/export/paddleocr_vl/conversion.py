from __future__ import annotations

import inspect

import coreai_torch
import torch


def add_named_exported_program(
    converter,
    exported_program,
    *,
    entrypoint_name: str,
    input_names: list[str],
    output_names: list[str],
    state_names: list[str] | None = None,
):
    fn = converter.add_exported_program

    signature = inspect.signature(fn)
    parameters = signature.parameters

    kwargs = {
        "input_names": input_names,
        "output_names": output_names,
    }

    if state_names is not None:
        if "state_names" not in parameters:
            raise RuntimeError(
                f"Installed coreai-torch does not expose state_names.\nsignature: {signature}"
            )

        kwargs["state_names"] = state_names

    possible_names = (
        "entrypoint_name",
        "entry_point_name",
        "function_name",
        "name",
    )

    selected = None

    for candidate in possible_names:
        if candidate in parameters:
            kwargs[candidate] = entrypoint_name

            selected = candidate
            break

    if selected is None:
        raise RuntimeError(
            "Installed coreai-torch does not expose "
            "a multi-entrypoint name parameter.\n"
            f"signature: {signature}"
        )

    print(f"add_exported_program {entrypoint_name} using {selected}=...")

    fn(
        exported_program,
        **kwargs,
    )


def decompose_exported_program(
    exported_program: torch.export.ExportedProgram,
):
    return exported_program.run_decompositions(coreai_torch.get_decomp_table())
