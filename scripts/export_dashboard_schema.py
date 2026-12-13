"""Export dashboard Pydantic schemas to an OpenAPI 3.1.0 JSON document without importing torch."""

from __future__ import annotations

import importlib.util
import json
import logging
import sys
from pathlib import Path
from types import ModuleType
from typing import Annotated, Any

import typer
from pydantic import BaseModel
from pydantic.json_schema import JsonSchemaMode, models_json_schema

LOGGER = logging.getLogger(__name__)

REPO_ROOT = Path(__file__).resolve().parent.parent
DEFAULT_SCHEMAS_PATH = REPO_ROOT / "densor" / "dashboard" / "schemas.py"

app = typer.Typer(
    add_completion=False,
    rich_markup_mode=None,
    context_settings={"help_option_names": ["-h", "--help"]},
    help="Export Densor dashboard Pydantic schemas to deterministic OpenAPI 3.1.0 JSON.",
)


def load_schemas_module(schemas_path: Path = DEFAULT_SCHEMAS_PATH) -> ModuleType:
    """Load `densor/dashboard/schemas.py` directly without importing `densor` or `torch`.

    Args:
        schemas_path: Path to the Pydantic schemas Python module.

    Returns:
        The dynamically loaded module object.

    Raises:
        FileNotFoundError: If `schemas_path` does not exist.
        RuntimeError: If the module spec or loader cannot be constructed.
    """
    if not schemas_path.is_file():
        raise FileNotFoundError(f"Schemas module not found: {schemas_path}")
    module_name = "_densor_dashboard_schemas_isolated"
    spec = importlib.util.spec_from_file_location(module_name, schemas_path)
    if spec is None or spec.loader is None:
        raise RuntimeError(f"Failed to create module spec for {schemas_path}")
    module = importlib.util.module_from_spec(spec)
    sys.modules[module_name] = module
    spec.loader.exec_module(module)
    return module


def collect_schema_models(module: ModuleType) -> list[type[BaseModel]]:
    """Collect public `pydantic.BaseModel` subclasses defined in `module`.

    Args:
        module: Loaded schemas module.

    Returns:
        Sorted list of public `BaseModel` subclasses defined directly in `module`.
    """
    models: list[type[BaseModel]] = []
    for name, obj in vars(module).items():
        if name.startswith("_"):
            continue
        if isinstance(obj, type) and issubclass(obj, BaseModel) and obj is not BaseModel:
            if obj.__module__ == module.__name__:
                models.append(obj)
    models.sort(key=lambda cls: cls.__name__)
    return models


def build_openapi_document(schemas_path: Path = DEFAULT_SCHEMAS_PATH) -> dict[str, Any]:
    """Build a deterministic OpenAPI 3.1.0 document from dashboard Pydantic schemas.

    Args:
        schemas_path: Path to `densor/dashboard/schemas.py`.

    Returns:
        OpenAPI 3.1.0 dictionary containing sorted `components.schemas`.

    Raises:
        FileNotFoundError: If `schemas_path` does not exist.
        RuntimeError: If no public Pydantic models are found or module loading fails.
    """
    module = load_schemas_module(schemas_path)
    models = collect_schema_models(module)
    if not models:
        raise RuntimeError(f"No public BaseModel classes found in {schemas_path}")

    model_inputs: list[tuple[type[BaseModel], JsonSchemaMode]] = [(m, "serialization") for m in models]
    schemas_by_model, top_level = models_json_schema(
        model_inputs,
        ref_template="#/components/schemas/{model}",
    )

    schemas_map: dict[str, Any] = {}
    defs = top_level.get("$defs")
    if isinstance(defs, dict):
        for def_name, def_schema in defs.items():
            schemas_map[str(def_name)] = def_schema
    for (model_cls, _mode), model_schema in schemas_by_model.items():
        if model_cls.__name__ not in schemas_map:
            schemas_map[model_cls.__name__] = model_schema

    return {
        "openapi": "3.1.0",
        "info": {
            "title": "Densor Cluster Debug Dashboard",
            "version": "0.1.0",
        },
        "paths": {},
        "components": {
            "schemas": dict(sorted(schemas_map.items())),
        },
    }


def export_schema(output: Path | None = None, schemas_path: Path = DEFAULT_SCHEMAS_PATH) -> str:
    """Serialize the OpenAPI document to JSON and optionally write it to `output`.

    Args:
        output: Optional destination file path. Writes to stdout when `None`.
        schemas_path: Path to `densor/dashboard/schemas.py`.

    Returns:
        Serialized deterministic JSON string with a trailing newline.
    """
    doc = build_openapi_document(schemas_path=schemas_path)
    payload = json.dumps(doc, indent=2, sort_keys=True) + "\n"
    if output is not None:
        output.parent.mkdir(parents=True, exist_ok=True)
        output.write_text(payload, encoding="utf-8")
        LOGGER.info("Wrote OpenAPI schema to %s (%d bytes)", output, len(payload))
    else:
        sys.stdout.write(payload)
    return payload


@app.command()
def cli(
    output: Annotated[
        Path | None,
        typer.Option("--output", "-o", help="Write OpenAPI JSON to this path instead of stdout."),
    ] = None,
    schemas: Annotated[
        Path,
        typer.Option("--schemas", help="Path to densor/dashboard/schemas.py."),
    ] = DEFAULT_SCHEMAS_PATH,
) -> None:
    """Export Densor dashboard schemas as OpenAPI 3.1.0 JSON.

    Args:
        output: Optional destination JSON file path.
        schemas: Path to the dashboard Pydantic schemas file.
    """
    logging.basicConfig(level=logging.INFO, format="%(levelname)s %(name)s: %(message)s")
    export_schema(output=output, schemas_path=schemas)


def main() -> None:
    """CLI entrypoint for exporting dashboard OpenAPI schemas."""
    app()


if __name__ == "__main__":
    main()
